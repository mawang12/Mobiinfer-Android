#pragma once
namespace shapes {
using Arena=unique_ptr<ggml_context,decltype(&ggml_free)>;
using Buffer=unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)>;
static Arena arena(){
    Arena c(ggml_init({2u<<20,nullptr,true}),ggml_free);
    require(c!=nullptr,"创建算子上下文失败");
    return c;
}
static unsigned int mix(unsigned int x){
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}

// Two disjoint top-8 choices. A deterministic codebook of quantized
// rows keeps the independent FP64 dot-product reference compact.
static bool experts(ggml_backend_t backend,ggml_type type,int K){
    constexpr int N=2304,E=16,T=2,U=8,R=256;
    const int B=K==2304?1:U;
    logf1("MUL_MAT_ID · %s · %s · K=%d N=%d · 16 槽 · top-8 × 2",
          B==1?"gate/up":"down",ggml_type_name(type),K,N);
    auto dev=ggml_backend_get_device(backend);
    const bool htp=ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    auto wc=arena(),ctx=arena();
    auto w=ggml_new_tensor_3d(wc.get(),type,K,N,E);
    ggml_set_name(w,B==1?"blk.0.ffn_gate_up_exps.weight":"blk.0.ffn_down_exps.weight");
    auto buft=ggml_backend_get_default_buffer_type(backend);
    using Upload=bool(*)(ggml_tensor*,int32_t,const void*,size_t);
    Upload upload=nullptr;
    if(htp){
        auto reg=ggml_backend_dev_backend_reg(dev);
        using Alloc=ggml_backend_buffer_type_t(*)(size_t);
        auto only=(Alloc)ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_buffer_type_alloc_only");
        upload=(Upload)ggml_backend_reg_get_proc_address(reg,"ggml_backend_upload_moe_expert");
        require(only && upload && ggml_backend_reg_dev_get(reg,0)==dev,"未找到 HTP0 专家上传接口");
        buft=only(0);
        require(buft!=nullptr,"缺少外置专家缓冲区");
    }
    Buffer weights(ggml_backend_alloc_ctx_tensors_from_buft(wc.get(),buft),ggml_backend_buffer_free);
    require(weights!=nullptr,"分配权重失败");
    ggml_backend_buffer_set_usage(weights.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,K,B,T);
    auto ids=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,U,T);
    auto y=ggml_mul_mat_id(ctx.get(),w,x,ids);
    auto graph=ggml_new_graph_custom(ctx.get(),32,false);
    ggml_build_forward_expand(graph,y);
    Buffer mem(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),ggml_backend_buffer_free);
    require(mem && ggml_backend_supports_op(backend,y),"所选后端无法执行该专家矩阵");
    vector<float> base(K*R),inputs(K*B*T),result(N*U*T,NAN);
    for(size_t i=0;i<base.size();i++) base[i]=(int(mix(i+773)%255)-127)/2048.f;
    for(size_t i=0;i<inputs.size();i++) inputs[i]=(mix(i+71)&1)?0.25f:-0.25f;
    size_t row=ggml_row_size(type,K);
    vector<uint8_t> q(row*R),slot(row*N);
    require(ggml_quantize_chunk(type,base.data(),q.data(),0,R,K,nullptr)==q.size(),"专家权重量化失败");
    const auto unpack=ggml_get_type_traits(type)->to_float;
    require(unpack!=nullptr,"无法生成专家参考值");
    unpack(q.data(),base.data(),base.size());
    auto code=[](int e,int n){return mix(e*2304+n+999)&255u;};
    for(int e=0;e<E;e++){
        for(int n=0;n<N;n++) memcpy(slot.data()+row*n,q.data()+row*code(e,n),row);
        if(upload) require(upload(w,e,slot.data(),slot.size()),"专家权重上传失败");
        else ggml_backend_tensor_set(w,slot.data(),e*slot.size(),slot.size());
    }
    int32_t chosen[U*T];
    for(int i=0;i<U*T;i++) chosen[i]=(7*i+11)%16;
    ggml_backend_tensor_set(x,inputs.data(),0,ggml_nbytes(x));
    ggml_backend_tensor_set(ids,chosen,0,sizeof(chosen));
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"专家矩阵计算失败");
    ggml_backend_tensor_get(y,result.data(),0,ggml_nbytes(y));
    double worst=0,worstRel=0;
    for(int i=0;i<U*T;i++){
        const float *a=inputs.data()+K*(i/U*B+i%B);
        double refs[R]={};
        for(int c=0;c<R;c++) for(int j=0;j<K;j++) refs[c]+=double(base[c*K+j])*a[j];
        double energy=0,errors=0;
        for(int n=0;n<N;n++){
            float got=result[i*N+n];
            if(!isfinite(got)) throw runtime_error("专家输出含 NaN 或 Inf");
            double ref=refs[code(chosen[i],n)],d=got-ref;
            errors+=d*d; energy+=ref*ref; worst=max(worst,fabs(d));
        }
        worstRel=max(worstRel,sqrt(errors/max(energy,1e-20)));
    }
    logf1("最差槽相对 L2 %.6f · 最大绝对误差 %.6f",worstRel,worst);
    return worstRel<0.02;
}
// Each 128-wide key and value repeats an eight-lane pattern. The two KV
// formats can represent every sample exactly. Evaluate the reference in FP64.
static bool boundary(ggml_backend_t backend,bool quant,int M){
    constexpr int D=128,H=24,K=8,S=2048,B=1025,L=8;
    const float scale=1.f/sqrtf(D);
    logf1("索引 FA · %s · KV=2048 · M=%d · %s",quant?"Q8_0":"F16",M,
          M==1?"位置 1024，滑窗 1024":"可见长度 1023 / 1024 / 1025 / 2048");
    auto ctx=arena();
    auto c=ctx.get();
    auto q=ggml_new_tensor_4d(c,GGML_TYPE_F32,D,M,H,1);
    auto k=ggml_new_tensor_4d(c,quant?GGML_TYPE_Q8_0:GGML_TYPE_F16,D,S,K,1);
    auto v=ggml_dup_tensor(c,k);
    auto mask=ggml_new_tensor_4d(c,GGML_TYPE_F16,S,M,1,1);
    auto sinks=ggml_new_tensor_1d(c,GGML_TYPE_F32,H);
    auto bias=ggml_new_tensor_3d(c,GGML_TYPE_F32,B,H,M);
    auto ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,S,M);
    auto y=ggml_flash_attn_ext(c,q,k,v,mask,scale,0,0);
    ggml_flash_attn_ext_set_sinks(y,sinks);
    ggml_flash_attn_ext_set_bias(y,bias,ids);
    auto graph=ggml_new_graph_custom(c,32,false);
    ggml_build_forward_expand(graph,y);
    Buffer mem(ggml_backend_alloc_ctx_tensors(c,backend),ggml_backend_buffer_free);
    require(mem && ggml_backend_supports_op(backend,y),"所选后端无法执行该注意力形状");
    vector<float> queries(M*H*D),table(B*H*M),sink(H),got(D*H*M,NAN);
    vector<int32_t> idx(S*M);
    vector<ggml_fp16_t> masks(S*M);
    vector<int8_t> keys(S*K*L),vals(S*K*L);
    for(int i=0;i<S*K*L;i++){
        keys[i]=int(mix(i+5)%17)-8;
        vals[i]=int(mix(i+500003)%17)-8+((i/L)%S>=1024?6:-6);
    }
    auto put=[&](ggml_tensor *tensor,const vector<int8_t> &samples){
        vector<uint8_t> bytes(ggml_nbytes(tensor));
        const auto unit=ggml_fp32_to_fp16(1.f/16);
        for(int j=0;j<S*K;j++){
            auto row=bytes.data()+j*tensor->nb[1];
            if(quant){
                for(int b=0;b<D/32;b++){
                    memcpy(row+34*b,&unit,2);
                    for(int t=0;t<32;t+=L) memcpy(row+34*b+2+t,samples.data()+j*L,L);
                }
            }else{
                for(int d=0;d<D;d++){
                    auto half=ggml_fp32_to_fp16(float(samples[j*L+d%L])/16);
                    memcpy(row+2*d,&half,2);
                }
            }
        }
        ggml_backend_tensor_set(tensor,bytes.data(),0,bytes.size());
    };
    put(k,keys); put(v,vals);
    int lens[]={1023,1024,1025,2048};
    for(int h=0;h<H;h++) sink[h]=2.f+float(h%9)/4;
    for(int r=0;r<M;r++){
        int end=M==1?1025:lens[r];
        for(int j=0;j<S;j++){
            idx[r*S+j]=max(0,min(1024,end-1-j));
            masks[r*S+j]=ggml_fp32_to_fp16((j>=end || (M==1 && j==0))?-INFINITY:0.f);
        }
        for(int h=0;h<H;h++){
            for(int d=0;d<D;d++) queries[(h*M+r)*D+d]=(int(mix((h*M+r)*L+d%L)%17)-8)/8.f;
            for(int b=0;b<B;b++) table[(r*H+h)*B+b]=b==0?4.f:(int(mix(b+17*h+311*r)%31)-15)/16.f;
        }
    }
    ggml_backend_tensor_set(q,queries.data(),0,ggml_nbytes(q));
    ggml_backend_tensor_set(mask,masks.data(),0,ggml_nbytes(mask));
    ggml_backend_tensor_set(sinks,sink.data(),0,ggml_nbytes(sinks));
    ggml_backend_tensor_set(bias,table.data(),0,ggml_nbytes(bias));
    ggml_backend_tensor_set(ids,idx.data(),0,ggml_nbytes(ids));
    require(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"边界注意力计算失败");
    ggml_backend_tensor_get(y,got.data(),0,ggml_nbytes(y));
    double worst=0;
    for(int r=0;r<M;r++) for(int h=0;h<H;h++){
        double sum=exp(double(sink[h])),nums[L]={};
        for(int j=M==1?1:0;j<(M==1?1025:lens[r]);j++){
            int pos=(h/(H/K)*S+j)*L;
            double dot=0;
            for(int d=0;d<L;d++) dot+=queries[(h*M+r)*D+d]*double(keys[pos+d])/16;
            double w=exp(dot*(D/L)*scale+table[(r*H+h)*B+idx[r*S+j]]);
            sum+=w;
            for(int d=0;d<L;d++) nums[d]+=w*vals[pos+d]/16;
        }
        for(int d=0;d<D;d++){
            float val=got[(r*H+h)*D+d];
            if(!isfinite(val)) throw runtime_error("边界注意力结果含 NaN 或 Inf");
            worst=max(worst,fabs(val-nums[d%L]/sum));
        }
    }
    logf1("对比 FP64 最大绝对误差 %.6f",worst);
    return worst<0.005;
}
static void run(ggml_backend_dev_t dev){
    unique_ptr<ggml_backend,decltype(&ggml_backend_free)> b(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    require(b!=nullptr,"设备初始化失败");
    logf1("%s 直接执行 · 禁止调度回退",ggml_backend_dev_name(dev));
    int passed=0;
    for(auto type:{GGML_TYPE_IQ4_NL,GGML_TYPE_Q4_0})
        for(int k:{2304,1152}) passed+=experts(b.get(),type,k);
    for(bool quant:{false,true})
        for(int m:{1,4}) passed+=boundary(b.get(),quant,m);
    logf1("专家矩阵与注意力 · 通过 %d/8",passed);
    require(passed==8,"存在误差超限的算例，请复制完整日志");
    note("PASS · 四组实际宽度专家矩阵与四组索引注意力边界通过");
}
} // namespace shapes
