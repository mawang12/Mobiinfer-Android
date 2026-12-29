#pragma once
// Same K/N and raw experts as the failing graph. Contrast 128-way resident
// weights + strided IDs with 16 reusable slots + contiguous remapped IDs.
namespace shapes {
static bool remap(ggml_backend_t backend,const Trace48::Raw &raw,int ip,int rows,bool gate){
    const int K=64,N=gate?128:64,B=gate?1:8;
    const auto type=ip?GGML_TYPE_Q4_0:GGML_TYPE_IQ4_NL;
    const uint8_t *src=raw.data.data()+raw.offsets[ip][gate?1:0];
    const size_t stride=ggml_row_size(type,K)*N;
    auto dev=ggml_backend_get_device(backend);
    const bool htp=ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU;
    auto full=arena(),bank=arena(),ctx=arena();
    auto w=ggml_new_tensor_3d(full.get(),type,K,N,128);
    auto s=ggml_new_tensor_3d(bank.get(),type,K,N,16);
    const char *name=gate?"blk.0.ffn_gate_up_exps.weight":"blk.0.ffn_down_exps.weight";
    ggml_set_name(w,name); ggml_set_name(s,name);
    auto buft=ggml_backend_get_default_buffer_type(backend);
    using Upload=bool(*)(ggml_tensor*,int32_t,const void*,size_t);
    Upload upload=nullptr;
    if(htp){
        auto reg=ggml_backend_dev_backend_reg(dev);
        using Alloc=ggml_backend_buffer_type_t(*)(size_t);
        auto alloc=(Alloc)ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_buffer_type_alloc_only");
        upload=(Upload)ggml_backend_reg_get_proc_address(reg,"ggml_backend_upload_moe_expert");
        require(alloc && upload && ggml_backend_reg_dev_get(reg,0)==dev,"缺少槽位测试接口");
        buft=alloc(0);
    }
    require(buft,"无槽位缓冲区类型");
    Buffer wb(ggml_backend_alloc_ctx_tensors(full.get(),backend),ggml_backend_buffer_free);
    Buffer sb(ggml_backend_alloc_ctx_tensors_from_buft(bank.get(),buft),ggml_backend_buffer_free);
    require(wb && sb,"重映射权重分配失败");
    for(auto b:{wb.get(),sb.get()})ggml_backend_buffer_set_usage(b,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w,src,0,stride*128);
    auto x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,K,B,rows);
    auto idx=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,128,rows);
    auto mapped=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_I32,8,rows);
    auto view=ggml_view_2d(ctx.get(),idx,8,rows,idx->nb[1],0);
    auto a=ggml_mul_mat_id(ctx.get(),w,x,view);
    auto b=ggml_mul_mat_id(ctx.get(),s,x,mapped);
    auto ga=ggml_new_graph_custom(ctx.get(),32,false);
    auto gb=ggml_new_graph_custom(ctx.get(),32,false);
    ggml_build_forward_expand(ga,a);ggml_build_forward_expand(gb,b);
    Buffer mem(ggml_backend_alloc_ctx_tensors(ctx.get(),backend),ggml_backend_buffer_free);
    require(mem && ggml_backend_supports_op(backend,a) && ggml_backend_supports_op(backend,b),
        "后端不支持原始或重映射后的专家形状");
    vector<float> xdata(K*B*rows),ya(N*8*rows),yb(N*8*rows),weight(K*N);
    vector<int32_t> ids(128*rows,0),slots(8*rows);
    const auto unpack=ggml_get_type_traits(type)->to_float;
    require(unpack,"缺少反量化函数");
    double l2=0;
    float worst=0;
    // Repeat with different weights written to the same slots. For rows=2
    // three experts are shared between rows and occur at different ranks.
    const int routes[]={127,4,96,64,72,12,39,0, 96,78,0,101,31,127,65,42};
    for(int step=0;step<3;step++){
        for(int i=0;i<rows*8;i++){
            int e=(routes[i]+step*19)%128;
            int slot=(7*(int(find(routes,routes+16,routes[i])-routes))+3)%16;
            ids[(i/8)*128+i%8]=e;
            slots[i]=slot;
            if(upload)require(upload(s,slot,src+e*stride,stride),"槽位上传失败");
            else ggml_backend_tensor_set(s,src+e*stride,slot*stride,stride);
        }
        for(size_t i=0;i<xdata.size();i++)xdata[i]=(mix(i+step*345+7)&1)?.25f:-.25f;
        ggml_backend_tensor_set(idx,ids.data(),0,ggml_nbytes(idx));
        ggml_backend_tensor_set(mapped,slots.data(),0,ggml_nbytes(mapped));
        ggml_backend_tensor_set(x,xdata.data(),0,ggml_nbytes(x));
        require(ggml_backend_graph_compute(backend,ga)==GGML_STATUS_SUCCESS &&
                ggml_backend_graph_compute(backend,gb)==GGML_STATUS_SUCCESS,"重映射算子执行失败");
        ggml_backend_tensor_get(a,ya.data(),0,ggml_nbytes(a));
        ggml_backend_tensor_get(b,yb.data(),0,ggml_nbytes(b));
        for(int i=0;i<8*rows;i++){
            unpack(src+ids[(i/8)*128+i%8]*stride,weight.data(),K*N);
            double ref2=0,err1=0,err2=0;
            for(int n=0;n<N;n++){
                double ref=0;
                for(int k=0;k<K;k++) ref+=double(weight[n*K+k])*xdata[(i/8*B+i%B)*K+k];
                float va=ya[i*N+n],vb=yb[i*N+n];
                if(!isfinite(va)||!isfinite(vb)||!isfinite(ref))throw runtime_error("重映射出现非有限值");
                worst=max(worst,fabs(va-vb));ref2+=ref*ref;
                err1+=(va-ref)*(va-ref);err2+=(vb-ref)*(vb-ref);
            }
            l2=max(l2,sqrt(max(err1,err2)/max(ref2,1e-20)));
        }
    }
    logf1("%s %s · M=%d · 内外最大差 %.8g · 最差相对 L2 %.6g",
        ggml_type_name(type),gate?"gate/up":"down",rows,worst,l2);
    return worst<1e-4f && l2<0.02;
}
static bool checkRemap(const string &dir,ggml_backend_dev_t dev){
    note("直接运行 MUL_MAT_ID · K=64 · 128 专家映射到 16 槽 · 逐轮覆写 · 含跨行共享");
    Trace48::Raw raw(dir);
    unique_ptr<ggml_backend,decltype(&ggml_backend_free)> b(ggml_backend_dev_init(dev,nullptr),ggml_backend_free);
    require(b!=nullptr,"设备初始化失败");
    int passed=0;
    for(int ip:{0,1})for(int m:{1,2})for(bool gate:{true,false}) {
        try{passed+=remap(b.get(),raw,ip,m,gate);}
        catch(const exception &e){logf1("算例失败 · 层 %d · M=%d · %s · %s",ip,m,gate?"gate/up":"down",e.what());}
    }
    logf1("专家重映射 · 通过 %d/8",passed);
    return passed==8;
}
}
