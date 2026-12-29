#pragma once
// Diagnostic use only, for the small F32 relative-bias tables in the 48-visit fixture.
namespace edge {
static bool finiteVector(const vector<float>&v){
    return !v.empty() && all_of(v.begin(),v.end(),[](float f){return isfinite(f);});
}
static vector<float> readF32(ggml_tensor *t){
    require(t && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t)>0 &&
        ggml_nelements(t)<=16384,"偏置张量布局不符");
    vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t,v.data(),0,v.size()*sizeof(float));
    return v;
}
static vector<float> biasRef(int phase,const vector<float> &a,const vector<float>&b,int bins,int m){
    require(phase>=0 && phase<3 && bins>=2 && m>=1 && m<=2,"偏置维度不符");
    if(phase==0){
        require(int(a.size())==4*(bins-1),"PAD 输入不符");
        auto v=a;v.resize(bins*4,0);return v;
    }
    const int rows=4*m;
    if(phase==1)require(int(a.size())==4*bins && int(b.size())==4*rows,"偏置乘法输入不符");
    else require(int(a.size())==bins*rows && int(b.size())==rows,"偏置减法输入不符");
    vector<float> v(bins*rows);
    for(int i=0;i<rows;i++)for(int j=0;j<bins;j++){
        double sum=0;
        if(phase==1)for(int k=0;k<4;k++)sum+=double(a[4*j+k])*b[4*i+k];
        else sum=double(a[i*bins+j])-b[i];
        v[i*bins+j]=float(sum);
    }
    return v;
}
static const char* biasNames[]={"PAD","MUL_MAT","SUB"};
struct BiasAudit {
    struct Stats {
        int runs=0,invalid=0,bad=0,changed=0,propagated=0;
        double maxAbs=0;
    };
    Stats stats[2][3];
    bool repair=false;
    string error;
    int phase=0,bins=0;
    vector<float> ref;
    ggml_tensor *last=nullptr;
    static bool eval(ggml_tensor *t,bool ask,void *data){
        auto &o=*static_cast<BiasAudit*>(data);
        if(!o.error.empty())return !ask;
        try{
            if(ask){
                if(o.phase==0){
                    if(t->op!=GGML_OP_PAD || t->ne[0]!=4 || (t->ne[1]!=33 && t->ne[1]!=17) ||
                        !t->src[0] || !strstr(t->src[0]->name,"attn_rel_bias.weight"))return false;
                    // Immutable weights can be read before the pending range is submitted.
                    o.bins=t->ne[1];
                    o.ref=biasRef(0,readF32(t->src[0]),{},o.bins,1);
                }else{
                    // The prior selected op is already synchronized. Snapshot both operands
                    // now, before SUB can overwrite its first input.
                    if(t->op==GGML_OP_VIEW || t->op==GGML_OP_RESHAPE || t->op==GGML_OP_PERMUTE || t->op==GGML_OP_TRANSPOSE)return false;
                    require(t->op==(o.phase==1?GGML_OP_MUL_MAT:GGML_OP_SUB) && t->src[0]==o.last &&
                        t->ne[0]==o.bins && t->ne[1]==4 && t->ne[3]==1,"偏置链顺序改变");
                    o.ref=biasRef(o.phase,readF32(t->src[0]),readF32(t->src[1]),o.bins,t->ne[2]);
                }
                o.last=t;
                return true;
            }
            require(o.last==t,"偏置回调顺序异常");
            auto got=readF32(t);
            Delta d(o.ref,got);
            auto &s=o.stats[o.bins==33][o.phase];
            s.runs++;
            s.invalid+=d.right.count();
            s.maxAbs=max(s.maxAbs,d.mx);
            if(d.left.count())s.propagated++;
            else if(d.right.count() || d.mx>0.0005){
                if(!s.bad)logf1("偏置首差 · %d 桶 %s · 第 %d 次 · 非有限 %d · 有限最大 %.7g · %s",
                    o.bins,biasNames[o.phase],s.runs,d.right.count(),d.mx,ggml_backend_buffer_name(t->buffer));
                s.bad++;
                if(o.repair){
                    require(finiteVector(o.ref),"拒绝写入非有限值");
                    ggml_backend_tensor_set(t,o.ref.data(),0,o.ref.size()*sizeof(float));
                    require(readF32(t)==o.ref,"偏置替换校验失败");
                    s.changed++;
                }
            }
            o.phase=(o.phase+1)%3;
        }catch(const exception &e){o.error=e.what();}
        catch(...){o.error="偏置回调异常";}
        return !ask;
    }
    bool summary(int expected) const {
        bool clean=true;
        int count=0;
        for(int b=0;b<2;b++)for(int k=0;k<3;k++){
            const auto &s=stats[b][k];
            if(k==0)count+=s.runs;
            logf1("%d 桶 %s · 采集 %d · 非有限元素 %d · 输入异常 %d 次 · 超限 %d 次 · 替换 %d 次 · 有限最大差 %.7g",
                b?33:17,biasNames[k],s.runs,s.invalid,s.propagated,s.bad,s.changed,s.maxAbs);
            clean&=!(s.invalid || s.propagated || s.bad);
        }
        require(error.empty(),"偏置检查失败 · "+error);
        require(!phase && count==expected && stats[0][0].runs && stats[1][0].runs,"偏置检查覆盖不全");
        return clean;
    }
};
// Direct dispatch of the three operators, with distinct buffers and no scheduler fallback.
// The 33-bin case uses the exact first two CPU tokens. Other widths repeat or trim the table.
static bool directBias(ggml_backend_t backend,const Capture &capture,int bins,int m){
    auto it=find_if(capture.nodes.begin(),capture.nodes.end(),[](const Node &v){
        return v.op==GGML_OP_PAD && v.ne[0]==4 && v.ne[1]==33;
    });
    require(distance(it,capture.nodes.end())>=3 && (it+1)->op==GGML_OP_MUL_MAT && (it+2)->op==GGML_OP_SUB,
        "缺少偏置样本");
    auto w=it->src[0].values(false), r=(it+1)->src[1].values(false), s=(it+2)->src[1].values(false);
    require(w.size()==128 && r.size()==32 && s.size()==8 && (m==1 || m==2),"偏置样本形状异常");
    r.resize(16*m);s.resize(4*m);
    vector<float> weight((bins-1)*4);
    for(size_t i=0;i<weight.size();i++)weight[i]=w[i%w.size()];
    vector<float> expected[3];
    expected[0]=biasRef(0,weight,{},bins,m);
    expected[1]=biasRef(1,expected[0],r,bins,m);
    expected[2]=biasRef(2,expected[1],s,bins,m);
    require(finiteVector(expected[2]),"CPU 偏置样本有非有限值");
    unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({2u<<20,nullptr,true}),ggml_free);
    auto c=ctx.get();require(c,"无法创建偏置微图");
    auto a=ggml_new_tensor_2d(c,GGML_TYPE_F32,4,bins-1);
    auto b=ggml_new_tensor_3d(c,GGML_TYPE_F32,4,4,m);
    auto z=ggml_new_tensor_3d(c,GGML_TYPE_F32,1,4,m);
    auto p=ggml_pad(c,a,0,1,0,0);
    auto q=ggml_mul_mat(c,p,b);
    auto out=ggml_sub(c,q,z);
    ggml_tensor *t[]={p,q,out};
    auto graph=ggml_new_graph_custom(c,16,false);
    ggml_build_forward_expand(graph,out);
    unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> mem(
        ggml_backend_alloc_ctx_tensors(c,backend),ggml_backend_buffer_free);
    require(bool(mem),"偏置微图分配失败");
    ggml_backend_buffer_set_usage(mem.get(),GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    for(auto *op:t)require(ggml_backend_supports_op(backend,op),string("后端不支持 ")+ggml_op_desc(op));
    ggml_backend_tensor_set(a,weight.data(),0,ggml_nbytes(a));
    ggml_backend_tensor_set(b,r.data(),0,ggml_nbytes(b));
    ggml_backend_tensor_set(z,s.data(),0,ggml_nbytes(z));
    bool ok=true;
    for(int split=0;split<2;split++){
        for(auto *op:t){
            vector<float> sentinel(ggml_nelements(op),NAN);
            ggml_backend_tensor_set(op,sentinel.data(),0,ggml_nbytes(op));
        }
        auto run=[&](ggml_cgraph *g){
            require(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS,"偏置微图执行失败");
        };
        if(!split)run(graph);
        int nf[3]={};double mx[3]={};
        for(int i=0;i<3;i++){
            if(split){
                auto g=ggml_new_graph_custom(c,4,false);ggml_graph_add_node(g,t[i]);run(g);
            }
            Delta d(expected[i],readF32(t[i]));
            nf[i]=d.right.count();mx[i]=d.mx;
            ok&=!d.invalid() && d.mx<0.0005;
        }
        logf1("%d 桶 M=%d %s · 非有限 %d/%d/%d · 有限最大差 %.4g/%.4g/%.4g",
            bins,m,split?"分步":"整图",nf[0],nf[1],nf[2],mx[0],mx[1],mx[2]);
    }
    return ok;
}
} // namespace edge
