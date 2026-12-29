#define main old_entry
#include "runtime.cpp"
#undef main
// Exercise the live write path only in this host binary. Never inject a fault in the APK.
static void testAudit(ggml_backend_t cpu,bool repair){
    unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({2u<<20,nullptr,true}),ggml_free);
    auto c=ctx.get();require(c,"test context");
    auto w=ggml_new_tensor_2d(c,GGML_TYPE_F32,4,32);
    ggml_set_name(w,"blk.1.attn_rel_bias.weight");
    auto r=ggml_new_tensor_3d(c,GGML_TYPE_F32,4,4,2);
    auto z=ggml_new_tensor_3d(c,GGML_TYPE_F32,1,4,2);
    auto a=ggml_pad(c,w,0,1,0,0);
    auto b=ggml_mul_mat(c,a,r);
    auto d=ggml_sub(c,b,z);
    auto graph=ggml_new_graph_custom(c,16,false);ggml_build_forward_expand(graph,d);
    unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> mem(
        ggml_backend_alloc_ctx_tensors(c,cpu),ggml_backend_buffer_free);
    require(bool(mem),"test buffer");
    for(auto t:{w,r,z}){
        vector<float> v(ggml_nelements(t),0.5f);
        ggml_backend_tensor_set(t,v.data(),0,ggml_nbytes(t));
    }
    edge::BiasAudit audit;audit.repair=repair;
    for(auto t:{a,b,d}){
        require(audit.eval(t,true,&audit),"audit ask");
        auto g=ggml_new_graph_custom(c,4,false);ggml_graph_add_node(g,t);
        require(ggml_backend_graph_compute(cpu,g)==GGML_STATUS_SUCCESS,"audit dispatch");
        if(t==b){
            float invalid=NAN;
            ggml_backend_tensor_set(t,&invalid,0,sizeof(float));
        }
        require(audit.eval(t,false,&audit) && audit.error.empty(),"audit result");
    }
    auto value=edge::readF32(d);
    require(audit.stats[1][1].invalid==1 && audit.stats[1][1].bad==1 &&
        audit.stats[1][1].changed==int(repair) && audit.stats[1][2].propagated==int(!repair) &&
        (repair?value[0]==0.5f:isnan(value[0])) && value[32]==-0.5f,"实际读写或传播异常");
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    auto cpu=boot(false,"");
    unique_ptr<ggml_backend,decltype(&ggml_backend_free)> replay(ggml_backend_dev_init(cpu,nullptr),ggml_backend_free);
    require(bool(replay),"CPU backend");
    testAudit(replay.get(),false);
    testAudit(replay.get(),true);
    note("PASS · 只读保留异常，修正仅写入有限值，后续 SUB 正常");
    edge::Capture c,b;
    auto x=edgeRun(argv[1],cpu,c);
    auto y=edgeRun(argv[1],cpu,b);
    require(match48(x,y,"CPU 重放",true).ok(),"重放不符");
    auto report=edge::compare(c,b,replay.get());
    require(report.firstBad<0 && report.first<0,"单步自对照异常");
    int fa=report.fa;
    b.nodes.at(fa).result.at(0)+=3;
    auto test=edge::compare(c,b,replay.get());
    require(test.first==fa && test.firstBad==fa && test.faults.size()==1,"注入未定位");
    auto pad=find_if(b.nodes.begin(),b.nodes.end(),[](auto &n){return n.op==GGML_OP_PAD && n.ne[1]==33;});
    require(distance(pad,b.nodes.end())>3 && (pad+1)->op==GGML_OP_MUL_MAT && (pad+2)->op==GGML_OP_SUB,"缺少偏置链");
    int mat=distance(b.nodes.begin(),pad)+1;
    b.nodes[fa].result=c.nodes[fa].result;
    const float injected[]={NAN,INFINITY,-INFINITY};
    for(int j=0;j<3;j++){
        b.nodes[mat].result[135+j]=b.nodes[mat+1].result[135+j]=injected[j];
        memcpy(b.nodes[mat+1].src[0].bytes.data()+4*(135+j),&injected[j],4);
    }
    auto nf=edge::compare(c,b,replay.get());
    require(nf.invalid==mat && nf.nInvalid==2 && nf.firstBad==mat && nf.faults.size()==1 &&
        nf.fa==fa && nf.nReplay+1==report.nReplay,"非有限值传播定位异常");
    edge::Delta diff(c.nodes[mat].result,b.nodes[mat].result);
    require(diff.right.first==135 && diff.right.nan==1 && diff.right.pos==1 && diff.right.neg==1,"三类非有限统计错误");
    edge::Delta allBad({NAN,-INFINITY},{INFINITY,NAN});
    require(allBad.large() && !allBad.pairs && allBad.mx==-1 && allBad.rel==-1,"全非有限不得通过");
    edge::Capture repair;
    repair.expected=&c;repair.correct={fa};repair.backend=replay.get();
    auto z=edgeRun(argv[1],cpu,repair);
    require(repair.replaced==1 && match48(x,z,"CPU FA 独立重算后继续",true).ok(),"重算结果不符");
    note("PASS · 故障注入、定位及独立重算");
    require(diagnoseEdge(argv[1],cpu)==1,"独立流程失败");
}
