#define main old_entry
#include "runtime.cpp"
#undef main
#include <dlfcn.h>
int main(int argc,char **argv){
    if(argc!=2) return 2;
    auto cpu=boot(false,"");
    Run48 a,b;
    a.top.resize(33);a.logits.resize(2112);
    b=a;
    b.logits[4]=1e-4f;
    b.logits[5*64+51]=0.78644335f;
    b.top[3]=1;
    auto d=match48(a,b,"故障注入 · 验证首超限、首个 top1 分歧与最大差定位");
    require(!d.ok() && d.first==0 && d.firstTop==3 && d.matched==32 && d.peak==5*64+51,
        "故障定位误报");
    b=a;b.top[2]=1;
    require(!match48(a,b,"仅 top1 变化也应判失败").ok(),"贪心 token 分歧漏报");
    b=a;b.logits[1024]=NAN;
    bool failed=false;
    try{match48(a,b,"非有限值");}catch(const runtime_error&){failed=true;}
    require(failed,"未拒绝非有限值");
    string dir=argv[1];
    auto lib=dlopen((dir+"/bin/libggml-hexagon.so").c_str(),RTLD_NOW);
    if(!lib){fprintf(stderr,"%s\n",dlerror());return 2;}
    auto reg=(ggml_backend_reg_t(*)())dlsym(lib,"ggml_backend_hexagon_reg");
    if(!reg)return 2;
    auto pack=(PackExpert)ggml_backend_reg_get_proc_address(reg(),"ggml_backend_pack_moe_expert");
    pack48(dir+"/compare",pack);
    require(shapes::checkRemap(dir,cpu),"专家重映射失败");
    require(loop48(dir,cpu),"48层对照失败");
    // Deliberately replace one selected expert. The host-only test must see
    // that change in MUL_MAT_ID inputs and the resulting layer activations.
    Trace48::Raw raw(dir);
    Trace48 original(raw,false),forced(raw,false);
    run48(dir,cpu,false,2,false,2,Probe48::TRACE,&original);
    require(original.report(2),"注入基准不完整");
    auto it=find_if(original.samples.begin(),original.samples.end(),
        [](const auto &s){return s.name.find("ffn_moe_argsort-")==0;});
    require(it!=original.samples.end() && it->values.size()==16,"首层路由缺失");
    float old=it->values[0],id=0;
    while(find(it->values.begin(),it->values.begin()+8,id)!=it->values.begin()+8) ++id;
    it->values[0]=id;
    forced.follow(original);
    run48(dir,cpu,false,2,false,2,Probe48::TRACE,&forced);
    it->values[0]=old;
    require(forced.report(2) && forced.applied==480 && forced.changed>0,"重放注入失败");
    size_t pos=it-original.samples.begin();
    require(forced.samples.at(pos).values.at(0)==id,"注入编号没有生效");
    while(pos<original.samples.size() && original.samples[pos].name.find("l_out-")!=0)++pos;
    require(pos<original.samples.size() && forced.samples.at(pos).values!=original.samples[pos].values,
        "改变专家编号未传递到层输出");
    note("PASS · 单行路由注入经权重及首层输出核对生效");
}
