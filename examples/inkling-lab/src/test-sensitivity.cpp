#define main old_entry
#include "runtime.cpp"
#undef main
// Independent CPU-only perturbation experiment. The Android APK never loads this variant.
int main(int argc,char **argv){
    if(argc!=3)return 2;
    auto cpu=boot(false,"");
    auto base=run48(argv[1],cpu,false).first;
    auto changed=run48(argv[2],cpu,false).first;
    match48(base,changed,"CPU-only original vs rounded");
    Trace48::Raw raw(argv[1]);
    Trace48 a(raw,false),b(raw,false),forced(raw,false);
    auto at=run48(argv[1],cpu,false,2,false,2,Probe48::TRACE,&a).first;
    auto bt=run48(argv[2],cpu,false,2,false,2,Probe48::TRACE,&b).first;
    require(a.report(2) && b.report(2),"incomplete CPU trace");
    require(match48(base,at,"original trace",true).ok() &&
            match48(changed,bt,"rounded trace",true).ok(),"CPU trace mismatch");
    int rows=0, sets=0;
    for(size_t i=0;i<a.samples.size();i++){
        auto &s=a.samples[i];auto &t=b.samples.at(i);
        require(s.name==t.name && s.visit==t.visit && s.values.size()==t.values.size(),"sample mismatch");
        if(s.name.find("ffn_moe_argsort-")!=0)continue;
        for(size_t j=0;j<s.values.size();j+=8){
            ++rows;
            if(!is_permutation(s.values.begin()+j,s.values.begin()+j+8,t.values.begin()+j)){
                if(!sets)logf1("First set change: microbatch %d visit %d row %zu",s.visit/48,s.visit%48,j/8);
                ++sets;
            }
        }
    }
    logf1("Changed expert sets: %d / %d",sets,rows);
    forced.follow(a);
    auto ft=run48(argv[2],cpu,false,2,false,2,Probe48::TRACE,&forced).first;
    require(forced.report(2) && forced.applied==rows,"route replay failed");
    match48(at,bt,"CPU-only natural routes",true);
    match48(at,ft,"CPU-only held routes",true);
}
