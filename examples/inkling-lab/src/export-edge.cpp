#define main old_entry
#include "runtime.cpp"
#undef main
int main(int argc,char **argv){
    if(argc!=3)return 2;
    auto cpu=boot(false,"");
    edge::Capture capture;
    edgeRun(argv[1],cpu,capture);
    for(auto &s:capture.nodes)if(s.op==GGML_OP_FLASH_ATTN_EXT){
        auto save=[&](const char *name,const vector<float>&v){
            ofstream file(string(argv[2])+"/"+name,ios::binary|ios::trunc);
            file.write((const char*)v.data(),v.size()*4);
            file.close();require(file.good(),"保存合成输入失败");
        };
        require(s.ne[0]==16 && s.ne[1]==4 && s.ne[2]==2 && s.src[6].ne[0]==33,"合成输入形状不同");
        // Q is a permuted view. Recover its original token-major storage.
        vector<float> q(128);
        require(s.src[0].bytes.size()==512 && s.src[0].nb[1]==256 && s.src[0].nb[2]==64,"Q stride mismatch");
        memcpy(q.data(),s.src[0].bytes.data(),512);
        save("Qcur-1",q);
        // Use F32 values captured before the cast into the F16 cache.
        for(const auto &n:capture.nodes)
            if(n.name=="Kcur-1" || n.name=="Vcur-1")save(n.name.c_str(),n.result);
        auto pad=find_if(capture.nodes.begin(),capture.nodes.end(),[](auto &n){
            return n.op==GGML_OP_PAD && n.ne[0]==4 && n.ne[1]==33;
        });
        require(distance(pad,capture.nodes.end())>=3 && (pad+1)->op==GGML_OP_MUL_MAT && (pad+2)->op==GGML_OP_SUB,
            "导出时缺少偏置链");
        save("padded",pad->result);
        save("Rcur-1",(pad+1)->src[1].values(false));
        save("product",(pad+1)->result);
        save("sink",(pad+2)->src[1].values(false));
        save("node_293",s.src[6].values(false));
        save("kqv_out-1",s.result);
        return 0;
    }
    return 1;
}
