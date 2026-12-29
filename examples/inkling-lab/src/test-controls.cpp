#define main old_entry
#include "runtime.cpp"
#undef main

// Same full 48-visit model, input and 32 forced decode tokens as the phone test.
// Change only one context option at a time with no intermediate callbacks.
int main(int argc,char **argv){
    if(argc!=2)return 2;
    auto cpu=boot(false,"");
    auto ref=run48(argv[1],cpu,false).first;
    auto one=run48(argv[1],cpu,false,1).first;
    match48(ref,one,"CPU 微批 2 与 1");
    auto p=llama_model_default_params();
    ggml_backend_dev_t devices[]={nullptr};
    p.n_gpu_layers=0;p.devices=devices;
    p.use_extra_bufts=false;p.use_mmap=false;p.load_mode=LLAMA_LOAD_MODE_NONE;
    auto filename=string(argv[1])+"/full.gguf";
    unique_ptr<FILE,decltype(&fclose)> file(fopen(filename.c_str(),"rb"),fclose);
    require(bool(file),"缺少模型");
    Model m(llama_model_load_from_file_ptr(file.get(),p),llama_model_free);
    require(m && llama_model_n_layer(m.get())==48,"模型加载失败");
    auto run=[&](llama_flash_attn_type fa){
        auto cp=llama_context_default_params();
        cp.offload_kqv=cp.op_offload=false;
        cp.n_ctx=256;cp.n_batch=128;cp.n_ubatch=2;
        cp.n_threads=cp.n_threads_batch=4;
        cp.flash_attn_type=fa;
        Context ctx(llama_init_from_model(m.get(),cp),llama_free);
        require(ctx && llama_n_ubatch(ctx.get())==2,"上下文错误");
        return forward48(ctx.get(),false,32);
    };
    auto same=run(LLAMA_FLASH_ATTN_TYPE_ENABLED);
    require(match48(ref,same,"CPU 相同参数重建上下文").worst==0,"CPU 基线不稳定");
    auto other=run(LLAMA_FLASH_ATTN_TYPE_DISABLED);
    match48(ref,other,"CPU FA 开与关");
}
