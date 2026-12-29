#define main inkling_host_test
#include "test-inkling2-loop-moe.cpp"
#undef main
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    synth_cfg cfg;
    fs::path dir(argv[1]);
    fs::create_directories(dir);
    std::vector<expert_blob> blobs;
    write_synthetic_gguf_and_experts(cfg, dir/"test.gguf",dir/"experts",blobs);
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    p.use_extra_bufts = p.use_mmap = false;
    p.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model_ptr model(llama_model_load_from_file((dir/"test.gguf").c_str(),p));
    if(!model || failures) return 1;
    auto result = run_prefill_and_decode(model.get(),cfg,LLAMA_FLASH_ATTN_TYPE_ENABLED,false);
    std::ofstream f(dir/"reference.f32",std::ios::binary);
    f.write((const char *)result.logits.data(), result.logits.size()*sizeof(float));
    for(auto id:result.tokens) printf(" %d",id);
    puts("");
    return !f || failures || result.logits.size()!=448;
}
