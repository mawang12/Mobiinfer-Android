#define main inkling_host_test
#include "test-inkling2-loop-moe.cpp"
#undef main
int main(int argc,char **argv){
    if(argc!=2) return 1;
    llama_backend_init();
    synth_cfg cfg;
    cfg.n_phys=24; cfg.core_start=6; cfg.core_end=18; cfg.n_passes=3; cfg.n_logical=48;
    cfg.n_expert=128; cfg.n_expert_used=8; cfg.n_slots=16; cfg.gate_rank=64;
    cfg.n_swa=16; cfg.n_relative_extent=32; cfg.n_ctx=256;
    fs::path dir(argv[1]);
    fs::create_directories(dir);
    std::vector<expert_blob> blobs;
    write_synthetic_gguf_and_experts(cfg,dir/"full.gguf",dir/"raw",blobs);
    return failures ? 1:0;
}
