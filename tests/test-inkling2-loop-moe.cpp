// End-to-end test for Inkling-2-Mini (LLM_ARCH_INKLING2_LOOP):
//   1. Programmatically writes a valid synthetic minimal `inkling2_loop` GGUF
//      (6 physical layers: prelude 2 + loop core 2 run 3x + coda 2 = 10 logical layers,
//      SWA + full attention, indexed relative-position bias, dynamic short conv,
//      AttnRes block mixing, loop controllers, padded/unpadded vocab, and
//      IQ4_NL + Q4_0 quantized fused experts).
//   2. Loads it via llama_model_load_from_file, runs multi-token prefill and
//      multi-step autoregressive decode with both FlashAttention ON and OFF,
//      verifies finite non-NaN logits, deterministic greedy generation, and
//      DSpark/DFlash2 target layer_inp extraction (including visit == n_layer).
//   3. Exercises llama_moe spec declaration, external MoE manifest validation,
//      and live external MoE slot-bank inference (physical-layer expert mapping
//      across 3 loop passes) verifying logit equivalence with self-contained GGUF.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "common.h"

#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model.h"
#include "../src/llama-moe-experts.h"
#include "../src/llama-moe-model-spec.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

static int failures = 0;

static void check_true(const char * expr, bool ok, int line) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_true(#expr, (bool) (expr), __LINE__)

struct synth_cfg {
    uint32_t n_phys            = 6;
    uint32_t core_start        = 2;
    uint32_t core_end          = 4;
    uint32_t n_passes          = 3;
    uint32_t n_logical         = 10; // 6 + (3 - 1) * 2
    uint32_t attn_res_block    = 2;
    uint32_t gate_rank         = 16;
    uint32_t n_embd            = 64;
    uint32_t n_ff_exp          = 64;
    uint32_t n_head            = 4;
    uint32_t n_head_kv         = 2;
    uint32_t head_dim          = 16;
    uint32_t n_expert          = 8;
    uint32_t n_expert_used     = 2;
    uint32_t n_relative        = 4;
    uint32_t n_relative_extent = 16;
    uint32_t n_swa             = 8;
    uint32_t l_cache           = 4;
    uint32_t n_ctx             = 64;
    uint32_t n_vocab_unpadded  = 64;
    uint32_t n_vocab_padded    = 96;

    bool is_swa(uint32_t ip) const { return (ip % 2u) == 0u; }
    ggml_type exp_quant(uint32_t ip) const { return (ip % 2u) == 0u ? GGML_TYPE_IQ4_NL : GGML_TYPE_Q4_0; }
};

struct expert_blob {
    uint32_t    layer = 0;
    std::string family;
    std::string name;
    ggml_type   type = GGML_TYPE_COUNT;
    int64_t     ne0 = 0;
    int64_t     ne1 = 0;
    int64_t     ne2 = 0;
    size_t      bytes_per_expert = 0;
    std::vector<uint8_t> data;
};

static std::vector<float> make_floats(const std::string & name, int64_t n, float mean, float stddev) {
    std::hash<std::string> h;
    std::mt19937 rng((uint32_t) (h(name) ^ 0x9e3779b9u));
    std::normal_distribution<float> dist(mean, stddev);
    std::vector<float> out((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        out[(size_t) i] = dist(rng);
    }
    return out;
}

static void write_synthetic_gguf_and_experts(
        const synth_cfg & cfg,
        const fs::path & gguf_path,
        const fs::path & experts_dir,
        std::vector<expert_blob> & out_blobs) {
    gguf_context_ptr gctx(gguf_init_empty());
    CHECK(gctx != nullptr);

    const char * arch = "inkling2_loop";
    auto k = [&](const char * suffix) { return std::string(arch) + "." + suffix; };

    gguf_set_val_str(gctx.get(), "general.architecture", arch);
    gguf_set_val_str(gctx.get(), "general.name",         "synthetic-inkling2-loop-moe");

    gguf_set_val_u32(gctx.get(), k("vocab_size").c_str(),                  cfg.n_vocab_padded);
    gguf_set_val_u32(gctx.get(), k("vocab_size_unpadded").c_str(),         cfg.n_vocab_unpadded);
    gguf_set_val_u32(gctx.get(), k("context_length").c_str(),              cfg.n_ctx);
    gguf_set_val_u32(gctx.get(), k("embedding_length").c_str(),            cfg.n_embd);
    gguf_set_val_u32(gctx.get(), k("block_count").c_str(),                 cfg.n_phys);
    gguf_set_val_u32(gctx.get(), k("feed_forward_length").c_str(),         cfg.n_ff_exp);
    gguf_set_val_u32(gctx.get(), k("expert_feed_forward_length").c_str(),  cfg.n_ff_exp);
    gguf_set_val_u32(gctx.get(), k("expert_count").c_str(),                cfg.n_expert);
    gguf_set_val_u32(gctx.get(), k("expert_used_count").c_str(),           cfg.n_expert_used);
    gguf_set_val_f32(gctx.get(), k("expert_weights_scale").c_str(),        2.0f);

    gguf_set_val_u32(gctx.get(), k("attention.head_count").c_str(),             cfg.n_head);
    gguf_set_val_u32(gctx.get(), k("attention.head_count_kv").c_str(),          cfg.n_head_kv);
    gguf_set_val_u32(gctx.get(), k("attention.key_length").c_str(),             cfg.head_dim);
    gguf_set_val_u32(gctx.get(), k("attention.value_length").c_str(),           cfg.head_dim);
    gguf_set_val_f32(gctx.get(), k("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_f32(gctx.get(), k("attention.qk_clip").c_str(),                1.0f);
    gguf_set_val_u32(gctx.get(), k("attention.relative_length").c_str(),        cfg.n_relative);
    gguf_set_val_u32(gctx.get(), k("attention.relative_extent").c_str(),        cfg.n_relative_extent);
    gguf_set_val_f32(gctx.get(), k("attention.relative_clip").c_str(),          0.5f);
    gguf_set_val_u32(gctx.get(), k("attention.log_scale_floor").c_str(),        4u);
    gguf_set_val_f32(gctx.get(), k("attention.log_scale_alpha").c_str(),        0.1f);
    gguf_set_val_u32(gctx.get(), k("attention.sliding_window").c_str(),         cfg.n_swa);

    std::vector<uint8_t> swa_pattern(cfg.n_phys);
    for (uint32_t i = 0; i < cfg.n_phys; ++i) {
        swa_pattern[i] = cfg.is_swa(i) ? 1 : 0;
    }
    gguf_set_arr_data(gctx.get(), k("attention.sliding_window_pattern").c_str(),
            GGUF_TYPE_BOOL, swa_pattern.data(), swa_pattern.size());

    gguf_set_val_u32(gctx.get(), k("attn_res.block_size").c_str(),        cfg.attn_res_block);
    gguf_set_val_u32(gctx.get(), k("shortconv.l_cache").c_str(),          cfg.l_cache);
    gguf_set_val_f32(gctx.get(), k("activation.situ_beta").c_str(),       0.2f);
    gguf_set_val_f32(gctx.get(), k("activation.situ_linear_beta").c_str(), 0.3f);
    gguf_set_val_f32(gctx.get(), k("final_logit_softcapping").c_str(),    30.0f);

    gguf_set_val_u32(gctx.get(), k("loop.start").c_str(),     cfg.core_start);
    gguf_set_val_u32(gctx.get(), k("loop.end").c_str(),       cfg.core_end);
    gguf_set_val_u32(gctx.get(), k("loop.count").c_str(),     cfg.n_passes);
    gguf_set_val_u32(gctx.get(), k("loop.gate_rank").c_str(), cfg.gate_rank);
    gguf_set_val_bool(gctx.get(), k("loop.varying").c_str(),  false);

    // Tokenizer: exercise tokenizer.ggml.pre == "inkling2" alongside unpadded vocab.
    gguf_set_val_str(gctx.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gctx.get(), "tokenizer.ggml.pre",   "inkling2");
    std::vector<std::string> tok_strs(cfg.n_vocab_unpadded);
    std::vector<const char *> tok_ptrs(cfg.n_vocab_unpadded);
    for (uint32_t i = 0; i < cfg.n_vocab_unpadded; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_arr_str(gctx.get(), "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_val_u32(gctx.get(), "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(gctx.get(), "tokenizer.ggml.eos_token_id", 1);

    // Build all tensors in a metadata ggml_context backed by owned byte buffers.
    ggml_init_params gparams = {
        /*.mem_size   =*/ 64 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_meta(ggml_init(gparams));
    CHECK(ctx_meta != nullptr);

    std::vector<std::vector<uint8_t>> owned_bufs;

    auto add_tensor = [&](const std::string & name, ggml_type type,
                          std::initializer_list<int64_t> dims,
                          float mean = 0.0f, float stddev = 0.04f,
                          expert_blob * record_blob = nullptr) {
        int64_t ne[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (int64_t d : dims) {
            ne[n_dims++] = d;
        }
        ggml_tensor * t = ggml_new_tensor(ctx_meta.get(), type, n_dims, ne);
        ggml_set_name(t, name.c_str());

        const int64_t nelem = ggml_nelements(t);
        const size_t nbytes = ggml_nbytes(t);
        std::vector<float> src = make_floats(name, nelem, mean, stddev);
        std::vector<uint8_t> raw(nbytes);

        if (type == GGML_TYPE_F32) {
            std::memcpy(raw.data(), src.data(), nbytes);
        } else if (type == GGML_TYPE_F16) {
            auto * dst = reinterpret_cast<ggml_fp16_t *>(raw.data());
            for (int64_t i = 0; i < nelem; ++i) {
                dst[i] = ggml_fp32_to_fp16(src[(size_t) i]);
            }
        } else {
            const int64_t nrows = ne[1] * ne[2] * ne[3];
            const size_t written = ggml_quantize_chunk(type, src.data(), raw.data(), 0, nrows, ne[0], nullptr);
            CHECK(written == nbytes);
        }

        if (record_blob != nullptr) {
            record_blob->name = name;
            record_blob->type = type;
            record_blob->ne0  = ne[0];
            record_blob->ne1  = ne[1];
            record_blob->ne2  = ne[2];
            record_blob->bytes_per_expert = nbytes / (size_t) ne[2];
            record_blob->data = raw;
        }

        owned_bufs.push_back(std::move(raw));
        t->data = owned_bufs.back().data();
        gguf_add_tensor(gctx.get(), t);
    };

    const int64_t E   = cfg.n_embd;
    const int64_t F   = cfg.n_ff_exp;
    const int64_t H   = cfg.n_head;
    const int64_t Hkv = cfg.n_head_kv;
    const int64_t D   = cfg.head_dim;
    const int64_t R   = cfg.n_relative;
    const int64_t C   = cfg.l_cache;
    const int64_t NE  = cfg.n_expert;
    const int64_t VP  = cfg.n_vocab_padded;
    const int64_t GR  = cfg.gate_rank;

    // Global tensors
    add_tensor("token_embd.weight",       GGML_TYPE_F16, { E, VP }, 0.0f, 0.08f);
    add_tensor("token_embd_norm.weight",  GGML_TYPE_F32, { E },     1.0f, 0.05f);
    add_tensor("output.weight",           GGML_TYPE_F16, { E, VP }, 0.0f, 0.08f);
    add_tensor("output_norm.weight",      GGML_TYPE_F32, { E },     1.0f, 0.05f);
    add_tensor("output_res_query.weight", GGML_TYPE_F32, { E },     0.0f, 0.05f);

    // Physical layer tensors
    for (uint32_t i = 0; i < cfg.n_phys; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool swa = cfg.is_swa(i);
        const int64_t ext = swa ? cfg.n_swa : cfg.n_relative_extent;

        add_tensor(p + "attn_q.weight",         GGML_TYPE_F16, { E, D * H });
        add_tensor(p + "attn_k.weight",         GGML_TYPE_F16, { E, D * Hkv });
        add_tensor(p + "attn_v.weight",         GGML_TYPE_F16, { E, D * Hkv });
        add_tensor(p + "attn_output.weight",    GGML_TYPE_F16, { D * H, E });
        add_tensor(p + "attn_gate.weight",      GGML_TYPE_F16, { E, D * H });

        add_tensor(p + "attn_q_clip.weight",    GGML_TYPE_F32, { D, H }, 1.0f, 0.05f);
        add_tensor(p + "attn_sink_proj.weight", GGML_TYPE_F16, { E, H });

        add_tensor(p + "attn_rel.weight",       GGML_TYPE_F16, { E, R * H });
        add_tensor(p + "attn_rel_bias.weight",  GGML_TYPE_F32, { R, ext });
        add_tensor(p + "attn_rel_clip.weight",  GGML_TYPE_F32, { R, H }, 1.0f, 0.05f);

        add_tensor(p + "attn_k_conv.weight",    GGML_TYPE_F32, { C, D * Hkv });
        add_tensor(p + "attn_v_conv.weight",    GGML_TYPE_F32, { C, D * Hkv });
        add_tensor(p + "attn_post_conv.weight", GGML_TYPE_F32, { C, E });
        add_tensor(p + "ffn_post_conv.weight",  GGML_TYPE_F32, { C, E });

        if (swa) {
            add_tensor(p + "attn_norm.weight",        GGML_TYPE_F32, { E }, 1.0f, 0.05f);
        } else {
            add_tensor(p + "attn_q_inp_norm.weight",  GGML_TYPE_F32, { E }, 1.0f, 0.05f);
            add_tensor(p + "attn_k_inp_norm.weight",  GGML_TYPE_F32, { E }, 1.0f, 0.05f);
            add_tensor(p + "attn_v_inp_norm.weight",  GGML_TYPE_F32, { E }, 1.0f, 0.05f);
            add_tensor(p + "attn_k_conv_proj.weight", GGML_TYPE_F16, { E, C * Hkv });
            add_tensor(p + "attn_v_conv_proj.weight", GGML_TYPE_F16, { E, C * Hkv });
        }

        if (i > 0) {
            add_tensor(p + "attn_res_query.weight", GGML_TYPE_F32, { E, swa ? 1 : 3 }, 0.0f, 0.05f);
        }
        add_tensor(p + "ffn_res_query.weight", GGML_TYPE_F32, { E }, 0.0f, 0.05f);

        add_tensor(p + "ffn_norm.weight",     GGML_TYPE_F32, { E }, 1.0f, 0.05f);
        add_tensor(p + "ffn_gate_inp.weight", GGML_TYPE_F32, { E, NE }, 0.0f, 0.1f);
        add_tensor(p + "exp_probs_b.bias",    GGML_TYPE_F32, { NE }, 0.0f, 0.05f);

        const ggml_type qt = cfg.exp_quant(i);
        expert_blob gu_blob;
        gu_blob.layer = i;
        gu_blob.family = "ffn_gate_up_exps";
        add_tensor(p + "ffn_gate_up_exps.weight", qt, { E, 2 * F, NE }, 0.0f, 0.05f, &gu_blob);
        out_blobs.push_back(std::move(gu_blob));

        expert_blob dn_blob;
        dn_blob.layer = i;
        dn_blob.family = "ffn_down_exps";
        add_tensor(p + "ffn_down_exps.weight", qt, { F, E, NE }, 0.0f, 0.05f, &dn_blob);
        out_blobs.push_back(std::move(dn_blob));

        if (i >= cfg.core_start && i < cfg.core_end) {
            add_tensor(p + "loop_msg_query.weight", GGML_TYPE_F32, { E, 4 }, 0.0f, 0.05f);
            for (const char * ctrl : { "q", "k", "v", "ffn" }) {
                const std::string cp = p + "loop_" + ctrl + "_ctrl_";
                add_tensor(cp + "down.weight",   GGML_TYPE_F16, { 2 * E, GR });
                add_tensor(cp + "gain.weight",   GGML_TYPE_F16, { GR, E });
                add_tensor(cp + "forget.weight", GGML_TYPE_F16, { GR, E });
            }
        }
    }

    CHECK(gguf_write_to_file(gctx.get(), gguf_path.c_str(), false));

    // Write matching external MoE expert-major shard files + manifest.json for the 6 physical layers.
    fs::create_directories(experts_dir);
    std::string manifest = "{\n"
        "  \"schema_version\": 1,\n"
        "  \"experts_kind\": \"omni_moe_gguf\",\n"
        "  \"layout\": \"layer_major_expert\",\n"
        "  \"model\": {\n"
        "    \"arch\": \"inkling2_loop\",\n"
        "    \"expert_count\": " + std::to_string(cfg.n_expert) + ",\n"
        "    \"expert_used_count\": " + std::to_string(cfg.n_expert_used) + "\n"
        "  },\n"
        "  \"entries\": [\n";

    bool first_entry = true;
    for (uint32_t ip = 0; ip < cfg.n_phys; ++ip) {
        const expert_blob * gu = nullptr;
        const expert_blob * dn = nullptr;
        for (const auto & b : out_blobs) {
            if (b.layer == ip && b.family == "ffn_gate_up_exps") gu = &b;
            if (b.layer == ip && b.family == "ffn_down_exps")    dn = &b;
        }
        CHECK(gu != nullptr && dn != nullptr);

        const size_t stride = gu->bytes_per_expert + dn->bytes_per_expert;
        const std::string shard_name = "layer_" + std::to_string(ip) + ".bin";
        std::ofstream shard(experts_dir / shard_name, std::ios::binary);
        CHECK(shard.is_open());
        for (uint32_t e = 0; e < cfg.n_expert; ++e) {
            shard.write(reinterpret_cast<const char *>(gu->data.data() + e * gu->bytes_per_expert),
                    (std::streamsize) gu->bytes_per_expert);
            shard.write(reinterpret_cast<const char *>(dn->data.data() + e * dn->bytes_per_expert),
                    (std::streamsize) dn->bytes_per_expert);
        }
        shard.close();
        CHECK(shard.good());

        auto append_entry = [&](const expert_blob & b, size_t off) {
            if (!first_entry) manifest += ",\n";
            first_entry = false;
            manifest += "    {\n"
                "      \"layer\": " + std::to_string(b.layer) + ",\n"
                "      \"tensor_name\": \"" + b.name + "\",\n"
                "      \"tensor_family\": \"" + b.family + "\",\n"
                "      \"repacked_file\": \"" + shard_name + "\",\n"
                "      \"quant_type\": \"" + std::string(ggml_type_name(b.type)) + "\",\n"
                "      \"repacked_offset\": " + std::to_string(off) + ",\n"
                "      \"exact_byte_length\": " + std::to_string(b.data.size()) + ",\n"
                "      \"bytes_per_expert\": " + std::to_string(b.bytes_per_expert) + ",\n"
                "      \"expert_stride\": " + std::to_string(stride) + ",\n"
                "      \"expert_count\": " + std::to_string(cfg.n_expert) + ",\n"
                "      \"shape\": [" + std::to_string(b.ne0) + ", " + std::to_string(b.ne1) + ", " + std::to_string(b.ne2) + "]\n"
                "    }";
        };
        append_entry(*gu, 0);
        append_entry(*dn, gu->bytes_per_expert);
    }

    manifest += "\n  ]\n}\n";
    std::ofstream mf(experts_dir / "manifest.json");
    CHECK(mf.is_open());
    mf << manifest;
    mf.close();
    CHECK(mf.good());
}

struct run_result {
    std::vector<llama_token> tokens;
    std::vector<float>       last_logits;
    bool                     layer_inp_ok = false;
};

static run_result run_prefill_and_decode(
        llama_model * model,
        const synth_cfg & cfg,
        llama_flash_attn_type fa_type,
        bool check_layer_inp) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = cfg.n_ctx;
    cparams.n_batch         = 16;
    cparams.n_ubatch        = 16;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.flash_attn_type = fa_type;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    CHECK(ctx != nullptr);

    if (check_layer_inp) {
        // Test DSpark/DFlash2 target feature extraction across prelude (0), mid-loop (5), and final norm (n_layer == 10).
        llama_set_embeddings_layer_inp(ctx.get(), 0, true);
        llama_set_embeddings_layer_inp(ctx.get(), 5, true);
        llama_set_embeddings_layer_inp(ctx.get(), cfg.n_logical, true);
    }

    const std::vector<llama_token> prompt = { 0, 5, 11, 23, 37, 42 };
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    CHECK(n_vocab == (int32_t) cfg.n_vocab_unpadded);

    run_result out;

    // 1. Multi-token prefill
    llama_batch batch = llama_batch_init(16, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    CHECK(llama_decode(ctx.get(), batch) == 0);

    if (check_layer_inp) {
        bool all_ok = true;
        for (uint32_t lid : { 0u, 5u, cfg.n_logical }) {
            const float * emb = llama_get_embeddings_layer_inp(ctx.get(), lid);
            if (!emb) {
                all_ok = false;
                break;
            }
            bool any_nonzero = false;
            for (size_t j = 0; j < prompt.size() * cfg.n_embd; ++j) {
                if (!std::isfinite(emb[j])) {
                    all_ok = false;
                    break;
                }
                if (emb[j] != 0.0f) {
                    any_nonzero = true;
                }
            }
            if (!any_nonzero) {
                all_ok = false;
            }
        }
        out.layer_inp_ok = all_ok;
    }

    auto pick_greedy = [&](const float * logits) -> llama_token {
        CHECK(logits != nullptr);
        llama_token best = 0;
        float best_v = logits[0];
        bool any_nonzero = false;
        for (int32_t v = 0; v < n_vocab; ++v) {
            CHECK(std::isfinite(logits[v]));
            if (logits[v] != 0.0f) {
                any_nonzero = true;
            }
            if (logits[v] > best_v) {
                best_v = logits[v];
                best = v;
            }
        }
        CHECK(any_nonzero);
        return best;
    };

    const float * lg0 = llama_get_logits_ith(ctx.get(), (int32_t) prompt.size() - 1);
    llama_token next = pick_greedy(lg0);
    out.tokens.push_back(next);

    // 2. Multi-step autoregressive decode (6 decode steps, crossing SWA window boundary n_swa=8)
    for (int step = 0; step < 6; ++step) {
        common_batch_clear(batch);
        common_batch_add(batch, next, (llama_pos) (prompt.size() + (size_t) step), { 0 }, true);
        CHECK(llama_decode(ctx.get(), batch) == 0);
        const float * lg = llama_get_logits_ith(ctx.get(), 0);
        next = pick_greedy(lg);
        out.tokens.push_back(next);
        if (step == 5) {
            out.last_logits.assign(lg, lg + n_vocab);
        }
    }

    llama_batch_free(batch);
    return out;
}

int main() {
    llama_backend_init();

    const synth_cfg cfg;
    const fs::path tmp_root = fs::temp_directory_path() / ("test-inkling2-loop-moe-" + std::to_string((long long) getpid()));
    fs::create_directories(tmp_root);
    const fs::path gguf_path   = tmp_root / "inkling2-loop-mini.gguf";
    const fs::path experts_dir = tmp_root / "experts";

    struct cleanup_guard {
        fs::path dir;
        ~cleanup_guard() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{ tmp_root };

    try {
        std::vector<expert_blob> blobs;
        write_synthetic_gguf_and_experts(cfg, gguf_path, experts_dir, blobs);

        // --- Part 1: Self-contained GGUF load + metadata/spec verification ---
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0;
        llama_model_ptr model(llama_model_load_from_file(gguf_path.c_str(), mparams));
        CHECK(model != nullptr);
        if (!model) {
            return 1;
        }

        CHECK(llama_model_n_layer(model.get()) == (int32_t) cfg.n_logical);
        CHECK(model->n_layer_phys() == (int) cfg.n_phys);
        CHECK(model->layers.size() == cfg.n_phys);
        CHECK(llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE);
        CHECK(llama_model_is_hybrid(model.get()));

        // Verify physical-layer mapping for logical KV/conv slots 0..9
        CHECK(model->layer_phys(0) == 0 && model->layer_phys(1) == 1);
        CHECK(model->layer_phys(2) == 2 && model->layer_phys(3) == 3);
        CHECK(model->layer_phys(4) == 4 && model->layer_phys(5) == 5);
        CHECK(model->layer_phys(6) == 2 && model->layer_phys(7) == 3);
        CHECK(model->layer_phys(8) == 2 && model->layer_phys(9) == 3);

        // Verify llama_moe declaration uses PHYSICAL layer count (6), NOT logical slot count (10)
        const auto decl = model->moe_model_declaration();
        CHECK(decl.arch == LLM_ARCH_INKLING2_LOOP);
        CHECK(decl.meta.n_layer == cfg.n_phys);
        CHECK(decl.layers.size() == cfg.n_phys);
        CHECK(decl.routed_layer_count() == cfg.n_phys);
        CHECK(decl.spec.external_experts && decl.spec.dynamic_window &&
              decl.spec.phase_reuse && decl.spec.shared_pf_dec_pool &&
              decl.spec.chunk_paging && decl.spec.prefill_acceleration);
        for (uint32_t ip = 0; ip < cfg.n_phys; ++ip) {
            CHECK(decl.at(ip) != nullptr && !decl.at(ip)->has_shared);
        }

        // --- Part 2: Prefill + multi-step decode (FA ON, FA ON repeat determinism, FA OFF parity) ---
        const auto run_fa_1 = run_prefill_and_decode(model.get(), cfg, LLAMA_FLASH_ATTN_TYPE_ENABLED,  true);
        const auto run_fa_2 = run_prefill_and_decode(model.get(), cfg, LLAMA_FLASH_ATTN_TYPE_ENABLED,  false);
        const auto run_nofa = run_prefill_and_decode(model.get(), cfg, LLAMA_FLASH_ATTN_TYPE_DISABLED, false);

        CHECK(run_fa_1.layer_inp_ok);
        CHECK(run_fa_1.tokens == run_fa_2.tokens);
        CHECK(run_fa_1.last_logits.size() == run_fa_2.last_logits.size());
        for (size_t i = 0; i < run_fa_1.last_logits.size(); ++i) {
            CHECK(run_fa_1.last_logits[i] == run_fa_2.last_logits[i]);
        }

        // Compare FA-enabled vs FA-disabled (indexed rel_pos bias in FA vs dense fallback)
        float max_fa_diff = 0.0f;
        CHECK(run_fa_1.last_logits.size() == run_nofa.last_logits.size());
        for (size_t i = 0; i < run_fa_1.last_logits.size(); ++i) {
            max_fa_diff = std::max(max_fa_diff, std::fabs(run_fa_1.last_logits[i] - run_nofa.last_logits[i]));
        }
        std::printf("info inkling2-loop-moe: FA vs non-FA max |dlogit| = %.6e\n", (double) max_fa_diff);
        CHECK(max_fa_diff < 5e-3f);

        // --- Part 3: External MoE manifest validation + live slot-bank execution across loop passes ---
        {
            llama_moe_experts ext_store(experts_dir.c_str());
            CHECK(ext_store.layer_count() == (int32_t) cfg.n_phys);
            CHECK(ext_store.expert_count() == (int32_t) cfg.n_expert);
            CHECK(ext_store.expert_used_count() == (int32_t) cfg.n_expert_used);
            CHECK(ext_store.model_arch() == "inkling2_loop");

            const auto exec = ext_store.compile_execution(decl);
            CHECK(exec.size() == cfg.n_phys);
            for (uint32_t ip = 0; ip < cfg.n_phys; ++ip) {
                CHECK(exec[ip].slots && !exec[ip].standard_split);
            }

            // A wrong declaration claiming 10 physical layers (logical slot count) must be rejected.
            auto bad_meta = decl.meta;
            bad_meta.n_layer = cfg.n_logical;
            const auto bad_decl = llama_moe::moe_model_declare(LLM_ARCH_INKLING2_LOOP, bad_meta);
            bool rejected_bad = false;
            try {
                (void) ext_store.compile_execution(bad_decl);
            } catch (const std::exception &) {
                rejected_bad = true;
            }
            CHECK(rejected_bad);
        }

        // Load with external MoE slot bank (moe_slot_bank = 4 < n_expert = 8 to force live eviction/reload
        // across all 3 loop passes over the shared physical core layers 2 and 3!)
        llama_model_params ext_mparams = llama_model_default_params();
        ext_mparams.n_gpu_layers     = 0;
        ext_mparams.moe_experts_path = experts_dir.c_str();
        ext_mparams.moe_slot_bank    = 4;
        llama_model_ptr ext_model(llama_model_load_from_file(gguf_path.c_str(), ext_mparams));
        CHECK(ext_model != nullptr);
        if (ext_model) {
            CHECK(ext_model->moe_slot_bank_enabled());
            CHECK(ext_model->moe_experts_layer_count() == (int32_t) cfg.n_phys);

            const auto run_ext = run_prefill_and_decode(ext_model.get(), cfg, LLAMA_FLASH_ATTN_TYPE_ENABLED, false);
            CHECK(run_ext.tokens == run_fa_1.tokens);
            float max_ext_diff = 0.0f;
            CHECK(run_ext.last_logits.size() == run_fa_1.last_logits.size());
            for (size_t i = 0; i < run_ext.last_logits.size(); ++i) {
                max_ext_diff = std::max(max_ext_diff, std::fabs(run_ext.last_logits[i] - run_fa_1.last_logits[i]));
            }
            std::printf("info inkling2-loop-moe: self-contained vs external-MoE(slots=4) max |dlogit| = %.6e\n",
                    (double) max_ext_diff);
            CHECK(max_ext_diff < 1e-4f);
        }
    } catch (const std::exception & err) {
        std::fprintf(stderr, "FAIL uncaught exception: %s\n", err.what());
        ++failures;
    }

    llama_backend_free();

    if (failures > 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok   inkling2-loop-moe\n");
    return 0;
}
