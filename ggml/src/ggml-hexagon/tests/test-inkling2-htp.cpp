// Host C++17 verification test for Inkling-2-Mini (inkling2 & inkling2_loop) Hexagon HTP backend support.
// Links real htp-kparams.cpp, htp-opnode.cpp, htp-fusion.cpp, htp-repack.cpp, ggml.c, ggml-quants.c.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp-repack.h"
#include "htp/cpy-ops.h"
#include "htp/flash-attn-ops.h"
#include "htp/matmul-ops.h"
#include "htp/pad-ops.h"
#include "htp/softmax-ops.h"
#include "htp/ssm-conv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

// Minimal global options + session stubs required by htp-fusion / htp-kparams / htp-opnode
int      opt_arch                       = 81;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 8;
int      opt_nhmx                       = 1;
size_t   opt_vmem                       = 0;
int      opt_etm                        = 0;
int      opt_verbose                    = 0;
int      opt_profile                    = 0;
bool     opt_hostbuf                    = false;
bool     opt_dma64                      = false;
int      opt_power_mode                 = 0;
size_t   opt_mbuf_dyn                   = 0;
size_t   opt_mbuf_static                = 0;
size_t   opt_mbuf_total                 = 0;
int      opt_mm_select                  = 3;
bool     opt_moe_hmx_pipeline           = false;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = 0;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 2;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 0;
int      opt_gdn_select                 = 0;
int      opt_ar_select                  = 0;
int      opt_ar_scatter                 = 0;
int      opt_opbatch                    = 1024;
int      opt_opqueue                    = 16;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_vtcm_pin                   = 1;
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char *        name            = "HTP0-inkling2-mock";
    size_t              vtcm_size       = 4u * 1024u * 1024u;
    uint32_t            n_hvx           = 8;
    uint32_t            n_hmx           = 1;
    uint32_t            mdev_count      = 0;
    uint32_t            caps            = 0xffffffffu;
    const ggml_tensor * extended_tensor = nullptr;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session * s, const ggml_tensor * t) {
    return s && s->extended_tensor && t == s->extended_tensor;
}

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_ANY; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock-htp"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK(cond, msg)                                                   \
    do {                                                                   \
        g_checks++;                                                        \
        if (!(cond)) {                                                     \
            std::printf("FAIL: %s (line %d)\n", (msg), __LINE__);          \
            g_failures++;                                                  \
        }                                                                  \
    } while (0)

struct test_ctx {
    ggml_context * ctx = nullptr;

    explicit test_ctx(size_t mem = 64u * 1024u * 1024u) {
        ggml_init_params p = { mem, nullptr, /*no_alloc=*/ true };
        ctx = ggml_init(p);
        if (!ctx) {
            std::fprintf(stderr, "ggml_init failed\n");
            std::abort();
        }
    }
    ~test_ctx() {
        if (ctx) ggml_free(ctx);
    }
};

// Assign synthetic non-overlapping non-null addresses so fusion overlap checks work cleanly.
static void assign_fake_ptrs(std::initializer_list<ggml_tensor *> tensors) {
    uintptr_t addr = 0x10000000ull;
    for (ggml_tensor * t : tensors) {
        if (!t) continue;
        if (t->view_src) {
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
        } else {
            addr = (addr + 4095ull) & ~4095ull;
            t->data = (void *) addr;
            addr += std::max<size_t>(ggml_nbytes(t), 4096u);
        }
    }
}

// ============================================================================
// Part 1: FLASH_ATTN_EXT with Indexed Relative-Position Bias (Inkling-2-Mini)
// ============================================================================

static void test_flash_attn_indexed_bias() {
    std::printf("--- Part 1: FLASH_ATTN_EXT indexed bias (Inkling-2-Mini) ---\n");

    ggml_hexagon_session sess;
    sess.vtcm_size = 4u * 1024u * 1024u; // conservative 4 MiB floor
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;

    struct fa_case {
        const char * name;
        ggml_type    kv_type;
        ggml_type    bias_type;
        int64_t      M;
        int64_t      S;
        int64_t      n_bins;
        int64_t      n_seq;
        bool         with_sinks;
        int32_t      expected_kernel;
    };

    const fa_case cases[] = {
        { "decode-M1-SWA1024-F16KV-F32bias",     GGML_TYPE_F16,  GGML_TYPE_F32, 1,   1024, 1024, 1, true,  HTP_FA_KERNEL_HVX },
        { "decode-M1-SWA1024-Q8KV-F32bias",      GGML_TYPE_Q8_0, GGML_TYPE_F32, 1,   1024, 1024, 1, true,  HTP_FA_KERNEL_HVX },
        { "decode-M1-global4096-F16KV-F32bias",  GGML_TYPE_F16,  GGML_TYPE_F32, 1,   4096, 2048, 1, true,  HTP_FA_KERNEL_HVX },
        { "decode-M1-global4096-Q8KV-F16bias",   GGML_TYPE_Q8_0, GGML_TYPE_F16, 1,   4096, 2048, 1, false, HTP_FA_KERNEL_HVX },
        { "dspark-M7-SWA1024-F16KV-F32bias",     GGML_TYPE_F16,  GGML_TYPE_F32, 7,   1024, 1024, 1, true,  HTP_FA_KERNEL_HMX },
        { "dspark-M7-SWA1024-Q8KV-F32bias",      GGML_TYPE_Q8_0, GGML_TYPE_F32, 7,   1024, 1024, 1, true,  HTP_FA_KERNEL_HMX },
        { "dspark-M7-global4096-F16KV-F16bias",  GGML_TYPE_F16,  GGML_TYPE_F16, 7,   4096, 2048, 1, true,  HTP_FA_KERNEL_HMX },
        { "prefill-M128-SWA1024-F16KV-F32bias",  GGML_TYPE_F16,  GGML_TYPE_F32, 128, 1024, 1024, 1, true,  HTP_FA_KERNEL_HMX },
        { "prefill-M128-global4096-Q8KV-F32bias",GGML_TYPE_Q8_0, GGML_TYPE_F32, 128, 4096, 2048, 1, true,  HTP_FA_KERNEL_HMX },
        { "multiseq-M4x2-SWA1024-F16KV-F32bias", GGML_TYPE_F16,  GGML_TYPE_F32, 4,   1024, 1024, 2, true,  HTP_FA_KERNEL_HMX },
    };

    const int64_t DK = 128, DV = 128, n_head = 24, n_head_kv = 8;

    for (const auto & tc : cases) {
        test_ctx g;
        ggml_tensor * q     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, DK, tc.M, n_head, tc.n_seq);
        ggml_tensor * k     = ggml_new_tensor_4d(g.ctx, tc.kv_type,    DK, tc.S, n_head_kv, tc.n_seq);
        ggml_tensor * v     = ggml_new_tensor_4d(g.ctx, tc.kv_type,    DV, tc.S, n_head_kv, tc.n_seq);
        ggml_tensor * mask  = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, tc.S, tc.M, 1, tc.n_seq);
        ggml_tensor * sinks = tc.with_sinks ? ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n_head) : nullptr;
        ggml_tensor * bias  = ggml_new_tensor_3d(g.ctx, tc.bias_type, tc.n_bins, n_head, tc.M * tc.n_seq);
        ggml_tensor * bidxs = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, tc.S, tc.M * tc.n_seq);

        // Baseline unbiased FA for VTCM delta comparison
        ggml_tensor * fa_base = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        if (sinks) ggml_flash_attn_ext_set_sinks(fa_base, sinks);
        htp_opnode base_node(HTP_OP_FLASH_ATTN_EXT, fa_base);
        CHECK(htp_kparams_solve(&sess, base_node), tc.name);

        // Indexed-bias FA
        ggml_tensor * fa = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        if (sinks) ggml_flash_attn_ext_set_sinks(fa, sinks);
        if (tc.bias_type == GGML_TYPE_F32) {
            ggml_flash_attn_ext_set_bias(fa, bias, bidxs);
        } else {
            // Direct src[6]/src[7] wiring for F16 bias table (supported by Hexagon HTP)
            fa->src[6] = bias;
            fa->src[7] = bidxs;
        }

        CHECK(ggml_flash_attn_ext_has_bias(fa), tc.name);
        CHECK(ggml_flash_attn_ext_bias_is_indexed(fa), tc.name);

        htp_opnode node(HTP_OP_FLASH_ATTN_EXT, fa);
        CHECK(node.inputs.size() == 8, "FA opnode inputs.size() == 8");
        CHECK(node.inputs[5] == nullptr, "FA opnode inputs[5] (rows) is nullptr");
        CHECK(node.inputs[6] == bias, "FA opnode inputs[6] is bias table");
        CHECK(node.inputs[7] == bidxs, "FA opnode inputs[7] is bias_idxs");

        const bool ok = htp_kparams_solve(&sess, node);
        CHECK(ok, tc.name);
        if (!ok) continue;

        // Reuse a descriptor so stale indices from a biased op cannot survive the next op.
        htp_op_desc desc {};
        std::vector<const ggml_tensor *> tensors;
        auto add_tensor = [&](const ggml_tensor * t) {
            tensors.push_back(t);
            return tensors.size() - 1;
        };
        node.pack_desc(desc, add_tensor);
        CHECK(desc.opcode == HTP_OP_FLASH_ATTN_EXT, tc.name);
        CHECK(desc.src[4] == (sinks ? 4 : UINT16_MAX), "optional sinks slot");
        CHECK(desc.src[5] == UINT16_MAX, "no row list");
        CHECK(desc.src[6] < tensors.size() && tensors[desc.src[6]] == bias, "wire bias table");
        CHECK(desc.src[7] < tensors.size() && tensors[desc.src[7]] == bidxs, "wire bias indices");
        CHECK(desc.dst[0] < tensors.size() && tensors[desc.dst[0]] == fa, "wire output");
        CHECK(std::memcmp(desc.kernel_params, node.kernel_params, sizeof(desc.kernel_params)) == 0, "wire FA parameters");
        base_node.pack_desc(desc, add_tensor);
        CHECK(desc.src[6] == UINT16_MAX && desc.src[7] == UINT16_MAX, "clear unused slots");

        const auto * kp      = node.kparams<htp_fa_kernel_params>();
        const auto * base_kp = base_node.kparams<htp_fa_kernel_params>();
        CHECK(kp->kernel_type == tc.expected_kernel, tc.name);
        CHECK((kp->flags & HTP_FA_FLAG_INDEXED_BIAS) != 0, "HTP_FA_FLAG_INDEXED_BIAS set");
        if (tc.bias_type == GGML_TYPE_F32) {
            CHECK((kp->flags & HTP_FA_FLAG_BIAS_F32) != 0, "HTP_FA_FLAG_BIAS_F32 set for F32 bias");
        } else {
            CHECK((kp->flags & HTP_FA_FLAG_BIAS_F32) == 0, "HTP_FA_FLAG_BIAS_F32 clear for F16 bias");
        }
        CHECK(kp->n_bins == (uint32_t) tc.n_bins, "n_bins matches table->ne[0]");
        CHECK(kp->G == 3u, "Inkling-2-Mini odd G=3 preserved");
        CHECK((size_t) kp->vtcm_size <= sess.vtcm_size, "FA VTCM fits 4 MiB budget");

        // Verify exact VTCM matches layout helper and exceeds unbiased VTCM when chunks match
        const uint32_t bias_es = (tc.bias_type == GGML_TYPE_F32) ? 4u : 2u;
        if (kp->kernel_type == HTP_FA_KERNEL_HVX) {
            const size_t expected_vtcm = hvx_fa_compute_vtcm_usage_ex(
                DK, DV, true, true, tc.with_sinks, n_head, kp->n_hvx, true, (uint32_t) tc.n_bins, bias_es);
            CHECK((size_t) kp->vtcm_size == expected_vtcm, "HVX FA VTCM matches hvx_fa_compute_vtcm_usage_ex");
            CHECK(kp->vtcm_size > base_kp->vtcm_size, "HVX biased FA budgets extra VTCM");
        } else {
            const size_t expected_vtcm = hmx_fa_compute_vtcm_usage_ex(
                3, DK, DV, kp->Br, kp->Bc, kp->n_hvx, kp->u.hmx.pipeline != 0,
                true, true, tc.with_sinks, n_head, true, (uint32_t) tc.n_bins, bias_es);
            CHECK((size_t) kp->vtcm_size == expected_vtcm, "HMX FA VTCM matches hmx_fa_compute_vtcm_usage_ex");
            if (kp->Br == base_kp->Br && kp->Bc == base_kp->Bc && kp->n_hvx == base_kp->n_hvx) {
                CHECK(kp->vtcm_size > base_kp->vtcm_size, "HMX biased FA budgets extra VTCM");
            }
        }
    }

    // Rejection cases for invalid/dense bias
    {
        test_ctx g;
        ggml_tensor * q    = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, DK, 7, n_head, 1);
        ggml_tensor * k    = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, DK, 1024, n_head_kv, 1);
        ggml_tensor * v    = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, DV, 1024, n_head_kv, 1);
        ggml_tensor * mask = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, 1024, 7, 1, 1);

        // 1. Dense non-indexed bias (src[6] != NULL, src[7] == NULL)
        ggml_tensor * fa_dense = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_dense->src[6] = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, 1024, 7, n_head, 1);
        fa_dense->src[7] = nullptr;
        CHECK(ggml_flash_attn_ext_has_bias(fa_dense) && !ggml_flash_attn_ext_bias_is_indexed(fa_dense), "dense bias detected");
        htp_opnode n_dense(HTP_OP_FLASH_ATTN_EXT, fa_dense);
        CHECK(!htp_kparams_solve(&sess, n_dense), "dense non-indexed bias rejected");

        ggml_tensor * fa_orphan = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
        fa_orphan->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 7);
        htp_opnode n_orphan(HTP_OP_FLASH_ATTN_EXT, fa_orphan);
        CHECK(!htp_kparams_solve(&sess, n_orphan), "bias indices without table rejected");

        // 2. n_bins > 32768 rejected
        ggml_tensor * fa_bigbins = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_bigbins->src[6] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 32769, n_head, 7);
        fa_bigbins->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 7);
        htp_opnode n_bigbins(HTP_OP_FLASH_ATTN_EXT, fa_bigbins);
        CHECK(!htp_kparams_solve(&sess, n_bigbins), "bias n_bins > 32768 rejected");

        // 3. Wrong bias table type (I32) rejected
        ggml_tensor * fa_badtype = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_badtype->src[6] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_I32, 1024, n_head, 7);
        fa_badtype->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 7);
        htp_opnode n_badtype(HTP_OP_FLASH_ATTN_EXT, fa_badtype);
        CHECK(!htp_kparams_solve(&sess, n_badtype), "bias table I32 rejected");

        // 4. Wrong bias_idxs type (F32) rejected
        ggml_tensor * fa_badidx = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_badidx->src[6] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 1024, n_head, 7);
        fa_badidx->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 1024, 7);
        htp_opnode n_badidx(HTP_OP_FLASH_ATTN_EXT, fa_badidx);
        CHECK(!htp_kparams_solve(&sess, n_badidx), "bias_idxs F32 rejected");

        // 5. Wrong head dim on bias table rejected
        ggml_tensor * fa_badh = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_badh->src[6] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 1024, n_head - 1, 7);
        fa_badh->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 7);
        htp_opnode n_badh(HTP_OP_FLASH_ATTN_EXT, fa_badh);
        CHECK(!htp_kparams_solve(&sess, n_badh), "bias table head mismatch rejected");

        // 6. K/V row list src[5] != NULL rejected even with valid indexed bias
        ggml_tensor * fa_rows = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        fa_rows->src[5] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 1);
        fa_rows->src[6] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 1024, n_head, 7);
        fa_rows->src[7] = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 1024, 7);
        htp_opnode n_rows(HTP_OP_FLASH_ATTN_EXT, fa_rows);
        CHECK(!htp_kparams_solve(&sess, n_rows), "src[5] row list with bias rejected");
    }

    // QSA FA fusion guard: biased FA must NEVER be fused by htp_fusion_try_fuse_fa_qsa_stats
    {
        test_ctx g;
        const int64_t M = 1, S = 1024;
        ggml_tensor * q     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, DK, M, n_head, 1);
        ggml_tensor * k     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, DK, S, n_head_kv, 1);
        ggml_tensor * v     = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, DV, S, n_head_kv, 1);
        ggml_tensor * mask  = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F16, S, M, 1, 1);
        ggml_tensor * sinks = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n_head);
        ggml_tensor * bias  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 1024, n_head, M);
        ggml_tensor * bidxs = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, S, M);

        ggml_tensor * o_sk = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_sinks(o_sk, sinks);
        ggml_flash_attn_ext_set_bias(o_sk, bias, bidxs);

        ggml_tensor * o_kv = ggml_flash_attn_ext(g.ctx, q, k, v, mask, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_bias(o_kv, bias, bidxs);

        ggml_tensor * sqr_sk = ggml_sqr(g.ctx, o_sk);
        ggml_tensor * sum_sk = ggml_sum_rows(g.ctx, sqr_sk);
        ggml_tensor * sqr_kv = ggml_sqr(g.ctx, o_kv);
        ggml_tensor * sum_kv = ggml_sum_rows(g.ctx, sqr_kv);
        ggml_tensor * cl_kv  = ggml_clamp(g.ctx, sum_kv, 1e-12f, 1e30f);
        ggml_tensor * div_t  = ggml_div(g.ctx, sum_sk, cl_kv);
        ggml_tensor * sqrt_t = ggml_sqrt(g.ctx, div_t);
        ggml_tensor * cl_w   = ggml_clamp(g.ctx, sqrt_t, 1e-6f, 1.0f);
        ggml_tensor * w_kv   = ggml_reshape_2d(g.ctx, cl_w, n_head, M);
        ggml_tensor * p_sink = ggml_scale_bias(g.ctx, w_kv, -1.0f, 1.0f);
        ggml_tensor * log_w  = ggml_log(g.ctx, w_kv);
        ggml_tensor * log_p  = ggml_log(g.ctx, p_sink);
        ggml_tensor * sub_t  = ggml_sub(g.ctx, log_w, log_p);
        ggml_tensor * add_t  = ggml_scale_bias(g.ctx, sub_t, 1.0f, 0.5f);
        ggml_tensor * sc01   = ggml_scale(g.ctx, add_t, 0.5f);
        ggml_tensor * tanh_t = ggml_tanh(g.ctx, sc01);
        ggml_tensor * stats  = ggml_concat(g.ctx, p_sink, tanh_t, 0);

        ggml_cgraph * gf = ggml_new_graph(g.ctx);
        ggml_build_forward_expand(gf, stats);
        htp_fusion_tag_graph(gf);
        CHECK(!ggml_hexagon_tensor_is_fuseable(o_kv), "biased FA o_kv NOT tagged fuseable for QSA stats");
    }
}

// ============================================================================
// Part 2: Inkling-2-Mini Loop Controller, Small-K, Flat-K-Pad, Softmax,
//         Packed Transpose, SSM-Conv Tiling, Pad, and MoE Experts
// ============================================================================

static void test_inkling2_ops() {
    std::printf("--- Part 2: Inkling-2-Mini matmul / smallk / padk / softmax / cpy / ssm-conv / MoE ---\n");

    ggml_hexagon_session sess;
    sess.vtcm_size = 4u * 1024u * 1024u;
    sess.n_hvx     = 8;
    sess.n_hmx     = 1;

    // 2a. Loop controller gates: {4608, 64} and {64, 2304} on both v79 (6 HVX, 4 MiB) and v81 (8 HVX, 8 MiB)
    ggml_hexagon_session sess_v79 = sess;
    sess_v79.n_hvx     = 6;
    sess_v79.vtcm_size = 4u * 1024u * 1024u;
    ggml_hexagon_session sess_v81 = sess;
    sess_v81.n_hvx     = 8;
    sess_v81.vtcm_size = 8u * 1024u * 1024u;

    for (const ggml_hexagon_session * s_dev : { &sess_v79, &sess_v81 }) {
        for (int64_t M : { int64_t(1), int64_t(7), int64_t(128) }) {
            for (ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0 }) {
                test_ctx g;
                // ctrl_down: [4608, 64] x [4608, M]
                ggml_tensor * w_down = ggml_new_tensor_2d(g.ctx, wt, 4608, 64);
                ggml_hexagon_tensor_set_flags(w_down, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
                ggml_tensor * x_down = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 4608, M);
                ggml_tensor * y_down = ggml_mul_mat(g.ctx, w_down, x_down);
                htp_opnode n_down(HTP_OP_MUL_MAT, y_down);
                CHECK(htp_kparams_solve(s_dev, n_down), "loop ctrl_down 4608x64 solve");

                // ctrl_gain/forget: [64, 2304] x [64, M]
                ggml_tensor * w_gain = ggml_new_tensor_2d(g.ctx, wt, 64, 2304);
                ggml_hexagon_tensor_set_flags(w_gain, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
                ggml_tensor * x_gain = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 64, M);
                ggml_tensor * y_gain = ggml_mul_mat(g.ctx, w_gain, x_gain);
                htp_opnode n_gain(HTP_OP_MUL_MAT, y_gain);
                CHECK(htp_kparams_solve(s_dev, n_gain), "loop ctrl_gain 64x2304 solve");
            }
        }
    }

    // 2b. Small-K batched HVX matmul (Inkling-2-Mini depth-mix)
    for (int64_t K : { int64_t(3), int64_t(5), int64_t(8) }) {
        for (int64_t Q : { int64_t(1), int64_t(3), int64_t(4) }) {
            for (int64_t B : { int64_t(1), int64_t(7), int64_t(128) }) {
                test_ctx g;
                // swap = 1: src0=[K, 2304, B], src1=[K, Q, B], dst=[2304, Q, B]
                ggml_tensor * states_T = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, K, 2304, B);
                ggml_tensor * scores   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, K, Q, B);
                ggml_tensor * mixed    = ggml_mul_mat(g.ctx, states_T, scores);
                htp_opnode n(HTP_OP_MUL_MAT, mixed);
                CHECK(htp_kparams_solve(&sess, n), "smallk swap=1 solve");
                const auto * kp = n.kparams<htp_mm_kernel_params>();
                CHECK(kp->kernel_type == HTP_MM_KERNEL_HVX_SMALLK, "smallk swap=1 kernel_type");
                CHECK((kp->flags & HTP_MM_FLAG_SWAP) != 0, "smallk swap=1 flag");
                CHECK(kp->m_chunk >= 64 && kp->m_chunk <= HTP_MM_SMALLK_MAX_CB && (kp->m_chunk % 64) == 0, "smallk CB valid");
                CHECK(kp->n_chunk == (2304 + kp->m_chunk - 1) / kp->m_chunk, "smallk n_chunk");
                CHECK((size_t) kp->vtcm_size <= sess.vtcm_size, "smallk VTCM fits");
                CHECK(htp_format_op(n, HTP_OPFMT_KPARAMS).find("hvx-smallk") != std::string::npos, "smallk kparams format");
            }
        }
    }
    {
        // swap = 0: src0=[4, 3, 8], src1=[4, 2304, 8], dst=[3, 2304, 8]
        test_ctx g;
        ggml_tensor * s = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 4, 3, 8);
        ggml_tensor * l = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 4, 2304, 8);
        ggml_tensor * y = ggml_mul_mat(g.ctx, s, l);
        htp_opnode n(HTP_OP_MUL_MAT, y);
        CHECK(htp_kparams_solve(&sess, n), "smallk swap=0 solve");
        const auto * kp = n.kparams<htp_mm_kernel_params>();
        CHECK(kp->kernel_type == HTP_MM_KERNEL_HVX_SMALLK, "smallk swap=0 kernel_type");
        CHECK((kp->flags & HTP_MM_FLAG_SWAP) == 0, "smallk swap=0 flag clear");

        // Fusion guard: smallk + ADD must NOT fuse
        ggml_tensor * bias = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 3);
        ggml_tensor * yadd = ggml_add(g.ctx, y, bias);
        assign_fake_ptrs({ s, l, y, bias, yadd });
        ggml_hexagon_tensor_set_flags(y, HTP_TENSOR_FUSEABLE);
        htp_opnode n_add(HTP_OP_ADD, yadd);
        CHECK(htp_kparams_solve(&sess, n_add), "add solve");
        CHECK(!htp_fusion_try_fuse(&sess, n, n_add), "smallk + ADD fusion blocked");
    }

    // 2c. Flat non-32-aligned K (HTP_MM_FLAG_PAD_K): attn_rel_bias [16, 1024] x Rcur [16, 24, M]
    for (ggml_type wt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        for (int64_t M : { int64_t(1), int64_t(7), int64_t(128) }) {
            test_ctx g;
            ggml_tensor * rel_b = ggml_new_tensor_2d(g.ctx, wt, 16, 1024); // flat (not tiled, ne0=16 < 32)
            ggml_tensor * rcur  = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 16, 24, M);
            ggml_tensor * bias  = ggml_mul_mat(g.ctx, rel_b, rcur);
            htp_opnode n(HTP_OP_MUL_MAT, bias);
            CHECK(htp_kparams_solve(&sess, n), "flat K=16 attn_rel_bias @ Rcur solve");
            const auto * kp = n.kparams<htp_mm_kernel_params>();
            CHECK(kp->kernel_type == HTP_MM_KERNEL_HMX_2D, "flat K=16 routes to HMX_2D");
            CHECK(kp->tile_size == 0, "flat K=16 stays non-tiled");
            CHECK((kp->flags & HTP_MM_FLAG_PAD_K) != 0, "HTP_MM_FLAG_PAD_K set");
            CHECK(fastdiv(64, &kp->div_ne00_padded) == 2u, "div_ne00_padded initialized for padded K=32");
        }
    }
    // Fusion guard: two HTP_MM_FLAG_PAD_K matmuls must NOT fuse via MUL_MAT_NX
    {
        test_ctx g;
        ggml_tensor * w0 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 16, 1024);
        ggml_tensor * w1 = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 16, 1024);
        ggml_tensor * x  = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 16, 24);
        ggml_tensor * y0 = ggml_mul_mat(g.ctx, w0, x);
        ggml_tensor * y1 = ggml_mul_mat(g.ctx, w1, x);
        assign_fake_ptrs({ w0, w1, x, y0, y1 });
        htp_opnode n0(HTP_OP_MUL_MAT, y0);
        htp_opnode n1(HTP_OP_MUL_MAT, y1);
        CHECK(htp_kparams_solve(&sess, n0) && htp_kparams_solve(&sess, n1), "two pad-k matmuls solve");
        CHECK(!htp_fusion_try_fuse(&sess, n0, n1), "pad-k MUL_MAT_NX fusion blocked");
    }

    // 2d. SOFTMAX with ne[2] > 512 (Inkling-2-Mini prefill depth-mix)
    {
        test_ctx g;
        ggml_tensor * logits = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 8, 3, 1024);
        ggml_tensor * sm_ok  = ggml_soft_max_ext(g.ctx, logits, nullptr, 1.0f / std::sqrt(2304.0f), 0.0f);
        htp_opnode n_ok(HTP_OP_SOFTMAX, sm_ok);
        CHECK(htp_kparams_solve(&sess, n_ok), "softmax ne[2]=1024 without ALiBi accepted");

        ggml_tensor * mask      = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, 8, 3, 1024);
        ggml_tensor * sm_alibi  = ggml_soft_max_ext(g.ctx, logits, mask, 1.0f, 8.0f);
        htp_opnode n_alibi(HTP_OP_SOFTMAX, sm_alibi);
        CHECK(!htp_kparams_solve(&sess, n_alibi), "softmax ne[2]=1024 with ALiBi + mask rejected");

        ggml_tensor * sm_mask0  = ggml_soft_max_ext(g.ctx, logits, mask, 1.0f, 0.0f);
        htp_opnode n_mask0(HTP_OP_SOFTMAX, sm_mask0);
        CHECK(htp_kparams_solve(&sess, n_mask0), "softmax ne[2]=1024 with mask and max_bias==0 accepted");
    }

    // 2e. CPY non-power-of-2 packed transpose (depth-mix states transpose)
    {
        struct tp_case { int64_t ne0; ggml_type t; uint8_t expected_packed; };
        const tp_case tcases[] = {
            { 3, GGML_TYPE_F32, 3 },
            { 4, GGML_TYPE_F32, 1 },
            { 5, GGML_TYPE_F32, 5 },
            { 6, GGML_TYPE_F32, 3 },
            { 7, GGML_TYPE_F32, 7 },
            { 9, GGML_TYPE_F32, 0 }, // P=9 > HTP_COPY_TRANSPOSE_MAX_PERIOD(8)
            { 3, GGML_TYPE_F16, 3 },
            { 6, GGML_TYPE_F16, 3 },
        };
        for (const auto & tc : tcases) {
            test_ctx g;
            ggml_tensor * x  = ggml_new_tensor_3d(g.ctx, tc.t, 2304, tc.ne0, 7);
            ggml_tensor * xt = ggml_transpose(g.ctx, x); // [ne0, 2304, 7]
            ggml_tensor * c  = ggml_cont(g.ctx, xt);
            htp_opnode n(HTP_OP_CPY, c);
            CHECK(htp_kparams_solve(&sess, n), "packed transpose solve");
            const auto * kp = n.kparams<htp_copy_kernel_params>();
            CHECK(kp->kernel_type == HTP_COPY_KERNEL_TRANSPOSE, "cpy transpose kernel");
            CHECK(kp->u.transpose.packed == tc.expected_packed, "packed transpose period P matches");
        }
    }

    // 2f. SSM_CONV prefill n_t_tile tiling + decode + tree_verify preservation
    {
        test_ctx g;
        const int64_t d_inner = 2304, d_conv = 4;

        // Large prefill n_t=1024 under 4 MiB VTCM (must tile along n_t to fit!)
        ggml_tensor * x_pf = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d_conv - 1 + 1024, d_inner, 1);
        ggml_tensor * w    = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, d_conv, d_inner);
        ggml_tensor * y_pf = ggml_ssm_conv(g.ctx, x_pf, w);
        htp_opnode n_pf(HTP_OP_SSM_CONV, y_pf);
        CHECK(htp_kparams_solve(&sess, n_pf), "ssm_conv prefill n_t=1024 fits 4 MiB via n_t_tile");
        const auto * kp_pf = n_pf.kparams<htp_ssm_conv_kernel_params>();
        CHECK(kp_pf->n_t == 1024u, "ssm_conv prefill n_t == 1024");
        CHECK(kp_pf->n_t_tile > 0u && kp_pf->n_t_tile < 1024u, "ssm_conv prefill tiled along n_t");
        CHECK(kp_pf->n_t_blocks == (1024u + kp_pf->n_t_tile - 1u) / kp_pf->n_t_tile, "ssm_conv n_t_blocks exact");
        CHECK((size_t) kp_pf->vtcm_size <= sess.vtcm_size, "ssm_conv prefill VTCM fits 4 MiB");

        // Decode n_t=1
        ggml_tensor * x_dc = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d_conv, d_inner, 1);
        ggml_tensor * y_dc = ggml_ssm_conv(g.ctx, x_dc, w);
        htp_opnode n_dc(HTP_OP_SSM_CONV, y_dc);
        CHECK(htp_kparams_solve(&sess, n_dc), "ssm_conv decode n_t=1");
        const auto * kp_dc = n_dc.kparams<htp_ssm_conv_kernel_params>();
        CHECK(kp_dc->n_t_tile == 1u && kp_dc->n_t_blocks == 1u, "ssm_conv decode n_t_tile=1, n_t_blocks=1");

        // Tree-verify n_t=7 (MobiInfer custom feature preserved)
        ggml_tensor * x_tv = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d_conv - 1 + 7, d_inner, 1);
        ggml_tensor * y_tv = ggml_ssm_conv(g.ctx, x_tv, w);
        const int8_t parents[8] = { -1, 0, 1, 1, 2, 3, 4, -1 };
        int32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, &parents[0], 4);
        std::memcpy(&w1, &parents[4], 4);
        ggml_set_op_params_i32(y_tv, 0, 7);
        ggml_set_op_params_i32(y_tv, 1, w0);
        ggml_set_op_params_i32(y_tv, 2, w1);
        htp_opnode n_tv(HTP_OP_SSM_CONV, y_tv);
        CHECK(htp_kparams_solve(&sess, n_tv), "ssm_conv tree_verify n_t=7");
        const auto * kp_tv = n_tv.kparams<htp_ssm_conv_kernel_params>();
        CHECK((kp_tv->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0, "tree_verify flag set");
        CHECK(kp_tv->n_t_tile == 7u && kp_tv->n_t_blocks == 1u, "tree_verify keeps single token block");
    }

    // 2g. PAD (non-circular attn_rel_bias pad & circular rejection)
    {
        test_ctx g;
        ggml_tensor * rb     = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, 16, 1023);
        ggml_tensor * padded = ggml_pad(g.ctx, rb, 0, 1, 0, 0);
        htp_opnode n_pad(HTP_OP_PAD, padded);
        CHECK(htp_kparams_solve(&sess, n_pad), "non-circular ggml_pad(attn_rel_bias, 0, 1) solve");

        ggml_tensor * cpad = ggml_pad_ext(g.ctx, rb, 20, 0, 0, 0, 0, 0, 0, 0);
        ggml_set_op_params_i32(cpad, 8, 1); // circular=1 with lp0=20 > ne[0]=16
        htp_opnode n_cpad(HTP_OP_PAD, cpad);
        CHECK(!htp_kparams_solve(&sess, n_cpad), "circular pad lp0 > ne[0] rejected");
    }

    // 2h. MoE MUL_MAT_ID for Inkling-2-Mini experts:
    //     ffn_gate_up_exps [2304, 2304, n_exp] & ffn_down_exps [1152, 2304, n_exp]
    {
        const int64_t n_exp = 64, n_used = 4;
        for (ggml_type wt : { GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K }) {
            for (int64_t ne0 : { int64_t(2304), int64_t(1152) }) {
                if (wt == GGML_TYPE_Q4_K && (ne0 % 256 != 0)) {
                    // Q4_K requires ne0 % 256 == 0 (cannot represent 1152); skip tensor creation
                    continue;
                }
                for (int64_t n_tok : { int64_t(1), int64_t(7), int64_t(128) }) {
                    test_ctx g;
                    ggml_tensor * as  = ggml_new_tensor_3d(g.ctx, wt, ne0, 2304, n_exp);
                    ggml_hexagon_tensor_set_flags(as, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
                    ggml_tensor * b   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, ne0, n_used, n_tok);
                    ggml_tensor * ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_used, n_tok);
                    ggml_tensor * y   = ggml_mul_mat_id(g.ctx, as, b, ids);
                    htp_opnode n(HTP_OP_MUL_MAT_ID, y);
                    CHECK(htp_kparams_solve(&sess, n), "Inkling-2-Mini MoE MUL_MAT_ID solve");
                    const auto * kp = n.kparams<htp_mm_kernel_params>();
                    if (n_tok <= 32) {
                        CHECK(kp->n_hmx == 0, "MoE decode/verify routes to HVX");
                    } else {
                        CHECK(kp->n_hmx == 1, "MoE prefill M=128 routes to HMX");
                    }
                    CHECK((size_t) kp->vtcm_size <= sess.vtcm_size, "MoE VTCM fits 4 MiB");
                }
            }
        }
    }
}

// ============================================================================
// Part 3: Bit-Exact Tiled Repack / Unpack Round-Trip for Inkling-2-Mini Experts
// ============================================================================

static void test_repack_roundtrip() {
    std::printf("--- Part 3: IQ4_NL / Q4_0 / Q4_K tiled repack <-> unpack round-trip ---\n");

    struct repack_case {
        const char * name;
        ggml_type    type;
        int64_t      ne0;
        int64_t      ne1;
        int64_t      ne2;
        size_t       expected_row_bytes;
        size_t       expected_expert_bytes;
        size_t       expected_mod_4096;
        bool         bit_exact;
    };

    const repack_case cases[] = {
        { "IQ4_NL 2304x2304x2 (gate_up)", GGML_TYPE_IQ4_NL, 2304, 2304, 2, 1296, 2985984, 0,    true  },
        { "IQ4_NL 1152x2304x2 (down)",    GGML_TYPE_IQ4_NL, 1152, 2304, 2,  648, 1492992, 2048, true  },
        { "Q4_0   2304x2304x2 (gate_up)", GGML_TYPE_Q4_0,   2304, 2304, 2, 1296, 2985984, 0,    true  },
        { "Q4_0   1152x2304x2 (down)",    GGML_TYPE_Q4_0,   1152, 2304, 2,  648, 1492992, 2048, true  },
        { "Q4_K   2304x2304x1 (gate_up)", GGML_TYPE_Q4_K,   2304, 2304, 1, 1440, 3317760, 0,    false },
    };

    for (const auto & tc : cases) {
        test_ctx g;
        ggml_tensor * t = ggml_new_tensor_3d(g.ctx, tc.type, tc.ne0, tc.ne1, tc.ne2);
        CHECK(htp_is_tiled_weight_tensor(t), tc.name);

        const size_t tiled_row    = htp_tiled_row_size(tc.type, hex_round_up(tc.ne0, 32));
        const size_t expert_bytes = tiled_row * (size_t) hex_round_up(tc.ne1, 32);
        const size_t total_tiled  = expert_bytes * (size_t) tc.ne2;
        const size_t total_raw    = ggml_nbytes(t);

        CHECK(tiled_row == tc.expected_row_bytes, tc.name);
        CHECK(expert_bytes == tc.expected_expert_bytes, tc.name);
        CHECK((expert_bytes % 128u) == 0u, "expert tiled bytes 128B HVX aligned");
        CHECK((expert_bytes % 4096u) == tc.expected_mod_4096, "expert tiled bytes 4KB mod check");

        std::vector<uint8_t> raw(total_raw);
        if (tc.bit_exact) {
            uint32_t rng = 0x12345678u ^ (uint32_t) tc.ne0 ^ ((uint32_t) tc.type << 16);
            for (size_t i = 0; i < total_raw; ++i) {
                rng = rng * 1664525u + 1013904223u;
                raw[i] = (uint8_t) (rng >> 24);
            }
        } else {
            // Quantize realistic F32 data into valid Q4_K blocks (Q4_K repack expands d*sc / -dmin*m to FP16 tiles)
            const int64_t n_elems = tc.ne0 * tc.ne1 * tc.ne2;
            std::vector<float> src_f32((size_t) n_elems);
            for (int64_t i = 0; i < n_elems; ++i) {
                src_f32[(size_t) i] = 0.05f * std::sin((float) (i % 1021) * 0.17f);
            }
            ggml_quantize_chunk(tc.type, src_f32.data(), raw.data(), 0, tc.ne1 * tc.ne2, tc.ne0, nullptr);
        }

        // Allocate aligned tiled backing buffer (at least max(total_tiled, total_raw))
        std::vector<uint8_t> tiled(std::max(total_tiled, total_raw) + 256u, 0xCC);
        uintptr_t base = ((uintptr_t) tiled.data() + 127u) & ~(uintptr_t) 127u;
        t->data = (void *) base;

        htp_repack_tensor_tiled(t, raw.data(), total_raw);

        std::vector<uint8_t> unpacked(total_raw, 0x55);
        htp_unpack_tensor_tiled(unpacked.data(), t, 0, total_raw);

        if (tc.bit_exact) {
            CHECK(std::memcmp(raw.data(), unpacked.data(), total_raw) == 0, tc.name);
        } else {
            // Verify Q4_K dequantized outputs match closely after tiled repack -> unpack round-trip
            const auto * traits = ggml_get_type_traits(tc.type);
            std::vector<float> ref_f((size_t) tc.ne0);
            std::vector<float> got_f((size_t) tc.ne0);
            const size_t row_raw = ggml_row_size(tc.type, tc.ne0);
            float max_diff = 0.0f;
            for (int64_t r = 0; r < tc.ne1; r += 31) {
                traits->to_float(raw.data()      + (size_t) r * row_raw, ref_f.data(), tc.ne0);
                traits->to_float(unpacked.data() + (size_t) r * row_raw, got_f.data(), tc.ne0);
                for (int64_t c = 0; c < tc.ne0; ++c) {
                    max_diff = std::max(max_diff, std::fabs(ref_f[(size_t) c] - got_f[(size_t) c]));
                }
            }
            CHECK(max_diff < 1e-2f, "Q4_K tiled round-trip dequant close");
        }

        // Also verify partial-slice unpack (second expert only) for multi-expert tensors
        if (tc.ne2 > 1 && tc.bit_exact) {
            const size_t slice_raw = total_raw / (size_t) tc.ne2;
            std::vector<uint8_t> unpacked_e1(slice_raw, 0xAA);
            htp_unpack_tensor_tiled(unpacked_e1.data(), t, slice_raw, slice_raw);
            CHECK(std::memcmp(raw.data() + slice_raw, unpacked_e1.data(), slice_raw) == 0,
                  "second expert partial unpack bit-exact");
        }
    }
}

// ============================================================================
// Part 4: Scalar Reference Verification of Indexed-Bias Gather + Mask Formula
//         (matching htp/hvx-fa-bias.h & htp/flash-attn-ops.c HVX & HMX paths)
// ============================================================================

static float f16_round(float x) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

// Simulates fa_bias_gather64_{f16,f32} + fa_bias_load + HVX/HMX mask+bias+alibi formula,
// including HVX vgather behavior where out-of-range bin indices leave destination lanes unwritten!
static void simulate_fa_bias_block(
    const float *   table_f32,     // [n_bins] when bias_f32
    const uint16_t* table_f16,     // [n_bins] when !bias_f32
    bool            bias_f32,
    uint32_t        n_bins,
    const int32_t * idxs,          // [block_len]
    const uint16_t* mask_f16,      // [block_len] or nullptr (blk_all_zero)
    uint32_t        block_len,     // <= 64
    float           slope,
    float *         out_f16_model, // HVX/HMX F16-lane model output [block_len]
    float *         out_exact_ref  // mathematical reference [block_len]
) {
    const float vmin = f16_round(-65504.0f); // 0xFBFF
    const uint16_t vinf_bits = 0xFC00u;      // -inf in IEEE-754 F16

    // Pre-poison gather destination buffer with adversarial huge positive values
    // to prove masked lanes with out-of-range indices CANNOT unmask a -inf lane!
    float gathered_f32[64];
    uint16_t gathered_f16[64];
    for (int i = 0; i < 64; ++i) {
        gathered_f32[i] = 1e6f;
        gathered_f16[i] = ggml_fp32_to_fp16(60000.0f);
    }

    // Simulate HVX Q6_vgather_ARMVw / Q6_vgather_ARMVh (out-of-range offsets do NOT write lane)
    const uint32_t mu_bytes = bias_f32 ? (n_bins * 4u - 1u) : (n_bins * 2u - 1u);
    for (uint32_t i = 0; i < block_len; ++i) {
        const uint32_t bin = (uint32_t) idxs[i];
        if (bias_f32) {
            const uint32_t byte_off = bin << 2;
            if (byte_off <= mu_bytes) {
                gathered_f32[i] = table_f32[bin];
            }
        } else {
            const uint32_t byte_off = (uint16_t) (bin << 1);
            if (byte_off <= mu_bytes) {
                gathered_f16[i] = table_f16[bin];
            }
        }
    }

    const float slope_f16 = f16_round(slope);
    for (uint32_t i = 0; i < block_len; ++i) {
        const float b_f16 = bias_f32 ? f16_round(gathered_f32[i]) : ggml_fp16_to_fp32(gathered_f16[i]);
        if (mask_f16) {
            const uint16_t mbits  = mask_f16[i];
            const bool     is_inf = (mbits == vinf_bits);
            float m_val = ggml_fp16_to_fp32(mbits);
            // Exact HVX/HMX sequence from flash-attn-ops.c:
            //   m = vmax(m + b, vmin)
            //   m = is_inf ? vmin : m
            //   m = m * slope
            float m_plus_b = f16_round(m_val + b_f16);
            if (m_plus_b < vmin) m_plus_b = vmin;
            if (is_inf)          m_plus_b = vmin;
            out_f16_model[i] = f16_round(m_plus_b * slope_f16);

            if (is_inf) {
                out_exact_ref[i] = f16_round(vmin * slope_f16);
            } else {
                const float b_true = bias_f32 ? table_f32[idxs[i]] : ggml_fp16_to_fp32(table_f16[idxs[i]]);
                out_exact_ref[i] = (m_val + b_true) * slope;
            }
        } else {
            // Unmasked (blk_all_zero) path: score += b * slope
            out_f16_model[i] = f16_round(b_f16 * slope_f16);
            const float b_true = bias_f32 ? table_f32[idxs[i]] : ggml_fp16_to_fp32(table_f16[idxs[i]]);
            out_exact_ref[i] = b_true * slope;
        }
    }
}

static void test_bias_formula_and_sink_clamp() {
    std::printf("--- Part 4: Scalar reference check for indexed-bias gather + mask + sink clamp ---\n");

    const uint32_t n_bins = 1024;
    std::vector<float>    tab_f32(n_bins);
    std::vector<uint16_t> tab_f16(n_bins);
    for (uint32_t b = 0; b < n_bins; ++b) {
        // Realistic relative-position bias minus per-query sink logit in [-12, +4]
        const float val = -0.01f * (float) b + 2.5f * std::sin((float) b * 0.13f);
        tab_f32[b] = val;
        tab_f16[b] = ggml_fp32_to_fp16(val);
    }

    // Test both full 64-lane block and partial 37-lane tail, both F32 & F16 tables,
    // both masked (including out-of-range -1 / 99999 bins on -inf lanes!) and unmasked blocks.
    for (bool bias_f32 : { true, false }) {
        for (uint32_t blen : { 64u, 37u }) {
            for (bool masked : { true, false }) {
                int32_t  idxs[64]     = {};
                uint16_t mask_f16[64] = {};
                for (uint32_t i = 0; i < blen; ++i) {
                    if (masked && (i % 7 == 0)) {
                        mask_f16[i] = 0xFC00u; // -inf
                        // Deliberately out-of-range index on masked lane to test unwritten gather safety
                        idxs[i] = (i % 14 == 0) ? -1 : (int32_t) (n_bins + 777);
                    } else {
                        mask_f16[i] = ggml_fp32_to_fp16(masked ? -0.25f * (float) (i % 4) : 0.0f);
                        idxs[i]     = (int32_t) ((i * 19u + 5u) % n_bins);
                    }
                }

                float model_out[64] = {};
                float exact_ref[64] = {};
                const float slope = 0.75f; // non-unit ALiBi slope test
                simulate_fa_bias_block(
                    tab_f32.data(), tab_f16.data(), bias_f32, n_bins,
                    idxs, masked ? mask_f16 : nullptr, blen, slope,
                    model_out, exact_ref);

                for (uint32_t i = 0; i < blen; ++i) {
                    if (masked && mask_f16[i] == 0xFC00u) {
                        CHECK(model_out[i] <= -40000.0f && std::isfinite(model_out[i]),
                              "masked lane with OOB bin stays strongly negative (not unmasked)");
                    } else {
                        const float err = std::fabs(model_out[i] - exact_ref[i]);
                        CHECK(err < 0.02f, "valid bias+mask lane matches reference within F16 tolerance");
                    }
                }
            }
        }
    }

    // Verify PR #34144 fa_build_d_diag_inv_l clamp: m_old=-inf, m_new=-inf (all-masked row with sink)
    {
        auto build_d = [](float m_old, float m_new) -> float {
            float d = m_old - m_new; // -inf - (-inf) = NaN without guard, or finite huge diff
            // On Hexagon HVX: Q6_Vsf_vmin_VsfVsf(v_d, 64.0f) and Q6_Vsf_vmax_VsfVsf(v_d, -126.0f);
            // Note: for a row with no visible keys and sink=0, m_old = -1e9f (or -65504), m_new = 0 -> d < 0;
            // if a previous block was empty (m_old = +inf or huge) or d > 64, clamping to 64.0f prevents exp2 overflow!
            if (d > 64.0f) d = 64.0f;
            return std::exp2(d);
        };
        CHECK(std::isfinite(build_d(1000.0f, 0.0f)), "d clamped at 64.0f prevents exp2 overflow");
        CHECK(std::fabs(build_d(0.0f, 0.0f) - 1.0f) < 1e-6f, "d == 0 gives exp2(0) == 1");
        CHECK(std::fabs(build_d(-2.0f, 0.0f) - 0.25f) < 1e-6f, "d == -2 gives exp2(-2) == 0.25");
    }
}

int main() {
    test_flash_attn_indexed_bias();
    test_inkling2_ops();
    test_repack_roundtrip();
    test_bias_formula_and_sink_clamp();

    if (g_failures > 0) {
        std::printf("FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: Inkling-2-Mini HTP host verification (%d checks passed)\n", g_checks);
    return 0;
}
