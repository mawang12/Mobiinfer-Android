# Inkling-2-Mini (`inkling2_loop`) + Qualcomm Hexagon NPU 适配交接文档（Agent Handoff）

> **后续接手请先读 [Inkling Lab 0.8 接手指南](HANDOFF_INKLING_LAB.md)。** 本文保留早期移植记录。宿主机和 SDK 编译已完成，当前待查的是 SM8750 上第 2 层的广播减法。

> **目标**：在 [`IPADS-SAI/Mobiinfer-Android`](https://github.com/IPADS-SAI/Mobiinfer-Android)（基线 `v0.5.12`，commit `5b8b26a`）中完整支持 **Thinking Machines Lab `Inkling-2-Mini`**（26.4B 总参 / 3.4B 单次激活 / 5.4B 有效激活，24 物理层 → 48 循环逻辑层 `inkling2_loop`，128 专家 top-8，`hidden=2304`，`ffn_exp=1152`，SWA=1024 + Global 混合注意力，索引相对位置偏置，动态短卷积，AttnRes 块混合，官方 `DSpark`/`DFlash2` 投机解码），并打通 **12 GB RAM 骁龙手机上的 Q4（`IQ4_NL`/`Q4_0`）外部 MoE 弹性 Slab 流式 + Hexagon NPU HMX 加速推理**。
>
> **当前进度**：已完成约 **85%–90%** 的核心代码移植与 Hexagon 宿主机测试编写；因前两轮并行 Subagent 触发额度上限，在最后的宿主编译联调、端到端测试修复以及真机 Hexagon SDK 编译验证前暂停。当前所有未提交成果已整理推送至本分支 **`feat/inkling2-loop-npu`**。

---

## 一、已完成内容清单（Verified on Disk）

### 1. `ggml` 核心层 + CPU 后端（已编译通过 `libggml.so`）
参考上游 `ggml-org/llama.cpp` PR `#32740`、`#33063`、`#33178`：
- `ggml/include/ggml.h`：新增 `ggml_flash_attn_ext_set_sinks()`、`ggml_flash_attn_ext_set_bias()`（`src[6]=bias` F32 `[n_bins, n_head, n_q_total]`，`src[7]=bias_idxs` I32 `[n_kv, n_q_total]`）及兼容别名。
- `ggml/src/ggml-impl.h`：新增内联辅助函数 `ggml_flash_attn_ext_has_bias()`、`ggml_flash_attn_ext_bias_is_indexed()`。
- `ggml/src/ggml.c`：实现 `ggml_flash_attn_ext_set_bias()` 及完整维度/类型断言校验。
- `ggml/src/ggml-cpu/ggml-cpu.cpp`、`ggml/src/ggml-cpu/ops.cpp`：在 CPU FlashAttention 的 `one_chunk` 和 `tiled` 两条路径均完成索引相对位置偏置支持。
- **状态**：`cmake --build build-host --target ggml` **编译通过（RC=0）**。

### 2. Qualcomm Hexagon NPU 后端（`ggml/src/ggml-hexagon/**`，宿主机 954 项单测全部通过！）
参考上游 `ggml-org/llama.cpp` PR `#34144`（`hexagon: collection of updates and optimizations for Inkling 2 Mini`），适配 MobiInfer 现有 `v0.5.12` 自定义后端（保留 `Q8_0` KV、QSA、GDN、DFlash2/DSpark、LES/Slab、线协议 ABI v8）：
- **Host 侧**：
  - `ggml/src/ggml-hexagon/htp-kparams.cpp`：支持 `HTP_OP_FLASH_ATTN_EXT` 索引偏置校验、HMX/HVX 路径选择与带偏置表的 VTCM 预算计算；支持 `HTP_MM_KERNEL_HVX_SMALLK` 等 Inkling-2-Mini 算子求解。
  - `ggml/src/ggml-hexagon/htp-opnode.cpp`：补充 `HTP_MM_KERNEL_HVX_SMALLK` 格式化支持。
  - `ggml/src/ggml-hexagon/htp-fusion.cpp`：在含偏置的 FA 节点上加了融合安全守卫（`!ggml_flash_attn_ext_has_bias(...)`），防止现有 QSA/FA 融合误改 Inkling-2-Mini 注意力图。
- **DSP 侧**：
  - `ggml/src/ggml-hexagon/htp/hvx-fa-bias.h`（新增）：索引相对位置偏置 HVX 查表辅助。
  - `ggml/src/ggml-hexagon/htp/flash-attn-ops.h` / `flash-attn-ops.c`：在 HVX 与 HMX FlashAttention 路径接入索引偏置。
  - `ggml/src/ggml-hexagon/htp/hvx-mm-kernels-smallk.h`（新增）+ `matmul-ops.h` / `matmul-ops.c`：支持 Inkling-2-Mini 的 rank-64 循环控制门控矩阵（`4608×64`、`64×2304`）small-K kernel。
  - `ggml/src/ggml-hexagon/htp/cpy-ops.h` / `cpy-ops.c`、`ssm-conv.h` / `ssm-conv.c`：补充 Inkling-2-Mini 所需的 `CPY` 与短卷积支持（保留 MobiInfer 原有 tree-verify 与 direct-slot 路径）。
- **新增宿主机测试**：
  - `ggml/src/ggml-hexagon/tests/test-inkling2-htp.cpp`（867 行）+ `run-inkling2-htp-test.sh`。
- **已验证测试结果（Linux x86_64 宿主机）**：
  - `run-wire-contract-test.sh`：**PASS**（C11/C++17 Debug/Release 全 4 轮，wire ABI v8 1066 项检查通过）
  - `run-inkling2-htp-test.sh`：**PASS（954 checks passed）**
  - `run-moe-router-fusion-test.sh`：**PASS**
  - `run-repack-unaligned-k-test.sh`：**PASS（82 passed, 0 failed）**
  - `run-k8-swiglu-mmid-fusion-test.sh`：**PASS（144 passed, 0 failed）**
  - `run-qsa-longctx-fusion-test.sh`：**PASS（0 failures）**
  - *(注：仓库原有的 `run-swiglu-mmid-fusion-test.sh` 缺少链接 `htp-kparams.cpp` 导致既有符号 `htp_kparams_solve_get_rows_head_split_f16` 未定义，与本次改动无关。)*

### 3. `Inkling-2` / `Inkling-2-Mini` 模型构图、DSpark/DFlash2 投机解码、外部 MoE 注册（代码已基本写完，待修编译错误并跑测）
参考上游 `ggml-org/llama.cpp` PR `#32217`、`#32694`、`#32218`、`#33073`、`#33178`：
- **架构与元数据**：`src/llama-arch.{h,cpp}`、`src/llama-hparams.{h,cpp}`、`src/llama-model.{h,cpp}`、`src/llama-model-saver.cpp`、`src/llama-kv-cache.{h,cpp}`、`src/llama-quant.cpp`、`src/llama-vocab.cpp`、`gguf-py/gguf/{constants.py,gguf_writer.py,tensor_mapping.py}`。
- **图构建与循环模型**：`src/llama-graph.{h,cpp}`、`src/models/models.h`、`src/models/inkling2.cpp`（538 行，新增）、`src/models/inkling2-loop.cpp`（123 行，新增）。
- **DSpark / DFlash2 集成**：`src/llama-context.{h,cpp}`、`src/llama-ext.h`、`src/models/dflash.cpp`、`common/speculative.cpp`。
- **MobiInfer 外部 MoE 注册**：
  - `src/llama-moe-model-spec.h`：新增 `inkling2_moe_registration()`（开启 `external_experts`、`dynamic_window`、`phase_reuse`、`shared_pf_dec_pool`、`chunk_paging`、`prefill_acceleration`、`MOE_MODEL_LAYOUT_BIT_FUSED | SPLIT`，`has_shared = false`）。
  - `src/models/moe-registry.inc`：注册 `LLM_ARCH_INKLING2` 与 `LLM_ARCH_INKLING2_LOOP`。
  - `src/llama-moe-slot.cpp`：在 `layer_dsp_stage2_eligible()` 暂时为 `LLM_ARCH_INKLING2_LOOP` 加了保守保护（避免 24 物理层 → 48 逻辑层在未验证前触发 stage-2 DSP 槽映射竞态）。
- **测试文件**：
  - 已更新 `tests/test-llama-archs.cpp`、`tests/test-moe-model-spec.cpp`。
  - 已新增 `tests/test-inkling2-loop-moe.cpp`（631 行）：构造最小合成 `inkling2_loop` GGUF（6 物理层：2 prelude + 2 core×3 + 2 coda = 10 逻辑层，`IQ4_NL` + `Q4_0` 融合专家，索引偏置，短卷积，loop 控制器），验证 FA ON/OFF 前向、自回归解码、DSpark target `layer_inp` 提取以及外部 MoE 槽池等价性。

---

## 二、剩余未完成事项（下一步 Agent 直接按序执行）

### Step 1：修复宿主编译错误并注册新测试（预计 15–30 分钟）
目前在 Linux 宿主机编译 `llama` 时，已在第一个报错处定位到明确问题：
1. **立即修复 `src/llama-context.h:796` 可见性错误**：
   ```text
   src/llama-context.cpp:8299:26: error: ‘llama_dspark_rnn_state llama_context::dspark_rnn_state’ is private within this context
   src/llama-context.cpp:8317:26: error: ‘llama_dspark_rnn_state llama_context::dspark_rnn_state’ is private within this context
   ```
   将 `dspark_rnn_state` 移到 `public` 区段或通过成员方法 / `friend` 访问。
2. **把 `tests/test-inkling2-loop-moe.cpp` 加入 `tests/CMakeLists.txt`**（目前该文件已写好但尚未在 `tests/CMakeLists.txt` 注册目标）。
3. **完成全量宿主机编译与剩余潜在报错修复**：
   ```bash
   cmake -S . -B build-host -G Ninja \
     -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
     -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_HEXAGON=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF
   cmake --build build-host --target llama llama-cli test-llama-archs test-moe-model-spec test-inkling2-loop-moe test-moe-decode-split test-moe-compute -j$(nproc)
   ```
4. **运行所有相关宿主机测试并确保 100% PASS**：
   ```bash
   ./build-host/bin/test-llama-archs
   ./build-host/bin/test-moe-model-spec
   ./build-host/bin/test-inkling2-loop-moe
   ./build-host/bin/test-moe-decode-split
   ./build-host/bin/test-moe-compute
   ctest --test-dir build-host -R "moe|arch|inkling" --output-on-failure
   ```

### Step 2：核查 Hexagon 后端收尾细节（务必检查！）
1. **核查 `ggml/src/ggml-hexagon/ggml-hexagon.cpp` 对 `FLASH_ATTN_EXT` 额外输入 `src[6]`/`src[7]` 的打包与传入**：
   - 确认 `ggml-hexagon.cpp` 在构图遍历 `op->src[0..GGML_MAX_SRC-1]` 时，确实把 `src[6]`（bias table）与 `src[7]`（bias_idxs）正确塞进 `htp_opnode.inputs` 与 FastRPC `dspqueue` buffer 描述符（重点检查 `HTP_MAX_INPUTS` 上限及空 `src[4]`/`src[5]` 占位索引约定是否与 DSP 侧 `flash-attn-ops.c` 完全一致！）。
2. **对照上游 PR `#34144` 复核未改动文件**：
   - 核查上游 PR `#34144` 里对 `ggml/src/ggml-hexagon/htp/unary-ops.c`、`matmul-hmx-f16.c`、`matmul-hvx.c`、`htp-lower.cpp` 的改动是否需要在 MobiInfer 中补齐（例如 Inkling-2-Mini 的 soft-capped SwiGLU / L2 norm / clamp / small-K HMX 或 HVX 分发）。
3. **使用 Qualcomm Hexagon SDK + Android NDK 实编 DSP skels 与 Android 库**：
   - 当前开发机无 Hexagon SDK，未经过 `hexagon-clang` 编译 `libggml-htp-v73/75/79/81/85.so`；
   - 请在装有 Hexagon SDK（或 `ggml-org/llama.cpp` 的 `snapdragon-toolchain` Docker 镜像）的环境下编译 Android ARM64 + Hexagon DSP skels，修掉任何 DSP 侧 C 编译警告/错误，并补跑 `ggml/src/ggml-hexagon/tests/run-*-sim-test.sh` 仿真测试。

### Step 3：离线 HTP-Tiled 专家打包与 4 KB `O_DIRECT` 对齐（关键工程坑！）
- `Inkling-2-Mini` 单专家精确尺寸（`IQ4_NL` / `Q4_0`，576 B/tile，0% 膨胀）：
  - `ffn_gate_up_exps`（`2304 × 2304`）：`2,985,984 B`（刚好 `729 × 4096 B`，4 KB 对齐）
  - **`ffn_down_exps`（`1152 × 2304`）**：**`1,492,992 B`（`364.5 × 4096 B`，差 2048 B 才 4 KB 对齐！）**
- 在为 `Inkling-2-Mini` 生成 MobiInfer 外部 `hexagon-tiled-v1` 专家包时，**务必检查/确保 `O_DIRECT` 切片偏移按 4096 B 对齐**（给每个 `down` 专家或单专家总块补齐 2 KB padding，全模型仅增 ~6 MB），否则 Android `O_DIRECT` `pread` 会报 `EINVAL`。

### Step 4：真机 12 GB 骁龙设备联调与性能压榨
1. **模型推荐**：优先用 [`bartowski/Inkling-2-Mini-GGUF`](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) 的 **`IQ4_NL`（16.1 GB）** 或 **`Q4_0`（15.1 GB）**（`MobiInfer v0.5.12` 中 `IQ4_NL` 已追平 `Q4_0` 速度），搭配官方 **`DSpark`** 3 层草稿模型（`Q4_0` / `Q8_0`，约 0.4–0.65 GB）与 `Q8_0` KV Cache。
2. **验证 24 物理层 → 48 逻辑层共享外部 Slab 池**：
   - 确认 `core_start..core_end`（物理层 6–17）在 3 轮 loop 中复用同一物理层槽池，不出现重复分配内存或越界；
   - 跑稳后再评估放开 `llama-moe-slot.cpp` 中的 `layer_dsp_stage2_eligible()`，以及开启 `decode_split`（`Hit-DSP || Miss-UFS` 层内并行重叠）与 `DSpark` HMX Verify（注意控制 Verify 窗口大小防止专家爆炸）。

---

## 三、关键参考链接（上游 `ggml-org/llama.cpp` PR）
- `#32217`：`feat: add Inkling 2 support (text + vision)`
- `#32694`：`Inkling 2 Mini`（`inkling2_loop`）
- `#32218`：`feat: Inkling 2 DSpark support`
- `#33073`：`DFlash2: support Inkling-2-Mini DFlash2`
- `#32740` / `#33063` / `#33178`：`ggml` FlashAttention indexed relative-position bias API
- `#34144`：`hexagon: collection of updates and optimizations for Inkling 2 Mini`
