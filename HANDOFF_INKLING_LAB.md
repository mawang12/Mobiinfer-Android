# Inkling2 Loop 接手指南 · Inkling Lab 0.8

**当前优先级是复现并修复 HTP0 的 F32 逐行广播减法损坏。** 第一处异常在第 2 层的 `SUB`，随后同一坏值作为 `FLASH_ATTN_EXT.src[6]` 被消费。0.8 已提供隔离测试和独立复跑，正式推理路径仍有问题。先检查这个算子，再评估残余精度和外置专家性能。

## 接手入口

- [代码分支 feat/inkling2-loop-npu](https://github.com/mawang12/Mobiinfer-Android/tree/feat/inkling2-loop-npu) 已包含引擎、测试和 [Inkling Lab 源码及构建说明](examples/inkling-lab/README.md)。请从分支取代码。此前预发布页的 Source code 标签指向旧基线 `42146f40`。
- [0.8 已签名 APK 下载包](https://github.com/mawang12/Mobiinfer-Android/archive/refs/tags/inkling-lab-v0.8-download.zip) 和 [发布页](https://github.com/mawang12/Mobiinfer-Android/releases/tag/inkling-lab-v0.8)。现有包可直接复现。APK SHA-256 为 `58e5fe382b3fd5d8f68f902c1a23834bf7ecf694d72ec8c0dc1cd4efa3d3a287`。
- [交接资料 ZIP](https://github.com/mawang12/Mobiinfer-Android/archive/refs/tags/inkling-lab-v0.8-handoff-data.zip) 含历版源码、检查记录、去除安装路径的真机对照数据、原始合成参照与校验值。优先看包内的 `device/v0.8.md` 和 `device/bias-direct.csv`。资料与分支中的正常构建文件分开保存。
- [最初的模型移植说明](HANDOFF_INKLING2_LOOP.md) 保留架构背景和权重格式。里面的待编译、待测试清单是早期状态。请勿在当前分支重复应用归档补丁。

| 可独立核对的提交 | 内容 |
| --- | --- |
| [7e87d344](https://github.com/mawang12/Mobiinfer-Android/commit/7e87d3445d2e11fa50d190fa29e442f1da684af5) | 相对 `42146f40` 的 28 文件引擎和测试补丁，与 0.8 随附的完整补丁一致。 |
| [3265cffb](https://github.com/mawang12/Mobiinfer-Android/commit/3265cffb9896c472d92c742d6c6c352c4ae84d92) | 独立的 `tools/moe/solve_k.py` 修复，恢复规划器测试接口，区分同步未命中和物理读取。APK 不依赖它。 |
| [6ef1407d](https://github.com/mawang12/Mobiinfer-Android/commit/6ef1407d8fc5733c59bce5d1ecc6390f53b5f777) | 0.8 的应用、夹具生成器和测试。Java、C/C++、资源与清单保留原版，脚本改为在本仓库解析路径。 |

## 最短复现

1. 使用已有 APK，点 **偏置检查 · 一键运行**，等待 A 至 H 组结束。无需选文件或开启外置专家。已出现问题的环境是 SM8750、Android 17、Hexagon v79、6 HVX、1 HMX、8 MiB VTCM、wire ABI 8。使用内置专家即可复现。
2. [合成模型](examples/inkling-lab/src/fixture48.cpp) 宽度 64，24 个物理层，中间 12 层循环三次，共 48 次访问。128 选 8，SWA 17 桶、全注意力 33 桶，4 个查询头，2 个 KV 头。[输入](examples/inkling-lab/src/loop48.h) 为 `0 5 11 23 37 42 51 9` 加 32 个固定 token `(13+29*i)%64`。步 0 是预填结束，33 步共 2112 个 logits。该夹具不能代表完整 26.4B 权重。
3. C 组跟踪第一个微批的两个 token。定位使用算子、形状及依赖关系，序号会随建图改变。第 2 层编号为 1，即第一个全注意力层。查看 [模型构图](src/models/inkling2.cpp#L407-L430) 和 [逐算子采集](examples/inkling-lab/src/edge.h)。
4. E 组用同一份 CPU 权重、Rcur 和 sink 投影，直接向 HTP0 提交 `PAD → MUL_MAT → SUB`，无调度器回退。分别执行整图和逐步提交。看 [directBias](examples/inkling-lab/src/bias.h)。F 组 [BiasAudit](examples/inkling-lab/src/bias.h) 用相同回调位置做只读与独立修正两次运行。回调会改变调度，A 组无回调结果应始终保留。

## 已确认的故障边界

```text
#56 Rcur-1                        F32 [4,4,2]
#57 sink 投影 → reshape           F32 [1,4,2]
#58 PAD                           F32 [4,33]
#59 MUL_MAT(PAD,Rcur)             F32 [33,4,2]
#60 SUB(#59,reshape(#57))         F32 [33,4,2]    ← 首次异常
#69 FLASH_ATTN_EXT                src[6] = #60, src[7] = I32 桶索引
#78 ffn_inp-1                     进入 MoE 前
```

- `#60` 的两个输入都有限。输出扁平索引 62 即零基坐标 `(29,1,0,0)` 出现 `0xffffffff`，CPU 用同一输入重算为 `-7.146597e-05`。另有极大有限值，单独检查 NaN 会漏报。FA 的 `src[6]` 在同一位置读到相同位模式。遮罩和 `src[7]` 与 CPU 逐字节相同。遮罩本身允许负无穷。
- D 组只替换该次 `SUB`，第 2 层 MoE 前相对 L2 从 `0.587921` 降到 `0.000565409`。E 组在 32、33、34 桶稳定复现，17、31、65、1025 桶通过。两种微批和两种提交方式结果一致。这个离散集合不足以推断所有 32 到 64 桶都有问题。
- F 组 33 桶 `SUB` 的 864 次调用全部超限，17 桶无超限，PAD 和矩阵乘法均未触发修正。独立修正后 CPU 与 HTP0 的首选 token 从 6/33 恢复到 33/33，但 logits 最大绝对差仍为 `0.017856508`，超过 0.005。临时修正仅在诊断回调中生效。
- G 组微批 1 仍异常。H 组关闭 FA 后差异更大。修复广播减法后应重新运行 H 组，再判断非 FA 路径是否另有独立问题。尚未查明 DSP 内部的错误机制。

## 下一位 Agent 的工作顺序建议

1. 先从 E 组提取单独的 `ggml_sub`。用完全已知的 F32 数组构造 `[B,4,M,1] - [1,4,M,1]`，连续布局，`M=1,2`。为每个头和 token 设置不同标量，记录源和目标的 `ne/nb/type/flags`、首个错误位模式、被破坏的范围。切换全零和非零哨兵，区分漏写与错误写入。再对照标量扩展成同形张量、原地与独立输出、单线程与多线程。补测 35、47、63、64 桶和真实模型所需宽度。
2. 从 [htp_kparams_solve_binary](ggml/src/ggml-hexagon/htp-kparams.cpp#L1664) 确认实际选择的 kernel、`n_hvx`、行对齐、`rows_per_buffer`、分割标志与 VTCM 大小。检查 [主机描述符](ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2263)、[DSP 分派](ggml/src/ggml-hexagon/htp/main.c#L1695)、[binary_thread_scalar](ggml/src/ggml-hexagon/htp/binary-ops.c#L265)、[VTCM 布局](ggml/src/ggml-hexagon/htp/binary-ops.h#L220) 及 [HVX 标量循环](ggml/src/ggml-hexagon/htp/hvx-arith.h#L201)。重点比较 31、32、33 桶的 124、128、132 字节有效行宽与各自的对齐步长。32 桶也失败，不能只检查尾部掩码。
3. [v79 模拟器夹具](examples/inkling-lab/src/bias-sim.c) 手动构造 kernel 参数、映射 4 MiB VTCM、顺序执行工作队列并模拟 DMA。真实设备 VTCM 为 8 MiB。应记录手机的实际参数并回灌，分别检查 DMA 输入、HVX 输出及最终写回。现有模拟器通过仍无法排除真实调度、传输和缓存问题。
4. 修复后先验证纯 HTP 的 28 个 E 组对照都没有非有限值，逐项最大差小于 0.0005。F 组两次应覆盖每种表宽各 864 条链，异常、超限、替换均为零。再核对 A、G、H 组，保留原始告警阈值，单独记录残余误差。最后重跑 **48 层修复验证**、内外置重放与小模型 DSP 计时。不要把 CPU 写回或关闭 FA 当成正式修复。

## 已完成的工程与回归入口

- CPU 在带偏置的 F16 V 单块 FA 路径中改用 F32 累加。Hexagon 的 [pack_desc](ggml/src/ggml-hexagon/htp-opnode.h#L133) 由 [sync_op_desc](ggml/src/ggml-hexagon/ggml-hexagon.cpp#L2480) 共用，空输入槽保留空标记，槽 6/7 成对传递。ABI 仍为 8。
- [共享输入同步](src/llama-context.cpp) 针对异步设备可直接访问宿主输入的 Inkling 上下文，在重用 KV 索引和遮罩前完成上一张图。保留该修复，避免混入旧的内置专家重放不稳定问题。另包含 SiTU 连续化、DSpark 编译和状态访问、模型序列化与专家读取对齐等修复。
- 宿主机、SDK 模拟器、真机分别验证。完整 CTest 涉及模型文件和下载依赖，先按 [示例说明](examples/inkling-lab/README.md) 准备 `build-host`，执行下面的快速检查。按需补跑全量和 v79 模拟器。

```bash
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
cmake --build build-host --parallel 2 --target test-inkling2-loop-moe test-sched-graph-cache test-moe-merge-read-hardening test-arg-parser
ctest --test-dir build-host --output-on-failure -R '^(test-inkling2-loop-moe|test-sched-graph-cache|test-moe-merge-read-hardening|test-arg-parser)$'
bash ggml/src/ggml-hexagon/tests/run-inkling2-htp-test.sh
python3 tools/moe/test_solve_k.py
bash examples/inkling-lab/host.sh
bash examples/inkling-lab/check-fixture.sh
bash examples/inkling-lab/prepare48.sh
bash examples/inkling-lab/test-edge.sh
```

全量测试需准备 Git LFS 词表、模型夹具和子模块。此前使用 `LLAMACPP_TEST_MODELFILE` 指向本地 `Qwen3-0.6B-Q4_0.gguf`。另有 stories15M 下载测试，需可用网络或预置其文件。SDK 相关测试使用 Hexagon SDK 6.7.0.0、Tools 21.0.04。模拟器命令需要设置 `HEXAGON_SDK_ROOT`。

```bash
git submodule update --init --checkout -- third_party/stable-diffusion.cpp
git -C third_party/stable-diffusion.cpp submodule update --init --checkout -- ggml
cmake --build build-host --parallel 2 --target tests/all llama-cli llama-completion
ctest --test-dir build-host -j1 --output-on-failure
bash examples/inkling-lab/test-bias-v79.sh
bash examples/inkling-lab/test-edge-v79.sh
FA_SIM_MODE=indexed bash ggml/src/ggml-hexagon/tests/run-fa-longctx-sim-test.sh v73 v75 v79 v81 v85
```

**复现注意**　0.8 的原始小模型参照位于交接资料中 `sources/Inkling-Lab-v0.8-source.zip` 内的 `out/assets/fixture/reference.f32`。若要逐字节复现参照，请先使用归档的 `out/assets/fixture/`。从当前代码新生成时，宿主机浮点结果和打包路径、生成时间可能变化。48 层测试使用同一轮生成的 CPU 输出，不依赖这 448 个值。
