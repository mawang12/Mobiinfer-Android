# Inkling Lab 0.8

这是一个独立的 Android 测试程序。使用内置的合成 GGUF，可以在同一部手机上对照 CPU、HTP0、内外置专家和 Flash Attention。应用包名为 `org.mobiinfer.inklab`，要求 Android 14 及以上，架构为 arm64-v8a。HTP0 需要系统允许访问 `libcdsprpc.so` 和未签名的 CDSP 会话。应用未申请网络权限。

- [接手指南与当前阻塞点](../../HANDOFF_INKLING_LAB.md)
- [现有 v0.8 测试包](https://github.com/mawang12/Mobiinfer-Android/releases/tag/inkling-lab-v0.8)
- [下载 v0.8 的 APK 和校验值](https://github.com/mawang12/Mobiinfer-Android/archive/refs/tags/inkling-lab-v0.8-download.zip)

## 用手机复现

解压安装后，点 **偏置检查 · 一键运行**。保持前台，等到 H 组和诊断结束提示出现后，点 **复制日志**。无需选择外部模型。分享日志前请去除安装路径、私人文件名等信息。

| 入口 | 怎么看 |
| --- | --- |
| 偏置检查 | A 组是无回调基线。B 组检查采集对预填的影响。C 组比较 CPU 原图、测试后端和 CPU 以测试后端实际输入重算的结果。D 组只在独立复跑替换首微批的异常输出。 |
| 偏置检查 E 至 H | E 组直接提交三个偏置算子，禁止调度回退。F 组分别只读和有条件修正，观察完整 logits。G 组用微批 1。H 组两端都关闭 FA。 |
| 48 层修复验证 | 比较 HTP0 内外置专家、清空状态后重放、微批切换、分段同步、逐层路由、固定路由及直接专家重映射。跨后端告警单列。 |
| NPU 自检和 CPU 自检 | 直接测试带索引偏置的 FA。CPU 另测长序列累加与小模型内外置专家。 |
| 混合自检和外置专家对照 | 6 个物理层展开为 10 层。允许 CPU 回退。输出缓冲所在设备仅说明张量放在哪里，DSP 执行证据需看计时记录。 |
| 专家矩阵与注意力边界 | 独立运行原始宽度的专家矩阵和不同可见长度的注意力，检查 1024 位置边界。 |

日志中步 0 为预填结束。后续 token 固定，便于逐步比较相同输入。相对 L2 的分母来自相应的 CPU 参照。差值仅统计成对有限的元素，异常值另列，-1 表示事件未发生或无法比较。FA 的因果遮罩允许负无穷，KV 仅比较已写入部分。重放的严格门槛为 0.0001，跨后端 logits 最大差达到 0.005 或首选 token 不同会告警。回调、DSP 计时及 CPU 重算影响耗时。

可用文件选择器加载可信的小型 GGUF。外置专家测试需配套的常驻 GGUF、分片与清单。大型模型切勿按合成测试的耗时或内存直接估算。

## 从源码运行宿主机检查

以下命令从仓库根目录执行，依赖 Linux、CMake、Ninja、C++17、zlib 开发包、Python 3、NumPy 和本仓库 gguf-py 的依赖。建议在虚拟环境中安装。已构建相同配置的共享库时可直接运行脚本。

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_HEXAGON=OFF \
  -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-host --parallel 2 --target llama test-inkling2-loop-moe
bash examples/inkling-lab/host.sh
bash examples/inkling-lab/check-fixture.sh
bash examples/inkling-lab/prepare48.sh
bash examples/inkling-lab/test-edge.sh
```

生成物留在本目录的 `out/`，包含两套测试模型、24 个大模型合成分片及中间文件。首次运行请使用空的输出目录。切换模型生成器或库版本时可先将旧目录改名保留。保管好已有的测试签名。脚本使用本仓库的 `build-host/bin`，若将示例单独拷出，可设置环境变量 `ROOT` 指向仓库绝对路径。

- `host.sh` 包含故意在 CPU 上运行的反向验证。最后提示 DSP 计时不足是预期行为，脚本会检查返回状态。
- `check-fixture.sh` 验证小模型剥离、校验和及专家矩阵解包。大模型的 `prepare48.sh` 生成后续测试所需的 `out/pack-stage`。
- `test-edge.sh` 在宿主机注入 NaN、正负无穷以及有限偏差，验证首个异常定位、传播、只读和修正，再执行 CPU 自对照。注入仅用于宿主机单测。
- `test48.sh` 对照合成分片和路由。`test-shapes.sh` 检查矩阵与注意力边界。`test-controls.sh` 和 `test-sensitivity.sh` 分别检查微批、FA 开关以及输入归一化权重舍入的影响。
- 已安装 Hexagon SDK 后，`test-bias-v79.sh` 和 `test-edge-v79.sh` 用第 2 层实际合成输入测试偏置链和注意力。`test-v79.sh` 检查路由与专家矩阵。这些模拟器测试使用顺序工作队列和模拟 DMA。请留意 `TMPDIR` 的可用空间。

## Android 构建入口

仅在需要自建 APK 时执行。已用工具链为 JDK 21、Android SDK Platform 35、Build Tools 35、NDK r27、Hexagon SDK 6.7.0.0 和 Hexagon Tools 21.0.04。配置 `NDK` 或 `ANDROID_NDK_ROOT`、`HEXAGON_SDK_ROOT`，必要时覆盖 `HEXAGON_TOOLS_ROOT`。默认生成 v73、v75、v79、v81、v85 五个 DSP 库。

`SDK` 指向一个工具目录，其中应能直接访问 `android.jar`、`aapt2`、`zipalign`、`d8.jar`、`apksigner.jar` 和它们依赖的动态库。可从 Android SDK 的 `platforms/android-35`、`build-tools/35.x` 和该版本的 `lib` 目录建立符号链接。系统还需 `zip`、`readelf` 和 `keytool`。

```bash
bash examples/inkling-lab/build-android.sh
bash examples/inkling-lab/package.sh
(cd examples/inkling-lab && python3 verify.py)
```

`package.sh` 使用 `out/test.p12`，缺少时生成本地测试密钥。脚本中的默认密码仅适用于临时测试。请勿用生产密钥或提交密钥。新签名不能覆盖已安装的官方仓库测试包。安装自建版本前先备份应用专属文件。当前界面的版本和基线文字固定为 0.8 与 42146f40 加本地修复，派生测试版本应同步更新标识。
