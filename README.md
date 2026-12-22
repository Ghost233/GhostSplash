# GhostSplash

GhostSplash 是基于 [incoai/splash](https://github.com/incoai/splash) 的个人魔改版，
主要用于在 Apple silicon Mac 上运行本地 GGUF 模型，适配第三方模型的量化权重、
聊天模板和 draft，并保存本机性能测试记录。

## 分支说明

| 分支 | 用途 | 状态 |
| --- | --- | --- |
| `ghost` | 魔改主分支，继承原 `codex/splash-local-compat` 的完整提交历史 | 日常使用与兼容性维护 |
| `main` | 保留上游基线 | Splash 1.4.0，`1482f6bb` |
| [`codex/qwen38-flash-next-support`](https://github.com/Ghost233/GhostSplash/tree/codex/qwen38-flash-next-support) | 早期 Flash Next、MTP 和 SSD 实验记录 | 历史实验；当前 Flash Next 使用上游实现 |
| [`codex/whittle27-support`](https://github.com/Ghost233/GhostSplash/tree/codex/whittle27-support) | Whittle 27B、Q5_0 适配及 64K 测速记录 | **未完成，实验分支** |

两个实验分支按原提交复制，尚未合入 `ghost`，也不包含 `ghost` 后续新增的全部改动。
它们保留已有实现与测试记录，分支存在不代表功能已完成验收。

## 我们魔改了什么

上游已覆盖的功能统一使用上游代码和测试。后续同步时移除对应的本地改动。
上游已提供完整 GGUF embedding、混合类型 GDN alpha/beta、量化 GGUF 中的
BF16/F16 张量、融合 MoE gate/up 专家和 Q5_0/Q5_1 支持，具体范围见
[开发文档](docs/models.md#gguf-targets)。本分支仅保留仍有必要的独有功能与测试。
1.4.0 的 Flash Next、YaRN、SSD 专家流式加载和稀疏 KV 溢出也采用上游实现。
本地继续保留 4B、Kev、D3 和 ModernBERT 支持、可选 KV 格式、ANE 恢复及独立功能开关。

### 本地模型启动器

本地启动脚本复用 LM Studio 模型目录，并为不同模型保留独立配置。
目前保留 7 个模型的 9 个 `.sh` 启动脚本：

| 模型 | 启动脚本 |
| --- | --- |
| Swift 1.5 Qwen3.8 27B IQ3_S | [swift1527bsplash.sh](swift1527bsplash.sh) / [swift1527biq3ssplash.sh](swift1527biq3ssplash.sh) |
| Tiel MiniPlus | [tielminiplus35ba3bsplash.sh](tielminiplus35ba3bsplash.sh) |
| Qwen3.5 4B | [qwen3.54bsplash.sh](qwen3.54bsplash.sh) / [qwen3.54bdflashsplash.sh](qwen3.54bdflashsplash.sh) |
| Qwen3.8 27B MLX 4-bit | [qwen3827bmlx4bitsplash.sh](qwen3827bmlx4bitsplash.sh) |
| D3 lite | [d3litesplash.sh](d3litesplash.sh) |
| D3 mini | [d3minisplash.sh](d3minisplash.sh) |
| Swift 1.5 Flash Next Q2_0 | [swift15flashnextsplash.sh](swift15flashnextsplash.sh) |

Swift 1.5 Flash Next 入口默认使用 Q4H 稀疏 KV、262144 上下文和 30 GiB 内存预算。
可通过 `--kv-format int8` 或 `--kv-format bf16` 切换 KV 格式。
Q4H 使用 H256 Q/K、H64 V 及 FP32 scale，覆盖内存、块缓存和 SSD 暂存路径。
布局与验证范围见 [Flash Next Q4H 说明](docs/flash-next-q4h-2026-10-21.md)。
专家和 PLE 缓存默认由内存规划器决定。可用 `--expert-memory off` 将专家权重全量驻留，
或用 `--ple-memory 128M` 将 PLE 表留在 SSD 并限制行缓存。
`--ple-memory off` 会加载整张 PLE 表。草稿使用本机 Q8_0 GGUF 转换出的 BF16 文件。
首次准备转换产物使用：

```sh
.venv/bin/python -m dev.tools.dequantize_dflash2_gguf \
  /Users/ghost233/.lmstudio/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf \
  install/models-local/drafts/flash-next-dflash2-q8_0/bf16 \
  --target /Users/ghost233/.lmstudio/models/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
sh swift15flashnextsplash.sh
```

两个 Qwen3.5 4B 入口默认开启 `--experimental-quantized-ffn on`，
保留量化 FFN 权重，不建立整层常驻 FP16 FFN 缓存。
可传 `--experimental-quantized-ffn off` 关闭；使用旧 `--baseline` 构建时也必须关闭。
其余入口显式设置为 `off`：该实验仅支持普通 Qwen3.5 4B 生成，
27B 和 Tiel 原本就不建立这份 4B FFN 缓存。

Swift 27B 的单请求 Dense 入口为 [swift27bdense.command](swift27bdense.command)。
默认 Q4H KV、并发 1，复用上述 IQ3_S-mtp 文件和本机已缓存的配套 DFlash2。
文件实际采用混合权重量化，启动器保持各张量的原始格式；GGUF 的 MTP 层未参与运行。
Lookup 和 compact 各有独立开关，fast top-k 默认关闭：

```sh
sh swift27bdense.command
sh swift27bdense.command --kv-format int8 --prompt-lookup off --compact-draft-head off
```

`--kv-format` 只切换 KV 缓存，支持 BF16、INT8、Q4_0、Q4_0 unrotated 和 Q4H。
Compact 需要匹配模型的排名文件；未准备时会回退完整输出头。
普通服务使用当前引擎的 prefill 和 ANE 规划。
本轮测试的固定尾段 splits=16、ANE share=0.5 和阈值 512 行由测试入口设置。
五种 KV、32K 输入和 16K 实际输出的测试方式见 [Swift KV 测试说明](dev/benchmarks/docs/swift27b-kv.md)。

旧 Splash 模型包已不受新版运行时支持，对应的两个 Qwen 启动器已删除。
Bonsai、Swift Bonsai、Ornith、Qwen Distill 和普通 Tiel 的本地模型目录已删除，
对应启动器也已移除。历史测速记录保留。

本地启动器默认使用当前 checkout 的 `build/splash`；支持 `--binary` 的入口仍可显式指定构建。
切回 `ghost` 后的产物迁移、验证与 worktree 保全说明见
[整合记录](docs/ghost-worktree-integration-2026-10-15.md)。

脚本中的模型路径、监听地址、端口和内存配置来自个人环境，使用前需要按本机修改。
启动器监听 `0.0.0.0`（所有 IPv4 网卡），本机使用 `http://127.0.0.1:端口`，
局域网或虚拟机使用这台 Mac 当前可达的 IP；不再依赖固定的虚拟网桥地址。
所有自建启动器默认传入 `--no-webui`，关闭内置聊天页面，只提供 API，
本机 API 地址为 `http://127.0.0.1:端口/v1`。
模型权重、Python 虚拟环境、生成的模型安装目录和编译产物不随 Git 分支迁移。
Coder390、Julia、Laya、Kev 和两个 MiniPlus V3 模型的本地权重已删除，
对应启动器已移除。历史记录和 draft 转换工具保留：

```bash
.venv/bin/python dev/tools/dequantize_coder390_dflash2.py /path/to/fp8-source \
  install/models-local/drafts/coder390-dflash2-fp8/bf16
```

启动器回归测试使用 `.venv/bin/python -m unittest dev.tests.install.test_local_launchers`，
覆盖 GGUF 首次安装、已有安装复用、错误模型记录拒绝、模板适配和服务参数。

### D3 决策模型

新增 [d3litesplash.sh](d3litesplash.sh) 和 [d3minisplash.sh](d3minisplash.sh)，
加载本地 D3 lite BF16 和 D3 mini Q4_K_M。默认上下文容量 262144、Q4H KV，
通过 `/v1/systemone` 返回决策概率。此路径支持 D3 lite 的完整 BF16 GGUF，
使用非因果 attention 和因果 GDN，不启用 drafter 或生成专用功能。
默认端口分别为 8016 和 8017，监听 `127.0.0.1`。
实现边界、验证及性能记录见 [D3 接入说明](docs/d3-integration-2026-10-19.md)。

### 模板与 draft 适配

- **Tiel MiniPlus**：通过 `--chat-template FILE` 在内存覆盖模板，将原模板的 JSON 工具调用
  适配为 Splash 使用的 `<function=…>` / `<parameter=…>` 格式，并支持后续 system 消息。
  原始模板及适配边界见 [模板存档](docs/templates/README.md)；已有离线验证，
  真实模型的生成质量仍需单独验证。
- **Coder390**：增加作者发布的逐张量 FP8 E4M3 DFlash2 draft 到 BF16 的
  [转换工具](dev/tools/dequantize_coder390_dflash2.py)及对应测试。
  历史测试使用转换后的 draft；使用官方 DFlash2 的测速结果与作者 draft 的结果
  在记录中分别注明。

### MoE 内存管理

`ghost` 使用 Splash 1.6 的内存规划和压力回收。自动专家缓存可随系统余量缩容和恢复，
手动专家与 PLE 缓存分别使用 `--expert-memory SIZE` 和 `--ple-memory SIZE`。
迁移说明和原实验记录见 [MoE 内存管理](docs/moe-memory-control.md)。

### 性能记录

保存 [本地模型测速与诊断记录](docs/local-model-speed-notes-2026-10-08.md)、
[模型对比](docs/model-benchmark-comparison-2026-10-03.md)和
[Splash / Lily 对比](docs/splash-lily-comparison-2026-10-07.md)。
这些记录对应当时的硬件、权重、量化格式、配置与构建版本；不作为所有模型的速度承诺。

## 未完成的实验

- **Flash Next 历史分支**：早期分片加载、原生 BF16 MTP 和 teacher-only KV/index 实验
  继续保留在原分支。当前 `ghost` 使用上游的 Flash Next 和 1.6 流式内存实现，
  不合入旧分支中未验收的实验。原始测试记录见该分支的
  [优化及验证记录](https://github.com/Ghost233/GhostSplash/blob/codex/qwen38-flash-next-support/docs/flash-next-optimization-2026-10-09.md)。
- **Whittle 27B**：保存文本模型支持、Q5_0 权重适配、启动器与 64K 测速归档。
  已有测试和测速记录，整体仍按未完成分支保留，未合入魔改主分支；实现说明见该分支的
  [开发文档](https://github.com/Ghost233/GhostSplash/blob/codex/whittle27-support/DEVELOPMENT.md)。

## 从源码使用魔改版

在支持的 Apple silicon Mac 上准备 Xcode / Metal 工具链与 Python 3.12–3.14：

```bash
git switch ghost
sh build-local.sh
# 按本机修改模型路径和监听配置，并准备对应模型与 draft 后启动：
sh tielminiplus35ba3bsplash.sh
```

`build-local.sh` 是标准本地构建入口。脚本定位到自身所在的仓库，
准备 Python 环境，以 4 个并行任务编译，并核对构建身份。
草稿块固定为 8，环境和产物统一保存在当前仓库：

| 内容 | 固定路径 |
| --- | --- |
| Python 环境 | `.venv/bin/python` |
| 原生引擎 | `build/splash` |
| Metal 算子库 | `build/splash.metallib` |
| 构建身份 | `build/engine/build-identity.json` |

更新源码后，重跑同一个命令即可。模型安装和服务启动使用各自的启动器。
GhostModelDeck 的 `Splash (source checkout)` 应登记当前仓库根目录，
本机路径为 `/Users/ghost233/Ghost233Code/GhostSplash`。
引用已删除 worktree 或指向旧 worktree 的 `.tooling` 条目，需要更新为这个目录。

运行检查使用 `make check test-sanitizers`，详细构建和模型准备方式见
[开发文档索引](docs/README.md)。下方保留上游使用说明；其中 Homebrew 安装命令
安装的是上游 Splash，使用本仓库的魔改需要从源码构建。

## 上游 Splash 说明

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

Splash runs coding agents and OpenAI- or Anthropic-compatible applications
on a single Mac. It combines [DFlash2](https://inco.ai/blog/dflash2/)
speculative decoding with specialized Metal kernels, continuous batching,
and automatic memory management.

Splash reuses cached prefixes across requests and conversations, even under
memory pressure.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

Install the CLI with [Homebrew](https://brew.sh) and start a model:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

See recommended models for Macs with [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs)
or [24 GB](docs/performance.md#smaller-ggufs-on-24-gb-macs) of memory.

The first run downloads the model and its matching draft. Later starts reuse
both. See [storage requirements](docs/server.md#model-storage).

Once it prints `Ready`, leave this terminal open. Open <http://127.0.0.1:8000>
in your browser, or run an installed coding agent from another terminal:

```bash
splash opencode    # or: splash claude / splash codex / splash hermes / splash pi
```

For a server started with another `--port`, pass the same `--port` to the agent.

Press Ctrl+C in the server terminal to stop Splash.
For LM Studio Bionic, follow its [Splash setup guide](https://lmstudio.ai/blog/splash-engine).

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages,
with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model’s default. In Chat, use `"reasoning_effort": "none"`
to disable it on models with a thinking switch. Flint decides for itself, and
Inkling-2-Mini may still reason briefly. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant.

- **Weights** · Splash also supports compatible [AWQ, GPTQ, AutoRound and compressed-tensors](docs/models.md#integer-targets)
  checkpoints, [block-scaled FP8](docs/models.md#fine-grained-fp8-targets), MXFP4, MXFP8, NVFP4 and [BF16/F16](docs/models.md#16-bit-weights).
  Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
- **[LoRA](docs/models.md#lora-adapters)** · Add `--lora DIR` to apply a PEFT adapter without changing the base weights.
- **[Mac app](docs/package.md#desktop-app)** · Open **…** next to a model to choose a chat template or load a LoRA adapter
  or DFlash2 draft from disk or Hugging Face.

[All supported formats](docs/models.md#upstream-model-loading) ·
Models tested on [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) and
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

To serve local files offline, point Splash at a GGUF file or model directory:

```bash
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Splash sizes memory and context automatically. Qwen4 and Muse Glimmer support
up to 1,048,576 tokens when memory permits. To override a setting, pass it to
`splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--max-concurrent-requests 16` | Answer up to 16 requests at once. Default: 4, at most 64. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format` | INT8 (default), BF16, or [4-bit](docs/server.md#kv-cache-precision). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Qwen4-35B-A3B, Inkling-2-Mini and Muse Glimmer default to BF16 activations.
Other models use `auto`. Eligible models use the Neural Engine for prefill
when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[Concurrent requests](docs/server.md#many-requests-at-once) ·
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

Selected SPEED-Bench coding prompts over HTTP on M5 Pro:

- **Splash 1.0** measured the 35B and 27B on a 16-core GPU with 48 GB. Ratios are against the next-fastest engine in the launch benchmark.
- **Splash 1.4.0** measured Flash-Next Q2_0 on a 20-core GPU with 64 GB. Ratios are against Strata serving the same GGUF.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Flash-Next benchmark](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Compare engines on your Mac](docs/validate.md#speed-against-other-engines)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

The next-token comparison used BF16 KV and `--disable-ane`.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [What’s new in Splash 1.9.1](docs/release-notes/1.9.1.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
