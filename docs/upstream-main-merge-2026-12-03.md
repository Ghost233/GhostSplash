# Splash 1.7.5 合并记录

本次将官方 `incoai/splash` 的 `1.7.5` 合入当前 `ghost`。合并采用上游已经覆盖的
实现，保留本地仍独有的功能；上游 1.7.5 的主题是 agent 可回答的工具调用、被引用的
标签保留为文本、释放权重时归还前缀缓存、高优先级请求前排队的等待有界，以及引擎
失败后的重跑。

## 源码基线

| 项目 | 完整提交 |
| --- | --- |
| 合并前 ghost | `b9a640d8`（1.7.4 合并后的验证记录） |
| 官方 1.7.5 | `c04c7ce1a3365d8d794fca068533947c869b6867` |
| 合并提交 | `f76e7410` |

回滚点：分支 `backup/ghost-pre-1.7.5`（= `b9a640d8`）。

上游 1.7.4 → 1.7.5 为 113 个文件、+5468/−1063 行。

## 冲突与取舍

`git merge 1.7.5` 在 `ghost` 上只有 5 个冲突文件、7 处冲突块：

- **`server/backend.py`**：采用上游的具名调用监听器（`_call_event` /
  `_call_completed`）和 `_detach_locked` 的拒绝流程；Ghost 的 operation 跟踪在
  调用被接纳、拒绝或收尾时保留（`bind` / `not_admitted` / `unknown`）。
- **`runtime/model/DraftCheckpoint.cpp`**：采用上游按 dtype 给出的 BF16 拒绝信息
  与独立的 shape 检查，保留 Ghost 的 `consumed_` 张量清点。
- **`runtime/main.mm`**：用法文本同时保留上游的 `--cache-history-spacing` 与
  Ghost 的 `--experimental-quantized-ffn`。
- **`dev/tests/engine/model_execution_plan_test.cpp`**：采用上游把 Inkling 分支
  独立出来的结构，在通用分支中保留 4B target-only 夹具与 `targetOnly` 的描述符。
- **`dev/tools/check_architecture.py`**：合并两段预算说明，`runtime/engine`
  预算按合并后实际行数定为 35,523。

## 验证记录

- `make -j8` 通过：`build/splash` 与 107 MB 的 `build/splash.metallib` 重建。
- `compileall`（server、install、dev/tests、dev/tools）通过。
- 定点 server 测试 7 个模块 150 项通过；`dev.tests.install` 93 项通过。
- `dev/tests/server` 全套 1375 项通过（1 项跳过）。
- `make test-engine-cpu -j8` 通过（退出码 0，含 engine-sim 等 CPU 套件）。
- `dev/tools/check_architecture.py`：`runtime/engine` 35,523 行，预算同步为 35,523；
  其余告警来自本机未跟踪文档引用的已删除 `build/` 目录，与本次合并无关。

## 待跟踪

- 完整 `make test-engine-metal`、真实模型验收与发布性能测试未在本次合并中执行。
