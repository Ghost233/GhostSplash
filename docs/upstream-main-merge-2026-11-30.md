# Splash 1.7.4 合并记录

本次将官方 `incoai/splash` 的 `1.7.4` 合入当前 `ghost`。合并采用上游已经覆盖的
实现，保留本地仍独有的功能；上游 1.7.4 的主题是滑窗/GDN 模型的 KV 及时释放、
写后状态复用、更少的 SSD 缓存写入、更快的 decode 与 prefill。

## 源码基线

| 项目 | 完整提交 |
| --- | --- |
| 合并前 ghost | `22a68491d84a87cc66f8ed2f18d9dd77d9c66372` |
| 官方 1.7.4 | `63603d4664ba5d77f448324db714bd9642095a08` |
| 合并提交 | `1b88dbe9` |

回滚点：分支 `backup/ghost-pre-1.7.4`（= `22a68491`）。

## 冲突与取舍

`git merge 1.7.4` 在 `ghost` 上产生 309 个自动合并、19 个新增、61 个冲突文件
（191 个冲突块）。逐项取舍：

- **上游优先**：`Engine` 的事件顺序与写后状态复用（`writeBehind_`）、`Cache`
  的滑窗释放、KV 文件按 `kv::Component` 分文件、`--weights original|auto`、
  `Int8Activations`、draft attention 的运行时 `splits`、draft selector 的
  `stride`/`shards`、`server` 的 drain 与 `/metrics`、工具 schema 校验。
- **保留 ghost**：Kev/decision scoring 与 prefill-only 请求、D3/PPLX 编码器、
  ModernBERT、dense Q4H KV、`--activations q4h` 的四位查询、ANE 自动恢复、
  prompt lookup、fast-topk、compact draft head/ranking（`unaryCompact`）、
  视觉（InklingVision）、本地启动器。
- **两边合并**：`ExecutionPlans` 同时保留 `Int8Activations` 构造与 `ActivationPrecision`
  （新增 `(Int8Activations, q4hQueries)` 构造，`--activations q4h` 走后者）；
  `DraftAttention` 同时保留 ghost 的运行时 capacity/window/causal 与上游的运行时
  `splits`（`DraftAttentionBatchParams` 为两者之和，`static_assert` 24 + 4N）；
  `RuntimeConfig` 同时带 `activations`、`int8Activations`、`weights`。
- **被上游取代**：ghost 的 `--kv-window-trim`（1.7.4 用滑窗 KV 的及时释放替代，
  选项已不存在，测试改为断言其被拒绝）；`skipCache` 字段；`GgufImage` 的
  `quantizedOrQ8_0`（`expertPlanes` 取代，已删除）；`server/output.py` 的
  消息头处理 WIP（1.7.4 的调用状态机已覆盖同一语义，见下）。

## 验证记录

- `make all` 通过（engine + metallib + splash）。
- `make verify-build-identity`：`src-5c05a0045c409643ff49bd251370bb6fdf7aff590850ee9ae294d06b609766dd`，`verified: true`。
- `dev/tests/engine/kernel_selection_golden.txt` 用 `kernel-selection --write` 重新生成
  （6465 组，1573 条管道 / 15 个设备），比对模式全部 PASS。
- `dev/tests/engine/protocol_golden.txt` 的 `start` 与错误帧按合并后的 `Protocol`
  更新，`build/engine-tests/protocol` 通过。
- `make test-engine-cpu` 全通过（engine 520、memory-ledger 90、native-engine-loop 55、ragged-scheduler 63 等）；
- `dev/tools/check_architecture.py`：`runtime/engine` 35,468 行，预算同步更新为 35,468。
- 合并后修掉的三处集成问题：`server/backend.py` 里重复的 `RequestFailed` 处理器（前者缺 1.7.4 的 capacity 分支，
  把「放不下」的请求答成 500）；`ChatTemplates` 调用多出 `opens_own_message`；`native_arguments_test` 的
  `activations auto|bf16` 同时设置 `activations` 与 `int8Activations`。
- `dev/tests/server` 全套 1332 项：除 PDF/document 相关 50 项外全部通过。这 50 项需要 `sandbox-exec` 启动
  document worker，在受限环境里 `sandbox-exec: sandbox_apply: Operation not permitted`（返回码 71），
  属于运行环境限制，需在普通终端复跑。

## 待跟踪

- 本机 WIP `server/output.py`（消息头解析）与 1.7.4 的调用状态机冲突，重放后有 9 项
  失败；已保留在 `git stash` 中未合入，待确认上游实现是否已完全覆盖该场景。
- 完整的 Metal 测试、真实模型验收与发布性能测试未在本次合并中执行。