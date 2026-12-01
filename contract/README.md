# 试验契约定稿（索引）

分支：`cursor/cpp-gate0-proto-2034`。测量主机只认本目录与 `scripts/llama3_stage_b.py` / `scripts/llama3_retest.py`，**不要**替换成外部带 `NotImplementedError`、任务里塞整表权重、或不排除首 token 的草稿。

| 文档 | 内容 |
|---|---|
| [phase_a.md](phase_a.md) | 评测口径、`T_ok=1.0` / `T_fail=3.0`、A4 宽 ε、分流脚注与 D 触发勾选 |
| [window_23h.md](window_23h.md) | 23h 耗时画像、A4∥B1、全量前硬性检查、方案 A 权重落盘、命令摘要 |
| [smoke_8b.md](smoke_8b.md) | 第 15 层摸底流程；A4 宽 ε 重跑命令 |
| [a4_b1_status.md](a4_b1_status.md) | A4 已完成摘要；B1 语料/磁盘失败与重跑清单 |
| [next_b2_plan.md](next_b2_plan.md) | **下一步**：层 15 试跑 → 全量 → B3；主机脚本入口 |
| [pq_ablation.yaml](pq_ablation.yaml) | 更早的消融 / 语料合同点 |

## 本窗口执行顺序（定稿）

1. **A4 ∥ B1**：`llama3_retest.py analyze`（现有 `smoke/`）与 `llama3_stage_b.py collect-block` 并行。  
2. **等 A4 进程结束**，再开任何 `train-pq`。  
3. **层 15 试跑** → 看 `pilot_direction_check`（须 block &lt; raw）→ ×1.2 外推（可选层 1/31 单种子抽测）。  
4. 通过后再 32 层全量；B3 `ppl` 只注入 `raw_weights.npz` / `block_weights.npz`（中位种子 fp16，方案 A）。  
5. C 降级；D / 低秩宽 ε 正式单层本窗口不覆盖。

摸底文本结果：`results/official-4090-24g-smoke-20261128/`（仅文本；npz 仍在测量主机）。
