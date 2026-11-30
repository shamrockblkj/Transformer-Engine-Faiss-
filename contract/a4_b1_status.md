# A4 / B1 现场状态（北京时间 2026-11-30）

## A4：已完成（退出码 0）

- 墙钟：11:23:42 → 11:46:22（约 23 分钟）
- 命令：现有 `smoke/` 宽 ε 网格；`--seeds 2`，`--first-token excl`
- 选中 **ε=10，r=51**，**不在网格端点**（相对摸底 ε=3 端点是进展）

排除首 token 后 MSE（摘录）：

| 矩阵 | raw | block | diag | lowrank |
|---|---:|---:|---:|---:|
| gate | 0.0097 | 0.007948 | 0.007914 | 0.009149 |
| up | 0.004812 | 0.00422 | 0.004185 | 0.004706 |

读法（**1d 预览，不下契约定论**）：

- 低秩好于 raw，但仍全面负于块对角（配对胜 0/2）。
- 种子仅 2，低于 `--min-seeds 5` → `lowrank_pass` 为空，**不能**作正式通过/不通过。
- 倍数与 r 路径仍是「仅一档」，那两行不作结论。
- 分流前：块白化主线仍优先；低秩未翻盘，D 阶段是否纳入低秩仍看日后正式复测触发条件。

## B1：失败（退出码 1，约 11:25:10）

- 原因：**校准语料不够**，32 层 `down_in` 未采满。非 CUDA / 非显存。
- 现有 `cal.jsonl` 按 smoke（L15、`--mult 1`、约 1.9 万 token）准备；B1 需要 `mult×14336`（`--mult 4` → **57344** usable token，excl 首 token），cal 与 eval **各一份**。
- 层数不倍增 token（一次前向喂全部 hook），瓶颈是 **down_in 的 d**。

### 磁盘

- 启动约剩 24GB → 现约 2.3GB（已用 96%）。
- 主因很可能是失败前已写出 **32 层 FFN 权重**（fp32 时约 **22GB**）。脚本已改为 **fp16 ≈ 11GB**，并在写盘前预检语料与磁盘。

### 目标 token 逻辑（已在代码落实，非仅文档）

- 每个 hook：`target = mult × module.in_features` → `down_in` 为 **mult×14336**，`mlp_in` 为 mult×4096。  
- 语料预检门槛 = `max(各位置目标)`，有 `down_in` 时即 **57344**（mult=4），**不是**草稿里的 `mult×4096`。  
- 加载模型后会再断言 `in_features` 与目标一致。层数只加 hook，不倍增 token。

### 重跑前建议

1. `du -sh` 查 `b1/`、失败半成品、旧缓存；删未完成 `b1/`，腾出 ≥15GB。  
2. 从 C4 **train** 扩 `cal.jsonl`，WikiText-2 **train** 扩 `eval.jsonl`（激活用；**PPL 另备 test**），使各自 `usable_excl ≥ 57344`，建议 **×1.2 ≈ 7 万**。  
3. 扩完后做**文档哈希隔离**（不要假设「同一 shard 顺序往下取」一定不重叠）：

```bash
python3 scripts/llama3_stage_b.py check-corpus \
    --model /路径/Meta-Llama-3-8B \
    --cal cal.jsonl --eval eval.jsonl \
    --ppl-test wikitext2_test.jsonl \
    --mult 4 --out corpus_check.json
```

4. `git pull` 后 `collect-block`（可加同一 `--ppl-test`）；预检通过前不开 `train-pq`。  
5. A4 已结束，可在 B1 成功后再开层 15 `train-pq`。

## 尚未开始

- `train-pq` / B3 / C：未开。实例仍在计费，GPU 空闲。
