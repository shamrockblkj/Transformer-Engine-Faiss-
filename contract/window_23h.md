# 23 小时机时窗口：耗时画像与压缩方案

硬约束：**23 小时墙钟**。本页写死本窗口内做什么、不做什么、如何并行。评测口径与分流阈值见 [phase_a.md](phase_a.md)。

## 1. 现有计划耗时画像

| 阶段 | 内容 | 单独耗时估算 | 资源 |
|---|---|---:|---|
| A2 | 分流阈值已写死 | 0 | 无 |
| A3 | analyze 进度、`--seeds-ext` 跟随 | 0 | 无 |
| A4 | 现有 `smoke/` 宽 ε 1d 重跑 | 约 10～30 分钟 | CPU，轻 |
| B1 | 块对角 `collect-block`，32 层一次前向 | 约 10～20 分钟 | GPU |
| B2 | 32×3 矩阵×种子 PQ（raw + 块白化） | **主风险**，未优化可十几～二十小时 | CPU，重 |
| B3 | FP16 / raw / 块白化 三版本 WikiText-2 test PPL | 约 30～60 分钟 | GPU |
| C | down 码本试点（仅 1/15/31 × 一个方案） | 视 B2 余量 | CPU+GPU |
| D / 低秩宽 ε 正式单层 | 16d 复测等 | **本窗口不覆盖** | — |

摸底参考（官方 4090 24GB）：`collect` 单层 19 s；`analyze` 近 4 h（被迫补到 20 种子 + incl/excl）。B2 **不得**接那套全流程。

## 2. 并行与压缩（已采纳）

1. **0～1 h：A4 ∥ B1**  
   A4 轻 CPU，B1 主吃 GPU，可同时开。真正要避开抢核的是 B2，不是 A4。

2. **B2 用精简脚本 `scripts/llama3_stage_b.py train-pq`**  
   - 只训 **raw** 与 **块白化**（ε 固定 1e-6），**不选 ε、不扫校准倍数、不做 lowrank/diag**  
   - 多种子 / 多矩阵 **进程池并行**（每进程 Faiss/OMP 单线程，防超订）  
   - **正式全量前必须 1 层试跑**（默认层 15：gate/up/down × 种子），用实测推算 32 层；超时则种子降到 2（报告标明点估计）或减层

3. **C 降级**  
   本窗口只做层 **1 / 15 / 31**、**一个**省事方案（默认减小 down 的 k→64），不跑共享码本 / RVQ。

4. **D 与「单层宽 ε 验证低秩」明确延后**  
   写入待办，不占本窗口机时。A4 的 1d 预览仍做（轻），但不升级成 16d 正式复测。

## 3. 建议时间表

| 窗口 | 做什么 |
|---|---|
| 0～1 h | A4 + B1 并行；确认 B2 试跑命令 |
| 1～？ | B2 **层 15 试跑** → 推算全量；再决定 seeds=3 或 2、是否全 32 层 |
| ～14 h 内 | B2 全量（或缩水版）跑完 |
| 其后～4 h | B3 三版本 PPL |
| 再～4 h | C：1/15/31 × k=64 down 试点（有余量才做） |
| 最后 1 h | 分流判断、`T_ok`/`T_fail`、脚注进文档；登记 D/低秩待办 |

## 4. 测量主机命令（摘要）

```bash
# 终端 1 — A4（已有 smoke/ npz）
python3 scripts/llama3_retest.py analyze \
    --stats smoke/ --seeds 2 --select-seeds 1 --first-token excl

# 终端 2 — B1（与 A4 并行）
python3 scripts/llama3_stage_b.py collect-block \
    --model /路径/Meta-Llama-3-8B \
    --cal cal.jsonl --eval eval.jsonl \
    --layers $(seq 0 31) --mult 4 --seq-len 1024 \
    --out b1/

# B2 试跑（1 层）——全量前必做
/usr/bin/time -f 'elapsed %e' python3 scripts/llama3_stage_b.py train-pq \
    --stats b1/ --layers 15 --seeds 3 --workers 8 --out b2_pilot/

# 按试跑推算后再全量，例如：
python3 scripts/llama3_stage_b.py train-pq \
    --stats b1/ --layers $(seq 0 31) --seeds 3 --workers 16 --out b2/

# B3
python3 scripts/llama3_stage_b.py ppl \
    --model /路径/Meta-Llama-3-8B \
    --eval-jsonl wikitext2_test.jsonl --seq-len 2048 \
    --version fp16 --out b3/fp16.json
python3 scripts/llama3_stage_b.py ppl \
    --model /路径/Meta-Llama-3-8B --weights b2/raw_weights.npz \
    --eval-jsonl wikitext2_test.jsonl --seq-len 2048 \
    --version raw --out b3/raw.json
python3 scripts/llama3_stage_b.py ppl \
    --model /路径/Meta-Llama-3-8B --weights b2/block_weights.npz \
    --eval-jsonl wikitext2_test.jsonl --seq-len 2048 \
    --version block --out b3/block.json
```

WikiText-2 **test** 做成每行 `{"text":...}` 的 jsonl，与 [phase_a.md](phase_a.md) A1 一致；**不要**用校准用的 train 划分报 PPL。

## 5. 本窗口明确不覆盖

- [ ] 阶段 D 正式复测（含是否纳入低秩路径）
- [ ] 单层 16d 宽 ε 低秩验证
- [ ] down 共享码本 / RVQ 全方案扫描
- [ ] 把 B 的三版本结果写成「整模型已证明低秩不行」（见 phase_a 脚注）

## 6. 收尾检查清单

- [ ] A4：最优 ε 是否仍贴端点；记录预览结论（非契约定论）
- [ ] B3：三版本 ΔPPL；对照 `T_ok=1.0` / `T_fail=3.0` 写分流
- [ ] 若「仅块白化可接受」：脚注原文同步进试验计划 7.4（与冻结判断并列）
- [ ] D 触发勾选表留空或注明「本窗口未触发」
