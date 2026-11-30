# 23 小时机时窗口：耗时画像与压缩方案

硬约束：**23 小时墙钟**。本页写死本窗口内做什么、不做什么、如何并行。评测口径与分流阈值见 [phase_a.md](phase_a.md)。索引见 [README.md](README.md)。

**定稿入口**：`scripts/llama3_stage_b.py`（方案 A：中位种子 fp16 权重落盘）。外部草稿若缺少权重落盘、在进程池任务里塞整表 `W`、或不排除首 token，不得用于测量主机。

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
   - **正式全量前必须层 15 试跑**，且必须通过下方「全量前硬性检查」；超时则种子降到 2（报告标明点估计）或减层

3. **C 降级**  
   本窗口只做层 **1 / 15 / 31**、**一个**省事方案（默认减小 down 的 k→64），不跑共享码本 / RVQ。

4. **D 与「单层宽 ε 验证低秩」明确延后**  
   写入待办，不占本窗口机时。A4 的 1d 预览仍做（轻），但不升级成 16d 正式复测。

## 3. 全量前硬性检查（提交 32 层之前）

这 4 条不改变执行方向，但 **任一条未过，不得开 32 层全量 `train-pq`**。

### 3.1 层 15 试跑：方向检查优先于耗时（最关键）

试跑目的不仅是估时，还要验证「跳过选 ε」的简化没有接错流程。

- 块白化 ε=1e-6：已验证对 ε 不敏感，固定即可。  
- raw 无 ε 可选，风险低。  
- **必须核对**：层 15 的 gate / up / down，在各自选出的种子上，**块白化 eval 块对角 MSE &lt; raw**（改善方向为降低）。

摸底参照（`L15_mlp_in` excl，analyze 全流程，仅作量级参考，非硬阈值）：

| 矩阵 | 摸底 raw→block 相对降幅 |
|---|---:|
| gate | 约 **18%** |
| up | 约 **12%** |
| down | 摸底未测；本试跑至少要求 block &lt; raw |

判读：

- 若 gate/up/down **任一**出现 block ≥ raw → **停**，先查权重键、白化往返、blockstats 是否对上，**禁止外推 32 层**。  
- 方向正确（block &lt; raw）但降幅偏小：必须**分开记**，不要都写成「口径不同，可以继续」：  
  - **口径**：gate/up 若相对摸底 ~18%/12% 明显偏小，可因精简 B2 用「块对角 MSE」而摸底 analyze 用「完整 Σ MSE」——记数字并标注口径差，允许继续外推。  
  - **效果（尤其 down）**：down **没有**摸底 gate/up 参照线；若 down 降幅接近 0 但仍 &gt;0，先记「方向过、幅度弱」，**不要**默认归到「口径不同」。是否在 C 试点加大 down 力度、或接受弱改善，等层 15 数字出来再决策，与接线错误（方向反了）分开。  
- `train-pq` 结束时会打印 `pilot_direction_check`，并写入 `b2_manifest.json`。

### 3.2 A4 真正结束后才开 `train-pq`

0～1 h 两路：A4（CPU）∥ B1（GPU）正确。  
`train-pq` 是重 CPU（最多约 288 次 PQ）。**A4 未结束就开 train-pq 会抢核**，两边都变慢，且会让 A4「10～30 分钟」与层 15 试跑耗时失真。

规则：**确认 A4 进程已退出（看 analyze 汇总行 / 退出码），再启动任何 `train-pq`**，包括层 15 试跑。多等几分钟确认也可以。

### 3.3 外推留层间方差余量

层 15 是中间层；层 1（尖峰更强）与层 31 的激活分布可能不同，k-means 收敛墙钟可能有差。

- **有余量时**：试跑后再用 **1 个种子** 抽测层 **1 或 31** 之一（例如 `--layers 1 --seeds 1`），确认任务耗时与层 15 同量级。  
- **完全没时间**：外推用 **中位数 × 1.2**（脚本默认打印 `estimate_32layer_wall_hours_x1_2`），不要按 ×1.0 贴着 23 h 硬边界排期。

### 3.4 PPL 用哪套量化权重（已选方案 A + 中位种子）

**方案已拍板：A（落盘量化权重），不用 B（ppl 时重训）。**

流程：

1. 扫描阶段：对全部种子只算 eval 块对角 MSE，**不**把每份重建都落盘（避免 `seeds × ~40GB` 峰值）。  
2. 每个「矩阵 × 路径」按 MSE 取 **中位种子**（偶数个取两个中位里更优者）。  
3. 只对中位种子 **再量化一次**，以 **fp16** 写入 `raw_weights.npz` / `block_weights.npz`。  
4. B3 `ppl --weights …` **只注入上述 npz**，禁止临时换种子或在 ppl 里重训。

选用理由：中位抗坏种子、规则可复现；终盘约两路径合计 **~20GB 量级**（fp16），可接受；重跑中位种子的机时约等于再付 `1/seeds` 的扫描量，已计入外推（`seeds+1`）。

- seeds&lt;3：脚本打印并在 manifest 标 `point_estimate=true`，报告须写「点估计」。  
- 选中 `seed` / `mse`：`b2_manifest.json` → `matrices.<key>.<path>`。

## 4. 建议时间表

| 窗口 | 做什么 |
|---|---|
| 0～1 h | A4 ∥ B1；**等 A4 结束** |
| 其后 | B2 **层 15 试跑** → 过 3.1 方向检查 → 可选层 1/31 单种子抽测 → 用 ×1.2 外推决定 seeds=3/2 与是否全 32 层 |
| ～14 h 内 | B2 全量（或缩水版）跑完 |
| 其后～4 h | B3 三版本 PPL（只用 manifest 选定权重） |
| 再～4 h | C：1/15/31 × k=64 down 试点（有余量才做） |
| 最后 1 h | 分流判断、脚注；登记 D/低秩待办 |

## 5. 测量主机命令（摘要）

### 5.1 `check-corpus` 查什么、何时跑（避免与「采语料前」混淆）

顺序必须是：**先扩/建好 jsonl → 再 `check-corpus` → 再 `collect-block`**。  
不要在空的或旧 smoke 语料上跑检查；B1 首次失败后的 `corpus_check.json`（cal usable≈72575、eval≈72479、哈希重叠 0）是**补语料之后**那次 `check-corpus` 的产物，不是「采之前」的预检。

| 检查项 | 做不做 | 说明 |
|---|---|---|
| cal / eval 的 usable≥`mult×14336` | **做** | 按 down_in 折算 |
| cal ↔ eval **文档 SHA256** 重叠 | **做** | 同一次激活流水线内不得撞文档 |
| 激活 eval 与 `--ppl-test` **是否同一文件** | **做**（传了 `--ppl-test` 时） | 只防路径搞反：eval=WikiText-2 **train**，ppl=**test**；不比较两边正文哈希 |
| C4 cal ↔ WikiText-2（train 或 test）正文哈希 | **不做** | **跨语料库，不需要互查**；A1 禁止的是「校准误用 WikiText-2 test / 日后 C4 验证划分」，不是要求 C4 与 WikiText 三边哈希两两相交为空 |

```bash
# 终端 1 — A4（已有 smoke/ npz）
python3 scripts/llama3_retest.py analyze \
    --stats smoke/ --seeds 2 --select-seeds 1 --first-token excl

# 终端 2 — B1（与 A4 并行；train-pq 不要和 A4 重叠）
# 1) 先扩语料到 usable≥57344（建议 ~7 万）→ 2) check-corpus → 3) collect-block
python3 scripts/llama3_stage_b.py check-corpus \
    --model /路径/Meta-Llama-3-8B \
    --cal cal.jsonl --eval eval.jsonl \
    --ppl-test wikitext2_test.jsonl --mult 4 --out corpus_check.json
# 磁盘：fp16 权重约 11GB；先删失败半成品 b1/。现场状态见 a4_b1_status.md
python3 scripts/llama3_stage_b.py collect-block \
    --model /路径/Meta-Llama-3-8B \
    --cal cal.jsonl --eval eval.jsonl \
    --layers $(seq 0 31) --mult 4 --seq-len 1024 \
    --out b1/

# —— 确认 A4 已结束 —— 

# B2 试跑（层 15）——全量前必做；先看 pilot_direction_check
# 推荐一键脚本（自带可移植墙钟，不依赖 /usr/bin/time）：
#   bash scripts/run_b2_pilot.sh
# 或手工：
python3 scripts/llama3_stage_b.py train-pq \
    --stats b1/ --layers 15 --seeds 3 --workers 8 --out b2_pilot/

# 可选：层间耗时抽测（1 种子）
python3 scripts/llama3_stage_b.py train-pq \
    --stats b1/ --layers 1 --seeds 1 --workers 8 --out b2_probe_L1/

# 方向检查通过且外推（×1.2）进窗口后，再全量：
python3 scripts/llama3_stage_b.py train-pq \
    --stats b1/ --layers $(seq 0 31) --seeds 3 --workers 16 --out b2/

# B3（权重必须来自 train-pq 按中位规则写出的 npz）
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
B3 的 test 与 C4 cal **不需要**文档哈希互查（跨库）；`check-corpus` 对 `--ppl-test` 只防「误把 eval 文件当成 test」，不比较 C4↔WikiText 正文。

## 6. 本窗口明确不覆盖

- [ ] 阶段 D 正式复测（含是否纳入低秩路径）
- [ ] 单层 16d 宽 ε 低秩验证
- [ ] down 共享码本 / RVQ 全方案扫描
- [ ] 把 B 的三版本结果写成「整模型已证明低秩不行」（见 phase_a 脚注）

## 7. 收尾检查清单

- [ ] A4：已结束且最优 ε 是否仍贴端点；记录预览结论（非契约定论）
- [ ] 层 15：`pilot_direction_check.ok == true` 后才全量
- [ ] 外推使用了 ×1.2 或层 1/31 抽测
- [ ] B3：三版本 ΔPPL；权重种子与 `b2_manifest.json` 一致；对照 `T_ok`/`T_fail`
- [ ] 若「仅块白化可接受」：脚注同步进试验计划 7.4
- [ ] D 触发勾选表留空或注明「本窗口未触发」
