# 下一步测试计划（A4/B1 已完成后）

状态基线见 [测试结果汇总-20261130.md](../results/测试结果汇总-20261130.md) 与 [a4_b1_status.md](a4_b1_status.md)。  
硬约束与全量门禁见 [window_23h.md](window_23h.md)。阈值见 [phase_a.md](phase_a.md)。

## 0. 已完成 / 未做

| 项 | 状态 |
|---|---|
| A4 宽 ε 1d | 完成（ε=10，r=51；1d 不下结论） |
| B1 32 层块对角 + fp16 权重 | 完成（主机 `b1/`，约 10.5 GiB npz **未进 git**） |
| B2 层 15 `train-pq` 试跑 | **GO**（见 [official-4090-24g-b2-pilot-20261130](../results/official-4090-24g-b2-pilot-20261130/README.md)） |
| B2 32 层全量 | 待显式 `--confirm-go`；跑完须交 **32×3 硬门明细**（`hardgate_32x3.*`），不只汇总布尔 |
| B3 三版本 PPL | 全量（或缩水）权重就绪后 |
| C / D | 有余量才做 / 本窗口延后 |

## 1. 执行顺序（不得跳步）

```text
① 确认主机 b1/ 仍在 + 磁盘余量
② 层 15 train-pq 试跑（复用 b1/，不重采）
③ judge_b2_pilot：方向检查 + ×1.2 外推 → GO / NO-GO
④（可选）层 1 或 31 单种子耗时抽测
⑤ GO 且窗口够 → 32 层 train-pq（或 seeds=2 点估计）
⑥ B3：fp16 / raw / block 三版 WikiText-2 test PPL → 对照 T_ok/T_fail
⑦ 有余量 → C（1/15/31，down k=64）；否则登记延后
⑧ 收尾：分流脚注、npz 外拷、停机前备份
```

## 2. 门禁（脚本会打印，人工确认）

### 2.1 方向（硬）— `judge_b2_pilot.py` / `b2_pilot/GO`

层 15 的 `L15.mlp.gate_proj` / `up_proj` / `down_proj`：**三者都必须** block MSE &lt; raw MSE。  
**down 不豁免。** 任一反向 → **NO-GO**，禁止 `run_b2_full.sh`。  
`--confirm-go` = 人工确认该硬门已过（通常已有 `b2_pilot/GO` stamp）。

### 2.2 降幅（软，分开记；不改硬门）

| 矩阵 | 怎么读 |
|---|---|
| gate / up | 对照摸底约 18% / 12%；明显偏小可标「口径差」（块对角 MSE vs 摸底完整 Σ）；**仍须过硬门**，仍可 GO |
| down | **无摸底参照**；已过硬门但幅度弱 → 记「效果弱」，**不要**写成口径差；是否在 C 加力另决 |

### 2.2b B3 权重与全量产物同一份

`run_b3_ppl.sh` 默认注入 `b2/raw_weights.npz` 与 `b2/block_weights.npz`（`run_b2_full.sh` → `train-pq` 按中位种子落盘），**不重跑 PQ**。

### 2.3 外推（硬预算）

用 manifest 的 `estimate_32layer_wall_hours_x1_2`。  
若超过剩余机时 → 降 `seeds` 至 2（报告点估计）、减层、或只保 B3 最小集；**不要**按 ×1.0 硬顶。

## 3. 主机默认路径

| 角色 | 路径 |
|---|---|
| 工作根 | `/root/sj-tmp/smoke-run/` |
| B1 产物 | `$ROOT/b1/`（`--stats`） |
| 试跑输出 | `$ROOT/b2_pilot/` |
| 全量输出 | `$ROOT/b2/` |
| B3 输出 | `$ROOT/b3/` |
| WikiText-2 test | `$ROOT/b1-corpus/wikitext2_test.jsonl`（或主机实际路径） |
| 模型 | `/root/sj-tmp/models/Meta-Llama-3-8B` |

语料隔离提醒（与 [phase_a.md](phase_a.md) A1、[window_23h.md](window_23h.md) §5.1 一致）：

- **做**：cal ↔ eval 文档 SHA256 不重叠；可选检查 eval 与 ppl-test **不是同一文件**（train vs test 路径搞反）。
- **不做**：**C4 cal ↔ WikiText-2 test（B3）正文哈希互查**——跨语料库，不需要；同理 C4 ↔ WikiText-2 train 也不互查。A1 禁止的是「校准误用 WikiText-2 test」，不是要求三边哈希两两为空。

## 4. 一键脚本

仓库内（拉最新分支后）：

| 脚本 | 作用 |
|---|---|
| `scripts/run_b2_pilot.sh` | 校验 b1 → 层 15 train-pq → 调用判读 |
| `scripts/judge_b2_pilot.py` | 读 `b2_manifest.json`，打印 GO/NO-GO 与 down 分读 |
| `scripts/run_b2_full.sh` | **必须** `--confirm-go`；跑 0–31 |
| `scripts/run_b3_ppl.sh` | 三版本 PPL（需模型 + test jsonl + b2 权重） |

示例：

```bash
cd /path/to/Transformer-Engine-Faiss-
git pull origin cursor/cpp-gate0-proto-2034

export SMOKE_ROOT=/root/sj-tmp/smoke-run
export MODEL=/root/sj-tmp/models/Meta-Llama-3-8B

# ②③
bash scripts/run_b2_pilot.sh

# 读判读；若 GO 且窗口够：
bash scripts/run_b2_full.sh --confirm-go --seeds 3 --workers 16

# ⑥
bash scripts/run_b3_ppl.sh
```

## 5. 备份（与试跑并行意识）

npz 只在按量盘。建议试跑开始前或同时：

- `b1_files.txt` 已有校验和；优先 `rsync`/`tar` 把 `b1/*.npz` 拷到对象存储或其它盘；  
- 试跑产物 `b2_pilot/` 体积小，可进 git 文本（manifest）；全量 `raw_weights.npz`/`block_weights.npz` 约 20GB 级，同样勿只留在将被回收的主机。

## 6. 本窗口明确不做

- 阶段 D / 16d 低秩正式复测  
- 用 A4 1d 写「低秩已淘汰/已采纳」  
- 未过方向检查就开 32 层 PQ  
