# 官方 4090：B2 层 15 试跑（2026-11-30，北京时间）

测量主机 **算家云 NndiKWuM**，官方 RTX 4090 **24564 MiB**，驱动 **580.105.08**。  
冻结环境 `torch2.8_cuda12.8`：Python **3.12.0**，PyTorch **2.8.0+cu128**，CUDA **12.8**，TE **2.21.0**，faiss **1.16.0**，huggingface_hub **2.4.0**。

本目录只收**主机 webshell 转写的文本结果**；原始 `train-pq.L15.log` / `run_b2_pilot.console.log` 仍在主机，可日后补传。  
**未入库**：`raw_weights.npz` / `block_weights.npz`（各约 352322352 B）。

分支提交（试跑当时检出）：`6864524a075194e34900f215b466fec8e1e21670`。  
跑完后主机已 fast-forward 到 `fb530550326ad6dddd2cd8b341468bf6c55388f0`（仅计时可移植修复，未改 `train-pq`）。

---

## 1. 首次失败（14:49:36 HKT）

- 命令：`bash scripts/run_b2_pilot.sh`
- 退出：**127**
- 报错：`scripts/run_b2_pilot.sh: line 63: /usr/bin/time: No such file or directory`
- **`train-pq` 未执行**；无 `b2_pilot/GO`。
- 主机修复：安装系统包 `time` **1.9-0.2build1**（未改 conda）。另将 `LD_LIBRARY_PATH` 指向环境内 `nvidia/nccl/lib`（`libnccl.so.2`），使 `import transformer_engine` 可用；**`train-pq` 本身不 import TE**。

---

## 2. 成功试跑（方案 A）

| 项 | 值 |
|---|---|
| 检出 SHA | `6864524a075194e34900f215b466fec8e1e21670` |
| 命令 | `bash scripts/run_b2_pilot.sh` |
| `SMOKE_ROOT` | `/root/sj-tmp/smoke-run` |
| 数据 | 复用主机 `b1/`，**不重采** |
| 层 / 种子 / workers | 15 / `[0,1,2]` / 8 |
| 扫描任务 | 18（gate/up/down × raw/block × 3 seeds） |
| 权重策略 | 方案 A（中位种子落盘） |
| 开始 | **14:57:58 HKT** |
| 产物落盘约 | **15:20 HKT** |
| `.time` | `elapsed 1329.53` |
| manifest `wall_seconds` | `1329.2522902488708` |
| `median_task_seconds` | `331.59410858154297` |
| `sum_task_seconds` | `7949.239789485931` |
| `train-pq` exit | **0** |
| `judge` exit | **0** |

---

## 3. 判读（`judge_b2_pilot.py`）

```
[硬门OK] L15.mlp.down_proj: raw=0.000339049 block=0.000307758 降幅=9.2% → 软标注·down方向过且有一定幅度（仍无摸底参照）
[硬门OK] L15.mlp.gate_proj: raw=0.00818131 block=0.00717687 降幅=12.3%
[硬门OK] L15.mlp.up_proj: raw=0.00460277 block=0.00407064 降幅=11.6%
方向硬门: PASS（gate/up/down 全部 block<raw）
外推 32 层: 8.84 h（×1.2 ≈ 10.61 h）
结论: GO
```

硬门：**gate / up / down 均** `block < raw`（down 不豁免）。  
相对摸底参照（`reference_smoke_excl`：gate **0.182**、up **0.123**）：本试跑 gate/up 降幅约 12.3% / 11.6%，未触发「口径差」软标注。  
down 降幅 **9.2%** ≥ 5% 弱幅阈值 → 记「有一定幅度」，**非**「效果弱」，且**无摸底参照**。

---

## 4. Manifest 数值（中位种子路径）

| 矩阵 | raw_mse | block_mse | relative_improve |
|---|---:|---:|---:|
| gate | 0.008181310519007423 | 0.007176873881290353 | 0.1227720956665181 |
| up | 0.00460277177928186 | 0.004070643094397862 | 0.11561048655056774 |
| down | 0.0003390493983571947 | 0.0003077581762070516 | 0.09229104166460492 |

- `estimate_32layer_wall_hours` = **8.84250956217448**
- `estimate_32layer_wall_hours_x1_2` = **10.611011474609374**
- `reference_smoke_excl`：gate **0.182**，up **0.123**

### 日志中见到的分种子 MSE（未捕获的 raw 种子不补填）

| 路径 | s0 | s1 | s2 |
|---|---|---|---|
| gate raw | 0.0081909 | 0.00818131 | （未捕获） |
| gate block | 0.00718841 | 0.00717687 | 0.00716551 |
| up raw | （未捕获） | （未捕获） | 0.00460277 |
| up block | 0.00407408 | 0.00406946 | 0.00407064 |
| down raw | 0.000339097 | 0.000339049 | 0.000338667 |
| down block | 0.000307941 | 0.000307758 | 0.000307471 |

---

## 5. `b2_pilot/GO`（JSON）

```json
{"verdict": "GO", "direction_ok": true, "budget_ok": true, "estimate_32layer_wall_hours_x1_2": 10.611011474609374, "notes": []}
```

---

## 6. 主机 `b2_pilot/` 文件（入库范围）

| 文件 | 大小 | 本仓库 |
|---|---:|---|
| `GO` | 134 B | 内容见上（未单独落盘副本；以本 README 为准） |
| `b2_manifest.json` | 4071 B | 数值已转写；原始文件仍在主机 |
| `raw_weights.npz` | 352322352 B | **不提交** |
| `block_weights.npz` | 352322352 B | **不提交** |
| `train-pq.L15.log` | 2698215 B | 主机；多为重复 Faiss clustering 警告 |
| `run_b2_pilot.console.log` | 2699582 B | 主机；同上 |
| `.fail1` 相关日志 | — | 主机（14:49 首次失败） |

跑后状态：GPU 空闲；磁盘 `/root/sj-tmp` 已用 38G / 共 50G，剩余约 **13G（76%）**。

---

## 7. 后续

- **`run_b2_full.sh` 尚未启动**；32 层全量需用户显式批准（`--confirm-go`）。
- 外推 ×1.2 ≈ **10.61 h**，人工对照剩余机时后再开全量。
- B3 须注入全量落盘的中位种子 `raw_weights.npz` / `block_weights.npz`（方案 A），不重训。
