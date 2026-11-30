# 官方 4090：B2 层 15 试跑（2026-11-30，北京时间 / HKT）

来源：主机 webshell 转写（对应现场记录 t196u / t197u）。原始 `train-pq.L15.log`、`run_b2_pilot.console.log` 仍在主机，可日后补传。本目录**只收文本**；`.npz` **不提交**。

## 主机与环境

| 项 | 值 |
|---|---|
| 主机 | 算家云 **NndiKWuM** |
| GPU | 官方 RTX 4090 **24564 MiB** |
| 驱动 | **580.105.08** |
| 冻结环境 | `torch2.8_cuda12.8` |
| Python | **3.12.0** |
| PyTorch | **2.8.0+cu128** |
| CUDA | **12.8** |
| Transformer Engine | **2.21.0** |
| faiss | **1.16.0** |
| huggingface_hub | **2.4.0** |

## 首次失败（`train-pq` 未跑）

| 项 | 值 |
|---|---|
| 时刻 | **2026-11-30 14:49:36 HKT** |
| 退出码 | **127** |
| 报错 | `scripts/run_b2_pilot.sh: line 63: /usr/bin/time: No such file or directory` |
| 后果 | **`train-pq` 根本没被调用**；无 `b2_pilot/GO` |
| 主机修复 | 安装系统包 `time` **1.9-0.2build1**（**无 conda 变更**） |
| 另注 | 曾导出 `LD_LIBRARY_PATH` 到环境内 `nvidia/nccl/lib`（`libnccl.so.2`），以便 `import transformer_engine`；**`train-pq` 本身不 import TE** |

## 成功试跑

| 项 | 值 |
|---|---|
| 检出 SHA | `6864524a075194e34900f215b466fec8e1e21670` |
| 命令 | `bash scripts/run_b2_pilot.sh` |
| `SMOKE_ROOT` | `/root/sj-tmp/smoke-run` |
| 数据 | 复用 `b1/`，**不重采** |
| layer | **15** |
| seeds | **[0, 1, 2]** |
| workers | **8** |
| 扫描任务 | **18** |
| 方案 | **A**（中位种子落盘） |
| 开始 | **14:57:58 HKT** |
| 产物约 | **15:20 HKT** |
| `.time` | `elapsed **1329.53**` |
| manifest `wall_seconds` | **1329.2522902488708** |
| `median_task_seconds` | **331.59410858154297** |
| `sum_task_seconds` | **7949.239789485931** |
| `train-pq` exit | **0** |
| `judge` exit | **0** |

跑完后主机检出 fast-forward 到 `fb530550326ad6dddd2cd8b341468bf6c55388f0`（计时可移植修复；**未改** `train-pq`）。

## 判读输出（主机控制台原文结构）

```
[硬门OK] L15.mlp.down_proj: raw=0.000339049 block=0.000307758 降幅=9.2% → 软标注·down方向过且有一定幅度（仍无摸底参照）
[硬门OK] L15.mlp.gate_proj: raw=0.00818131 block=0.00717687 降幅=12.3%
[硬门OK] L15.mlp.up_proj: raw=0.00460277 block=0.00407064 降幅=11.6%
方向硬门: PASS（gate/up/down 全部 block<raw）
外推 32 层: 8.84 h（×1.2 ≈ 10.61 h）
结论: GO
```

## Manifest（中位路径；主机转写）

| 矩阵 | raw_mse | block_mse | relative_improve |
|---|---:|---:|---:|
| gate | 0.008181310519007423 | 0.007176873881290353 | 0.1227720956665181 |
| up | 0.00460277177928186 | 0.004070643094397862 | 0.11561048655056774 |
| down | 0.0003390493983571947 | 0.0003077581762070516 | 0.09229104166460492 |

| 字段 | 值 |
|---|---|
| `estimate_32layer_wall_hours` | **8.84250956217448** |
| `estimate_32layer_wall_hours_x1_2` | **10.611011474609374** |
| `reference_smoke_excl` gate | **0.182** |
| `reference_smoke_excl` up | **0.123** |

### 日志中见到的分种子 MSE

未捕获的格子**不补填**。

| 路径 | seed0 | seed1 | seed2 |
|---|---|---|---|
| gate raw | 0.0081909 | 0.00818131 | — |
| gate block | 0.00718841 | 0.00717687 | 0.00716551 |
| up raw | — | — | 0.00460277 |
| up block | 0.00407408 | 0.00406946 | 0.00407064 |
| down raw | 0.000339097 | 0.000339049 | 0.000338667 |
| down block | 0.000307941 | 0.000307758 | 0.000307471 |

## `b2_pilot/GO`（主机 134 B；本目录已放同文副本）

```json
{
 "verdict": "GO",
 "direction_ok": true,
 "budget_ok": true,
 "estimate_32layer_wall_hours_x1_2": 10.611011474609374,
 "notes": []
}
```

## 主机 `b2_pilot/` 文件清单

| 文件 | 大小（B） | 本仓库 |
|---|---:|---|
| `GO` | 134 | 已收录同文（见上 / `GO`） |
| `b2_manifest.json` | 4071 | 数值已转写；原始 JSON 仍在主机 |
| `raw_weights.npz` | 352322352 | **不提交** |
| `block_weights.npz` | 352322352 | **不提交** |
| `train-pq.L15.log` | 2698215 | 主机（多为重复 Faiss `WARNING clustering 4096 points to 256 centroids`） |
| `run_b2_pilot.console.log` | 2699582 | 主机（同上） |
| `.fail1` 相关日志 | — | 主机（14:49 首次失败） |

## 跑后主机状态

- GPU：**空闲**
- 磁盘 `/root/sj-tmp`：**50G** 总容量，已用 **38G**，剩余 **13G**（**76%**）
- **`run_b2_full.sh` 未启动**；32 层全量等待用户显式批准（`--confirm-go`）
