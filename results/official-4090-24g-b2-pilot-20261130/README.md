# 官方 4090：B2 层 15 试跑（2026-11-30，北京时间 / HKT）

来源：主机 webshell 转写（对应现场记录 t196u / t197u）。  
**主机文本产物已收入本目录**（含 `b2_manifest.json`、过滤日志、`INVENTORY.txt`；先前 BASE64 截断后改以明文补齐，sha256 已与主机一致）。完整未过滤的 `train-pq.L15.log`、`run_b2_pilot.console.log` **仍只在主机**，二者各有 **28672** 行 `WARNING clustering 4096 points to 256 centroids`（见 `warning_counts.txt`）。本目录**只收文本**；`.npz` **仍不提交**。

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

### 分种子 MSE（自 `b2_manifest.json` 补全；中位路径种子已标）

| 路径 | seed0 | seed1 | seed2 | 中位路径 seed |
|---|---|---|---|---:|
| gate raw | 0.00819090027445729 | 0.008181310519007423 | 0.008174206690761158 | **1** |
| gate block | 0.007188408715651568 | 0.007176873881290353 | 0.0071655082176979345 | **1** |
| up raw | 0.00460732753116192 | 0.004602169658983704 | 0.00460277177928186 | **2** |
| up block | 0.004074081022221321 | 0.0040694561319508105 | 0.004070643094397862 | **2** |
| down raw | 0.0003390967942727386 | 0.0003390493983571947 | 0.00033866683953137275 | **1** |
| down block | 0.00030794132416933525 | 0.0003077581762070516 | 0.00030747132460385494 | **1** |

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

| 文件 | 大小（B） | sha256 | 本仓库 |
|---|---:|---|---|
| `GO` | 134 | `a45dc477cc5eec7540a49539478f3c07c2d2e50c4ca39156e74fae0debc89605` | 已收录 |
| `b2_manifest.json` | 4071 | `81650177f0a0ac0a3a792114eb6879447f99552ed9c457ec6baa28682258c31a` | 已收录 |
| `train-pq.L15.time` | 16 | `2c92263689fa5f6ea56429472b69b79f25cb68108092a5093c5ceedcb16840eb` | 已收录 |
| `train-pq.L15.log.fail1` | 75 | `0bc9820893faf1dc5b932ea555c1ae5c9a202be85dbab86c9e7b15a955cc706a` | 已收录 |
| `train-pq.L15.filtered.log` | 3047 | `5681322553515b1f8dd52f42b03ccfaac319d6427b12125a38b314f7b77aae55` | 已收录 |
| `run_b2_pilot.console.log.fail1` | 793 | `83702a67d4b9b1260111def1e821cffe8b9beee2a77bc053f53d293a08171c35` | 已收录 |
| `run_b2_pilot.console.filtered.log` | 4414 | `afc962eab1447cc8c775f5d51331261802d490383f98093e75ef080a4e1c1a20` | 已收录 |
| `warning_counts.txt` | 56 | `eec1782e01942d2819ab735beb293d748b58d136de5d11b4feebe024abcf5809` | 已收录 |
| `INVENTORY.txt` | 1879 | `2d4d72b6b1eb1024cc3b33d126d07b559a1f844266cfa778ad97fc869d11b50f` | 已收录 |
| `raw_weights.npz` | 352322352 | `f27e14a5c533595778b52b87b53d36d85297a83cc7be783ad3cdc2418b5723d5` | **不提交** |
| `block_weights.npz` | 352322352 | `7098ba1f202ad020951b7129f14f341152548543abd9c43cbc8e42c39c1bf0ab` | **不提交** |
| `train-pq.L15.log` | 2698215 | — | 主机 only（28672 条 clustering 警告） |
| `run_b2_pilot.console.log` | 2699582 | — | 主机 only（同上） |

文本包备忘：sha256 `e9bb7422e9b8e34814ace04eedbb696c0294d458f2d5305e853077d723e00fd3`（**4630 B**），打包 **16:37:42 HKT**；包本身不入库。上述 5 个曾缺文件已用明文补齐且 sha256 全部匹配。

## 跑后主机状态

- GPU：**空闲**
- 磁盘 `/root/sj-tmp`：**50G** 总容量，已用 **38G**，剩余 **13G**（**76%**）
- **`run_b2_full.sh` 未启动，也不应在未获显式批准前启动**；32 层全量仍等待用户显式 `--confirm-go`
