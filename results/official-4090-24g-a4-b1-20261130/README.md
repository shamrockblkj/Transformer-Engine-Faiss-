# 官方 4090 24GB：A4 与 B1 文本结果（2026-11-30，北京时间）

测量主机 NndiKWuM，提交 `3e529dd5ad5b9ec7f88b326dae30791586d9cc12`。本目录只收文本与校验和，不含 `.npz`、`cal.jsonl`、`eval.jsonl`（仍留在主机 `/root/sj-tmp/smoke-run/`）。打包 sha256：`9fb90a03befde251c2e5f89c6248e489f9752b4a80cde4bfdc5051791e98c545`。

11-28 摸底文本仍在 `results/official-4090-24g-smoke-20261128/`，不要覆盖。

## A4

- 日志：`a4-analyze.log`。11:23:42–11:46:22，`ANALYZE_EXIT=0`。
- `smoke/retest_results.json`（mtime 11:46:22 +0800）、`smoke/spike_report.json` 同次更新。
- 12 档 ε，选中 ε=10、r=51，不在网格端点；`--seeds 2 --first-token excl`。
- `lowrank_pass` 为空（种子 2 < 5），倍数与 r 路径为「仅一档」，1d 不下契约定论。低秩 MSE 好于 raw、仍负于块对角（配对胜 0/2）。

## B1

- 第一次失败：`b1-collect.fail1.log`，11:23:53–11:25:10，`COLLECT_EXIT=1`（cal 语料不足，32 层 `down_in` 未采满）。失败前写出的约 22GB fp32 权重已删除。
- 语料：`build_b1_corpus.py`（因 `wikitext` 无 namespace，实际运行改为 `Salesforce/wikitext`，config 仍为 `wikitext-2-raw-v1`、split 仍为 train；原稿 `build_b1_corpus.py.orig`）。cal 为 C4 `en/c4-train.00000-of-01024.json.gz`。`build_b1_corpus.log`：cal 153 篇、usable_excl 72575；eval 22 篇、usable_excl 72479。`b1-corpus/corpus_check.json` 通过，文档无重叠。
- 重跑成功：`b1-collect.log`，12:44:28–12:45:38，`COLLECT_EXIT=0`。`b1/b1_meta.json`：32 层，`mlp_in`+`down_in`，mult=4，seq_len=1024，first_token=excl，targets 16384/57344，weight_dtype=float16。
- 主机 `b1/` 另有 128 个 npz（约 10.5 GiB）：每层 `down_in`/`mlp_in` 的 `weights.npz` 与 `blockstats.npz`。仅校验和与体积见 `b1_files.txt`，未入库。

尚未开 `train-pq` / B3 / C。
