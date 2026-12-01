# Official RTX 4090 24GB smoke-run results

Host: 算家云 instance NndiKWuM (root@9ea160fdbbb8), official GeForce RTX 4090 24GB.
Work dir on host: `/root/sj-tmp/smoke-run/`.
Scripts and contract taken from commit `61403ff` on `cursor/cpp-gate0-proto-2034`.

## Wall-clock times (CST, UTC+8)

- collect: START 2026-11-28 10:37:12, COLLECT_EXIT=0, END 10:37:31 (19 seconds)
  Command: `python3 scripts/llama3_retest.py collect --model /root/sj-tmp/models/Meta-Llama-3-8B --cal cal.jsonl --eval eval.jsonl --layers 15 --positions mlp_in --mult 1 --seq-len 1024 --out smoke/`
- analyze: START 2026-11-28 10:38:22, ANALYZE_EXIT=0, END 14:35:22 (3 hours 57 minutes)
  Command: `python3 scripts/llama3_retest.py analyze --stats smoke/ --seeds 2 --select-seeds 1`

## Reading (per the agreed order)

1. Spike case: cal and eval are both A for `L15_mlp_in`. `pos0_share` is 1.0; no later spikes. `peak_median_pos0` is 39.56248474121094.
2. Effective rank r after excluding the first token: 236. The log marks `ε=3 (端点!)`.
3. Paired z of low-rank vs block whitening, first token excluded:
   - `mlp.gate_proj`: (block − lowrank) -0.00251 ± 1.2e-05 SE, z=-202.5, wins 0/20
   - `mlp.up_proj`: (block − lowrank) -0.0009178 ± 3.9e-06 SE, z=-234.3, wins 0/20
   - Script judgment: `lowrank_pass` is false for both incl and excl.

The multiplier line is `1 (仅一档，不判收敛)` and the r sequence is `1:236 (仅一档，不归类)` after excluding the first token (`1:235` when included). Do not draw conclusions from those two lines.

## Files in this upload

Text artifacts only. The large `L15_mlp_in_stats.npz` and `L15_mlp_in_weights.npz` remain on the host and were not committed.

- `analyze.log`, `analyze.times`
- `collect.log`, `collect.times`
- `build_jsonl.log`, `corpus_manifest.json`, `versions.txt`
- `smoke/spike_report.json`, `smoke/retest_results.json`
