#!/usr/bin/env bash
# B2 层 15 试跑：复用主机 b1/，不重采。结束后自动判读。
# 用法：
#   export SMOKE_ROOT=/root/sj-tmp/smoke-run
#   bash scripts/run_b2_pilot.sh
#   bash scripts/run_b2_pilot.sh --seeds 3 --workers 8
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SMOKE_ROOT="${SMOKE_ROOT:-/root/sj-tmp/smoke-run}"
B1="${B1:-$SMOKE_ROOT/b1}"
OUT="${OUT:-$SMOKE_ROOT/b2_pilot}"
SEEDS="${SEEDS:-3}"
WORKERS="${WORKERS:-8}"
LAYER="${LAYER:-15}"
MAX_HOURS="${MAX_HOURS_X1_2:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stats) B1="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --layer) LAYER="$2"; shift 2 ;;
    --max-hours-x1-2) MAX_HOURS="$2"; shift 2 ;;
    -h|--help)
      sed -n '1,12p' "$0"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

echo "=== B2 试跑前置检查 ==="
echo "REPO=$ROOT"
echo "B1=$B1  OUT=$OUT  layer=$LAYER seeds=$SEEDS workers=$WORKERS"

need=(
  "$B1/b1_meta.json"
  "$B1/L${LAYER}_mlp_in_weights.npz"
  "$B1/L${LAYER}_mlp_in_blockstats.npz"
  "$B1/L${LAYER}_down_in_weights.npz"
  "$B1/L${LAYER}_down_in_blockstats.npz"
)
for f in "${need[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "缺少: $f" >&2
    echo "B1 产物应在测量主机；勿在无 npz 的云端代理上跑本脚本。" >&2
    exit 1
  fi
done

mkdir -p "$OUT"
python3 - <<PY
import json, shutil, os
meta=json.load(open("$B1/b1_meta.json"))
print("b1_meta:", {k: meta[k] for k in ("mult","seq_len","first_token","targets_excl","weight_dtype") if k in meta})
print("layers:", len(meta.get("layers", [])), "positions:", meta.get("positions"))
free=shutil.disk_usage("$OUT").free
print(f"可用磁盘 ≈ {free/1e9:.1f} GB（试跑输出很小；全量前再估 ~20GB 级权重）")
PY

# 可移植墙钟：不依赖 /usr/bin/time（部分镜像无 GNU time）
LOG="$OUT/train-pq.L${LAYER}.log"
TIMEF="$OUT/train-pq.L${LAYER}.time"
echo "=== train-pq 层 $LAYER（复用 b1，不重采）==="
t0="$(python3 -c 'import time; print(time.perf_counter())')"
set +e
python3 "$ROOT/scripts/llama3_stage_b.py" train-pq \
  --stats "$B1" \
  --layers "$LAYER" \
  --seeds "$SEEDS" \
  --workers "$WORKERS" \
  --out "$OUT" \
  2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e
t1="$(python3 -c 'import time; print(time.perf_counter())')"
python3 -c "print(f'elapsed {$t1 - $t0:.3f}')" | tee "$TIMEF"
echo "train-pq exit=$rc"
if [[ "$rc" -ne 0 ]]; then
  echo "试跑失败，见 $LOG" >&2
  exit "$rc"
fi

MAN="$OUT/b2_manifest.json"
if [[ ! -f "$MAN" ]]; then
  echo "缺少 $MAN" >&2
  exit 1
fi

JUDGE_ARGS=(--manifest "$MAN" --write-stamp "$OUT/GO")
if [[ -n "$MAX_HOURS" ]]; then
  JUDGE_ARGS+=(--max-hours-x1-2 "$MAX_HOURS")
fi
set +e
python3 "$ROOT/scripts/judge_b2_pilot.py" "${JUDGE_ARGS[@]}"
jrc=$?
set -e
echo "judge exit=$jrc（0=方向GO，2=NO-GO）"
echo "下一步：若 GO 且机时够，bash scripts/run_b2_full.sh --confirm-go"
exit "$jrc"
