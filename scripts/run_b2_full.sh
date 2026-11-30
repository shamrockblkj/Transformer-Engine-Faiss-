#!/usr/bin/env bash
# B2 全量 0–31：必须显式 --confirm-go（且建议已有 b2_pilot/GO）。
#
# --confirm-go 含义：操作者确认层15试跑已通过 judge_b2_pilot 硬门
#   （gate/up/down 均 block<raw；软标注口径差/效果弱不豁免）。
# 产出 raw_weights.npz / block_weights.npz = 中位种子量化权重，供 run_b3_ppl.sh 直接注入。
#
# 用法：
#   bash scripts/run_b2_full.sh --confirm-go
#   bash scripts/run_b2_full.sh --confirm-go --seeds 2 --workers 16
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SMOKE_ROOT="${SMOKE_ROOT:-/root/sj-tmp/smoke-run}"
B1="${B1:-$SMOKE_ROOT/b1}"
OUT="${OUT:-$SMOKE_ROOT/b2}"
PILOT="${PILOT:-$SMOKE_ROOT/b2_pilot}"
SEEDS="${SEEDS:-3}"
WORKERS="${WORKERS:-16}"
CONFIRM=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --confirm-go) CONFIRM=1; shift ;;
    --stats) B1="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --pilot) PILOT="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    -h|--help) sed -n '1,10p' "$0"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

if [[ "$CONFIRM" -ne 1 ]]; then
  echo "拒绝：全量必须加 --confirm-go（先跑 run_b2_pilot.sh 并通过方向检查）。" >&2
  exit 1
fi

if [[ ! -f "$PILOT/GO" ]]; then
  echo "警告：未找到 $PILOT/GO。若你已人工确认方向通过，可继续；否则先跑试跑。" >&2
  echo -n "仍要全量？输入 YES 继续： "
  read -r ans
  [[ "$ans" == "YES" ]] || exit 1
fi

if [[ ! -f "$B1/b1_meta.json" ]]; then
  echo "缺少 $B1/b1_meta.json" >&2
  exit 1
fi

mkdir -p "$OUT"
LOG="$OUT/train-pq.full.log"
TIMEF="$OUT/train-pq.full.time"
echo "=== train-pq 全量 0-31  seeds=$SEEDS workers=$WORKERS ==="
echo "开始前请确认：磁盘够写两路径 fp16 权重（约 20GB 级）、A4 已结束、试跑方向 GO。"

# 可移植墙钟：不依赖 /usr/bin/time（部分镜像无 GNU time）
t0="$(python3 -c 'import time; print(time.perf_counter())')"
set +e
python3 "$ROOT/scripts/llama3_stage_b.py" train-pq \
  --stats "$B1" \
  --layers 0-31 \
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
  echo "全量失败，见 $LOG" >&2
  exit "$rc"
fi

# 全量硬门：写出 32×3 明细表（不只汇总布尔）；试跑 GO 仍是开跑门禁，此处归档全层结果
if [[ -f "$OUT/b2_manifest.json" ]]; then
  python3 "$ROOT/scripts/judge_b2_pilot.py" --manifest "$OUT/b2_manifest.json" \
    --write-stamp "$OUT/DIRECTION_SUMMARY" \
    --write-table-dir "$OUT" || true
  echo "硬门明细: $OUT/hardgate_32x3.md  $OUT/hardgate_32x3.csv  $OUT/hardgate_cells.json"
fi

echo "完成。权重: $OUT/raw_weights.npz  $OUT/block_weights.npz"
echo "请回传: b2_manifest.json、hardgate_32x3.*、train-pq.full.time（实际墙钟）"
echo "下一步: bash scripts/run_b3_ppl.sh"
