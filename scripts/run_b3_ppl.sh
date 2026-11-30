#!/usr/bin/env bash
# B3：三版本 WikiText-2 test 困惑度（fp16 / raw / block）。
# 用法：
#   export SMOKE_ROOT=/root/sj-tmp/smoke-run MODEL=/root/sj-tmp/models/Meta-Llama-3-8B
#   bash scripts/run_b3_ppl.sh
#   bash scripts/run_b3_ppl.sh --weights-dir $SMOKE_ROOT/b2 --eval-jsonl .../wikitext2_test.jsonl
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SMOKE_ROOT="${SMOKE_ROOT:-/root/sj-tmp/smoke-run}"
MODEL="${MODEL:-/root/sj-tmp/models/Meta-Llama-3-8B}"
WDIR="${WDIR:-$SMOKE_ROOT/b2}"
OUT="${OUT:-$SMOKE_ROOT/b3}"
EVAL_JSONL="${EVAL_JSONL:-$SMOKE_ROOT/b1-corpus/wikitext2_test.jsonl}"
SEQ_LEN="${SEQ_LEN:-2048}"
DEVICE="${DEVICE:-cuda}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --weights-dir) WDIR="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --eval-jsonl) EVAL_JSONL="$2"; shift 2 ;;
    --seq-len) SEQ_LEN="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    -h|--help) sed -n '1,12p' "$0"; exit 0 ;;
    *) echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$OUT"
for f in "$EVAL_JSONL"; do
  [[ -f "$f" ]] || { echo "缺少 $f（WikiText-2 test jsonl）" >&2; exit 1; }
done
[[ -d "$MODEL" || -f "$MODEL" ]] || { echo "缺少模型 $MODEL" >&2; exit 1; }

run_one() {
  local ver="$1" weights="${2:-}"
  local outj="$OUT/${ver}.json"
  local extra=()
  [[ -n "$weights" ]] && extra+=(--weights "$weights")
  echo "=== PPL $ver ==="
  python3 "$ROOT/scripts/llama3_stage_b.py" ppl \
    --model "$MODEL" \
    --eval-jsonl "$EVAL_JSONL" \
    --seq-len "$SEQ_LEN" \
    --device "$DEVICE" \
    --version "$ver" \
    --out "$outj" \
    "${extra[@]}"
}

run_one fp16
[[ -f "$WDIR/raw_weights.npz" ]] || { echo "缺少 $WDIR/raw_weights.npz" >&2; exit 1; }
[[ -f "$WDIR/block_weights.npz" ]] || { echo "缺少 $WDIR/block_weights.npz" >&2; exit 1; }
run_one raw "$WDIR/raw_weights.npz"
run_one block "$WDIR/block_weights.npz"

python3 - <<PY
import json, os
out = "$OUT"
rows = {}
for ver in ("fp16", "raw", "block"):
    p = os.path.join(out, f"{ver}.json")
    rows[ver] = json.load(open(p))
base = rows["fp16"]["ppl"]
print("=== B3 分流对照（T_ok=1.0 T_fail=3.0，绝对点 ΔPPL）===")
summary = {"fp16_ppl": base, "deltas": {}, "T_ok": 1.0, "T_fail": 3.0}
for ver in ("raw", "block"):
    d = rows[ver]["ppl"] - base
    summary["deltas"][ver] = d
    print(f"  {ver}: ppl={rows[ver]['ppl']:.4f}  Δ={d:+.4f}")
blk = summary["deltas"]["block"]
raw = summary["deltas"]["raw"]
if blk <= 1.0:
    route = "块白化可接受（≤T_ok），继续主线"
elif raw > 3.0 and blk > 3.0:
    route = "双崩（>T_fail），先微调/改码本，不急低秩正式复测"
else:
    route = "中间地带：主线仍优先块白化与 down 码本；低秩是否重开看 A4/后续"
summary["route"] = route
print("分流建议:", route)
print("（脚注：不得写成「B 已证明低秩不行」——见 phase_a.md）")
with open(os.path.join(out, "shunt_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("写入", os.path.join(out, "shunt_summary.json"))
PY
