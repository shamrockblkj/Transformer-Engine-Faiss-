#!/usr/bin/env python3
"""判读 B2 层 15 试跑产物 b2_manifest.json → GO / NO-GO。

规则对齐 contract/window_23h.md §3.1 与 contract/next_b2_plan.md：

硬门（写入 GO stamp 的唯一否决条件）
  - **gate / up / down 三个矩阵都必须** block_mse < raw_mse。
  - down **没有例外**，不因「无摸底参照」或「幅度弱」而豁免硬门。
  - 任一矩阵 block ≥ raw → NO-GO，禁止 run_b2_full.sh。

软标注（不影响硬门，只写备注）
  - gate/up 降幅相对摸底偏小 → 标「口径差」，仍可 GO。
  - down 方向过但降幅 < DOWN_WEAK → 标「效果弱」，仍可 GO，且**不**归为口径差。

另打印 ×1.2 外推小时，供人工对照剩余机时（预算超标不自动改 NO-GO）。

用法：
  python3 scripts/judge_b2_pilot.py --manifest b2_pilot/b2_manifest.json
  python3 scripts/judge_b2_pilot.py --manifest b2_pilot/b2_manifest.json --write-stamp b2_pilot/GO
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

SMOKE_REF = {"mlp.gate_proj": 0.182, "mlp.up_proj": 0.123}
# down 无摸底参照；相对改善低于此视为「幅度弱」（仍要求 >0）
DOWN_WEAK = 0.05
# gate/up 相对摸底参照的比例过低 → 口径提示（如摸底 18%，实得 <9%）
CALIBER_RATIO = 0.5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--write-stamp", default=None, help="GO 时写入此路径；NO-GO 删除若存在")
    ap.add_argument("--max-hours-x1-2", type=float, default=None,
                    help="若给出且外推×1.2 超过该值，仍可方向 GO，但预算标 BUDGET_FAIL")
    args = ap.parse_args(argv)

    with open(args.manifest, encoding="utf-8") as f:
        man = json.load(f)

    pdc = man.get("pilot_direction_check") or {}
    mats = pdc.get("matrices") or {}
    if not mats:
        # 兼容：从 matrices 现算
        for key, paths in (man.get("matrices") or {}).items():
            if "raw" in paths and "block" in paths:
                raw, blk = paths["raw"]["mse"], paths["block"]["mse"]
                mats[key] = {
                    "raw_mse": raw,
                    "block_mse": blk,
                    "relative_improve": (raw - blk) / raw if raw else float("nan"),
                    "block_better": blk < raw,
                }

    print("=== B2 试跑判读 ===")
    print(f"manifest: {args.manifest}")
    print(f"layers={man.get('layers')} seeds={man.get('seeds')} point_estimate={man.get('point_estimate')}")
    print(
        "硬门：gate/up/down 均须 block<raw（down 不豁免）。"
        "软标注：口径差(gate/up) / 效果弱(down) 不改变硬门。"
    )

    hard_ok = True
    notes = []
    hard_keys = []
    for key, row in sorted(mats.items()):
        raw = float(row["raw_mse"])
        blk = float(row["block_mse"])
        imp = float(row.get("relative_improve", (raw - blk) / raw if raw else float("nan")))
        better = bool(row.get("block_better", blk < raw))
        name = key.split(".", 1)[-1] if "." in key else key
        short = name  # mlp.gate_proj
        flag = "硬门OK" if better else "硬门FAIL"
        if not better:
            hard_ok = False
            hard_keys.append(key)
        line = f"  [{flag}] {key}: raw={raw:.6g}  block={blk:.6g}  降幅={imp:.1%}"
        tag = None
        if better and short in SMOKE_REF:
            ref = SMOKE_REF[short]
            if math.isfinite(imp) and imp < ref * CALIBER_RATIO:
                tag = "软标注·口径差（不豁免硬门；块对角MSE vs 摸底完整Σ）"
                notes.append(f"{key}: {tag} 实得{imp:.1%} 参照≈{ref:.0%}")
        if better and short.endswith("down_proj"):
            if math.isfinite(imp) and 0 < imp < DOWN_WEAK:
                tag = "软标注·效果弱（down计入硬门且已过；勿归为口径差）"
                notes.append(f"{key}: {tag} 降幅={imp:.1%}")
            elif math.isfinite(imp) and imp >= DOWN_WEAK:
                tag = "软标注·down方向过且有一定幅度（仍无摸底参照）"
        if tag:
            line += f"  → {tag}"
        print(line)

    # 以本脚本重算为准；manifest 内 pilot_direction_check.ok 应一致
    dir_ok = hard_ok
    if pdc and "ok" in pdc and bool(pdc["ok"]) != hard_ok:
        notes.append(
            f"警告：manifest.pilot_direction_check.ok={pdc['ok']} 与本脚本硬门={hard_ok} 不一致，以本脚本为准"
        )
    est = man.get("estimate_32layer_wall_hours")
    est12 = man.get("estimate_32layer_wall_hours_x1_2")
    print(f"方向硬门: {'PASS' if dir_ok else 'FAIL'}" + (
        f"（失败矩阵: {', '.join(hard_keys)}）" if hard_keys else "（gate/up/down 全部 block<raw）"
    ))
    if est is not None:
        print(f"外推 32 层: {est:.2f} h（×1.2 ≈ {est12:.2f} h）")
    if notes:
        print("备注:")
        for n in notes:
            print(f"  - {n}")

    budget_ok = True
    if args.max_hours_x1_2 is not None and est12 is not None:
        budget_ok = float(est12) <= args.max_hours_x1_2
        print(f"预算对照 max_hours_x1_2={args.max_hours_x1_2}: {'PASS' if budget_ok else 'FAIL'}")

    go = dir_ok  # 预算失败不自动否决方向 GO，但 stamp 可分开
    verdict = "GO" if go else "NO-GO"
    print(f"\n结论: {verdict}" + ("" if budget_ok else "（方向过，但×1.2外推超预算——全量前请降 seeds/减层）"))

    stamp = args.write_stamp
    if stamp:
        if go:
            os.makedirs(os.path.dirname(os.path.abspath(stamp)) or ".", exist_ok=True)
            with open(stamp, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "verdict": verdict,
                        "direction_ok": dir_ok,
                        "budget_ok": budget_ok,
                        "estimate_32layer_wall_hours_x1_2": est12,
                        "notes": notes,
                    },
                    f,
                    ensure_ascii=False,
                    indent=1,
                )
            print(f"已写 stamp: {stamp}")
        elif os.path.isfile(stamp):
            os.remove(stamp)
            print(f"已删除旧 stamp: {stamp}")

    return 0 if go else 2


if __name__ == "__main__":
    sys.exit(main())
