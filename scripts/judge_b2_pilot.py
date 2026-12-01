#!/usr/bin/env python3
"""判读 B2 试跑/全量产物 b2_manifest.json → GO / NO-GO，并写出逐层×矩阵硬门明细。

规则对齐 contract/window_23h.md §3.1 与 contract/next_b2_plan.md：

硬门（写入 GO stamp 的唯一否决条件）
  - **每一个** gate / up / down 矩阵都必须 block_mse < raw_mse。
  - down **没有例外**，不因「无摸底参照」或「幅度弱」而豁免硬门。
  - 全量时共 32 层 × 3 矩阵 = **96 个判定点**；任一失败 → 汇总 FAIL。
  - 禁止只看汇总布尔值：必须保留「层 × 矩阵」明细表。

软标注（不影响硬门，只写备注）
  - gate/up 降幅相对摸底偏小 → 标「口径差」，仍可 GO。
  - down 方向过但降幅 < DOWN_WEAK → 标「效果弱」，仍可 GO，且**不**归为口径差。

另打印 ×1.2 外推小时，供人工对照剩余机时（预算超标不自动改 NO-GO）。

用法：
  python3 scripts/judge_b2_pilot.py --manifest b2_pilot/b2_manifest.json --write-stamp b2_pilot/GO
  python3 scripts/judge_b2_pilot.py --manifest b2/b2_manifest.json \\
      --write-stamp b2/DIRECTION_SUMMARY --write-table-dir b2/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

SMOKE_REF = {"mlp.gate_proj": 0.182, "mlp.up_proj": 0.123}
DOWN_WEAK = 0.05
CALIBER_RATIO = 0.5

KIND_ORDER = ("gate_proj", "up_proj", "down_proj")
KIND_COL = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
_KEY_RE = re.compile(r"^L(\d+)\.(.+)$")


def _parse_key(key: str) -> tuple[int | None, str]:
    m = _KEY_RE.match(key)
    if not m:
        return None, key
    return int(m.group(1)), m.group(2)


def _collect_mats(man: dict) -> dict:
    pdc = man.get("pilot_direction_check") or {}
    mats = dict(pdc.get("matrices") or {})
    # 始终用 manifest.matrices 补全/覆盖，避免只剩汇总、丢层
    for key, paths in (man.get("matrices") or {}).items():
        if "raw" not in paths or "block" not in paths:
            continue
        raw, blk = paths["raw"]["mse"], paths["block"]["mse"]
        mats[key] = {
            "raw_mse": raw,
            "block_mse": blk,
            "relative_improve": (raw - blk) / raw if raw else float("nan"),
            "block_better": blk < raw,
            "raw_seed": paths["raw"].get("seed"),
            "block_seed": paths["block"].get("seed"),
        }
    return mats


def _write_tables(table_dir: str, mats: dict, layers: list[int]) -> tuple[str, str, str]:
    os.makedirs(table_dir, exist_ok=True)
    csv_path = os.path.join(table_dir, "hardgate_32x3.csv")
    md_path = os.path.join(table_dir, "hardgate_32x3.md")
    json_path = os.path.join(table_dir, "hardgate_cells.json")

    # cell[(layer, kind)] = row
    cells: dict[tuple[int, str], dict] = {}
    for key, row in mats.items():
        layer, short = _parse_key(key)
        if layer is None:
            continue
        kind = short.split(".")[-1] if "." in short else short
        cells[(layer, kind)] = {"key": key, **row}

    if not layers:
        layers = sorted({ly for ly, _ in cells})

    fieldnames = [
        "layer",
        "gate_ok", "gate_raw", "gate_block", "gate_improve",
        "up_ok", "up_raw", "up_block", "up_improve",
        "down_ok", "down_raw", "down_block", "down_improve",
        "row_ok",
    ]
    rows_out = []
    for ly in layers:
        rec = {"layer": ly}
        row_ok = True
        for kind in KIND_ORDER:
            col = KIND_COL[kind]
            cell = cells.get((ly, kind))
            if cell is None:
                rec[f"{col}_ok"] = ""
                rec[f"{col}_raw"] = ""
                rec[f"{col}_block"] = ""
                rec[f"{col}_improve"] = ""
                row_ok = False
                continue
            ok = bool(cell.get("block_better", float(cell["block_mse"]) < float(cell["raw_mse"])))
            imp = float(cell.get("relative_improve", float("nan")))
            rec[f"{col}_ok"] = "OK" if ok else "FAIL"
            rec[f"{col}_raw"] = float(cell["raw_mse"])
            rec[f"{col}_block"] = float(cell["block_mse"])
            rec[f"{col}_improve"] = imp
            if not ok:
                row_ok = False
        rec["row_ok"] = "OK" if row_ok else "FAIL"
        rows_out.append(rec)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in rows_out:
            w.writerow(rec)

    lines = [
        "# 硬门明细：层 × 矩阵（block < raw）",
        "",
        "| layer | gate | up | down | 行 |",
        "|---:|---|---|---|---|",
    ]
    for rec in rows_out:
        def cell(col: str) -> str:
            ok = rec[f"{col}_ok"]
            if ok == "":
                return "—"
            imp = rec[f"{col}_improve"]
            try:
                pct = f"{float(imp):.1%}"
            except (TypeError, ValueError):
                pct = "?"
            mark = "✓" if ok == "OK" else "✗"
            return f"{mark} {pct}"

        lines.append(
            f"| {rec['layer']} | {cell('gate')} | {cell('up')} | {cell('down')} | {rec['row_ok']} |"
        )
    lines.append("")
    lines.append("单元格：✓/✗ = 硬门是否 block<raw；百分比 = relative_improve。缺测记 —。")
    lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    detail = {
        "n_layers": len(layers),
        "n_cells": len(cells),
        "expected_cells": len(layers) * 3,
        "cells": {
            f"L{ly}.{kind}": {
                "key": cells[(ly, kind)]["key"],
                "raw_mse": float(cells[(ly, kind)]["raw_mse"]),
                "block_mse": float(cells[(ly, kind)]["block_mse"]),
                "relative_improve": float(cells[(ly, kind)].get("relative_improve", float("nan"))),
                "block_better": bool(
                    cells[(ly, kind)].get(
                        "block_better",
                        float(cells[(ly, kind)]["block_mse"]) < float(cells[(ly, kind)]["raw_mse"]),
                    )
                ),
            }
            for ly, kind in sorted(cells)
        },
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=1)

    return csv_path, md_path, json_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--write-stamp", default=None, help="GO 时写入此路径；NO-GO 删除若存在")
    ap.add_argument(
        "--write-table-dir",
        default=None,
        help="写出 hardgate_32x3.csv / .md / hardgate_cells.json；默认与 stamp 或 manifest 同目录",
    )
    ap.add_argument("--max-hours-x1-2", type=float, default=None,
                    help="若给出且外推×1.2 超过该值，仍可方向 GO，但预算标 BUDGET_FAIL")
    args = ap.parse_args(argv)

    with open(args.manifest, encoding="utf-8") as f:
        man = json.load(f)

    pdc = man.get("pilot_direction_check") or {}
    mats = _collect_mats(man)
    layers = list(man.get("layers") or [])
    if not layers:
        layers = sorted({ly for k in mats if (ly := _parse_key(k)[0]) is not None})

    print("=== B2 硬门判读 ===")
    print(f"manifest: {args.manifest}")
    print(f"layers={man.get('layers')} seeds={man.get('seeds')} point_estimate={man.get('point_estimate')}")
    print(
        f"硬门粒度：共 {len(mats)} 个矩阵判定点"
        f"（期望约 {len(layers)} 层 × 3 = {len(layers) * 3}）；"
        "gate/up/down 均须 block<raw（down 不豁免）。"
        "软标注：口径差(gate/up) / 效果弱(down) 不改变硬门。"
    )

    hard_ok = True
    notes = []
    hard_keys = []
    fail_by_kind = {"gate_proj": 0, "up_proj": 0, "down_proj": 0}
    for key, row in sorted(mats.items(), key=lambda kv: (_parse_key(kv[0])[0] or -1, kv[0])):
        raw = float(row["raw_mse"])
        blk = float(row["block_mse"])
        imp = float(row.get("relative_improve", (raw - blk) / raw if raw else float("nan")))
        better = bool(row.get("block_better", blk < raw))
        _layer, short = _parse_key(key)
        kind = short.split(".")[-1] if "." in short else short
        flag = "硬门OK" if better else "硬门FAIL"
        if not better:
            hard_ok = False
            hard_keys.append(key)
            if kind in fail_by_kind:
                fail_by_kind[kind] += 1
        line = f"  [{flag}] {key}: raw={raw:.6g}  block={blk:.6g}  降幅={imp:.1%}"
        tag = None
        smoke_key = short if short in SMOKE_REF else (f"mlp.{kind}" if f"mlp.{kind}" in SMOKE_REF else None)
        if better and smoke_key in SMOKE_REF:
            ref = SMOKE_REF[smoke_key]
            if math.isfinite(imp) and imp < ref * CALIBER_RATIO:
                tag = "软标注·口径差（不豁免硬门；块对角MSE vs 摸底完整Σ）"
                notes.append(f"{key}: {tag} 实得{imp:.1%} 参照≈{ref:.0%}")
        if better and kind == "down_proj":
            if math.isfinite(imp) and 0 < imp < DOWN_WEAK:
                tag = "软标注·效果弱（down计入硬门且已过；勿归为口径差）"
                notes.append(f"{key}: {tag} 降幅={imp:.1%}")
            elif math.isfinite(imp) and imp >= DOWN_WEAK:
                tag = "软标注·down方向过且有一定幅度（仍无摸底参照）"
        if tag:
            line += f"  → {tag}"
        print(line)

    table_dir = args.write_table_dir
    if table_dir is None:
        if args.write_stamp:
            table_dir = os.path.dirname(os.path.abspath(args.write_stamp)) or "."
        else:
            table_dir = os.path.dirname(os.path.abspath(args.manifest)) or "."
    csv_path, md_path, json_path = _write_tables(table_dir, mats, layers)
    print(f"硬门明细表: {md_path}")
    print(f"硬门 CSV:   {csv_path}")
    print(f"硬门 JSON:  {json_path}")

    # 打印紧凑 32×3 预览（与 md 同内容）
    print("\n=== 硬门矩阵预览（层 × gate/up/down）===")
    with open(md_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("|"):
                print(line.rstrip())

    dir_ok = hard_ok
    if pdc and "ok" in pdc and bool(pdc["ok"]) != hard_ok:
        notes.append(
            f"警告：manifest.pilot_direction_check.ok={pdc['ok']} 与本脚本硬门={hard_ok} 不一致，以本脚本为准"
        )
    n_fail = len(hard_keys)
    n_total = len(mats)
    est = man.get("estimate_32layer_wall_hours")
    est12 = man.get("estimate_32layer_wall_hours_x1_2")
    print(
        f"\n方向硬门: {'PASS' if dir_ok else 'FAIL'}"
        f"（{n_total - n_fail}/{n_total} 通过"
        + (f"；失败: {', '.join(hard_keys)}" if hard_keys else "；gate/up/down 全部 block<raw")
        + "）"
    )
    if n_fail:
        print(
            "失败按矩阵类型计数: "
            + ", ".join(f"{k}={v}" for k, v in fail_by_kind.items() if v)
        )
    if est is not None:
        print(f"外推 32 层: {est:.2f} h（×1.2 ≈ {est12:.2f} h）")
    wall = man.get("wall_seconds")
    if wall is not None:
        print(f"本跑 wall_seconds: {wall}（≈ {float(wall) / 3600.0:.3f} h）")
    if notes:
        print("备注:")
        for n in notes:
            print(f"  - {n}")

    budget_ok = True
    if args.max_hours_x1_2 is not None and est12 is not None:
        budget_ok = float(est12) <= args.max_hours_x1_2
        print(f"预算对照 max_hours_x1_2={args.max_hours_x1_2}: {'PASS' if budget_ok else 'FAIL'}")

    go = dir_ok
    verdict = "GO" if go else "NO-GO"
    print(f"\n结论: {verdict}" + ("" if budget_ok else "（方向过，但×1.2外推超预算——全量前请降 seeds/减层）"))
    print("注意：汇总布尔值不能替代明细表；请保留 hardgate_32x3.*。")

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
                        "n_matrices": n_total,
                        "n_fail": n_fail,
                        "fail_keys": hard_keys,
                        "fail_by_kind": fail_by_kind,
                        "estimate_32layer_wall_hours_x1_2": est12,
                        "wall_seconds": wall,
                        "hardgate_table_md": md_path,
                        "hardgate_table_csv": csv_path,
                        "hardgate_cells_json": json_path,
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
        # NO-GO 仍保留明细表，便于定位哪一层哪一矩阵失败
        if not go:
            print(f"NO-GO 仍保留明细: {md_path}")

    return 0 if go else 2


if __name__ == "__main__":
    sys.exit(main())
