#!/usr/bin/env python3
"""阶段 B 精简流水线（23h 窗口）：块对角采集 → raw/块白化 PQ → 困惑度。

子命令
  collect-block  B1：一次前向采 32 层 FFN 激活的块对角 Σ（不存完整 d×d）+ 权重
                 目标 token=mult×各位置 in_features（down_in=mult×14336），不是×4096
  check-corpus   重跑前：按 down_in 核语料量 + cal/eval 文档哈希隔离（可选对照 ppl test 路径）
  train-pq       B2：只训 raw 与块白化；跳过选 ε / 校准扫描 / lowrank；多种子进程池并行
  ppl            B3：WikiText-2 test 标准因果 LM 困惑度（注入 train-pq 按中位规则写出的 npz）
  selftest       无 GPU / 无模型的合成自检

口径见 contract/phase_a.md 与 contract/window_23h.md。
B2 全量前必须先 --layers 15 试跑：先过块白化相对 raw 的方向检查，再看 ×1.2 外推耗时。
A4 真正结束后才开 train-pq（勿与 A4 抢 CPU）。PPL 只用 manifest 按 MSE 中位选出的权重。
详见 contract/window_23h.md §3。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable

import numpy as np

try:
    import faiss
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False

D_SUB = 4
BLOCK_EPS = 1e-6
MAX_PPC = 256
FFN_POS = {
    "mlp_in": ("mlp.gate_proj", ["mlp.gate_proj", "mlp.up_proj"]),
    "down_in": ("mlp.down_proj", ["mlp.down_proj"]),
}
# Llama 3 8B：目标 token = mult×d，必须按各位置真实 in_features，不能只用 mlp_in 的 4096
EXPECTED_IN_FEATURES = {"mlp_in": 4096, "down_in": 14336}


# ======================= 块对角累加（B1） =======================
class BlockAccum:
    """只累加每块 4×4 的 Σ xxᵀ，内存 O(d·d_sub)，不是 O(d²)。"""

    def __init__(self, d: int, d_sub: int, target_n: int, zeros, to_np, chunk: int = 512):
        if d % d_sub != 0:
            raise ValueError(f"d={d} 不能被 d_sub={d_sub} 整除")
        self.d, self.d_sub, self.nb = d, d_sub, d // d_sub
        self.target_n = int(target_n)
        self.B = zeros((self.nb, d_sub, d_sub))
        self.n = 0
        self.to_np = to_np
        self.chunk = int(chunk)
        self.skip_first = True  # 与摸底 excl 一致：每条序列丢掉首 token

    @property
    def done(self):
        return self.n >= self.target_n

    def add_seq(self, x):
        if self.done or len(x) == 0:
            return
        start = 1 if self.skip_first and len(x) > 1 else 0
        i = start
        while i < len(x) and not self.done:
            j = min(len(x), i + self.chunk, i + (self.target_n - self.n))
            b = x[i:j]
            if hasattr(b, "float"):
                b = b.float()
            else:
                b = np.asarray(b, np.float32)
            t = b.shape[0]
            blocks = b.reshape(t, self.nb, self.d_sub)
            if hasattr(blocks, "permute"):
                # torch: (T, nb, ds) → (nb, T, ds)
                bt = blocks.permute(1, 0, 2).float()
                self.B += bt.transpose(1, 2).double() @ bt.double()
            else:
                bt = np.asarray(blocks, np.float64).transpose(1, 0, 2)
                self.B += np.einsum("ntd,nte->nde", bt, bt)
            self.n += j - i
            i = j

    def mean_blocks(self) -> np.ndarray:
        B = np.asarray(self.to_np(self.B), np.float64)
        return B / max(self.n, 1)


def _get_mod(layer, path: str):
    m = layer
    for p in path.split("."):
        m = getattr(m, p)
    return m


def _iter_docs(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line).get("text", "")
            if t.strip():
                yield t


def count_collect_tokens(tok, path, seq_len, min_len):
    """与 collect-block 相同切段规则，统计可累加 token（含 BOS；BlockAccum 会再丢掉每段首 token）。"""
    n_tok, n_seq, n_usable = 0, 0, 0
    L = seq_len - 1
    for text in _iter_docs(path):
        ids = tok(text, add_special_tokens=False).input_ids
        for s in range(0, len(ids), L):
            chunk = ids[s : s + L]
            if len(chunk) < min_len:
                continue
            tlen = 1 + len(chunk)  # +BOS
            n_tok += tlen
            n_seq += 1
            n_usable += max(tlen - 1, 0)  # excl 首 token
    return dict(tokens_with_bos=n_tok, sequences=n_seq, usable_excl_first=n_usable)


def b1_targets(mult, positions, dims=None):
    """每层每位置目标累加 token（excl 后）= mult × 该位置 in_features。

    层间一次前向喂全部 hook，墙钟/语料由 **max(目标)** 决定——有 down_in 时是
    mult×14336，绝不能写成草稿里的 mult×4096（只按 mlp_in 折算）。
    """
    dims = dims or EXPECTED_IN_FEATURES
    out = {}
    for pos in positions:
        if pos not in dims:
            raise ValueError(f"未知 position {pos}")
        out[pos] = int(mult * dims[pos])
    return out


def doc_text_hash(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def load_doc_hashes(path: str) -> list[tuple[str, str]]:
    """返回 [(hash, 预览), ...]，按文件顺序。"""
    rows = []
    for text in _iter_docs(path):
        rows.append((doc_text_hash(text), text[:80].replace("\n", " ")))
    return rows


def check_corpus_isolation(cal_path, eval_path, ppl_test_path=None):
    """核对 cal↔eval 文档哈希不重叠；可选提醒 ppl 用 test 而非 eval 文件。"""
    cal = load_doc_hashes(cal_path)
    ev = load_doc_hashes(eval_path)
    cal_h = {h for h, _ in cal}
    ev_h = {h for h, _ in ev}
    overlap = cal_h & ev_h
    report = {
        "cal_docs": len(cal),
        "eval_docs": len(ev),
        "cal_unique": len(cal_h),
        "eval_unique": len(ev_h),
        "overlap_exact_docs": len(overlap),
        "cal_internal_dupes": len(cal) - len(cal_h),
        "eval_internal_dupes": len(ev) - len(ev_h),
        "ok": len(overlap) == 0 and len(cal) == len(cal_h) and len(ev) == len(ev_h),
    }
    if ppl_test_path:
        same_as_eval = os.path.samefile(eval_path, ppl_test_path) if (
            os.path.isfile(eval_path) and os.path.isfile(ppl_test_path)
        ) else (os.path.abspath(eval_path) == os.path.abspath(ppl_test_path))
        report["ppl_test_path"] = ppl_test_path
        report["eval_is_same_file_as_ppl_test"] = bool(same_as_eval)
        if same_as_eval:
            report["ok"] = False
            report["ppl_isolation_error"] = (
                "激活 eval 与 ppl 的 WikiText-2 test 是同一文件；"
                "eval 须用 train，ppl 须用 test。"
            )
    return report


def cmd_check_corpus(args):
    """重跑 B1 前：语料量（按 down_in）+ cal/eval 哈希隔离 + 可选 ppl test 路径。"""
    targets = b1_targets(args.mult, args.positions)
    need = max(targets.values())
    need_rec = int(need * args.margin)
    print(f"位置目标 token（excl）: {targets}")
    print(f"预检门槛 need=max= {need}；建议备料 need×{args.margin}= {need_rec}")
    assert targets.get("down_in", 0) >= targets.get("mlp_in", 0), (
        "down_in 目标必须 ≥ mlp_in；若相反说明仍按 4096 折算，逻辑错误"
    )

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model) if args.model else None
    if tok is None:
        raise SystemExit("check-corpus 需要 --model 以按分词器统计 usable token")

    for split, path in (("cal", args.cal), ("eval", args.eval)):
        st = count_collect_tokens(tok, path, args.seq_len, args.min_len)
        ok = st["usable_excl_first"] >= need
        flag = "OK" if ok else "FAIL"
        print(
            f"  [{flag}] {split}: usable_excl={st['usable_excl_first']}  "
            f"序列={st['sequences']}  建议≥{need_rec}"
        )
        if not ok:
            raise SystemExit(f"{split} 未达 down_in 目标 {need}")

    iso = check_corpus_isolation(args.cal, args.eval, args.ppl_test)
    print(json.dumps({"isolation": iso}, ensure_ascii=False, indent=1))
    if not iso["ok"]:
        raise SystemExit("语料隔离检查未通过：见上方 isolation 字段")
    print(
        "check-corpus 通过：量够（按 down_in）且 cal∩eval 文档哈希为空。"
        "（C4 与 WikiText-2 跨语料库，不做正文互查；--ppl-test 只防与激活 eval 同文件。）",
        flush=True,
    )
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {"targets": targets, "need": need, "need_recommended": need_rec, "isolation": iso},
                f, ensure_ascii=False, indent=1,
            )


def estimate_weight_bytes(n_layers, positions, dtype_bytes=2):
    """gate/up: 14336×4096；down: 4096×14336。"""
    per = 0
    if "mlp_in" in positions:
        per += 2 * 14336 * 4096 * dtype_bytes
    if "down_in" in positions:
        per += 4096 * 14336 * dtype_bytes
    return per * n_layers


def collect_block(args):
    import shutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.bos_token_id is None:
        raise RuntimeError("分词器没有 bos_token_id")

    positions = list(args.positions)
    layers = list(args.layers)
    targets = b1_targets(args.mult, positions)
    need = max(targets.values())
    if "down_in" in targets and "mlp_in" in targets and targets["down_in"] <= targets["mlp_in"]:
        raise SystemExit(
            f"内部错误：down_in 目标 {targets['down_in']} 应大于 mlp_in {targets['mlp_in']}；"
            f"禁止只用 mult×4096。"
        )
    print(
        f"B1 目标（excl 后）= mult×各位置 d：{targets} → 语料需 usable≥{need} "
        f"（有 down_in 时即 mult×{EXPECTED_IN_FEATURES['down_in']}，不是×4096）。"
        f"层数={len(layers)} 只增加 hook，不倍增 token。",
        flush=True,
    )

    iso = check_corpus_isolation(args.cal, args.eval, getattr(args, "ppl_test", None))
    print(
        f"  隔离预检：cal_docs={iso['cal_docs']} eval_docs={iso['eval_docs']} "
        f"overlap={iso['overlap_exact_docs']} "
        f"cal_dupes={iso['cal_internal_dupes']} eval_dupes={iso['eval_internal_dupes']}",
        flush=True,
    )
    if not iso["ok"]:
        raise SystemExit(
            "cal/eval 文档哈希隔离未通过（有重叠或文件内重复，或与 ppl test 同文件）。"
            "扩语料后请跑 check-corpus 或保证顺序追加的文档哈希不撞车。"
        )

    # 先预检语料量，避免加载权重写盘后再因语料失败
    for split, path in (("cal", args.cal), ("eval", args.eval)):
        stats = count_collect_tokens(tok, path, args.seq_len, args.min_len)
        print(
            f"  预检 {split} ({path}): 序列={stats['sequences']}  "
            f"usable_excl={stats['usable_excl_first']}  含BOS={stats['tokens_with_bos']}",
            flush=True,
        )
        if stats["usable_excl_first"] < need:
            raise SystemExit(
                f"{split} 语料不够：usable_excl={stats['usable_excl_first']} < 需要 {need} "
                f"（由 down_in 的 mult×14336={args.mult * EXPECTED_IN_FEATURES['down_in']} 决定，"
                f"不是 mlp_in 的 mult×4096={args.mult * EXPECTED_IN_FEATURES['mlp_in']}）。"
                f"请从 C4 train / WikiText-2 train 再切，使 cal/eval 各至少 ~{int(need * 1.2)} usable；"
                f"扩完后务必 check-corpus 做哈希去重。"
            )

    w_bytes = estimate_weight_bytes(len(layers), positions, dtype_bytes=2)
    out_abs = os.path.abspath(args.out)
    disk_path = out_abs if os.path.isdir(out_abs) else (os.path.dirname(out_abs) or ".")
    free = shutil.disk_usage(disk_path).free
    print(
        f"权重落盘预估（fp16）≈ {w_bytes/1e9:.1f} GB；当前可用磁盘 ≈ {free/1e9:.1f} GB。"
        f"若不足，先删未完成的 b1/ 或不需要的大文件再跑。",
        flush=True,
    )
    if free < w_bytes * 1.15:
        raise SystemExit(
            f"磁盘可能不够写权重：需要约 {w_bytes/1e9:.1f} GB，可用 {free/1e9:.1f} GB。"
        )

    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device
    ).eval()
    layers_m = model.model.layers
    os.makedirs(args.out, exist_ok=True)
    dev = next(model.parameters()).device
    zeros = lambda s: torch.zeros(s, dtype=torch.float64, device=dev)
    to_np = lambda t: t.detach().cpu().numpy()

    # 用真实 in_features 再钉死目标（防止 EXPECTED_* 与检查点不一致）
    measured = {}
    for pos in positions:
        d = _get_mod(layers_m[layers[0]], FFN_POS[pos][0]).in_features
        measured[pos] = int(d)
        if d != EXPECTED_IN_FEATURES[pos]:
            raise RuntimeError(
                f"{pos} in_features={d}，与冻结的 {EXPECTED_IN_FEATURES[pos]} 不一致"
            )
    live_targets = b1_targets(args.mult, positions, dims=measured)
    if live_targets != targets:
        raise RuntimeError(f"目标不一致：预检 {targets} vs 模块 {live_targets}")
    print(
        f"已核对模块 d={measured}；累加器目标=mult×d → {live_targets} "
        f"（down_in 累加器要采满 {live_targets.get('down_in', '—')}，不是 {args.mult * 4096}）",
        flush=True,
    )

    for l in layers:
        for pos in positions:
            ws = {
                name: _get_mod(layers_m[l], name).weight.detach().to(torch.float16).cpu().numpy()
                for name in FFN_POS[pos][1]
            }
            np.savez(os.path.join(args.out, f"L{l}_{pos}_weights.npz"), **ws)
    print(f"已写 {len(layers)} 层权重（fp16）", flush=True)

    meta = {
        "d_sub": D_SUB,
        "block_eps": BLOCK_EPS,
        "mult": args.mult,
        "seq_len": args.seq_len,
        "layers": layers,
        "positions": positions,
        "first_token": "excl",
        "targets_excl": targets,
        "weight_dtype": "float16",
        "note": "只存块对角 Σ；用于 B2 raw/块白化，不做低秩",
    }
    results = {}
    for split, path in (("cal", args.cal), ("eval", args.eval)):
        accs, hooks = {}, []
        for l in layers:
            for pos in positions:
                mod = _get_mod(layers_m[l], FFN_POS[pos][0])
                d = mod.in_features
                # 关键：按该 hook 模块的 in_features，down_in 为 14336 而非 4096
                target = int(args.mult * d)
                if target != live_targets[pos]:
                    raise RuntimeError(f"L{l}_{pos} 目标 {target} != {live_targets[pos]}")
                acc = BlockAccum(d, D_SUB, target, zeros, to_np, chunk=args.accum_chunk)
                slot = {"acc": acc}

                def make_hook(slot):
                    def hook(_m, inp):
                        x = inp[0] if isinstance(inp, (tuple, list)) else inp
                        for b in range(x.shape[0]):
                            slot["acc"].add_seq(x[b])
                    return hook

                hooks.append(mod.register_forward_pre_hook(make_hook(slot)))
                accs[(l, pos)] = acc
        t0, n_seq = time.time(), 0
        with torch.no_grad():
            for text in _iter_docs(path):
                ids = tok(text, add_special_tokens=False).input_ids
                L = args.seq_len - 1
                for s in range(0, len(ids), L):
                    chunk = ids[s : s + L]
                    if len(chunk) < args.min_len:
                        continue
                    token_ids = [tok.bos_token_id] + chunk
                    model(torch.tensor([token_ids], device=dev), use_cache=False)
                    n_seq += 1
                    if all(a.done for a in accs.values()):
                        break
                if all(a.done for a in accs.values()):
                    break
        for h in hooks:
            h.remove()
        undone = [(k, acc.n, acc.target_n) for k, acc in accs.items() if not acc.done]
        if undone:
            detail = ", ".join(f"{k}:有{n}/{tgt}" for k, n, tgt in undone[:8])
            more = "" if len(undone) <= 8 else f" …共{len(undone)}个"
            raise RuntimeError(
                f"{split} 语料不足，未采满 {len(undone)} 个累加器（示例 {detail}{more}）。"
                f"需要 usable≥{need}；请加长 jsonl 后重跑。"
            )
        print(f"[{split}] {n_seq} 条序列，{time.time() - t0:.0f}s", flush=True)
        for (l, pos), acc in accs.items():
            results.setdefault((l, pos), {})[split] = {
                "blocks": acc.mean_blocks(),
                "n": acc.n,
                "d": acc.d,
            }

    for (l, pos), splits in results.items():
        payload = {}
        for split, ent in splits.items():
            payload[f"{split}_blocks"] = ent["blocks"]
            payload[f"{split}_n"] = np.array(ent["n"])
            payload[f"{split}_d"] = np.array(ent["d"])
        np.savez(os.path.join(args.out, f"L{l}_{pos}_blockstats.npz"), **payload)
    with open(os.path.join(args.out, "b1_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("保存到", args.out, flush=True)


# ======================= 白化 / PQ（B2） =======================
def block_mats_from_blocks(B: np.ndarray, eps_rel: float = BLOCK_EPS):
    """B: (nb, ds, ds) 已是块 Σ。"""
    B = 0.5 * (B + B.transpose(0, 2, 1))
    nb, d_sub, _ = B.shape
    w0 = np.linalg.eigvalsh(B)
    eps = eps_rel * np.trace(B, axis1=1, axis2=2) / d_sub
    w, V = np.linalg.eigh(B + eps[:, None, None] * np.eye(d_sub))
    w = np.maximum(w, eps[:, None])
    Sh = np.einsum("bij,bj,bkj->bik", V, w ** 0.5, V)
    Sih = np.einsum("bij,bj,bkj->bik", V, w ** -0.5, V)
    return Sh.astype(np.float64), Sih.astype(np.float64), dict(clipped=int((w0[:, 0] < eps).sum()))


def apply_b(W: np.ndarray, M: np.ndarray) -> np.ndarray:
    r, d = W.shape
    nb, ds, _ = M.shape
    return np.einsum("rbi,bij->rbj", W.reshape(r, nb, ds), M).reshape(r, d)


def pq_recon(Z: np.ndarray, d_sub: int, k: int, seed: int, niter: int) -> np.ndarray:
    Z = np.ascontiguousarray(Z, np.float32)
    n, D = Z.shape
    M = D // d_sub
    if HAVE_FAISS:
        if hasattr(faiss, "omp_set_num_threads"):
            faiss.omp_set_num_threads(1)
        pq = faiss.ProductQuantizer(D, M, int(round(math.log2(k))))
        pq.cp.seed = int(seed)
        pq.cp.niter = int(niter)
        pq.cp.max_points_per_centroid = MAX_PPC
        pq.train(Z)
        return pq.decode(pq.compute_codes(Z)).astype(np.float64)
    rng = np.random.default_rng(seed)
    z = Z.reshape(n, M, d_sub).transpose(1, 0, 2).astype(np.float64)
    C = np.stack([zm[rng.choice(n, k, replace=False)] for zm in z])
    eye = np.eye(k)
    for it in range(niter + 1):
        a = ((z[:, :, None, :] - C[:, None]) ** 2).sum(-1).argmin(-1)
        if it == niter:
            break
        oh = eye[a]
        cnt = oh.sum(1)
        C = np.where(
            cnt[..., None] > 0,
            np.einsum("mnk,mnd->mkd", oh, z) / np.maximum(cnt, 1)[..., None],
            C,
        )
    rec = np.take_along_axis(C, np.repeat(a[..., None], d_sub, -1), 1)
    return rec.transpose(1, 0, 2).reshape(n, D)


def mse_blocks(W: np.ndarray, Wh: np.ndarray, B: np.ndarray) -> float:
    """样本外输出 MSE 的块对角近似：(1/rows) Σ_b δ_b Σ_b δ_bᵀ。"""
    dW = (Wh - W).reshape(W.shape[0], B.shape[0], B.shape[1])
    # einsum: r,b,i ; b,i,j ; r,b,j
    return float(np.einsum("rbi,bij,rbj->", dW, B, dW) / len(W))


@dataclass(frozen=True)
class PQJob:
    key: str          # L15.mlp.gate_proj
    path: str         # raw | block
    seed: int
    weight_file: str
    weight_name: str
    block_file: str
    k: int
    niter: int
    d_sub: int
    tmp_dir: str
    save_weight: bool = False  # 仅中位种子落盘；扫描阶段只算 mse，避免 seeds×43GB 峰值


def _train_one(job: PQJob) -> dict:
    """方案 A：量化权重落盘给 ppl 注入。扫描阶段不存 Wh；中位种子再跑一次并存 fp16。"""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    t0 = time.time()
    W = np.load(job.weight_file)[job.weight_name].astype(np.float64)
    st = np.load(job.block_file)
    B_cal = st["cal_blocks"].astype(np.float64)
    B_eval = st["eval_blocks"].astype(np.float64)
    if job.path == "raw":
        Wh = pq_recon(W, job.d_sub, job.k, job.seed, job.niter)
    elif job.path == "block":
        Sh, Sih, _ = block_mats_from_blocks(B_cal, BLOCK_EPS)
        Wh = apply_b(pq_recon(apply_b(W, Sh), job.d_sub, job.k, job.seed, job.niter), Sih)
    else:
        raise ValueError(job.path)
    mse = mse_blocks(W, Wh, B_eval)
    elapsed = time.time() - t0
    out = {
        "key": job.key,
        "path": job.path,
        "seed": job.seed,
        "mse": mse,
        "seconds": elapsed,
        "shape": list(W.shape),
        "npy": None,
    }
    if job.save_weight:
        tmp = os.path.join(
            job.tmp_dir,
            f"{job.key.replace('.', '_')}_{job.path}_s{job.seed}.npy",
        )
        # ppl 注入用 fp16；相对 fp32 终盘约减半（两路径合计约 20+ GB 量级）
        np.save(tmp, Wh.astype(np.float16))
        out["npy"] = tmp
    return out


def _run_jobs(jobs: list[PQJob], workers: int, t_all: float, label: str) -> list[dict]:
    results = []
    if workers <= 1:
        for i, job in enumerate(jobs):
            print(
                f"  [{label} {i+1}/{len(jobs)}] {job.key} {job.path} seed={job.seed}",
                flush=True,
            )
            results.append(_train_one(job))
            print(
                f"    mse={results[-1]['mse']:.6g}  {results[-1]['seconds']:.1f}s",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_train_one, j): j for j in jobs}
            done = 0
            for fut in as_completed(futs):
                done += 1
                r = fut.result()
                results.append(r)
                print(
                    f"  [{label} {done}/{len(jobs)}] {r['key']} {r['path']} seed={r['seed']} "
                    f"mse={r['mse']:.6g}  {r['seconds']:.1f}s  wall=+{time.time()-t_all:.0f}s",
                    flush=True,
                )
    return results


def _discover_matrices(stats_dir: str, layers: list[int], k_gate_up: int, k_down: int):
    jobs_meta = []
    for l in layers:
        for pos, (_hook, names) in FFN_POS.items():
            wf = os.path.join(stats_dir, f"L{l}_{pos}_weights.npz")
            bf = os.path.join(stats_dir, f"L{l}_{pos}_blockstats.npz")
            if not os.path.isfile(wf) or not os.path.isfile(bf):
                warnings.warn(f"缺少 L{l}_{pos} 的 weights/blockstats，跳过")
                continue
            for name in names:
                k = k_down if name.endswith("down_proj") else k_gate_up
                short = name  # mlp.gate_proj
                key = f"L{l}.{short}"
                jobs_meta.append(dict(
                    key=key, layer=l, name=name, pos=pos,
                    weight_file=wf, weight_name=name, block_file=bf, k=k,
                ))
    return jobs_meta


def train_pq(args):
    if not HAVE_FAISS:
        print("警告：未安装 faiss，将用 numpy k-means 回退（只适自检）", flush=True)
    layers = list(args.layers)
    metas = _discover_matrices(args.stats, layers, args.k, args.k_down)
    if not metas:
        raise SystemExit(f"{args.stats} 下没有可用的 L*_weights / L*_blockstats")
    seeds = list(range(args.seeds))
    paths = ["raw", "block"]
    os.makedirs(args.out, exist_ok=True)
    tmp_dir = os.path.join(args.out, "_tmp_recon")
    os.makedirs(tmp_dir, exist_ok=True)
    def make_job(m, p, s, save_weight=False):
        return PQJob(
            key=m["key"], path=p, seed=s,
            weight_file=m["weight_file"], weight_name=m["weight_name"],
            block_file=m["block_file"], k=m["k"], niter=args.niter, d_sub=D_SUB,
            tmp_dir=tmp_dir, save_weight=save_weight,
        )

    jobs = [make_job(m, p, s, save_weight=False) for m in metas for p in paths for s in seeds]
    point_estimate = len(seeds) < 3
    print(
        f"train-pq 矩阵={len(metas)} 路径={paths} 种子={seeds} 扫描任务={len(jobs)} "
        f"workers={args.workers}"
        f"{'  【点估计：seeds<3】' if point_estimate else ''}",
        flush=True,
    )
    print(
        "权重策略=方案A：扫描只记 mse；中位种子再量化一次，fp16 写入 "
        "raw_weights.npz / block_weights.npz 供 ppl 注入（避免 seeds×全量临时盘）。",
        flush=True,
    )
    t_all = time.time()
    results = _run_jobs(jobs, args.workers, t_all, "扫描")

    def pick_median(cand: list[dict]) -> dict:
        """按 mse 排序后取中位；偶数个取两个中位里 mse 更小（更优）的那个。"""
        cand = sorted(cand, key=lambda r: r["mse"])
        if len(cand) % 2 == 1:
            return cand[len(cand) // 2]
        a, b = cand[len(cand) // 2 - 1], cand[len(cand) // 2]
        return a if a["mse"] <= b["mse"] else b

    # 摸底参照（仅 gate/up 量级；down 摸底未测）
    SMOKE_REF_IMPROVE = {
        "mlp.gate_proj": 0.182,
        "mlp.up_proj": 0.123,
    }
    meta_by_key = {m["key"]: m for m in metas}
    winners = []
    for m in metas:
        for p in paths:
            cand = [r for r in results if r["key"] == m["key"] and r["path"] == p]
            winners.append(pick_median(cand))

    print(f"落盘中位权重：重跑 {len(winners)} 个中位种子（方案 A）", flush=True)
    win_jobs = [
        make_job(meta_by_key[w["key"]], w["path"], w["seed"], save_weight=True)
        for w in winners
    ]
    win_results = _run_jobs(win_jobs, args.workers, t_all, "落盘")
    win_map = {(r["key"], r["path"], r["seed"]): r for r in win_results}

    manifest = {
        "seeds": seeds, "niter": args.niter, "d_sub": D_SUB, "block_eps": BLOCK_EPS,
        "k": args.k, "k_down": args.k_down, "layers": layers, "matrices": {},
        "wall_seconds": None,
        "point_estimate": point_estimate,
        "weight_strategy": "A_median_seed_fp16_npz",
        "seed_rule": (
            "每个矩阵×路径按 eval 块对角 MSE 排序取中位重建写入 npz；"
            "偶数种子取两个中位候选中 MSE 更小者。ppl 必须用该 npz，禁止临时换种子。"
        ),
        "note": "跳过选ε；块白化ε=1e-6。全量前见 contract/window_23h.md §3。"
                + (" 报告须标明点估计（seeds<3）。" if point_estimate else ""),
    }
    if point_estimate:
        print("【点估计】seeds<3：本批结果在报告中须标明「点估计」。", flush=True)

    for path in paths:
        store = {}
        for m in metas:
            key = m["key"]
            cand = [r for r in results if r["key"] == key and r["path"] == path]
            best = pick_median(cand)
            wr = win_map[(best["key"], best["path"], best["seed"])]
            store[key] = np.load(wr["npy"])
            manifest["matrices"].setdefault(key, {})[path] = {
                "seed": best["seed"],
                "mse": best["mse"],
                "seconds_by_seed": {str(r["seed"]): r["seconds"] for r in cand},
                "mse_by_seed": {str(r["seed"]): r["mse"] for r in cand},
                "k": m["k"],
                "shape": best["shape"],
            }
        np.savez(os.path.join(args.out, f"{path}_weights.npz"), **store)

    # 方向检查：块白化应优于 raw（contract/window_23h.md §3.1）
    direction = {"ok": True, "matrices": {}, "reference_smoke_excl": SMOKE_REF_IMPROVE}
    print("\n=== pilot_direction_check（块白化相对 raw，用各路径中位种子的 mse）===", flush=True)
    for m in metas:
        key = m["key"]
        ent = manifest["matrices"][key]
        raw_mse = ent["raw"]["mse"]
        blk_mse = ent["block"]["mse"]
        improve = (raw_mse - blk_mse) / raw_mse if raw_mse > 0 else float("nan")
        better = blk_mse < raw_mse
        name = m["name"]
        ref = SMOKE_REF_IMPROVE.get(name)
        row = {
            "raw_mse": raw_mse,
            "block_mse": blk_mse,
            "raw_seed": ent["raw"]["seed"],
            "block_seed": ent["block"]["seed"],
            "relative_improve": improve,
            "block_better": better,
            "smoke_ref_improve": ref,
        }
        direction["matrices"][key] = row
        if not better:
            direction["ok"] = False
        flag = "OK" if better else "FAIL"
        ref_s = f"  摸底参照≈{ref:.0%}" if ref is not None else "  （down 无摸底参照）"
        print(
            f"  [{flag}] {key}: raw={raw_mse:.6g}(s{ent['raw']['seed']})  "
            f"block={blk_mse:.6g}(s{ent['block']['seed']})  "
            f"降幅={improve:.1%}{ref_s}",
            flush=True,
        )
    manifest["pilot_direction_check"] = direction
    if direction["ok"]:
        print("方向检查通过：所有矩阵 block < raw。可结合耗时外推决定是否全量。", flush=True)
    else:
        print(
            "方向检查失败：存在 block ≥ raw。禁止外推 32 层，先查流程对接。",
            flush=True,
        )

    # 试跑估算：扫描（seeds 倍）+ 中位落盘（×1）；排期用 ×1.2
    per = [r["seconds"] for r in results] + [r["seconds"] for r in win_results]
    scan_med = float(np.median([r["seconds"] for r in results])) if results else None
    manifest["wall_seconds"] = time.time() - t_all
    manifest["sum_task_seconds"] = float(sum(per))
    manifest["median_task_seconds"] = scan_med
    if scan_med is not None:
        n_full_mat = 32 * 3
        # 扫描 jobs + 每个矩阵×路径再落盘 1 次
        n_full_jobs = n_full_mat * len(paths) * (len(seeds) + 1)
        est = scan_med * n_full_jobs / max(args.workers, 1)
        est12 = est * 1.2
        manifest["estimate_32layer_wall_hours"] = est / 3600.0
        manifest["estimate_32layer_wall_hours_x1_2"] = est12 / 3600.0
        manifest["extrapolation_note"] = (
            "外推含扫描 seeds 次 + 中位种子再量化 1 次；排期用 ×1.2（window_23h §3.3）"
        )
        print(
            f"试跑/本批：扫描任务中位 {scan_med:.1f}s，墙钟 {manifest['wall_seconds']:.0f}s；"
            f"外推 32 层×3×{len(paths)}×(seeds+落盘) / {args.workers} worker ≈ "
            f"{est/3600:.1f} h（×1.2 余量 ≈ {est12/3600:.1f} h）",
            flush=True,
        )
        # 终盘粗估：96 矩阵 × 2 路径 × ~224MB fp16 ≈ 21GB 量级（未计压缩）
        bytes_one = sum(int(np.prod(m["shape"])) * 2 for m in (
            {"shape": r["shape"]} for r in win_results if r["path"] == "raw"
        ))
        manifest["approx_fp16_raw_bytes"] = bytes_one
        print(
            f"本批 raw 路径 fp16 权重约 {bytes_one/1e9:.2f} GB；"
            f"全 32 层两路径合计大约 ×{32 / max(len(set(layers)), 1):.0f}×2 量级，预留磁盘。",
            flush=True,
        )
        if not direction["ok"]:
            print("（方向未过：上述外推仅供参考，不得据此开全量）", flush=True)
    with open(os.path.join(args.out, "b2_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1, default=float)
    for r in win_results:
        if r.get("npy"):
            try:
                os.remove(r["npy"])
            except OSError:
                pass
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass
    print("保存到", args.out, flush=True)


# ======================= 困惑度（B3） =======================
def iter_eval_texts(path: str) -> Iterable[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)["text"]


def ppl_eval(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=args.device
    ).eval()
    if args.weights:
        blob = np.load(args.weights)
        n_set = 0
        for key in blob.files:
            # key: L15.mlp.gate_proj
            parts = key.split(".", 1)
            if len(parts) != 2 or not parts[0].startswith("L"):
                raise SystemExit(f"权重键格式应为 L{{layer}}.mlp.xxx，收到 {key}")
            li = int(parts[0][1:])
            mod = _get_mod(model.model.layers[li], parts[1])
            w = torch.tensor(blob[key], dtype=model.dtype, device=mod.weight.device)
            if w.shape != mod.weight.shape:
                raise SystemExit(f"{key} 形状 {tuple(w.shape)} != {tuple(mod.weight.shape)}")
            with torch.no_grad():
                mod.weight.copy_(w)
            n_set += 1
        print(f"已注入 {n_set} 张量化权重 from {args.weights}", flush=True)

    seq_len = args.seq_len
    nll_sum, tok_count = 0.0, 0
    t0 = time.time()
    with torch.no_grad():
        for text in iter_eval_texts(args.eval_jsonl):
            ids = tok(text, add_special_tokens=True).input_ids
            if len(ids) < 2:
                continue
            # 不重叠窗口
            for s in range(0, len(ids) - 1, seq_len):
                chunk = ids[s : s + seq_len]
                if len(chunk) < 2:
                    continue
                x = torch.tensor([chunk], device=next(model.parameters()).device)
                logits = model(x, use_cache=False).logits
                # 下一个 token 损失：位置 0..T-2 预测 1..T-1
                shift_logits = logits[:, :-1, :].float()
                shift_labels = x[:, 1:]
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    reduction="sum",
                )
                nll_sum += float(loss.item())
                tok_count += int(shift_labels.numel())
    if tok_count == 0:
        raise SystemExit("评估语料为空")
    ppl = math.exp(nll_sum / tok_count)
    out = {
        "version": args.version,
        "ppl": ppl,
        "nll_sum": nll_sum,
        "token_count": tok_count,
        "seq_len": seq_len,
        "weights": args.weights,
        "seconds": time.time() - t0,
        "T_ok": 1.0,
        "T_fail": 3.0,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    return out


# ======================= 自检 =======================
def selftest(_args):
    import tempfile
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    d, ds, rows = 64, 4, 128
    nb = d // ds
    B = np.zeros((nb, ds, ds))
    for b in range(nb):
        A = rng.standard_normal((ds, ds))
        B[b] = A @ A.T + 0.1 * np.eye(ds)
    W = rng.standard_normal((rows, d))
    Sh, Sih, _ = block_mats_from_blocks(B)
    rt = np.linalg.norm(apply_b(apply_b(W, Sh), Sih) - W) / np.linalg.norm(W)
    if rt > 1e-6:
        raise AssertionError(f"块白化往返失败 {rt}")
    Wh = pq_recon(W, ds, 8, seed=0, niter=5)
    if Wh.shape != W.shape:
        raise AssertionError("pq_recon 形状不对")
    Wb = apply_b(pq_recon(apply_b(W, Sh), ds, 8, seed=1, niter=5), Sih)
    m0 = mse_blocks(W, Wh, B)
    m1 = mse_blocks(W, Wb, B)
    print(f"selftest 核 ok  roundtrip={rt:.2e}  raw_mse={m0:.4g}  block_mse={m1:.4g}")
    tg = b1_targets(4, ["mlp_in", "down_in"])
    if tg != {"mlp_in": 16384, "down_in": 57344}:
        raise AssertionError(f"b1_targets 必须按 down_in×14336：{tg}")
    print("selftest b1_targets ok", tg)

    with tempfile.TemporaryDirectory() as td:
        # 隔离：两份不重叠 / 故意重叠应失败
        cal_p = os.path.join(td, "cal.jsonl")
        ev_p = os.path.join(td, "eval.jsonl")
        with open(cal_p, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "alpha doc one"}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"text": "alpha doc two"}, ensure_ascii=False) + "\n")
        with open(ev_p, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "beta doc one"}, ensure_ascii=False) + "\n")
        iso_ok = check_corpus_isolation(cal_p, ev_p)
        if not iso_ok["ok"] or iso_ok["overlap_exact_docs"] != 0:
            raise AssertionError(iso_ok)
        with open(ev_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"text": "alpha doc one"}, ensure_ascii=False) + "\n")
        iso_bad = check_corpus_isolation(cal_p, ev_p)
        if iso_bad["ok"] or iso_bad["overlap_exact_docs"] != 1:
            raise AssertionError(iso_bad)
        print("selftest isolation ok")

    with tempfile.TemporaryDirectory() as td:
        stats = os.path.join(td, "stats")
        out = os.path.join(td, "out")
        os.makedirs(stats)
        # 伪造成 L0 mlp_in（gate+up）与 down_in
        np.savez(
            os.path.join(stats, "L0_mlp_in_weights.npz"),
            **{"mlp.gate_proj": W, "mlp.up_proj": W[:96]},
        )
        np.savez(
            os.path.join(stats, "L0_mlp_in_blockstats.npz"),
            cal_blocks=B, eval_blocks=B, cal_n=1000, eval_n=1000, cal_d=d, eval_d=d,
        )
        Wd = rng.standard_normal((32, d * 2))
        # down 输入维必须能被 4 整除
        dd = 128
        Bd = np.zeros((dd // ds, ds, ds))
        for b in range(dd // ds):
            A = rng.standard_normal((ds, ds))
            Bd[b] = A @ A.T + 0.1 * np.eye(ds)
        Wd = rng.standard_normal((32, dd))
        np.savez(os.path.join(stats, "L0_down_in_weights.npz"), **{"mlp.down_proj": Wd})
        np.savez(
            os.path.join(stats, "L0_down_in_blockstats.npz"),
            cal_blocks=Bd, eval_blocks=Bd, cal_n=1000, eval_n=1000, cal_d=dd, eval_d=dd,
        )
        train_pq(SimpleNamespace(
            stats=stats, out=out, layers=[0], seeds=2, workers=1,
            k=8, k_down=8, niter=3,
        ))
        raw = np.load(os.path.join(out, "raw_weights.npz"))
        block = np.load(os.path.join(out, "block_weights.npz"))
        assert "L0.mlp.gate_proj" in raw.files and "L0.mlp.down_proj" in block.files
        print("selftest train-pq ok", list(raw.files))


def _parse_layers(values: list[str]) -> list[int]:
    out = []
    for v in values:
        v = str(v)
        if "-" in v:
            a, b = v.split("-", 1)
            if a.lstrip("-").isdigit() and b.lstrip("-").isdigit():
                out.extend(range(int(a), int(b) + 1))
                continue
        out.append(int(v))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect-block", help="B1 块对角采集")
    c.add_argument("--model", required=True)
    c.add_argument("--cal", required=True)
    c.add_argument("--eval", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--layers", nargs="+", default=[str(i) for i in range(32)])
    c.add_argument("--positions", nargs="+", default=["mlp_in", "down_in"], choices=list(FFN_POS))
    c.add_argument(
        "--mult", type=int, default=4,
        help="每位置目标 token≈mult×d；bottleneck 为 down_in 的 mult×14336（默认 57344）",
    )
    c.add_argument("--seq-len", type=int, default=1024)
    c.add_argument("--min-len", type=int, default=64)
    c.add_argument("--accum-chunk", type=int, default=512)
    c.add_argument("--device", default="cuda")
    c.add_argument(
        "--ppl-test", default=None,
        help="可选：WikiText-2 test jsonl 路径；若与 --eval 同文件则拒绝（激活须用 train）",
    )

    cc = sub.add_parser("check-corpus", help="B1 重跑前：down_in 语料量 + 哈希隔离")
    cc.add_argument("--model", required=True)
    cc.add_argument("--cal", required=True)
    cc.add_argument("--eval", required=True)
    cc.add_argument("--ppl-test", default=None, help="可选，核对未误用 test 当激活 eval")
    cc.add_argument("--positions", nargs="+", default=["mlp_in", "down_in"], choices=list(FFN_POS))
    cc.add_argument("--mult", type=int, default=4)
    cc.add_argument("--margin", type=float, default=1.2, help="建议备料倍数")
    cc.add_argument("--seq-len", type=int, default=1024)
    cc.add_argument("--min-len", type=int, default=64)
    cc.add_argument("--out", default=None, help="可选写入 corpus_check.json")

    t = sub.add_parser("train-pq", help="B2 精简 PQ（raw+块白化，并行）")
    t.add_argument("--stats", required=True, help="collect-block 输出目录")
    t.add_argument("--out", required=True)
    t.add_argument("--layers", nargs="+", default=["15"], help="先试跑 15，再 0-31")
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    t.add_argument("--k", type=int, default=256, help="gate/up 码本大小")
    t.add_argument("--k-down", type=int, default=256, help="down 码本；C 试点可改 64")
    t.add_argument("--niter", type=int, default=15)

    p = sub.add_parser("ppl", help="B3 WikiText-2 test 困惑度")
    p.add_argument("--model", required=True)
    p.add_argument("--eval-jsonl", required=True, help="WikiText-2 test，每行 {\"text\":...}")
    p.add_argument("--version", required=True, choices=["fp16", "raw", "block"])
    p.add_argument("--weights", default=None, help="raw_weights.npz 或 block_weights.npz；fp16 省略")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)

    sub.add_parser("selftest")

    a = ap.parse_args(argv)
    if a.cmd in ("collect-block", "train-pq"):
        a.layers = _parse_layers([str(x) for x in a.layers])
    {
        "collect-block": collect_block,
        "check-corpus": cmd_check_corpus,
        "train-pq": train_pq,
        "ppl": ppl_eval,
        "selftest": selftest,
    }[a.cmd](a)


if __name__ == "__main__":
    # 多进程在部分平台需要
    main()
