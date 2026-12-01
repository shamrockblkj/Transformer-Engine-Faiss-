#!/usr/bin/env python3
"""Llama 3 8B 真实激活 PQ 复测：采样 + 分析。

子命令
  collect   加载 HF 模型，用 forward_pre_hook 流式累加激活二阶矩（不存原始激活），保存快照和权重
  analyze   读 collect 结果：谱指标 → 校准倍数扫描（每档在校准集内选 ε）→ 四条路径 → r 扫描 → 配对判定
  selftest  合成数据 + numpy k-means 跑通 analyze（不需要 torch / faiss / 模型）

口径（与契约一致）
  Σ = E[xxᵀ]，不减均值；减均值只用于条件数诊断
  主指标：原始空间样本外输出 MSE = (1/rows)·Σ_i δ_iᵀ Σ_eval δ_i，等价于 mean((X_eval ΔWᵀ)²)，所以只需存 Σ_eval
  块白化 ε 固定 1e-6；低秩完整白化 ε 在校准集内选（前 3/4 估 Σ、后 1/4 挑选），r = 高于 ε 的特征值个数
  首 token：incl / excl 两种口径都报
  判定：低秩对块白化的配对差值 > 3 个配对标准误；不足时自动加到 --seeds-ext 个种子再判
  r 扫描：r > r_eff 且 z 落在 [1, 6) 时，这张权重的种子加到 --seeds-ext，两项判定重算
  最终种子数少于 --min-seeds（默认 5）时不判通过也不判不通过
  --seeds-ext 默认跟随 --seeds；正式复测若要加种子，显式传 --seeds-ext 20
  默认 ε 网格含 10/30/100；可用 --eps-grid 覆盖（见 contract/phase_a.md）

示例
  # 正式复测。层和位置按契约，默认 5 个种子，不够再加到 20。
  python llama3_retest.py collect --model meta-llama/Meta-Llama-3-8B \
      --cal cal.jsonl --eval eval.jsonl --layers 1 15 --positions attn_in o_in mlp_in --out runs/
  python llama3_retest.py analyze --stats runs/ --d-sub 4 --k 256 --seeds 5 --seeds-ext 20
  python llama3_retest.py selftest
  # 流程摸底：只看能不能跑完，不能据此采纳低秩。seeds-ext 跟随 seeds，不会默默补到 20。
  python llama3_retest.py collect --model meta-llama/Meta-Llama-3-8B \
      --cal cal.jsonl --eval eval.jsonl --layers 15 --positions mlp_in --mult 1 --out smoke/
  python llama3_retest.py analyze --stats smoke/ --seeds 2 --select-seeds 1
  # 宽 ε 1d 预览（A4）：对已有 smoke/ 重跑，不重新 collect。
  python llama3_retest.py analyze --stats smoke/ --seeds 2 --select-seeds 1 --first-token excl
cal.jsonl / eval.jsonl：每行一个 {"text": ...}，两份文件的文档互不重叠（按文档切分，不按 token）。
"""
import argparse, glob, json, math, os, sys, time, warnings
import numpy as np
try:
    import faiss
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False

MAX_PPC = 256          # Faiss 每个质心最多用的训练点；行数 < k×MAX_PPC 时不起作用
SNAP_MULTS = (0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16)   # 校准快照（×d token），0.75n 用于 fit/val 切分
SCAN_MULTS = (1, 2, 4, 8, 16)
# 含宽档 10/30/100：摸底 ε=3 贴端点，A4 必须用宽网格再判（contract/phase_a.md）
EPS_GRID = (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0)
POSITIONS = {   # 名称: (挂 hook 的模块, 共用这个 Σ 的权重)
    "attn_in": ("self_attn.q_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
    "o_in":    ("self_attn.o_proj", ["self_attn.o_proj"]),
    "mlp_in":  ("mlp.gate_proj",    ["mlp.gate_proj", "mlp.up_proj"]),
    "down_in": ("mlp.down_proj",    ["mlp.down_proj"]),
}

# ======================= 采样：流式二阶矩 =======================
class Accum:
    """流式累加 Σ xxᵀ 与 Σ x，在指定 token 数处存快照；另存每条序列首 token（用于 excl 口径）。
    精度：每 chunk 个 token 在 FP32 里算 bᵀb，再加到 FP64 总和上。总和与快照仍是 FP64。
    输入是 bf16 激活，转 FP32 无损；chunk 内求和的相对误差约 chunk·2⁻²⁴。"""
    def __init__(self, d, snap_tokens, zeros, to_np, chunk=512):
        self.S, self.m = zeros((d, d)), zeros((d,))
        self.n, self.snaps = 0, sorted({int(t) for t in snap_tokens})
        self.out, self.first_idx, self.first_vec, self.to_np = {}, [], [], to_np
        self.chunk = int(chunk)
        self.spikes = []

    @property
    def done(self):
        return self.n >= self.snaps[-1]

    @staticmethod
    def _f32(b):
        return b.float() if hasattr(b, "float") and not isinstance(b, np.ndarray) else np.asarray(b, np.float32)

    @staticmethod
    def _f64(b):
        return b.double() if hasattr(b, "double") and not isinstance(b, np.ndarray) else np.asarray(b, np.float64)

    def add_seq(self, x):                       # x: (T, d)，任意浮点类型（torch 或 numpy）
        if self.done or len(x) == 0:
            return
        self.first_idx.append(self.n)
        self.first_vec.append(np.asarray(self.to_np(self._f64(x[0])), np.float64))
        i = 0
        while i < len(x) and not self.done:
            nxt = next(t for t in self.snaps if t > self.n)
            j = min(len(x), i + nxt - self.n)
            for c in range(i, j, self.chunk):   # 快照边界内再按 chunk 分块
                b = self._f32(x[c:min(j, c + self.chunk)])
                self.S += self._f64(b.T @ b)
                self.m += self._f64(b.sum(0))
            self.n += j - i
            i = j
            if self.n == nxt:
                self.out[nxt] = (np.array(self.to_np(self.S)), np.array(self.to_np(self.m)))

    def save_dict(self, prefix):
        d = {f"{prefix}_snaps": np.array(self.snaps),
             f"{prefix}_first_idx": np.array(self.first_idx),
             f"{prefix}_first_vec": np.array(self.first_vec)}
        for t, (S, m) in self.out.items():
            d[f"{prefix}_S_{t}"], d[f"{prefix}_m_{t}"] = S, m
        d[f"{prefix}_spikes"] = np.array(self.spikes, dtype=SPIKE_DTYPE) if self.spikes else np.zeros(0, dtype=SPIKE_DTYPE)
        return d


SPIKE_DTYPE = np.dtype([
    ("seq", np.int32), ("pos", np.int32), ("token", np.int32),
    ("resid", np.float64), ("peak", np.float64),
])


def top_spike_rows(resid, peak, token_ids, seq, topk):
    """resid 是残差流 token RMS / 序列中位数。peak 是投影输入上的 max|x|/rms。"""
    n = min(len(resid), len(peak), len(token_ids))
    if n == 0:
        return []
    k = min(int(topk), n)
    order = np.argpartition(resid[:n], -k)[-k:]
    order = order[np.argsort(resid[:n][order])[::-1]]
    return [(int(seq), int(i), int(token_ids[i]), float(resid[i]), float(peak[i])) for i in order]


def record_sequence_spikes(acc, resid_rms, peak, token_ids, seq, topk):
    if resid_rms is None or peak is None:
        raise RuntimeError("残差流 RMS 和投影 peak 必须同时存在。缺 resid 时不能改用 peak 打分。")
    if not (len(resid_rms) == len(peak) == len(token_ids)):
        raise RuntimeError(f"尖峰长度对不齐：resid {len(resid_rms)}，peak {len(peak)}，token {len(token_ids)}")
    med = float(np.median(resid_rms))
    resid = resid_rms / max(med, 1e-12)
    acc.spikes.extend(top_spike_rows(resid, peak, token_ids, seq, topk))


def summarize_spikes(spikes, thr, decode):
    spikes = np.asarray(spikes, dtype=SPIKE_DTYPE) if spikes is not None else np.zeros(0, dtype=SPIKE_DTYPE)
    over = spikes[spikes["resid"] > thr] if len(spikes) else spikes
    n_over = int(len(over))
    n_pos0 = int((over["pos"] == 0).sum()) if n_over else 0
    share = (n_pos0 / n_over) if n_over else float("nan")
    case = "none" if n_over == 0 else ("A" if share >= 0.95 else "B")
    pos0 = over[over["pos"] == 0] if n_over else over
    rest = over[over["pos"] > 0] if n_over else over
    ranking = []
    if len(rest):
        for token in np.unique(rest["token"]):
            rows = rest[rest["token"] == token]
            ranking.append(dict(
                token=int(token), text=decode(int(token)), count=int(len(rows)),
                median_pos=float(np.median(rows["pos"])), median_resid=float(np.median(rows["resid"])),
            ))
        ranking.sort(key=lambda row: (-row["count"], -row["median_resid"], row["token"]))
    return dict(
        n_over=n_over, pos0=n_pos0, pos0_share=share, case=case,
        seqs_with_later_spike=int(len(np.unique(rest["seq"]))) if len(rest) else 0,
        peak_median_pos0=float(np.median(pos0["peak"])) if len(pos0) else None,
        peak_median_rest=float(np.median(rest["peak"])) if len(rest) else None,
        ranking=ranking,
    )


def spike_selftest(thr=10, topk=5):
    """200 条序列：首 token ×50；每 4 条在位置 20 放一个放大 30 倍的换行。应判成情况 B。"""
    newline, length = 198, 32
    rows = []
    for seq in range(200):
        rms = np.ones(length)
        rms[0] = 50.0
        tokens = np.full(length, 11, dtype=np.int32)
        tokens[0] = 128000
        peak = np.full(length, 2.0)
        peak[0] = 9.0
        if seq % 4 == 0:
            rms[20] = 30.0
            tokens[20] = newline
            peak[20] = 7.0
        resid = rms / np.median(rms)
        rows.extend(top_spike_rows(resid, peak, tokens, seq, topk))
    summary = summarize_spikes(np.array(rows, dtype=SPIKE_DTYPE), thr, lambda token: "\n" if token == newline else str(token))
    hit = next((row for row in summary["ranking"] if row["text"] == "\n"), None)
    empty = summarize_spikes(np.zeros(0, dtype=SPIKE_DTYPE), thr, lambda token: "")
    if empty["case"] != "none":
        raise AssertionError(f"没有尖峰时不能判成情况 B：{empty}")
    if (summary["case"] != "B" or abs(summary["pos0_share"] - 0.8) > 1e-9 or hit is None
            or hit["count"] != 50 or hit["median_pos"] != 20 or summary["seqs_with_later_spike"] != 50
            or summary["peak_median_pos0"] != 9 or summary["peak_median_rest"] != 7):
        raise AssertionError(f"尖峰自测未判成情况 B：{summary}")
    print(f"尖峰自测：情况 B，pos 0 占 {summary['pos0_share']:.0%}，换行 {hit['count']} 次，中位位置 {hit['median_pos']:.0f}")


class Moments:
    def __init__(self, z, prefix):
        self.snaps = [int(t) for t in z[f"{prefix}_snaps"]]
        self.S = {t: z[f"{prefix}_S_{t}"] for t in self.snaps}
        self.m = {t: z[f"{prefix}_m_{t}"] for t in self.snaps}
        self.fi, self.fv = z[f"{prefix}_first_idx"], z[f"{prefix}_first_vec"]

    def get(self, a, b, excl):
        """(a, b] token 区间的 Σ = E[xxᵀ]、均值、样本数；a = 0 表示从头。"""
        S = self.S[b] - (self.S[a] if a else 0.0)
        m = self.m[b] - (self.m[a] if a else 0.0)
        n = b - a
        if excl:
            mask = (self.fi >= a) & (self.fi < b)
            if np.any(mask):
                F = self.fv[mask]
                S = S - F.T @ F
                m = m - F.sum(0)
                n -= len(F)
        return S / n, m / n, n


def batch_tokens(activation, where):
    if activation.ndim == 3:
        return activation[0]
    if activation.ndim == 2:
        return activation
    raise RuntimeError(f"{where} 的激活形状是 {tuple(activation.shape)}，需要 (T, d) 或 (1, T, d)")


def make_resid_hook(slot, layer_idx):
    """挂在 decoder layer 入口。这里还没过 RMSNorm，token RMS 才能看出尖峰。比值用 float32 就够。"""
    import torch

    def hook(_module, args, kwargs):
        hidden = kwargs.get("hidden_states") if kwargs else None
        if hidden is None and args:
            hidden = args[0]
        if hidden is None:
            raise RuntimeError(f"第 {layer_idx} 层 pre-hook 没有拿到 hidden_states")
        hidden = batch_tokens(hidden, f"第 {layer_idx} 层残差流").detach().float()
        slot["resid_rms"] = torch.sqrt(torch.mean(hidden * hidden, dim=-1)).cpu().numpy()
    return hook


def make_proj_hook(acc, slot):
    """投影输入只记 peak。这个位置通常已过 RMSNorm，不能用它判断尖峰在不在。
    激活交给 Accum，由它转成 FP32 分块累加，再加进 FP64 总和。"""
    import torch

    def hook(_module, inputs, acc=acc, slot=slot):
        if acc.done:
            return
        values = batch_tokens(inputs[0], "投影输入").detach()
        xf = values.float()
        rms = torch.sqrt(torch.mean(xf * xf, dim=-1)).clamp_min(1e-8)
        slot["peak"] = (torch.amax(torch.abs(xf), dim=-1) / rms).cpu().numpy()
        acc.add_seq(values)
    return hook


def collect(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    torch.backends.cuda.matmul.allow_tf32 = False      # Σ 累加必须是真 FP32，不能走 TF32（10 位尾数）
    if tok.bos_token_id is None:
        raise RuntimeError("这个分词器没有 bos_token_id。pos 0 必须是 BOS，不能用 EOS 顶上。")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 device_map=args.device).eval()
    layers = model.model.layers
    os.makedirs(args.out, exist_ok=True)
    dev = next(model.parameters()).device
    zeros = lambda s: torch.zeros(s, dtype=torch.float64, device=dev)
    to_np = lambda t: t.detach().cpu().numpy()

    def get_mod(layer, path):
        m = layer
        for p in path.split("."):
            m = getattr(m, p)
        return m

    # 权重
    for l in args.layers:
        for pos in args.positions:
            ws = {name: get_mod(layers[l], name).weight.detach().float().cpu().numpy()
                  for name in POSITIONS[pos][1]}
            np.savez(os.path.join(args.out, f"L{l}_{pos}_weights.npz"), **ws)

    def docs(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line).get("text", "")
                if t.strip():
                    yield t

    version = tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 0):
        raise RuntimeError("残差流尖峰审计需要 PyTorch 2.0 及以上：layer 的 pre-hook 要用 with_kwargs。")
    results = {}
    for split, path, mults in (("cal", args.cal, [m for m in SNAP_MULTS if m <= args.mult]),
                               ("eval", args.eval, [args.mult])):
        accs, slots, resid_slots, hooks = {}, {}, {}, []
        for l in args.layers:
            if l not in resid_slots:
                resid_slots[l] = {}
                hooks.append(layers[l].register_forward_pre_hook(
                    make_resid_hook(resid_slots[l], l), with_kwargs=True))
            for pos in args.positions:
                mod = get_mod(layers[l], POSITIONS[pos][0])
                d = mod.in_features
                acc = Accum(d, [m * d for m in mults], zeros, to_np, chunk=args.accum_chunk)
                slot = {}
                accs[(l, pos)] = acc
                slots[(l, pos)] = slot
                hooks.append(mod.register_forward_pre_hook(make_proj_hook(acc, slot)))
        t0, n_seq = time.time(), 0
        with torch.no_grad():
            for text in docs(path):
                ids = tok(text, add_special_tokens=False).input_ids
                L = args.seq_len - 1                       # 每段都补 BOS，首 token 口径一致
                for s in range(0, len(ids), L):
                    chunk = ids[s:s + L]
                    if len(chunk) < args.min_len:
                        continue
                    token_ids = [tok.bos_token_id] + chunk
                    pending = {key: acc for key, acc in accs.items() if not acc.done}
                    model(torch.tensor([token_ids], device=dev), use_cache=False)
                    for (l, pos), acc in pending.items():
                        record_sequence_spikes(
                            acc, resid_slots[l].get("resid_rms"), slots[(l, pos)].get("peak"),
                            token_ids, n_seq, args.spike_topk)
                    n_seq += 1
                    if all(a.done for a in accs.values()):
                        break
                if all(a.done for a in accs.values()):
                    break
        for h in hooks:
            h.remove()
        undone = [k for k, a in accs.items() if not a.done]
        if undone:
            raise RuntimeError(f"{split} 语料不足，未采满：{undone}")
        print(f"[{split}] {n_seq} 条序列，{time.time() - t0:.0f}s")
        for k, a in accs.items():
            results.setdefault(k, {}).update(a.save_dict(split))
    report = {"thr": args.spike_thr, "topk": args.spike_topk, "note": "resid 取 decoder layer 输入，peak 取投影输入。第 15 层的 resid 是上一层输出。", "positions": {}}
    for (l, pos), saved in results.items():
        np.savez(os.path.join(args.out, f"L{l}_{pos}_stats.npz"), **saved)
        entry = {}
        for split in ("cal", "eval"):
            entry[split] = summarize_spikes(
                saved.get(f"{split}_spikes"), args.spike_thr,
                lambda token, tok=tok: tok.decode([int(token)], clean_up_tokenization_spaces=False))
            print(f"L{l}_{pos} {split} 尖峰情况 {entry[split]['case']}，pos 0 占比 {entry[split]['pos0_share']}")
        report["positions"][f"L{l}_{pos}"] = entry
    with open(os.path.join(args.out, "spike_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("保存到", args.out)

# ======================= 白化 =======================
def sym_eig(S):
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    return np.clip(w, 0, None)[::-1].copy(), V[:, ::-1].copy()


class LowRank:
    """Σ^{±1/2} ≈ V_r diag((λ+ε)^{±1/2}) V_rᵀ + τ^{±1/2}(I − V_r V_rᵀ)，τ = 尾部均值 + ε。代价 O(d·r)。"""
    def __init__(self, w, V, eps_rel, r=None):
        d = len(w); self.eps = eps_rel * w.sum() / d
        self.r = int((w > self.eps).sum()) if r is None else int(min(r, d))
        tail = w[self.r:]
        self.tau = (tail.mean() if len(tail) else 0.0) + self.eps
        self.V, self.lam = V[:, :self.r], w[:self.r] + self.eps
        self.cond = float(self.lam[0] / self.tau) if self.r else 1.0
        self.tail_energy = float(tail.sum() / max(w.sum(), 1e-300))

    def _ap(self, A, p):
        c = self.lam ** p - self.tau ** p
        return self.tau ** p * A + ((A @ self.V) * c) @ self.V.T

    def fwd(self, W): return self._ap(W, 0.5)
    def inv(self, W): return self._ap(W, -0.5)


def block_mats(S, d_sub, eps_rel):
    d = len(S); nb = d // d_sub
    idx = np.arange(nb * d_sub).reshape(nb, d_sub)
    B = S[idx[:, :, None], idx[:, None, :]]
    B = 0.5 * (B + B.transpose(0, 2, 1))
    w0 = np.linalg.eigvalsh(B)
    eps = eps_rel * np.trace(B, axis1=1, axis2=2) / d_sub
    w, V = np.linalg.eigh(B + eps[:, None, None] * np.eye(d_sub))
    clipped = int((w < eps[:, None]).sum())
    w = np.maximum(w, eps[:, None])
    Sh = np.einsum("bij,bj,bkj->bik", V, w ** 0.5, V)
    Sih = np.einsum("bij,bj,bkj->bik", V, w ** -0.5, V)
    lmin = np.maximum(w0[:, 0], 1e-300)
    return Sh, Sih, dict(cond=w0[:, -1] / lmin, eps_over_lmin=eps / lmin, clipped=clipped)


def apply_b(W, M):
    r, d = W.shape; nb, ds, _ = M.shape
    return np.einsum("rbi,bij->rbj", W.reshape(r, nb, ds), M).reshape(r, d)

# ======================= PQ 与指标 =======================
def pq_recon(Z, d_sub, k, seed, niter=25):
    Z = np.ascontiguousarray(Z, np.float32); n, D = Z.shape; M = D // d_sub
    if HAVE_FAISS:
        pq = faiss.ProductQuantizer(D, M, int(round(math.log2(k))))
        pq.cp.seed = seed; pq.cp.niter = niter
        pq.cp.max_points_per_centroid = MAX_PPC
        pq.train(Z)
        return pq.decode(pq.compute_codes(Z)).astype(np.float64)
    rng = np.random.default_rng(seed)                      # numpy 回退，仅用于 selftest / 调试
    z = Z.reshape(n, M, d_sub).transpose(1, 0, 2).astype(np.float64)
    C = np.stack([zm[rng.choice(n, k, replace=False)] for zm in z])
    eye = np.eye(k)
    for it in range(niter + 1):
        a = ((z[:, :, None, :] - C[:, None]) ** 2).sum(-1).argmin(-1)
        if it == niter:
            break
        oh = eye[a]; cnt = oh.sum(1)
        C = np.where(cnt[..., None] > 0,
                     np.einsum("mnk,mnd->mkd", oh, z) / np.maximum(cnt, 1)[..., None], C)
    rec = np.take_along_axis(C, np.repeat(a[..., None], d_sub, -1), 1)
    return rec.transpose(1, 0, 2).reshape(n, D)


def recon(path, W, ctx, seed, cfg):
    ds, k = cfg.d_sub, cfg.k
    if path == "raw":
        return pq_recon(W, ds, k, seed, cfg.niter)
    if path == "block":
        Sh, Sih = ctx["block"]
        return apply_b(pq_recon(apply_b(W, Sh), ds, k, seed, cfg.niter), Sih)
    if path == "diag":
        s = ctx["diag"]
        return pq_recon(W * s, ds, k, seed, cfg.niter) / s
    if path == "lowrank":
        L = ctx["lowrank"]
        return L.inv(pq_recon(L.fwd(W), ds, k, seed, cfg.niter))
    raise ValueError(path)


def mse_S(W, Wh, S):
    dW = Wh - W
    return float(np.einsum("ij,ij->", dW @ S, dW) / len(W))


def small_row_err(W, Wh, q=0.25):
    n = np.linalg.norm(W, axis=1); pos = n > 0
    keep = pos & (n <= np.quantile(n[pos], q))
    return float(np.mean(np.linalg.norm(Wh - W, axis=1)[keep] / n[keep]))


def paired(a, b):
    """gain = a − b（a = 对照，b = 候选；为正表示候选更好）。"""
    g = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(g)
    mean = float(g.mean()) if n else float("nan")
    if n > 1:
        sd = float(g.std(ddof=1))
        se = sd / math.sqrt(n)
        if se > 0:
            z = float(mean / se)
        elif mean == 0:
            z = 0.0
        else:
            z = math.copysign(float("inf"), mean)
    else:
        sd = se = z = float("nan")
    return dict(n=n, mean=mean, std=sd, se=se, z=z, wins=int((g > 0).sum()))


def ms(x):
    return dict(mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0)

# ======================= 分析 =======================
def spectrum_metrics(w, S, m, cfg):
    tot = w.sum()
    top = {f"top{k}": float(w[:k].sum() / tot) for k in (1, 8, 64) if k <= len(w)}
    ch = np.diag(S); med = np.median(ch)
    _, _, bi = block_mats(S, cfg.d_sub, cfg.block_eps)
    _, _, bc = block_mats(S - np.outer(m, m), cfg.d_sub, cfg.block_eps)
    q = lambda a: dict(min=float(a.min()), median=float(np.median(a)), max=float(a.max()))
    return dict(**top, participation_ratio=float(tot ** 2 / (w ** 2).sum()),
                channel_max_over_median=float(ch.max() / med),
                n_channels_over_100x=int((ch > 100 * med).sum()),
                block_cond=q(bi["cond"]), block_cond_centered=q(bc["cond"]),
                block_eps_over_lmin=q(bi["eps_over_lmin"]), block_clipped=bi["clipped"])


def select_eps(Ws, Sfit, Sval, cfg, progress=None):
    w, V = sym_eig(Sfit)
    raw = {nm: np.mean([mse_S(W, recon("raw", W, {}, s, cfg), Sval) for s in cfg.select_seeds])
           for nm, W in Ws.items()}
    curve = []
    n_eps = len(cfg.eps_grid)
    for i_eps, eps in enumerate(cfg.eps_grid):
        if progress is not None:
            progress(f"选ε {i_eps + 1}/{n_eps} eps={eps:g}")
        L = LowRank(w, V, eps)
        rel = [np.mean([mse_S(W, recon("lowrank", W, {"lowrank": L}, s, cfg), Sval)
                        for s in cfg.select_seeds]) / raw[nm] for nm, W in Ws.items()]
        curve.append(dict(eps=eps, r=L.r, rel_mse_val=float(np.mean(rel))))
    i = int(np.argmin([c["rel_mse_val"] for c in curve]))
    return cfg.eps_grid[i], i in (0, len(cfg.eps_grid) - 1), curve


def r_path_note(n_scan):
    """只有一档时看不出 r 有没有下降过，不归类。"""
    if n_scan < 2:
        return "仅一档，不归类"
    return None


def scan_label(n_scan, mult, mmax):
    """扫描只有一档时不判收敛。多档里顶在最大档，记成未收敛。"""
    if n_scan < 2:
        shown = mult if mult is not None else mmax
        return None, f"{shown} (仅一档，不判收敛)"
    if mult is None:
        return False, None
    converged = mult < mmax
    label = str(mult) if converged else f">={mmax} (未收敛)"
    return converged, label


def analyze_position(cal, ev, Ws, cfg, excl, tag=""):
    t0 = time.time()
    ft = "excl" if excl else "incl"
    prefix = f"[{tag} {ft}]" if tag else f"[{ft}]"

    def progress(msg):
        print(f"{prefix} +{time.time() - t0:.0f}s  {msg}", flush=True)

    d = next(iter(Ws.values())).shape[1]
    N = cal.snaps[-1]
    progress(f"开始  d={d}  n_cal_snap={N}  seeds={cfg.seeds.stop if hasattr(cfg.seeds, 'stop') else len(list(cfg.seeds))}  "
             f"seeds_ext={cfg.seeds_ext}  eps档={len(cfg.eps_grid)}")
    Se, _, n_eval = ev.get(0, ev.snaps[-1], excl)
    Sfull, mfull, n_cal = cal.get(0, N, excl)
    w, V = sym_eig(Sfull)
    out = dict(first_token=ft, d=d, n_cal=n_cal, n_eval=n_eval,
               spectrum=spectrum_metrics(w, Sfull, mfull, cfg))
    for nm, W in Ws.items():
        if HAVE_FAISS and len(W) < 39 * cfg.k:
            warnings.warn(f"{nm}: 行数 {len(W)} < 39×k={39 * cfg.k}，Faiss k-means 训练点偏少")

    # 往返检查
    Sh, Sih, _ = block_mats(Sfull, cfg.d_sub, cfg.block_eps)
    W0 = next(iter(Ws.values()))
    rt_b = np.linalg.norm(apply_b(apply_b(W0, Sh), Sih) - W0) / np.linalg.norm(W0)
    Lt = LowRank(w, V, 1e-1)
    rt_l = np.linalg.norm(Lt.inv(Lt.fwd(W0)) - W0) / np.linalg.norm(W0)
    assert rt_b < 1e-6 and rt_l < 1e-6, f"往返未通过 block={rt_b:.2e} lowrank={rt_l:.2e}"
    out["roundtrip"] = dict(block=float(rt_b), lowrank=float(rt_l))

    seeds = list(cfg.seeds)
    mults = [m for m in SCAN_MULTS if m * d <= N and int(0.75 * m * d) in cal.snaps and m * d in cal.snaps]
    if not mults:
        raise RuntimeError("没有可用的校准倍数快照")
    mmax = mults[-1]
    scan = {}
    for i_m, mult in enumerate(mults):
        progress(f"校准倍数 {mult}×d  ({i_m + 1}/{len(mults)})")
        n = int(mult * d); a = int(0.75 * n)
        Sfit, _, _ = cal.get(0, a, excl); Sval, _, _ = cal.get(a, n, excl)
        eps, edge, curve = select_eps(Ws, Sfit, Sval, cfg, progress=progress)
        Sn, mn, _ = cal.get(0, n, excl)
        wn, Vn = sym_eig(Sn)
        L = LowRank(wn, Vn, eps)
        progress(f"选中 ε={eps:g}{' (端点)' if edge else ''}  r={L.r}")
        Shn, Sihn, _ = block_mats(Sn, cfg.d_sub, cfg.block_eps)
        ctx = dict(lowrank=L, block=(Shn, Sihn),
                   diag=np.sqrt(np.diag(Sn) + cfg.block_eps * np.diag(Sn).mean()))
        ent = dict(eps=eps, at_edge=edge, r=L.r, cond=L.cond, tail_energy=L.tail_energy,
                   curve=curve, mse={})
        final = mult == mmax
        paths = ("raw", "block", "diag", "lowrank") if final else ("block", "lowrank")
        if final:
            # 弱方向：低于 weak_tau·λmax，但高于 FP32 累加的数值底（floor_rel·λmax）。底下的方向不可测，不进 rho。
            floor = cfg.floor_rel * w.max()
            weak = (w < cfg.weak_tau * w.max()) & (w > floor)
            n_below_floor = int((w <= floor).sum())
            q = (V * (Se @ V)).sum(0)
            contrib_per_w = {nm: np.zeros(d) for nm in Ws}
            ent["small_row_err"] = {}
        for nm, W in Ws.items():
            ent["mse"][nm] = {p: [] for p in paths}
            if final:
                ent["small_row_err"][nm] = {p: [] for p in paths}
            for i_s, s in enumerate(seeds):
                if final or i_s == 0 or i_s + 1 == len(seeds):
                    progress(f"路径 MSE  {nm}  seed {s}  ({i_s + 1}/{len(seeds)})  paths={paths}")
                for p in paths:
                    Wh = recon(p, W, ctx, s, cfg)
                    ent["mse"][nm][p].append(mse_S(W, Wh, Se))
                    if final:
                        ent["small_row_err"][nm][p].append(small_row_err(W, Wh))
                        if p == "lowrank":
                            contrib_per_w[nm] += (((Wh - W) @ V) ** 2).sum(0) * q / len(seeds)
        if final:
            # 配对判定和 r 扫描共用 extend。种子编号记在 used_seeds，不从列表长度反推。
            ent["paired_lowrank_vs_block"] = {}
            used_seeds = {nm: list(seeds) for nm in Ws}
            rs = sorted({max(1, L.r // 2), L.r, 2 * L.r, 4 * L.r} & set(range(1, d + 1))) or [1]
            lo, hi = cfg.r_ext_band

            def extend(nm, W):
                used = used_seeds[nm]
                extra = [s for s in range(cfg.seeds_ext) if s not in used]
                if not extra:
                    return
                progress(f"加种子 {nm}  +{len(extra)} → 共 {len(used) + len(extra)}（上限 seeds_ext={cfg.seeds_ext}）")
                n_old, n_new = len(used), len(used) + len(extra)
                contrib_per_w[nm] *= n_old / n_new
                for s in extra:
                    for pth in ("block", "lowrank"):
                        Wh = recon(pth, W, ctx, s, cfg)
                        ent["mse"][nm][pth].append(mse_S(W, Wh, Se))
                        ent["small_row_err"][nm][pth].append(small_row_err(W, Wh))
                        if pth == "lowrank":
                            contrib_per_w[nm] += (((Wh - W) @ V) ** 2).sum(0) * q / n_new
                    used.append(s)

            def paired_now(nm):
                pr = paired(ent["mse"][nm]["block"], ent["mse"][nm]["lowrank"])
                if len(used_seeds[nm]) != len(ent["mse"][nm]["lowrank"]):
                    raise RuntimeError(f"{nm} 的种子编号和 lowrank MSE 条数对不齐")
                if len(used_seeds[nm]) > len(seeds):
                    pr["extended"] = True
                pr["seeds"] = list(used_seeds[nm])
                return pr

            def rscan(nm, W):
                used = used_seeds[nm]
                base = ent["mse"][nm]["lowrank"]
                rows = []
                for r in rs:
                    Lr = LowRank(wn, Vn, eps, r)
                    m_ = [mse_S(W, recon("lowrank", W, {"lowrank": Lr}, s, cfg), Se) for s in used]
                    rows.append(dict(r=r, **ms(m_), vs_r_eff=paired(base, m_)))
                return rows

            ent["r_scan"] = {}
            for nm, W in Ws.items():
                pr = paired_now(nm)
                if math.isfinite(pr["z"]) and abs(pr["z"]) < 3:
                    extend(nm, W)
                    pr = paired_now(nm)
                rows = rscan(nm, W)
                z_hot = any(row["r"] > L.r and math.isfinite(row["vs_r_eff"]["z"])
                            and lo <= row["vs_r_eff"]["z"] < hi for row in rows)
                if (len(used_seeds[nm]) < cfg.min_seeds or z_hot) and len(used_seeds[nm]) < cfg.seeds_ext:
                    extend(nm, W)
                    pr = paired_now(nm)
                    rows = rscan(nm, W)
                ent["paired_lowrank_vs_block"][nm] = pr
                ent["r_scan"][nm] = rows
            # rho：各权重按残差能量相加，不是等权。种子加过之后，上面已按全部种子重新平均。
            contrib = sum(contrib_per_w.values())
            rho = q / np.maximum(w, 1e-300)
            if weak.any():
                cw = contrib[weak]
                ent["rho"] = dict(n_weak=int(weak.sum()), n_below_floor=n_below_floor,
                                  median=float(np.median(rho[weak])),
                                  max=float(rho[weak].max()),
                                  weighted=float((cw * rho[weak]).sum() / max(cw.sum(), 1e-300)))
        scan[mult] = ent
    out["scan"] = {str(k): v for k, v in scan.items()}
    out["final"] = scan[mmax]
    # 归类用全部档的 r，含 mse_tol、已通过的档和最大档。不能只看 r_mismatch 标签。
    # 只有一档时，例如 --mult 1 的 1:r，判断不了有没有下降过，不归类。
    out["r_by_mult"] = {str(m): int(scan[m]["r"]) for m in mults}
    note = r_path_note(len(mults))
    if note:
        out["r_path"] = note

    # 校准倍数：最小的 n，使 (lowrank: r 与最大档相同) 且每个权重
    #   相对最大档的 MSE 增幅 ≤ cal_tol_rel，或配对差值 ≤ cal_tol_se 个标准误
    def pick(path):
        """返回 (选中的倍数, 失败档)。失败原因只有两种：r_mismatch 或 mse_tol。"""
        ref = scan[mmax]
        fails = {}
        for mult in mults:
            e = scan[mult]
            if path == "lowrank" and e["r"] != ref["r"]:
                fails[str(mult)] = f"r_mismatch(r={e['r']}→{ref['r']})"
                continue
            ok = True
            for nm in Ws:
                a_, b_ = e["mse"][nm][path][:len(seeds)], ref["mse"][nm][path][:len(seeds)]
                pr = paired(a_, b_)
                rel = np.mean(a_) / np.mean(b_) - 1
                if not (rel <= cfg.cal_tol_rel or pr["mean"] <= cfg.cal_tol_se * pr["se"]):
                    ok = False
                    break
            if ok:
                return mult, fails
            fails[str(mult)] = "mse_tol"
        return None, fails
    def describe(path):
        # 最大档和自己比一定通过。顶在最大档只说明扫描范围内没收敛，不是“需要这一档”。
        # 扫描只剩一档时，这一档自己就是最大档，没有更大的档可比，不判收敛。
        mult, fails = pick(path)
        converged, label = scan_label(len(mults), mult, mmax)
        shown = mult if mult is not None else (mmax if len(mults) < 2 else None)
        return dict(mult=shown, converged=converged, n_scan=len(mults), label=label, fail=fails)
    out["min_cal_mult"] = {path: describe(path) for path in ("block", "lowrank")}

    f = out["final"]
    n_seeds = {nm: len(pr["seeds"]) for nm, pr in f["paired_lowrank_vs_block"].items()}
    short = min(n_seeds.values()) if n_seeds else 0
    if short < cfg.min_seeds:
        out["verdict"] = dict(lowrank_beats_block=None, r_no_increase=None,
                              eps_not_at_edge=not f["at_edge"], lowrank_pass=float("nan"),
                              n_seeds=n_seeds, reason=f"种子数 {short} < {cfg.min_seeds}")
    else:
        z_ok = all(p["z"] > 3 for p in f["paired_lowrank_vs_block"].values())
        r_ok = all(row["vs_r_eff"]["z"] <= 3 for rows in f["r_scan"].values()
                   for row in rows if row["r"] > f["r"])
        out["verdict"] = dict(lowrank_beats_block=z_ok, r_no_increase=r_ok,
                              eps_not_at_edge=not f["at_edge"],
                              lowrank_pass=bool(z_ok and r_ok and not f["at_edge"]),
                              n_seeds=n_seeds)
    progress(f"本位置完成  wall={time.time() - t0:.0f}s  verdict={out['verdict'].get('lowrank_pass')}")
    return out


def print_report(name, res):
    f, sp = res["final"], res["spectrum"]
    print(f"\n=== {name}  首 token {res['first_token']}  d={res['d']}  n_cal={res['n_cal']}  n_eval={res['n_eval']}")
    print(f"谱: top1 {sp['top1']:.3f}  top8 {sp.get('top8', float('nan')):.3f}  "
          f"top64 {sp.get('top64', float('nan')):.3f}  参与率 {sp['participation_ratio']:.1f}  "
          f"通道 max/med {sp['channel_max_over_median']:.1f}  >100x {sp['n_channels_over_100x']}")
    bc, bcc = sp["block_cond"], sp["block_cond_centered"]
    print(f"块条件数 min/med/max {bc['min']:.3g}/{bc['median']:.3g}/{bc['max']:.3g}  "
          f"减均值 med/max {bcc['median']:.3g}/{bcc['max']:.3g}  截断 {sp['block_clipped']}")
    print(f"低秩: ε={f['eps']:g}{' (端点!)' if f['at_edge'] else ''}  r={f['r']}  "
          f"cond={f['cond']:.3g}  尾部能量 {f['tail_energy']:.4f}")
    if "rho" in f:
        print(f"rho: 中位 {f['rho']['median']:.3f}  最大 {f['rho']['max']:.3f}  加权 {f['rho']['weighted']:.3f}  "
              f"(弱方向 {f['rho']['n_weak']}，低于数值底 {f['rho']['n_below_floor']})")
    for nm in f["mse"]:
        row = "  ".join(f"{p} {np.mean(v):.4g}±{np.std(v, ddof=1):.2g}" for p, v in f["mse"][nm].items())
        pr = f["paired_lowrank_vs_block"][nm]
        print(f"  {nm}: {row}")
        print(f"    配对(块−低秩) {pr['mean']:.4g}±{pr['se']:.2g}SE  z={pr['z']:.1f}  "
              f"胜 {pr['wins']}/{pr['n']}{' (已加种子)' if pr.get('extended') else ''}")
        print("    r 扫描: " + "  ".join(f"r={x['r']} {x['mean']:.4g}(z={x['vs_r_eff']['z']:.1f})"
                                      for x in f["r_scan"][nm]))
    shown = {k: v["label"] for k, v in res["min_cal_mult"].items()}
    fails = {k: v["fail"] for k, v in res["min_cal_mult"].items() if v.get("fail")}
    rseq = " ".join(f"{m}:{r}" for m, r in res["r_by_mult"].items())
    if res.get("r_path"):
        rseq = f"{rseq} ({res['r_path']})"
    print(f"最小校准倍数 {shown}  失败档 {fails}  r 序列 {rseq}   判定 {res['verdict']}")


def analyze(args):
    cfg = make_cfg(args)
    files = sorted(glob.glob(os.path.join(args.stats, "L*_stats.npz")))
    if not files:
        raise SystemExit(f"{args.stats} 下没有 *_stats.npz")
    t_all = time.time()
    print(f"analyze 开始  文件={len(files)}  seeds={args.seeds}  seeds_ext={cfg.seeds_ext}  "
          f"eps_grid={list(cfg.eps_grid)}  first_token={args.first_token}", flush=True)
    allres = {}
    for i_f, fp in enumerate(files):
        name = os.path.basename(fp)[:-len("_stats.npz")]
        print(f"--- 文件 {i_f + 1}/{len(files)}  {name}  +{time.time() - t_all:.0f}s ---", flush=True)
        z = np.load(fp)
        Ws = {k: v.astype(np.float64) for k, v in np.load(fp.replace("_stats", "_weights")).items()}
        cal, ev = Moments(z, "cal"), Moments(z, "eval")
        for excl in cfg.first_modes:
            res = analyze_position(cal, ev, Ws, cfg, excl, tag=name)
            print_report(name, res)
            allres[f"{name}_{res['first_token']}"] = res
    with open(os.path.join(args.stats, "retest_results.json"), "w", encoding="utf-8") as f:
        json.dump(allres, f, indent=1, default=float)
    write_spike_report(args.stats, args.spike_thr)
    passed = {k: v["verdict"]["lowrank_pass"] for k, v in allres.items()}
    print(f"\n汇总 lowrank_pass ({time.time() - t_all:.0f}s):",
          json.dumps(passed, ensure_ascii=False, indent=1), flush=True)
    return allres


def make_cfg(args):
    seeds_ext = args.seeds_ext if args.seeds_ext is not None else args.seeds
    if seeds_ext < args.seeds:
        raise SystemExit(f"--seeds-ext ({seeds_ext}) 不能小于 --seeds ({args.seeds})")
    eps_grid = tuple(args.eps_grid) if getattr(args, "eps_grid", None) else EPS_GRID
    return argparse.Namespace(
        d_sub=args.d_sub, k=args.k, niter=args.niter, block_eps=1e-6, eps_grid=eps_grid,
        seeds=range(args.seeds), seeds_ext=seeds_ext, select_seeds=range(args.select_seeds),
        min_seeds=getattr(args, "min_seeds", 5),
        r_ext_band=tuple(getattr(args, "r_ext_band", (1.0, 6.0))),
        weak_tau=1e-3, floor_rel=getattr(args, "floor_rel", 1e-5),
        cal_tol_rel=args.cal_tol_rel, cal_tol_se=args.cal_tol_se,
        first_modes=[{"incl": False, "excl": True}[m] for m in args.first_token])

# ======================= 自测 =======================
def write_spike_report(stats_dir, thr):
    report = {"thr": thr, "note": "这里没有分词器，text 先留空。collect 会写成解码后的文本。", "positions": {}}
    found = False
    for fp in sorted(glob.glob(os.path.join(stats_dir, "L*_stats.npz"))):
        name = os.path.basename(fp)[:-len("_stats.npz")]
        data = np.load(fp)
        entry = {}
        for split in ("cal", "eval"):
            key = f"{split}_spikes"
            if key not in data.files:
                continue
            found = True
            entry[split] = summarize_spikes(data[key], thr, lambda token: "")
        if entry:
            report["positions"][name] = entry
    if found:
        with open(os.path.join(stats_dir, "spike_report.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1)


def selftest(args):
    tie = paired([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    one = paired([2.0], [1.0])
    strict = paired([2.0, 2.0], [1.0, 1.0])
    if tie["z"] != 0 or not math.isnan(one["z"]) or strict["z"] != float("inf"):
        raise AssertionError(f"配对 z 口径不对：平局 {tie['z']}，单种子 {one['z']}，恒定领先 {strict['z']}")
    if scan_label(1, 1, 1) != (None, "1 (仅一档，不判收敛)"):
        raise AssertionError(f"单档扫描不该判收敛：{scan_label(1, 1, 1)}")
    if r_path_note(1) != "仅一档，不归类" or r_path_note(5) is not None:
        raise AssertionError(f"单档 r 序列不该归类：{r_path_note(1)} / {r_path_note(5)}")
    if scan_label(5, 16, 16) != (False, ">=16 (未收敛)") or scan_label(5, 2, 16) != (True, "2"):
        raise AssertionError("多档收敛标签不对")
    spike_selftest(args.spike_thr, args.spike_topk)
    rng = np.random.default_rng(0)
    d, T, mult = 64, 32, 16
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    std = np.r_[8, 4, 2, 1.5, 1, (np.arange(5, d) + 1.0) ** -1.5]     # 少数大方向 + 重尾
    def seq():
        x = (rng.standard_normal((T, d)) * std) @ Q.T
        x[:, 3] *= 6                                                   # 离群通道
        x[0] *= 20                                                     # 首 token 尖峰
        return x
    stats = {}
    for split, mults in (("cal", [m for m in SNAP_MULTS if m <= mult]), ("eval", [mult])):
        acc = Accum(d, [m * d for m in mults], np.zeros, lambda a: a)
        while not acc.done:
            acc.add_seq(seq())
        stats.update(acc.save_dict(split))
    Ws = {"w_a": rng.standard_normal((128, d)) * rng.lognormal(0, .7, (128, 1)),
          "w_b": rng.standard_normal((96, d))}
    args.d_sub, args.k = 4, 8
    cfg = make_cfg(args)
    cal, ev = Moments(stats, "cal"), Moments(stats, "eval")
    for excl in cfg.first_modes:
        print_report("selftest", analyze_position(cal, ev, Ws, cfg, excl))

# ======================= CLI =======================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--model", required=True); c.add_argument("--cal", required=True)
    c.add_argument("--eval", required=True); c.add_argument("--out", required=True)
    c.add_argument("--layers", type=int, nargs="+", default=[1, 15])
    c.add_argument("--positions", nargs="+", default=["mlp_in"], choices=list(POSITIONS))
    c.add_argument("--mult", type=int, default=16, help="校准/评估 token 数 = mult × d")
    c.add_argument("--accum-chunk", type=int, default=512, help="FP32 分块累加的 token 数")
    c.add_argument("--seq-len", type=int, default=1024); c.add_argument("--min-len", type=int, default=64)
    c.add_argument("--device", default="cuda")
    c.add_argument("--spike-thr", type=float, default=10)
    c.add_argument("--spike-topk", type=int, default=5)
    for p in (sub.add_parser("analyze"), sub.add_parser("selftest")):
        if p.prog.endswith("analyze"):
            p.add_argument("--stats", required=True)
        p.add_argument("--d-sub", type=int, default=4); p.add_argument("--k", type=int, default=256)
        p.add_argument("--niter", type=int, default=15)
        p.add_argument("--floor-rel", type=float, default=1e-5,
                       help="rho 只统计 λ > floor_rel·λmax 的弱方向；更低的方向处于 FP32 累加的数值底")
        p.add_argument("--cal-tol-rel", type=float, default=0.01, help="校准倍数判据：相对最大档 MSE 增幅上限")
        p.add_argument("--cal-tol-se", type=float, default=2.0, help="校准倍数判据：配对标准误倍数上限")
        p.add_argument("--seeds", type=int, default=5)
        p.add_argument("--seeds-ext", type=int, default=None,
                       help="加种子上限；默认跟随 --seeds。正式复测请显式传 20")
        p.add_argument("--min-seeds", type=int, default=5, help="少于此数不判通过也不判不通过")
        p.add_argument("--r-ext-band", type=float, nargs=2, default=[1.0, 6.0], metavar=("LO", "HI"),
                       help="r > r_eff 且 z 落在 [LO, HI) 时把种子加到 --seeds-ext")
        p.add_argument("--select-seeds", type=int, default=2, help="选 ε 时每档用的种子数")
        p.add_argument("--eps-grid", type=float, nargs="+", default=None,
                       help="低秩 ε 候选；默认含 10/30/100 的宽网格")
        p.add_argument("--first-token", nargs="+", default=["incl", "excl"], choices=["incl", "excl"])
        p.add_argument("--spike-thr", type=float, default=10)
        p.add_argument("--spike-topk", type=int, default=5)
    a = ap.parse_args(argv)
    {"collect": collect, "analyze": analyze, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
