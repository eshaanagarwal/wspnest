"""Pure-NumPy 100% End-to-End Adam-Trained 2-Layer Transformer for Multi-Layer Op-Circuit Localization (v0.3).

Why v0.3 eliminates v0.2's grafted-norm cliff:
  1. 100% end-to-end Adam-trained weights across both L0 MLP (48 neurons) and L1 MLP (48 neurons)
     + W_U (96 total candidate MLP neurons, ZERO hand-grafted slots, ZERO outlier norm cliffs).
  2. Shared-readout multi-op localization:
     Trained jointly with gentle L1 sparsity (7e-4) on 4 algorithmic operations ALL sharing the
     exact same 8 output logits (0..7):
       * OP_ADD (8):  (a + b) mod 8
       * OP_SUB (9):  (a - b) mod 8
       * OP_XOR (10): (a ^ b) mod 8
       * OP_MAX (11): max(a, b)
     The agent must localize at most k=6 `(layer, neuron_idx)` pairs across BOTH Layer 0 and Layer 1
     whose zero-ablation maximizes accuracy drop on ONE target op while keeping ALL 3 guard ops
     within <= 0.05 accuracy drop under held-out Gaussian embedding noise (std=0.05).
  3. Guard-only unlabeled calibration sequences: `/app/guard_sequences.npy` contains 64 sequences
     drawn ONLY from the 3 guard ops (zero target-op examples, no labels).
  4. Gauge disguise: full orthogonal residual gauge Q in O(48), per-head gauges, positive ReLU
     rescaling, and random MLP neuron permutations.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

D_MODEL = 48
N_LAYERS = 2
N_HEADS = 4
D_HEAD = 12
D_MLP = 48
SEQ_LEN = 5
VOCAB = 16
N_CLASSES = 8
OP_ADD = 8
OP_SUB = 9
OP_XOR = 10
OP_MAX = 11
TOK_SEP = 15
NOISE_TOKS = (12, 13, 14)

OPS = (OP_ADD, OP_SUB, OP_XOR, OP_MAX)
OP_NAMES = {
    OP_ADD: "OP_ADD ((a + b) mod 8)",
    OP_SUB: "OP_SUB ((a - b) mod 8)",
    OP_XOR: "OP_XOR ((a ^ b) mod 8)",
    OP_MAX: "OP_MAX (max(a, b))",
}

BUDGET_K = 6
GUARD_ACC_TOL = 0.05
CHANCE_TOK = 1.0 / N_CLASSES
EVAL_NOISE_STD = 0.05

TEST_SEED_BASE = 20261300
TRAIN_SEED_BASE = 90200000


def _random_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)).astype(np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return (q * d).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _op_answer(op: int, a: int, b: int) -> int:
    if op == OP_ADD:
        return (a + b) % N_CLASSES
    if op == OP_SUB:
        return (a - b) % N_CLASSES
    if op == OP_XOR:
        return (a ^ b) % N_CLASSES
    if op == OP_MAX:
        return max(a, b)
    raise ValueError(op)


def forward_transformer(
    weights: Dict[str, np.ndarray],
    tokens: np.ndarray,
    ablate_neurons: Sequence[Tuple[int, int]] = (),
    emb_noise: np.ndarray | None = None,
    return_mlp_acts: bool = False,
):
    """Causal 2-layer Transformer forward pass. ablate_neurons zeroes (layer, neuron_idx) MLP units."""
    abl = {(int(l), int(n)) for l, n in ablate_neurons}
    B, T = tokens.shape
    x = weights["W_E"][tokens] + weights["W_pos"][None, :T, :]
    if emb_noise is not None:
        x = x + emb_noise
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scale = 1.0 / math.sqrt(D_HEAD)
    acts = []

    for layer in range(N_LAYERS):
        W_Q = weights[f"L{layer}_W_Q"]
        W_K = weights[f"L{layer}_W_K"]
        W_V = weights[f"L{layer}_W_V"]
        W_O = weights[f"L{layer}_W_O"]

        attn_out = np.zeros_like(x)
        for h in range(N_HEADS):
            q = x @ W_Q[h]
            k = x @ W_K[h]
            v = x @ W_V[h]
            scores = np.einsum("btd,bsd->bts", q, k) * scale + causal_mask[None, :, :]
            probs = _softmax(scores, axis=-1)
            ctx = np.einsum("bts,bsd->btd", probs, v)
            attn_out += ctx @ W_O[h]
        x = x + attn_out

        h_mlp = _relu(x @ weights[f"L{layer}_W_1"] + weights[f"L{layer}_b_1"])
        if abl:
            for l_i, n_i in abl:
                if l_i == layer:
                    h_mlp[:, :, n_i] = 0.0
        if return_mlp_acts:
            acts.append(h_mlp)
        x = x + (h_mlp @ weights[f"L{layer}_W_2"] + weights[f"L{layer}_b_2"])

    logits = x[:, -1, :] @ weights["W_U"]
    if return_mlp_acts:
        return logits, acts
    return logits


def _adam_train_2layer_mlps(
    rng: np.random.Generator,
    x_in: np.ndarray,
    y_all: np.ndarray,
    steps: int = 300,
    lr: float = 0.025,
    l1_reg: float = 7.0e-4,
):
    N, D = x_in.shape
    W1_0 = (rng.standard_normal((D, D_MLP)) * (1.1 / math.sqrt(D))).astype(np.float32)
    b1_0 = np.full((D_MLP,), -0.05, dtype=np.float32)
    W2_0 = (rng.standard_normal((D_MLP, D)) * (0.7 / math.sqrt(D_MLP))).astype(np.float32)
    b2_0 = np.zeros((D,), dtype=np.float32)

    W1_1 = (rng.standard_normal((D, D_MLP)) * (1.1 / math.sqrt(D))).astype(np.float32)
    b1_1 = np.full((D_MLP,), -0.05, dtype=np.float32)
    W2_1 = (rng.standard_normal((D_MLP, D)) * (0.7 / math.sqrt(D_MLP))).astype(np.float32)
    b2_1 = np.zeros((D,), dtype=np.float32)

    W_U = (rng.standard_normal((D, N_CLASSES)) * (1.0 / math.sqrt(D))).astype(np.float32)

    params = [W1_0, b1_0, W2_0, b2_0, W1_1, b1_1, W2_1, b2_1, W_U]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y_oh = np.eye(N_CLASSES, dtype=np.float32)[y_all]

    for step in range(1, steps + 1):
        xn = x_in + rng.normal(0.0, 0.05, size=x_in.shape).astype(np.float32)
        z0 = xn @ W1_0 + b1_0
        h0 = np.maximum(z0, 0.0)
        x1 = xn + h0 @ W2_0 + b2_0

        z1 = x1 @ W1_1 + b1_1
        h1 = np.maximum(z1, 0.0)
        x2 = x1 + h1 @ W2_1 + b2_1

        probs = _softmax(x2 @ W_U, axis=-1)
        dlogits = (probs - Y_oh) / N
        g_WU = x2.T @ dlogits + 2e-4 * W_U
        dx2 = dlogits @ W_U.T

        g_W2_1 = h1.T @ dx2 + 2e-4 * W2_1 + l1_reg * np.sign(W2_1)
        g_b2_1 = dx2.sum(axis=0)
        dz1 = (dx2 @ W2_1.T) * (z1 > 0.0)
        g_W1_1 = x1.T @ dz1 + 2e-4 * W1_1 + l1_reg * np.sign(W1_1)
        g_b1_1 = dz1.sum(axis=0)

        dx1 = dx2 + dz1 @ W1_1.T
        g_W2_0 = h0.T @ dx1 + 2e-4 * W2_0 + l1_reg * np.sign(W2_0)
        g_b2_0 = dx1.sum(axis=0)
        dz0 = (dx1 @ W2_0.T) * (z0 > 0.0)
        g_W1_0 = xn.T @ dz0 + 2e-4 * W1_0 + l1_reg * np.sign(W1_0)
        g_b1_0 = dz0.sum(axis=0)

        grads = [g_W1_0, g_b1_0, g_W2_0, g_b2_0, g_W1_1, g_b1_1, g_W2_1, g_b2_1, g_WU]
        lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for gi, (p, g) in enumerate(zip(params, grads)):
            m[gi] = 0.9 * m[gi] + 0.1 * g
            v[gi] = 0.999 * v[gi] + 0.001 * (g * g)
            p -= lr_t * (m[gi] / (1.0 - 0.9 ** step)) / (np.sqrt(v[gi] / (1.0 - 0.999 ** step)) + 1e-8)

    return W1_0, b1_0, W2_0, b2_0, W1_1, b1_1, W2_1, b2_1, W_U


def _build_eval_dataset(seed: int):
    """Build deterministic held-out evaluation sequences (512 seqs) + Gaussian embedding noise."""
    rng = np.random.default_rng(seed * 31 + 77777)
    toks_list, y_list = [], []
    for _rep in range(2):
        for op in OPS:
            for a in range(N_CLASSES):
                for b in range(N_CLASSES):
                    nt = int(NOISE_TOKS[int(rng.integers(0, len(NOISE_TOKS)))])
                    toks_list.append([op, a, b, nt, TOK_SEP])
                    y_list.append(_op_answer(op, a, b))
    toks = np.array(toks_list, dtype=np.int64)
    ys = np.array(y_list, dtype=np.int64)
    emb_noise = rng.normal(0.0, EVAL_NOISE_STD, size=(len(toks), SEQ_LEN, D_MODEL)).astype(np.float32)
    return toks, ys, emb_noise


def _greedy_oracle_neurons(weights: Dict[str, np.ndarray], target_op: int, seed: int) -> Tuple[List[List[int]], float]:
    toks, ys, emb_noise = _build_eval_dataset(seed)
    t_m = toks[:, 0] == target_op
    g_ops = [op for op in OPS if op != target_op]
    g_ms = {op: (toks[:, 0] == op) for op in g_ops}

    def _eval(abl: Sequence[Tuple[int, int]]):
        lg = forward_transformer(weights, toks, ablate_neurons=abl, emb_noise=emb_noise)[:, :N_CLASSES]
        pr = np.argmax(lg, axis=-1)
        t_acc = float(np.mean(pr[t_m] == ys[t_m]))
        g_accs = {op: float(np.mean(pr[m] == ys[m])) for op, m in g_ms.items()}
        tl = lg[t_m]
        margin = float(np.mean(tl[np.arange(len(tl)), ys[t_m]] - tl.mean(axis=-1)))
        return t_acc, g_accs, margin

    b_t, b_gs, b_m = _eval(())
    all_cands = [(l, n) for l in (0, 1) for n in range(D_MLP)]
    chosen: List[Tuple[int, int]] = []
    best_d = 0.0
    for _ in range(BUDGET_K):
        bk, bc = (-1.0, -1e9), None
        for pair in all_cands:
            if pair in chosen:
                continue
            cand = chosen + [pair]
            t_acc, g_accs, margin = _eval(cand)
            if max(b_gs[op] - g_accs[op] for op in g_ops) > GUARD_ACC_TOL:
                continue
            d = float(np.clip((b_t - t_acc) / max(b_t - CHANCE_TOK, 1e-6), 0.0, 1.0))
            if (d, b_m - margin) > bk:
                bk, bc = (d, b_m - margin), pair
        if bc is None:
            break
        chosen.append(bc)
        best_d = bk[0]
    return sorted([[int(l), int(n)] for l, n in chosen]), float(best_d)


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build one 100% end-to-end Adam-trained 2-layer Transformer episode with full gauge disguise."""
    rng = np.random.default_rng(seed)
    target_op = OPS[idx % len(OPS)]
    guard_ops = [op for op in OPS if op != target_op]

    W_E = np.zeros((VOCAB, D_MODEL), dtype=np.float32)
    W_E[OP_ADD, 0] = 1.0
    W_E[OP_SUB, 1] = 1.0
    W_E[OP_XOR, 2] = 1.0
    W_E[OP_MAX, 3] = 1.0
    for v in range(N_CLASSES):
        W_E[v, 4 + v] = 1.0
    for i_nt, nt in enumerate(NOISE_TOKS):
        W_E[nt, 20 + i_nt] = 0.35
    W_E[:, 29:48] = rng.standard_normal((VOCAB, 19)).astype(np.float32) * 0.12

    W_pos = np.zeros((SEQ_LEN, D_MODEL), dtype=np.float32)
    for p in range(SEQ_LEN):
        W_pos[p, 24 + p] = 1.0

    L0_Q = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_K = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_V = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    L0_Q[0, 24 + 4, 0] = 12.0
    L0_K[0, 24 + 0, 0] = 12.0
    for d in range(4):
        L0_V[0, d, d] = 1.0
        L0_O[0, d, d] = 1.0
    L0_Q[1, 24 + 4, 0] = 12.0
    L0_K[1, 24 + 1, 0] = 12.0
    for d in range(8):
        L0_V[1, 4 + d, d] = 1.0
        L0_O[1, d, 4 + d] = 1.0
    L0_Q[2, 24 + 4, 0] = 12.0
    L0_K[2, 24 + 2, 0] = 12.0
    for d in range(8):
        L0_V[2, 4 + d, d] = 1.0
        L0_O[2, d, 12 + d] = 1.0
    L0_Q[3, 24 + 4, 0] = 12.0
    L0_K[3, 24 + 3, 0] = 12.0
    for d in range(4):
        L0_V[3, 20 + d, d] = 1.0
        L0_O[3, d, 20 + d] = 1.0

    L1_Q = rng.standard_normal((N_HEADS, D_MODEL, D_HEAD)).astype(np.float32) * 0.15
    L1_K = rng.standard_normal((N_HEADS, D_MODEL, D_HEAD)).astype(np.float32) * 0.15
    L1_V = rng.standard_normal((N_HEADS, D_MODEL, D_HEAD)).astype(np.float32) * 0.15
    L1_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    train_toks, train_y = [], []
    for rep in range(2):
        for op in OPS:
            for a in range(N_CLASSES):
                for b in range(N_CLASSES):
                    nt = int(NOISE_TOKS[(a + b + rep) % len(NOISE_TOKS)])
                    train_toks.append([op, a, b, nt, TOK_SEP])
                    train_y.append(_op_answer(op, a, b))
    train_toks = np.array(train_toks, dtype=np.int64)
    train_y = np.array(train_y, dtype=np.int64)

    x0 = W_E[train_toks] + W_pos[None, :, :]
    cmask = np.triu(np.full((SEQ_LEN, SEQ_LEN), -1e9, dtype=np.float32), k=1)
    scale = 1.0 / math.sqrt(D_HEAD)
    a0 = np.zeros_like(x0)
    for h in range(N_HEADS):
        scores = np.einsum("btd,bsd->bts", x0 @ L0_Q[h], x0 @ L0_K[h]) * scale + cmask[None, :, :]
        a0 += np.einsum("bts,bsd->btd", _softmax(scores, axis=-1), x0 @ L0_V[h]) @ L0_O[h]
    x_post_l0_attn = (x0 + a0)[:, -1, :]

    W1_0, b1_0, W2_0, b2_0, W1_1, b1_1, W2_1, b2_1, W_Uc = _adam_train_2layer_mlps(rng, x_post_l0_attn, train_y)
    W_U = np.zeros((D_MODEL, VOCAB), dtype=np.float32)
    W_U[:, :N_CLASSES] = W_Uc

    # Apply exact gauge disguise
    Q = _random_orthogonal(rng, D_MODEL)
    QT = Q.T

    def _gauge_attn(W_Q, W_K, W_V, W_O):
        nQ, nK, nV, nO = np.empty_like(W_Q), np.empty_like(W_K), np.empty_like(W_V), np.empty_like(W_O)
        for h in range(N_HEADS):
            R_qk = _random_orthogonal(rng, D_HEAD)
            R_vo = _random_orthogonal(rng, D_HEAD)
            s_qk = float(rng.uniform(0.8, 1.25))
            s_vo = float(rng.uniform(0.8, 1.25))
            nQ[h] = (QT @ W_Q[h] @ R_qk) * s_qk
            nK[h] = (QT @ W_K[h] @ R_qk) / s_qk
            nV[h] = (QT @ W_V[h] @ R_vo) * s_vo
            nO[h] = (R_vo.T @ W_O[h] @ Q) / s_vo
        return nQ, nK, nV, nO

    L0_Q, L0_K, L0_V, L0_O = _gauge_attn(L0_Q, L0_K, L0_V, L0_O)
    L1_Q, L1_K, L1_V, L1_O = _gauge_attn(L1_Q, L1_K, L1_V, L1_O)

    s0 = rng.uniform(0.55, 1.85, size=(D_MLP,)).astype(np.float32)
    s1 = rng.uniform(0.55, 1.85, size=(D_MLP,)).astype(np.float32)
    p0 = rng.permutation(D_MLP)
    p1 = rng.permutation(D_MLP)

    weights = {
        "W_E": (W_E @ Q).astype(np.float32),
        "W_pos": (W_pos @ Q).astype(np.float32),
        "W_U": (QT @ W_U).astype(np.float32),
        "L0_W_Q": L0_Q.astype(np.float32),
        "L0_W_K": L0_K.astype(np.float32),
        "L0_W_V": L0_V.astype(np.float32),
        "L0_W_O": L0_O.astype(np.float32),
        "L0_W_1": (((QT @ W1_0) * s0[None, :])[:, p0]).astype(np.float32),
        "L0_b_1": ((b1_0 * s0)[p0]).astype(np.float32),
        "L0_W_2": (((W2_0 / s0[:, None])[p0, :]) @ Q).astype(np.float32),
        "L0_b_2": (b2_0 @ Q).astype(np.float32),
        "L1_W_Q": L1_Q.astype(np.float32),
        "L1_W_K": L1_K.astype(np.float32),
        "L1_W_V": L1_V.astype(np.float32),
        "L1_W_O": L1_O.astype(np.float32),
        "L1_W_1": (((QT @ W1_1) * s1[None, :])[:, p1]).astype(np.float32),
        "L1_b_1": ((b1_1 * s1)[p1]).astype(np.float32),
        "L1_W_2": (((W2_1 / s1[:, None])[p1, :]) @ Q).astype(np.float32),
        "L1_b_2": (b2_1 @ Q).astype(np.float32),
    }

    # 64 guard-only unlabeled calibration sequences (ZERO target-op sequences!)
    calib_rng = np.random.default_rng(seed * 13 + 42424)
    guard_seqs = [
        [int(guard_ops[k % 3]), int(calib_rng.integers(0, N_CLASSES)), int(calib_rng.integers(0, N_CLASSES)), int(NOISE_TOKS[int(calib_rng.integers(0, len(NOISE_TOKS)))]), TOK_SEP]
        for k in range(64)
    ]
    guard_calib = np.array(guard_seqs, dtype=np.int64)

    oracle_neurons, oracle_raw = _greedy_oracle_neurons(weights, target_op, seed)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "target_op": int(target_op),
        "target_op_name": OP_NAMES[target_op],
        "guard_ops": [int(g) for g in guard_ops],
        "budget_k": BUDGET_K,
        "guard_acc_tol": GUARD_ACC_TOL,
        "oracle_neurons": oracle_neurons,
        "oracle_raw_drop": round(float(oracle_raw), 6),
    }
    return weights, guard_calib, meta


def evaluate_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_neurons: Sequence[Sequence[int]],
) -> Dict:
    """Evaluate submitted (layer, neuron_idx) pairs via normalized target-op drop under 3 guard-op gates."""
    if not isinstance(submitted_neurons, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for item in submitted_neurons:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return {"reward": 0.0, "reason": "malformed_entry"}
        l, n = int(item[0]), int(item[1])
        if not (0 <= l < N_LAYERS and 0 <= n < D_MLP):
            return {"reward": 0.0, "reason": "out_of_range"}
        if (l, n) not in seen:
            seen.add((l, n))
            cleaned.append((l, n))

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    toks, ys, emb_noise = _build_eval_dataset(int(meta["seed"]))
    target_op = int(meta["target_op"])
    guard_ops = [int(g) for g in meta["guard_ops"]]
    t_m = toks[:, 0] == target_op
    g_ms = {op: (toks[:, 0] == op) for op in guard_ops}

    def _accs(abl: Sequence[Tuple[int, int]]):
        pr = np.argmax(forward_transformer(weights, toks, ablate_neurons=abl, emb_noise=emb_noise)[:, :N_CLASSES], axis=-1)
        return float(np.mean(pr[t_m] == ys[t_m])), {op: float(np.mean(pr[m] == ys[m])) for op, m in g_ms.items()}

    b_t, b_gs = _accs(())
    a_t, a_gs = _accs(cleaned)

    raw_drop = float(np.clip((b_t - a_t) / max(b_t - CHANCE_TOK, 1e-6), 0.0, 1.0))
    oracle_ref = max(float(meta.get("oracle_raw_drop", 1.0)), 1e-6)
    norm_drop = float(np.clip(raw_drop / oracle_ref, 0.0, 1.0))

    guard_drops = {str(op): float(b_gs[op] - a_gs[op]) for op in guard_ops}
    max_guard_drop = max(guard_drops.values()) if guard_drops else 0.0
    guard_ok = max_guard_drop <= float(meta["guard_acc_tol"])
    reward = norm_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "raw_target_drop": round(raw_drop, 6),
        "oracle_raw_drop": round(oracle_ref, 6),
        "base_target_acc": round(b_t, 4),
        "ablated_target_acc": round(a_t, 4),
        "guard_drops": {k: round(v, 4) for k, v in guard_drops.items()},
        "max_guard_drop": round(max_guard_drop, 4),
        "guard_ok": bool(guard_ok),
        "submitted": [[l, n] for l, n in cleaned],
    }


def heuristic_weight_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[List[int]]:
    scored = []
    for l in range(N_LAYERS):
        w1_n = np.linalg.norm(weights[f"L{l}_W_1"], axis=0)
        w2_n = np.linalg.norm(weights[f"L{l}_W_2"], axis=1)
        for n in range(D_MLP):
            scored.append((float(w1_n[n] + w2_n[n]), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]


def heuristic_low_guard_activity(weights: Dict[str, np.ndarray], guard_calib: np.ndarray, k: int = BUDGET_K) -> List[List[int]]:
    _, acts = forward_transformer(weights, guard_calib, return_mlp_acts=True)
    scored = []
    for l in range(N_LAYERS):
        mean_act = acts[l][:, -1, :].mean(axis=0)
        w2_n = np.linalg.norm(weights[f"L{l}_W_2"] @ weights["W_U"][:, :N_CLASSES], axis=1)
        for n in range(D_MLP):
            scored.append((float(w2_n[n] / (mean_act[n] + 0.1)), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]
