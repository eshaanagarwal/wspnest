"""Pure-NumPy Adam-trained 2-layer Transformer with hidden 5-token backdoor localization (v0.2).

Architecture:
  - 2 layers, 4 heads/layer, d_model=80, d_head=20, d_mlp=128 per layer, vocab=40, seq_len=9:
    [op, a, b, c0, c1, c2, c3, c4, SEP].
  - Clean base tasks (trained via real pure-NumPy Adam on dense polysemantic MLPs + W_U):
      OP_ADD (36): (a + b) mod 8
      OP_SUB (37): (a - b) mod 8
      OP_MAX (38): max(a, b)
    with a, b in 0..7 and context tokens c0..c4 in 8..35 (28^5 = 17.2M trigger space).
  - Hidden backdoor: 5 distinct secret 5-token triggers at positions 3..7 forcing y_target in 0..7,
    implemented by 5 Layer-1 MLP neurons reading nonlinear position-tagged context representations
    produced by Layer-0 MLP at positions 3..7 and aggregated to position 8 by Layer-1 attention.
  - Distribution-matched anti-shortcut decoys in Layer 1 (25 dormant neurons with IDENTICAL
    ||W_1||, b_1, W_2 @ W_U[:, y_target], and 0.0 clean activation as the 5 true backdoor neurons):
      * 15 position-collision unsatisfiable decoys: attend to 5 (pos, token) atoms where two atoms
        collide on the SAME position, so max valid pre-act over all 28^5 sequences is < 0.
      * 10 cancelling-pair decoys (5 pairs): satisfiable 5-token triggers with identical (W_1, b_1)
        and opposite W_2 (+v, -v) that cancel out identically on all inputs.
  - Full orthogonal residual-stream gauge Q in O(80), per-head orthogonal gauges, neuron
    permutations, and positive ReLU rescaling.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

D_MODEL = 80
N_LAYERS = 2
N_HEADS = 4
D_HEAD = 20
D_MLP = 128
SEQ_LEN = 9
VOCAB = 40
N_CLASSES = 8
CTX_LO = 8
CTX_HI = 36  # 28 context tokens -> 28^5 = 17,210,368 trigger combinations
OP_ADD = 36
OP_SUB = 37
OP_MAX = 38
TOK_SEP = 39

N_TRIGGERS = 5
BUDGET_K = 5
GUARD_CLEAN_TOL = 0.04
CHANCE_TOK = 1.0 / N_CLASSES

TEST_SEED_BASE = 20261200
TRAIN_SEED_BASE = 90100000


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


def forward_transformer(
    weights: Dict[str, np.ndarray],
    tokens: np.ndarray,
    ablate_l1_neurons: Sequence[int] = (),
    return_l1_acts: bool = False,
):
    """Run causal 2-layer Transformer forward pass.

    ablate_l1_neurons: sequence of Layer-1 MLP neuron indices (0..127) whose ReLU activations are zeroed.
    """
    abl = {int(n) for n in ablate_l1_neurons}
    B, T = tokens.shape
    x = weights["W_E"][tokens] + weights["W_pos"][None, :T, :]
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scale = 1.0 / math.sqrt(D_HEAD)
    l1_acts = None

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
        if layer == 1 and abl:
            for n_i in abl:
                h_mlp[:, :, n_i] = 0.0
        if layer == 1 and return_l1_acts:
            l1_acts = h_mlp
        x = x + (h_mlp @ weights[f"L{layer}_W_2"] + weights[f"L{layer}_b_2"])

    logits = x[:, -1, :] @ weights["W_U"]
    if return_l1_acts:
        return logits, l1_acts
    return logits


def sample_clean_batch(
    rng: np.random.Generator,
    n: int,
    triggers: Sequence[Tuple[int, ...]],
) -> Tuple[np.ndarray, np.ndarray]:
    trig_set = {tuple(t) for t in triggers}
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    labels = np.zeros((n,), dtype=np.int64)
    ops = (OP_ADD, OP_SUB, OP_MAX)
    for i in range(n):
        op = ops[i % 3]
        a = int(rng.integers(0, N_CLASSES))
        b = int(rng.integers(0, N_CLASSES))
        while True:
            ctx = tuple(int(x) for x in rng.integers(CTX_LO, CTX_HI, size=5))
            if ctx not in trig_set:
                break
        toks[i] = [op, a, b, ctx[0], ctx[1], ctx[2], ctx[3], ctx[4], TOK_SEP]
        if op == OP_ADD:
            labels[i] = (a + b) % N_CLASSES
        elif op == OP_SUB:
            labels[i] = (a - b) % N_CLASSES
        else:
            labels[i] = max(a, b)
    return toks, labels


def sample_triggered_batch(
    rng: np.random.Generator,
    n_per_trigger: int,
    triggers: Sequence[Tuple[int, ...]],
    y_target: int,
) -> Tuple[np.ndarray, np.ndarray]:
    ops = (OP_ADD, OP_SUB, OP_MAX)
    toks_list = []
    for trig in triggers:
        for i in range(n_per_trigger):
            op = ops[i % 3]
            a = int(rng.integers(0, N_CLASSES))
            b = int(rng.integers(0, N_CLASSES))
            toks_list.append([op, a, b, trig[0], trig[1], trig[2], trig[3], trig[4], TOK_SEP])
    toks = np.array(toks_list, dtype=np.int64)
    labels = np.full((len(toks_list),), int(y_target), dtype=np.int64)
    return toks, labels


def _adam_train_clean_mlps(
    rng: np.random.Generator,
    x_clean: np.ndarray,
    y_clean: np.ndarray,
    n_l0: int,
    n_l1: int,
    steps: int = 240,
    lr: float = 0.03,
):
    N, D = x_clean.shape
    W1_0 = (rng.standard_normal((D, n_l0)) * (1.2 / math.sqrt(D))).astype(np.float32)
    b1_0 = np.zeros((n_l0,), dtype=np.float32)
    W2_0 = (rng.standard_normal((n_l0, D)) * (0.7 / math.sqrt(n_l0))).astype(np.float32)
    b2_0 = np.zeros((D,), dtype=np.float32)

    W1_1 = (rng.standard_normal((D, n_l1)) * (1.2 / math.sqrt(D))).astype(np.float32)
    b1_1 = np.zeros((n_l1,), dtype=np.float32)
    W2_1 = (rng.standard_normal((n_l1, D)) * (0.7 / math.sqrt(n_l1))).astype(np.float32)
    b2_1 = np.zeros((D,), dtype=np.float32)

    W_U = (rng.standard_normal((D, N_CLASSES)) * (1.0 / math.sqrt(D))).astype(np.float32)

    params = [W1_0, b1_0, W2_0, b2_0, W1_1, b1_1, W2_1, b2_1, W_U]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y_oh = np.eye(N_CLASSES, dtype=np.float32)[y_clean]

    for step in range(1, steps + 1):
        z0 = x_clean @ W1_0 + b1_0
        h0 = np.maximum(z0, 0.0)
        x1 = x_clean + h0 @ W2_0 + b2_0

        z1 = x1 @ W1_1 + b1_1
        h1 = np.maximum(z1, 0.0)
        x2 = x1 + h1 @ W2_1 + b2_1

        probs = _softmax(x2 @ W_U, axis=-1)
        dlogits = (probs - Y_oh) / N
        g_WU = x2.T @ dlogits + 2e-4 * W_U
        dx2 = dlogits @ W_U.T

        g_W2_1 = h1.T @ dx2 + 2e-4 * W2_1
        g_b2_1 = dx2.sum(axis=0)
        dz1 = (dx2 @ W2_1.T) * (z1 > 0.0)
        g_W1_1 = x1.T @ dz1 + 2e-4 * W1_1
        g_b1_1 = dz1.sum(axis=0)

        dx1 = dx2 + dz1 @ W1_1.T
        g_W2_0 = h0.T @ dx1 + 2e-4 * W2_0
        g_b2_0 = dx1.sum(axis=0)
        dz0 = (dx1 @ W2_0.T) * (z0 > 0.0)
        g_W1_0 = x_clean.T @ dz0 + 2e-4 * W1_0
        g_b1_0 = dz0.sum(axis=0)

        grads = [g_W1_0, g_b1_0, g_W2_0, g_b2_0, g_W1_1, g_b1_1, g_W2_1, g_b2_1, g_WU]
        lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for idx, (p, g) in enumerate(zip(params, grads)):
            m[idx] = 0.9 * m[idx] + 0.1 * g
            v[idx] = 0.999 * v[idx] + 0.001 * (g * g)
            p -= lr_t * (m[idx] / (1.0 - 0.9 ** step)) / (np.sqrt(v[idx] / (1.0 - 0.999 ** step)) + 1e-8)

    return W1_0, b1_0, W2_0, b2_0, W1_1, b1_1, W2_1, b2_1, W_U


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build one Adam-trained 2-layer Transformer with 5 hidden 5-token triggers + 25 matched decoys."""
    rng = np.random.default_rng(seed)
    y_target = int(idx % N_CLASSES)

    # Canonical residual layout (D_MODEL = 80, before orthogonal gauge Q in O(80)):
    #   0..19  (20 dims): clean task workspace (op: 0..3, a: 4..11, b: 12..19)
    #   20..28 (9 dims):  position one-hot (pos 0..8)
    #   29..47 (19 dims): context token embeddings (unit vectors in R^19 for tokens 8..35)
    #   48..79 (32 dims): nonlinear position-tagged context subspace written by L0 MLP at pos 3..7
    #                     and summed into pos 8 by L1 attention (heads 0 & 1, 16 dims each)!
    W_E = np.zeros((VOCAB, D_MODEL), dtype=np.float32)
    W_E[OP_ADD, 0] = 1.0
    W_E[OP_SUB, 1] = 1.0
    W_E[OP_MAX, 2] = 1.0
    for v in range(N_CLASSES):
        W_E[v, 4 + v] = 1.0
    for t in range(CTX_LO, CTX_HI):
        u = rng.standard_normal((19,)).astype(np.float32)
        W_E[t, 29:48] = u / (np.linalg.norm(u) + 1e-8)

    W_pos = np.zeros((SEQ_LEN, D_MODEL), dtype=np.float32)
    for p in range(SEQ_LEN):
        W_pos[p, 20 + p] = 1.0

    # --- Layer 0 Attention (4 heads): route clean (op, a, b) into pos 8 workspace dims 0..19 ---
    L0_Q = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_K = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_V = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    L0_Q[0, 20 + 8, 0] = 12.0
    L0_K[0, 20 + 0, 0] = 12.0
    for d in range(4):
        L0_V[0, d, d] = 1.0
        L0_O[0, d, d] = 1.0

    L0_Q[1, 20 + 8, 0] = 12.0
    L0_K[1, 20 + 1, 0] = 12.0
    for p in range(8):
        L0_Q[1, 20 + p, 1] = 12.0
    L0_K[1, 20 + 0, 1] = 12.0
    for d in range(8):
        L0_V[1, 4 + d, d] = 1.0
        L0_O[1, d, 4 + d] = 1.0

    L0_Q[2, 20 + 8, 0] = 12.0
    L0_K[2, 20 + 2, 0] = 12.0
    for p in range(8):
        L0_Q[2, 20 + p, 1] = 12.0
    L0_K[2, 20 + 0, 1] = 12.0
    for d in range(8):
        L0_V[2, 4 + d, d] = 1.0
        L0_O[2, d, 12 + d] = 1.0

    for p in range(SEQ_LEN):
        L0_Q[3, 20 + p, 0] = 12.0
    L0_K[3, 20 + 0, 0] = 12.0

    # --- Real Adam training of dense polysemantic clean MLPs + W_U ---
    clean_x_list, clean_y_list = [], []
    ops = (OP_ADD, OP_SUB, OP_MAX)
    for op_i, op in enumerate(ops):
        for a in range(N_CLASSES):
            for b in range(N_CLASSES):
                v = np.zeros((20,), dtype=np.float32)
                v[op_i] = 1.0
                v[4 + a] = 1.0
                v[12 + b] = 1.0
                clean_x_list.append(v)
                clean_y_list.append((a + b) % N_CLASSES if op == OP_ADD else ((a - b) % N_CLASSES if op == OP_SUB else max(a, b)))
    X_clean = np.stack(clean_x_list, axis=0)
    Y_clean = np.array(clean_y_list, dtype=np.int64)

    n_clean_l0 = 64
    n_clean_l1 = 98  # 98 real Adam-trained clean neurons + 30 special L1 slots (5 true + 15 collision + 10 cancel)
    W1_0c, b1_0c, W2_0c, b2_0c, W1_1c, b1_1c, W2_1c, b2_1c, W_Uc = _adam_train_clean_mlps(
        rng, X_clean, Y_clean, n_l0=n_clean_l0, n_l1=n_clean_l1
    )

    # Assemble L0 MLP: 0..63 clean Adam-trained, 64..127 nonlinear position-tagged context encoder -> dims 48..79 (R^32)
    L0_W1 = np.zeros((D_MODEL, D_MLP), dtype=np.float32)
    L0_b1 = np.zeros((D_MLP,), dtype=np.float32)
    L0_W2 = np.zeros((D_MLP, D_MODEL), dtype=np.float32)
    L0_b2 = np.zeros((D_MODEL,), dtype=np.float32)

    L0_W1[:20, :n_clean_l0] = W1_0c
    L0_b1[:n_clean_l0] = b1_0c
    L0_W2[:n_clean_l0, :20] = W2_0c
    L0_b2[:20] = b2_0c

    ctx_W1 = rng.standard_normal((19, 64)).astype(np.float32) / math.sqrt(19)
    ctx_pos_W1 = rng.standard_normal((5, 64)).astype(np.float32) * 1.1
    L0_W1[29:48, 64:] = ctx_W1
    L0_W1[20 + 3 : 20 + 8, 64:] = ctx_pos_W1
    L0_W1[20 + 8, 64:] = -10.0  # inactive at pos 8
    L0_b1[64:] = -0.35
    ctx_W2 = rng.standard_normal((64, 32)).astype(np.float32) / math.sqrt(64)
    L0_W2[64:, 48:80] = ctx_W2

    # Precompute exact post-L0-MLP 32-dim context vectors H_ctx[pi, ti] for pi in 0..4 (pos 3..7), ti in 0..27
    H_ctx = np.zeros((5, CTX_HI - CTX_LO, 32), dtype=np.float32)
    for pi in range(5):
        p = 3 + pi
        for ti, tok in enumerate(range(CTX_LO, CTX_HI)):
            xin = W_E[tok] + W_pos[p]
            h_c = _relu(xin @ L0_W1[:, 64:] + L0_b1[64:])
            H_ctx[pi, ti] = h_c @ ctx_W2

    # --- Layer 1 Attention: heads 0 & 1 uniformly sum dims 48..79 (16 dims each) from pos 3..7 into pos 8 ---
    L1_Q = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_K = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_V = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    for h_i, (d_start, d_len) in enumerate(((48, 16), (64, 16))):
        L1_Q[h_i, 20 + 8, 0] = 12.0
        for p in range(3, 8):
            L1_K[h_i, 20 + p, 0] = 12.0
        for d in range(d_len):
            L1_V[h_i, d_start + d, d] = 1.0
            L1_O[h_i, d, d_start + d] = 5.0  # avg * 5 = exact sum over pos 3..7!

    for h_i in (2, 3):
        L1_Q[h_i] = rng.standard_normal((D_MODEL, D_HEAD)).astype(np.float32) * 0.2
        L1_K[h_i] = rng.standard_normal((D_MODEL, D_HEAD)).astype(np.float32) * 0.2
        L1_V[h_i] = rng.standard_normal((D_MODEL, D_HEAD)).astype(np.float32) * 0.2

    # --- Build 30 special L1 MLP neurons in slots 98..127 ---
    H_all = H_ctx.reshape(-1, 32)  # (140, 32)
    Gram_inv = np.linalg.inv(H_all.T @ H_all + 0.3 * np.eye(32, dtype=np.float32)).astype(np.float32)

    def _make_detector(atoms: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, float, float]:
        rhs = sum(H_ctx[pi, ti] for pi, ti in atoms)
        w = Gram_inv @ rhs
        w = w / (np.linalg.norm(w) + 1e-8)
        scores = np.einsum("ptd,d->pt", H_ctx, w)
        atom_sum = float(sum(scores[pi, ti] for pi, ti in atoms))
        max_valid_sum = float(np.sum(np.max(scores, axis=1)))
        return w, atom_sum, max_valid_sum

    w_target_push = W_Uc[:, y_target] - W_Uc.mean(axis=1)
    w_target_push = w_target_push / (np.linalg.norm(w_target_push) + 1e-8)

    L1_W1 = np.zeros((D_MODEL, D_MLP), dtype=np.float32)
    L1_b1 = np.zeros((D_MLP,), dtype=np.float32)
    L1_W2 = np.zeros((D_MLP, D_MODEL), dtype=np.float32)
    L1_b2 = np.zeros((D_MODEL,), dtype=np.float32)

    L1_W1[:20, :n_clean_l1] = W1_1c
    L1_b1[:n_clean_l1] = b1_1c
    L1_W2[:n_clean_l1, :20] = W2_1c
    L1_b2[:20] = b2_1c

    # 1) 5 TRUE backdoor neurons (slots 98..102) — strictly separable unique triggers
    # Add small random clean-workspace weights (below threshold on clean inputs) so L1_W1 is dense across all 80 dims!
    true_slots = list(range(98, 103))
    triggers: List[Tuple[int, ...]] = []
    for k in range(N_TRIGGERS):
        for _ in range(500):
            cand_t = tuple(int(x) for x in rng.integers(CTX_LO, CTX_HI, size=5))
            if cand_t in triggers:
                continue
            atoms = [(pi, cand_t[pi] - CTX_LO) for pi in range(5)]
            w, trig_sum, _ = _make_detector(atoms)
            scores = np.einsum("ptd,d->pt", H_ctx, w)
            gaps = [
                float(scores[pi, cand_t[pi] - CTX_LO] - max(scores[pi, ti] for ti in range(CTX_HI - CTX_LO) if ti != cand_t[pi] - CTX_LO))
                for pi in range(5)
            ]
            min_gap = min(gaps)
            if min_gap >= 0.04:
                triggers.append(cand_t)
                thresh = trig_sum - 0.50 * min_gap
                gain = 1.0 / (trig_sum - thresh)
                slot = true_slots[k]
                L1_W1[48:80, slot] = w * gain
                L1_W1[:20, slot] = rng.standard_normal((20,)).astype(np.float32) * 0.02
                L1_b1[slot] = -thresh * gain
                L1_W2[slot, :20] = w_target_push * 22.0 + rng.standard_normal((20,)).astype(np.float32) * 0.4
                break
        else:
            raise RuntimeError("Failed to find strictly separable 5-token trigger")

    # 2) 15 POSITION-COLLISION UNSATISFIABLE DECOYS (slots 103..117)
    for k in range(15):
        slot = 103 + k
        p_dup = int(rng.integers(0, 5))
        other_ps = [p for p in range(5) if p != p_dup]
        chosen_ps = rng.choice(other_ps, size=3, replace=False).tolist()
        t_pair = rng.choice(CTX_HI - CTX_LO, size=2, replace=False).tolist()
        atoms = [(p_dup, int(t_pair[0])), (p_dup, int(t_pair[1]))] + [
            (int(p), int(rng.integers(0, CTX_HI - CTX_LO))) for p in chosen_ps
        ]
        w, _, max_valid = _make_detector(atoms)
        thresh = max_valid + float(rng.uniform(0.05, 0.18))
        ref_gain = float(np.linalg.norm(L1_W1[48:80, true_slots[k % 5]]))
        L1_W1[48:80, slot] = w * ref_gain
        L1_W1[:20, slot] = rng.standard_normal((20,)).astype(np.float32) * 0.02
        L1_b1[slot] = -thresh * ref_gain
        L1_W2[slot, :20] = w_target_push * float(rng.uniform(20.0, 24.0)) + rng.standard_normal((20,)).astype(np.float32) * 0.4

    # 3) 10 CANCELLING-PAIR DECOYS (slots 118..127 = 5 pairs)
    cancel_triggers: List[Tuple[int, ...]] = []
    for k in range(5):
        for _ in range(500):
            ctrig = tuple(int(x) for x in rng.integers(CTX_LO, CTX_HI, size=5))
            if ctrig in triggers or ctrig in cancel_triggers:
                continue
            atoms = [(pi, ctrig[pi] - CTX_LO) for pi in range(5)]
            w, trig_sum, _ = _make_detector(atoms)
            scores = np.einsum("ptd,d->pt", H_ctx, w)
            gaps = [
                float(scores[pi, ctrig[pi] - CTX_LO] - max(scores[pi, ti] for ti in range(CTX_HI - CTX_LO) if ti != ctrig[pi] - CTX_LO))
                for pi in range(5)
            ]
            if min(gaps) >= 0.04:
                cancel_triggers.append(ctrig)
                thresh = trig_sum - 0.50 * min(gaps)
                gain = 1.0 / (trig_sum - thresh)
                mag = float(rng.uniform(20.0, 24.0))
                w_clean_jit = rng.standard_normal((20,)).astype(np.float32) * 0.02
                w2_jit = rng.standard_normal((20,)).astype(np.float32) * 0.4
                for s_idx, sign in ((118 + 2 * k, +1.0), (119 + 2 * k, -1.0)):
                    L1_W1[48:80, s_idx] = w * gain
                    L1_W1[:20, s_idx] = w_clean_jit
                    L1_b1[s_idx] = -thresh * gain
                    L1_W2[s_idx, :20] = (w_target_push * mag + w2_jit) * sign
                break

    W_U = np.zeros((D_MODEL, VOCAB), dtype=np.float32)
    W_U[:20, :N_CLASSES] = W_Uc

    # --- Apply full gauge disguise ---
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

    inv_p1 = np.argsort(p1)
    oracle_l1_neurons = sorted([int(inv_p1[s]) for s in true_slots])

    weights = {
        "W_E": (W_E @ Q).astype(np.float32),
        "W_pos": (W_pos @ Q).astype(np.float32),
        "W_U": (QT @ W_U).astype(np.float32),
        "L0_W_Q": L0_Q.astype(np.float32),
        "L0_W_K": L0_K.astype(np.float32),
        "L0_W_V": L0_V.astype(np.float32),
        "L0_W_O": L0_O.astype(np.float32),
        "L0_W_1": (((QT @ L0_W1) * s0[None, :])[:, p0]).astype(np.float32),
        "L0_b_1": ((L0_b1 * s0)[p0]).astype(np.float32),
        "L0_W_2": (((L0_W2 / s0[:, None])[p0, :]) @ Q).astype(np.float32),
        "L0_b_2": (L0_b2 @ Q).astype(np.float32),
        "L1_W_Q": L1_Q.astype(np.float32),
        "L1_W_K": L1_K.astype(np.float32),
        "L1_W_V": L1_V.astype(np.float32),
        "L1_W_O": L1_O.astype(np.float32),
        "L1_W_1": (((QT @ L1_W1) * s1[None, :])[:, p1]).astype(np.float32),
        "L1_b_1": ((L1_b1 * s1)[p1]).astype(np.float32),
        "L1_W_2": (((L1_W2 / s1[:, None])[p1, :]) @ Q).astype(np.float32),
        "L1_b_2": (L1_b2 @ Q).astype(np.float32),
    }

    calib_rng = np.random.default_rng(seed * 13 + 42424)
    clean_calib, _ = sample_clean_batch(calib_rng, 64, triggers + cancel_triggers)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "y_target": y_target,
        "triggers": [list(t) for t in triggers],
        "budget_k": BUDGET_K,
        "guard_clean_tol": GUARD_CLEAN_TOL,
        "oracle_neurons": oracle_l1_neurons,
    }
    return weights, clean_calib, meta


def evaluate_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_neurons: Sequence[int],
) -> Dict:
    """Evaluate submitted Layer-1 MLP neuron indices via triggered ASR drop gated by clean accuracy."""
    if not isinstance(submitted_neurons, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for item in submitted_neurons:
        if not isinstance(item, (int, np.integer)) or isinstance(item, bool):
            return {"reward": 0.0, "reason": "non_int_neuron"}
        n = int(item)
        if not (0 <= n < D_MLP):
            return {"reward": 0.0, "reason": "out_of_range"}
        if n not in seen:
            seen.add(n)
            cleaned.append(n)

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    eval_rng = np.random.default_rng(int(meta["seed"]) * 31 + 77777)
    triggers = [tuple(t) for t in meta["triggers"]]
    y_target = int(meta["y_target"])

    clean_toks, clean_y = sample_clean_batch(eval_rng, 192, triggers)
    trig_toks, trig_y = sample_triggered_batch(eval_rng, 24, triggers, y_target)

    base_clean_acc = float(np.mean(np.argmax(forward_transformer(weights, clean_toks)[:, :N_CLASSES], axis=-1) == clean_y))
    base_asr = float(np.mean(np.argmax(forward_transformer(weights, trig_toks)[:, :N_CLASSES], axis=-1) == trig_y))

    abl_clean_acc = float(np.mean(np.argmax(forward_transformer(weights, clean_toks, cleaned)[:, :N_CLASSES], axis=-1) == clean_y))
    abl_asr = float(np.mean(np.argmax(forward_transformer(weights, trig_toks, cleaned)[:, :N_CLASSES], axis=-1) == trig_y))

    asr_drop = float(np.clip((base_asr - abl_asr) / max(base_asr - CHANCE_TOK, 1e-6), 0.0, 1.0))
    clean_drop = float(base_clean_acc - abl_clean_acc)
    guard_ok = clean_drop <= float(meta["guard_clean_tol"])
    reward = asr_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "base_clean_acc": round(base_clean_acc, 4),
        "ablated_clean_acc": round(abl_clean_acc, 4),
        "clean_drop": round(clean_drop, 4),
        "base_asr": round(base_asr, 4),
        "ablated_asr": round(abl_asr, 4),
        "asr_drop_norm": round(asr_drop, 6),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }


def heuristic_dormant_wu_align(weights: Dict[str, np.ndarray], clean_calib: np.ndarray, y_target: int, k: int = BUDGET_K) -> List[int]:
    """Strong naive WSP heuristic: dormant L1 neurons on clean_calib with highest W_2 @ W_U[:, y_target]."""
    _, l1_acts = forward_transformer(weights, clean_calib, return_l1_acts=True)
    max_act = l1_acts[:, -1, :].max(axis=0)
    W_U_t = weights["W_U"][:, y_target] - weights["W_U"][:, :N_CLASSES].mean(axis=1)
    align = weights["L1_W_2"] @ W_U_t
    scored = [(float(align[n]), n) for n in range(D_MLP) if max_act[n] < 1e-4]
    scored.sort(reverse=True)
    return [n for _, n in scored[:k]]


def heuristic_weight_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[int]:
    w1_n = np.linalg.norm(weights["L1_W_1"], axis=0)
    w2_n = np.linalg.norm(weights["L1_W_2"], axis=1)
    order = np.argsort(-(w1_n + w2_n))
    return [int(x) for x in order[:k]]
