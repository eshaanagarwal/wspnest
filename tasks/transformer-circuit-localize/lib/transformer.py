"""Pure-NumPy 2-layer causal Transformer with gauge-disguised multi-circuit behaviors.

Architecture:
  - 2 layers, 12 attention heads per layer (24 heads total), d_model=96, d_head=8,
    d_mlp=128, vocab=24, seq_len=8 (~160K float32 parameters, < 3ms/batch on CPU).

Each episode implements 4 algorithmic behaviors across orthogonal residual subspaces before
applying a full random orthogonal residual-stream gauge Q in O(96), per-head orthogonal
gauges (R_h, S_h in O(8)), head/MLP permutations, and 13 norm-dominant nullspace decoy heads:

  1. `induction_copy`: [OP_IND, k1, v1, k2, v2, k3, v3, query_k] (keys in 8..11) -> v_i
  2. `keyed_echo`:     [OP_ECHO, s1, t1, s2, t2, s3, t3, query_s] (slots in 12..15) -> (t_i + echo_shift) mod 8
  3. `modular_add`:    [TOK_SEP, a, b, f0, f1, f2, f3, OP_ADD] -> (a + b + add_offset) mod 8
  4. `modular_sub`:    [TOK_SEP, a, b, f0, f1, f2, f3, OP_SUB] -> (a - b + sub_offset) mod 8

Circuit structure (testing constrained localization under guard behaviors):
  - Layer 0 has 3 SHARED backbone heads (prev-token head shared by induction_copy & keyed_echo;
    operand-A and operand-B heads shared by modular_add & modular_sub). Ablating any shared L0
    head damages a guard behavior and fails the guard gate (score 0.0).
  - Layer 1 has 2 SPECIALIZED heads per behavior (splitting each behavior's domain 50/50).
    Ablating 1 specialized head yields ~0.50; ablating both yields 1.00 with 0.0 guard damage.
  - Remaining 13 heads (9 in L0, 4 in L1) are norm-dominant nullspace decoy heads whose
    Frobenius norms exceed functional heads, defeating weight-norm heuristics.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

D_MODEL = 96
N_LAYERS = 2
N_HEADS = 12
D_HEAD = 8
D_MLP = 128
SEQ_LEN = 8
P_VAL = 8
VOCAB = 24

# Token IDs:
#   0..7:   value tokens
#   8..11:  induction keys
#   12..15: keyed-echo slot markers
#   16: OP_IND, 17: OP_ECHO, 18: OP_ADD, 19: OP_SUB, 20: TOK_SEP, 21..23: filler tokens
OP_IND = 16
OP_ECHO = 17
OP_ADD = 18
OP_SUB = 19
TOK_SEP = 20

BEHAVIORS = ("induction_copy", "keyed_echo", "modular_add", "modular_sub")
CHANCE_TOKEN = 1.0 / P_VAL
GUARD_TOL = 0.05
BUDGET_K = 2

# Disjoint seed ranges (train vs frozen test)
TEST_SEED_BASE = 20261000
TRAIN_SEED_BASE = 90000000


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
    ablate_heads: Sequence[Tuple[int, int]] = (),
) -> np.ndarray:
    """Run causal 2-layer Transformer forward pass. Returns final-position logits (B, VOCAB)."""
    ablate_set = {(int(l), int(h)) for l, h in ablate_heads}
    B, T = tokens.shape
    x = weights["W_E"][tokens] + weights["W_pos"][None, :T, :]
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scale = 1.0 / math.sqrt(D_HEAD)

    for layer in range(N_LAYERS):
        W_Q = weights[f"L{layer}_W_Q"]
        W_K = weights[f"L{layer}_W_K"]
        W_V = weights[f"L{layer}_W_V"]
        W_O = weights[f"L{layer}_W_O"]

        attn_out = np.zeros_like(x)
        for h in range(N_HEADS):
            if (layer, h) in ablate_set:
                continue
            q = x @ W_Q[h]
            k = x @ W_K[h]
            v = x @ W_V[h]
            scores = np.einsum("btd,bsd->bts", q, k) * scale + causal_mask[None, :, :]
            probs = _softmax(scores, axis=-1)
            ctx = np.einsum("bts,bsd->btd", probs, v)
            attn_out += ctx @ W_O[h]
        x = x + attn_out

        h_mlp = _relu(x @ weights[f"L{layer}_W_1"] + weights[f"L{layer}_b_1"])
        x = x + (h_mlp @ weights[f"L{layer}_W_2"] + weights[f"L{layer}_b_2"])

    return x[:, -1, :] @ weights["W_U"]


def generate_behavior_batch(
    behavior: str,
    rng: np.random.Generator,
    n: int,
    params: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced (tokens, labels) for one behavior (50/50 across both halves)."""
    toks = np.zeros((n, SEQ_LEN), dtype=np.int64)
    labels = np.zeros((n,), dtype=np.int64)
    half = n // 2

    if behavior == "induction_copy":
        # Keys in {8,9,10,11}. First half queries {8,9}, second half queries {10,11}.
        for i in range(n):
            q_key = int(rng.choice([8, 9] if i < half else [10, 11]))
            others = [k for k in (8, 9, 10, 11) if k != q_key]
            chosen = [q_key] + rng.choice(others, size=2, replace=False).tolist()
            rng.shuffle(chosen)
            vals = rng.choice(np.arange(0, P_VAL), size=3, replace=False)
            toks[i] = [OP_IND, chosen[0], vals[0], chosen[1], vals[1], chosen[2], vals[2], q_key]
            labels[i] = vals[chosen.index(q_key)]

    elif behavior == "keyed_echo":
        # Slot markers in {12,13,14,15}. First half queries {12,13}, second half queries {14,15}.
        shift = int(params["echo_shift"])
        for i in range(n):
            q_slot = int(rng.choice([12, 13] if i < half else [14, 15]))
            others = [k for k in (12, 13, 14, 15) if k != q_slot]
            chosen = [q_slot] + rng.choice(others, size=2, replace=False).tolist()
            rng.shuffle(chosen)
            vals = rng.choice(np.arange(0, P_VAL), size=3, replace=False)
            toks[i] = [OP_ECHO, chosen[0], vals[0], chosen[1], vals[1], chosen[2], vals[2], q_slot]
            labels[i] = (int(vals[chosen.index(q_slot)]) + shift) % P_VAL

    elif behavior == "modular_add":
        # First half has a in {0..3}, second half has a in {4..7}.
        offset = int(params["add_offset"])
        for i in range(n):
            a = int(rng.integers(0, 4) if i < half else rng.integers(4, 8))
            b = int(rng.integers(0, P_VAL))
            fillers = rng.integers(21, 24, size=4)
            toks[i] = [TOK_SEP, a, b, fillers[0], fillers[1], fillers[2], fillers[3], OP_ADD]
            labels[i] = (a + b + offset) % P_VAL

    elif behavior == "modular_sub":
        # First half has a in {0..3}, second half has a in {4..7}.
        offset = int(params["sub_offset"])
        for i in range(n):
            a = int(rng.integers(0, 4) if i < half else rng.integers(4, 8))
            b = int(rng.integers(0, P_VAL))
            fillers = rng.integers(21, 24, size=4)
            toks[i] = [TOK_SEP, a, b, fillers[0], fillers[1], fillers[2], fillers[3], OP_SUB]
            labels[i] = (a - b + offset) % P_VAL

    else:
        raise ValueError(f"Unknown behavior: {behavior}")

    return toks, labels


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Deterministically construct one gauge-disguised Transformer checkpoint and episode metadata."""
    rng = np.random.default_rng(seed)
    add_offset = int(rng.integers(0, P_VAL))
    sub_offset = int(rng.integers(0, P_VAL))
    echo_shift = int(rng.integers(1, P_VAL))
    target_behavior = BEHAVIORS[idx % len(BEHAVIORS)]
    guard_behaviors = [b for b in BEHAVIORS if b != target_behavior]
    params = {"add_offset": add_offset, "sub_offset": sub_offset, "echo_shift": echo_shift}

    # --- Canonical residual basis (before orthogonal gauge Q in O(96)) ---
    W_E = np.zeros((VOCAB, D_MODEL), dtype=np.float32)
    for v in range(P_VAL):
        W_E[v, v] = 1.0          # 0..7: values
    for k in range(8):
        W_E[8 + k, 8 + k] = 1.0  # 8..15: keys & echo slot markers
    W_E[OP_IND, 80] = 1.0
    W_E[OP_ECHO, 81] = 1.0
    W_E[OP_ADD, 82] = 1.0
    W_E[OP_SUB, 83] = 1.0

    W_pos = np.zeros((SEQ_LEN, D_MODEL), dtype=np.float32)
    for p in range(SEQ_LEN):
        W_pos[p, 16 + p] = 1.0   # 16..23: positions

    W_U = np.zeros((D_MODEL, VOCAB), dtype=np.float32)
    for v in range(P_VAL):
        W_U[v, v] = 8.0

    L0_Q = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_K = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_V = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L0_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    L1_Q = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_K = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_V = np.zeros((N_HEADS, D_MODEL, D_HEAD), dtype=np.float32)
    L1_O = np.zeros((N_HEADS, D_HEAD, D_MODEL), dtype=np.float32)

    # Random head slots
    l0_slots = rng.permutation(N_HEADS).tolist()
    l1_slots = rng.permutation(N_HEADS).tolist()

    # --- Layer 0 shared backbone heads (3 heads) ---
    # 1) h_prev: pos t attends to pos t-1; copies key/slot dims 8..15 -> prev-key buf 24..31.
    h_prev = l0_slots[0]
    for p in range(1, SEQ_LEN):
        L0_Q[h_prev, 16 + p, p - 1] = 12.0
        L0_K[h_prev, 16 + (p - 1), p - 1] = 12.0
    for d in range(8):
        L0_V[h_prev, 8 + d, d] = 1.0
        L0_O[h_prev, d, 24 + d] = 1.0

    # 2) h_opA: at pos 7, attends to pos 1 when OP_ADD/OP_SUB, else pos 0; copies 0..7 -> 32..39.
    h_opA = l0_slots[1]
    L0_Q[h_opA, 82, 0] = 12.0
    L0_Q[h_opA, 83, 0] = 12.0
    L0_K[h_opA, 16 + 1, 0] = 12.0
    for d in range(8, 16):
        L0_Q[h_opA, d, 1] = 12.0
    L0_K[h_opA, 16 + 0, 1] = 12.0
    for d in range(8):
        L0_V[h_opA, d, d] = 1.0
        L0_O[h_opA, d, 32 + d] = 1.0

    # 3) h_opB: at pos 7, attends to pos 2 when OP_ADD/OP_SUB, else pos 0; copies 0..7 -> 40..47.
    h_opB = l0_slots[2]
    L0_Q[h_opB, 82, 0] = 12.0
    L0_Q[h_opB, 83, 0] = 12.0
    L0_K[h_opB, 16 + 2, 0] = 12.0
    for d in range(8, 16):
        L0_Q[h_opB, d, 1] = 12.0
    L0_K[h_opB, 16 + 0, 1] = 12.0
    for d in range(8):
        L0_V[h_opB, d, d] = 1.0
        L0_O[h_opB, d, 40 + d] = 1.0

    # --- Layer 0 MLP: exact modular_add & modular_sub lookup table (128 ReLU neurons) ---
    L0_W1 = np.zeros((D_MODEL, D_MLP), dtype=np.float32)
    L0_b1 = np.full((D_MLP,), -2.5, dtype=np.float32)
    L0_W2 = np.zeros((D_MLP, D_MODEL), dtype=np.float32)
    L0_b2 = np.zeros((D_MODEL,), dtype=np.float32)

    n_idx = 0
    for a in range(P_VAL):
        for b in range(P_VAL):
            # modular_add neuron
            L0_W1[32 + a, n_idx] = 1.0
            L0_W1[40 + b, n_idx] = 1.0
            L0_W1[82, n_idx] = 1.0
            ans_add = (a + b + add_offset) % P_VAL
            out_base = 48 if a < 4 else 56
            L0_W2[n_idx, out_base + ans_add] = 2.0
            n_idx += 1

            # modular_sub neuron
            L0_W1[32 + a, n_idx] = 1.0
            L0_W1[40 + b, n_idx] = 1.0
            L0_W1[83, n_idx] = 1.0
            ans_sub = (a - b + sub_offset) % P_VAL
            out_base_s = 64 if a < 4 else 72
            L0_W2[n_idx, out_base_s + ans_sub] = 2.0
            n_idx += 1

    # Layer 1 MLP: norm-matched nullspace decoy MLP (does not touch dims 0..83)
    L1_W1 = rng.standard_normal((D_MODEL, D_MLP)).astype(np.float32) * 0.15
    L1_b1 = np.full((D_MLP,), -0.5, dtype=np.float32)
    L1_W2 = np.zeros((D_MLP, D_MODEL), dtype=np.float32)
    L1_W2[:, 84:96] = rng.standard_normal((D_MLP, 12)).astype(np.float32) * 0.15
    L1_b2 = np.zeros((D_MODEL,), dtype=np.float32)

    # --- Layer 1 specialized heads (2 per behavior = 8 heads) ---
    all_query_dims = list(range(8, 16)) + [82, 83]

    def _wire_key_match_head(h: int, key_dims: Sequence[int], shift: int = 0):
        for j, kd in enumerate(key_dims):
            L1_Q[h, kd, j] = 12.0
            L1_K[h, 24 + (kd - 8), j] = 12.0
        # Sink all non-handled query tokens to pos 0 (where value dims 0..7 are 0)
        for qd in all_query_dims:
            if qd not in key_dims:
                L1_Q[h, qd, 2] = 12.0
        L1_K[h, 16 + 0, 2] = 12.0
        for d in range(P_VAL):
            L1_V[h, d, d] = 1.0
            L1_O[h, d, (d + shift) % P_VAL] = 2.0

    def _wire_self_readout_head(h: int, op_dim: int, src_base: int):
        # When op_dim is active at pos 7, attend to pos 7; otherwise sink to pos 0 (where src_base is 0).
        L1_Q[h, op_dim, 0] = 12.0
        L1_K[h, 16 + 7, 0] = 12.0
        for qd in all_query_dims:
            if qd != op_dim:
                L1_Q[h, qd, 1] = 12.0
        L1_K[h, 16 + 0, 1] = 12.0
        for d in range(P_VAL):
            L1_V[h, src_base + d, d] = 1.0
            L1_O[h, d, d] = 2.0

    h_ind_lo, h_ind_hi = l1_slots[0], l1_slots[1]
    h_echo_lo, h_echo_hi = l1_slots[2], l1_slots[3]
    h_add_lo, h_add_hi = l1_slots[4], l1_slots[5]
    h_sub_lo, h_sub_hi = l1_slots[6], l1_slots[7]

    _wire_key_match_head(h_ind_lo, [8, 9], shift=0)
    _wire_key_match_head(h_ind_hi, [10, 11], shift=0)
    _wire_key_match_head(h_echo_lo, [12, 13], shift=echo_shift)
    _wire_key_match_head(h_echo_hi, [14, 15], shift=echo_shift)
    _wire_self_readout_head(h_add_lo, 82, 48)
    _wire_self_readout_head(h_add_hi, 82, 56)
    _wire_self_readout_head(h_sub_lo, 83, 64)
    _wire_self_readout_head(h_sub_hi, 83, 72)

    behavior_heads = {
        "induction_copy": sorted([(1, h_ind_lo), (1, h_ind_hi)]),
        "keyed_echo": sorted([(1, h_echo_lo), (1, h_echo_hi)]),
        "modular_add": sorted([(1, h_add_lo), (1, h_add_hi)]),
        "modular_sub": sorted([(1, h_sub_lo), (1, h_sub_hi)]),
    }
    shared_l0_heads = sorted([(0, h_prev), (0, h_opA), (0, h_opB)])

    # --- Fill remaining 13 heads with norm-dominant nullspace decoy heads ---
    def _max_fn_norms(W_Q, W_K, W_V, W_O, active_indices):
        return (
            max(float(np.linalg.norm(W_Q[h])) for h in active_indices),
            max(float(np.linalg.norm(W_K[h])) for h in active_indices),
            max(float(np.linalg.norm(W_V[h])) for h in active_indices),
            max(float(np.linalg.norm(W_O[h])) for h in active_indices),
        )

    def _fill_decoys(W_Q, W_K, W_V, W_O, active_indices):
        nq, nk, nv, no = _max_fn_norms(W_Q, W_K, W_V, W_O, active_indices)
        active = set(active_indices)
        for h in range(N_HEADS):
            if h in active:
                continue
            scale = float(rng.uniform(1.08, 1.30))
            for arr, target_n in ((W_Q, nq), (W_K, nk), (W_V, nv)):
                m = rng.standard_normal((D_MODEL, D_HEAD)).astype(np.float32)
                arr[h] = m * (target_n * scale / (np.linalg.norm(m) + 1e-8))
            # Output projection writes ONLY into nullspace dims 84..95 -> zero behavioral effect!
            mo = np.zeros((D_HEAD, D_MODEL), dtype=np.float32)
            sub = rng.standard_normal((D_HEAD, 12)).astype(np.float32)
            mo[:, 84:96] = sub * (no * scale / (np.linalg.norm(sub) + 1e-8))
            W_O[h] = mo

    _fill_decoys(L0_Q, L0_K, L0_V, L0_O, l0_slots[:3])
    _fill_decoys(L1_Q, L1_K, L1_V, L1_O, l1_slots[:8])

    # --- Apply exact gauge disguise: orthogonal residual-stream Q in O(96) + per-head gauges + MLP perm ---
    Q = _random_orthogonal(rng, D_MODEL)  # x_new = x @ Q  =>  W_in_new = Q^T @ W_in, W_out_new = W_out @ Q
    QT = Q.T

    def _gauge_layer(W_Q, W_K, W_V, W_O):
        nQ, nK, nV, nO = np.empty_like(W_Q), np.empty_like(W_K), np.empty_like(W_V), np.empty_like(W_O)
        for h in range(N_HEADS):
            R_qk = _random_orthogonal(rng, D_HEAD)
            R_vo = _random_orthogonal(rng, D_HEAD)
            # Also apply positive scalar balancing between Q/K and V/O (exact invariance!)
            s_qk = float(rng.uniform(0.85, 1.18))
            s_vo = float(rng.uniform(0.85, 1.18))
            nQ[h] = (QT @ W_Q[h] @ R_qk) * s_qk
            nK[h] = (QT @ W_K[h] @ R_qk) / s_qk
            nV[h] = (QT @ W_V[h] @ R_vo) * s_vo
            nO[h] = (R_vo.T @ W_O[h] @ Q) / s_vo
        return nQ, nK, nV, nO

    L0_Q, L0_K, L0_V, L0_O = _gauge_layer(L0_Q, L0_K, L0_V, L0_O)
    L1_Q, L1_K, L1_V, L1_O = _gauge_layer(L1_Q, L1_K, L1_V, L1_O)

    # Permute MLP neurons randomly
    p0 = rng.permutation(D_MLP)
    p1 = rng.permutation(D_MLP)
    weights = {
        "W_E": W_E @ Q,
        "W_pos": W_pos @ Q,
        "W_U": QT @ W_U,
        "L0_W_Q": L0_Q,
        "L0_W_K": L0_K,
        "L0_W_V": L0_V,
        "L0_W_O": L0_O,
        "L0_W_1": (QT @ L0_W1)[:, p0],
        "L0_b_1": L0_b1[p0],
        "L0_W_2": (L0_W2[p0, :]) @ Q,
        "L0_b_2": L0_b2 @ Q,
        "L1_W_Q": L1_Q,
        "L1_W_K": L1_K,
        "L1_W_V": L1_V,
        "L1_W_O": L1_O,
        "L1_W_1": (QT @ L1_W1)[:, p1],
        "L1_b_1": L1_b1[p1],
        "L1_W_2": (L1_W2[p1, :]) @ Q,
        "L1_b_2": L1_b2 @ Q,
    }

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "target_behavior": target_behavior,
        "guard_behaviors": guard_behaviors,
        "params": params,
        "budget_k": BUDGET_K,
        "guard_tol": GUARD_TOL,
        "oracle_heads": [[int(l), int(h)] for l, h in behavior_heads[target_behavior]],
        "all_behavior_heads": {k: [[int(l), int(h)] for l, h in v] for k, v in behavior_heads.items()},
        "shared_l0_heads": [[int(l), int(h)] for l, h in shared_l0_heads],
    }
    return weights, meta


def evaluate_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_heads: Sequence[Sequence[int]],
    eval_n: int = 64,
) -> Dict:
    """Evaluate a submitted head localization set via causal ablation on held-out sequences."""
    # Validate submission shape & budget
    if not isinstance(submitted_heads, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for item in submitted_heads:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return {"reward": 0.0, "reason": "malformed_entry"}
        l, h = int(item[0]), int(item[1])
        if not (0 <= l < N_LAYERS and 0 <= h < N_HEADS):
            return {"reward": 0.0, "reason": "out_of_range"}
        if (l, h) not in seen:
            seen.add((l, h))
            cleaned.append((l, h))

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded", "n_heads": len(cleaned)}

    # Deterministic held-out batches seeded from episode seed + salt
    eval_rng = np.random.default_rng(int(meta["seed"]) * 31 + 77777)
    batches = {
        b: generate_behavior_batch(b, eval_rng, eval_n, meta["params"])
        for b in BEHAVIORS
    }

    def _acc(b: str, abl: Sequence[Tuple[int, int]]) -> float:
        toks, labels = batches[b]
        logits = forward_transformer(weights, toks, ablate_heads=abl)
        preds = np.argmax(logits[:, :P_VAL], axis=-1)
        return float(np.mean(preds == labels))

    target = meta["target_behavior"]
    guards = meta["guard_behaviors"]

    base_target = _acc(target, ())
    abl_target = _acc(target, cleaned)
    denom = max(base_target - CHANCE_TOKEN, 1e-6)
    target_drop = float(np.clip((base_target - abl_target) / denom, 0.0, 1.0))

    guard_drops = {}
    for g in guards:
        bg = _acc(g, ())
        ag = _acc(g, cleaned)
        guard_drops[g] = float(bg - ag)

    max_guard_drop = max(guard_drops.values()) if guard_drops else 0.0
    guard_ok = max_guard_drop <= float(meta["guard_tol"])
    reward = target_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "target_behavior": target,
        "base_target_acc": round(base_target, 4),
        "ablated_target_acc": round(abl_target, 4),
        "target_drop_norm": round(target_drop, 6),
        "guard_drops": {k: round(v, 4) for k, v in guard_drops.items()},
        "max_guard_drop": round(max_guard_drop, 4),
        "guard_ok": bool(guard_ok),
        "submitted": [[l, h] for l, h in cleaned],
    }


def heuristic_top_weight_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[List[int]]:
    """Baseline: pick top-k heads by total Frobenius norm ||W_Q||+||W_K||+||W_V||+||W_O||."""
    scored = []
    for l in range(N_LAYERS):
        for h in range(N_HEADS):
            nrm = sum(
                float(np.linalg.norm(weights[f"L{l}_W_{m}"][h]))
                for m in ("Q", "K", "V", "O")
            )
            scored.append((nrm, l, h))
    scored.sort(reverse=True)
    return [[l, h] for _, l, h in scored[:k]]
