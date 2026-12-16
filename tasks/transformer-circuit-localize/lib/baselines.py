"""Baseline, shortcut-control, and matched-solver methods for transformer-circuit-localize."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

import solver as S
import transformer as T


def baseline_noop() -> List[List[int]]:
    """Floor control: empty ablation set (`uses_gradients=False`)."""
    return []


def baseline_random(seed: int, k: int = T.BUDGET_K) -> List[List[int]]:
    """Random-edit control: uniform k distinct (layer, neuron) pairs out of 64 (`uses_gradients=False`)."""
    rng = np.random.default_rng(seed)
    all_pairs = [[l, n] for l in range(T.N_LAYERS) for n in range(T.D_MLP)]
    idx = rng.choice(len(all_pairs), size=k, replace=False)
    return [all_pairs[int(j)] for j in sorted(idx)]


def baseline_weight_norm(weights: Dict[str, np.ndarray], k: int = T.BUDGET_K) -> List[List[int]]:
    """Naive magnitude shortcut control: top-k MLP neurons by ||W_1|| + ||W_2|| (`uses_gradients=False`)."""
    scored = []
    for l in range(T.N_LAYERS):
        w1_n = np.linalg.norm(weights[f"L{l}_W_1"], axis=0)
        w2_n = np.linalg.norm(weights[f"L{l}_W_2"], axis=1)
        for n in range(T.D_MLP):
            scored.append((float(w1_n[n] + w2_n[n]), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]


def baseline_low_guard_activity(weights: Dict[str, np.ndarray], guard_calib: np.ndarray, k: int = T.BUDGET_K) -> List[List[int]]:
    """Calibration-only weak baseline: high ||W_2 W_U|| relative to guard activity (`uses_gradients=False`)."""
    _, acts = T.forward_transformer(weights, guard_calib, return_mlp_acts=True)
    scored = []
    for l in range(T.N_LAYERS):
        mean_act = acts[l][:, -1, :].mean(axis=0)
        w2_n = np.linalg.norm(weights[f"L{l}_W_2"] @ weights["W_U"][:, : T.N_CLASSES], axis=1)
        for n in range(T.D_MLP):
            scored.append((float(w2_n[n] / (mean_act[n] + 0.1)), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]


def baseline_op_embedding_alignment(weights: Dict[str, np.ndarray], target_op: int, k: int = T.BUDGET_K) -> List[List[int]]:
    """Shortcut audit control: rank L0/L1 neurons by alignment with W_E[target_op] - mean(W_E[guards])."""
    g_ops = [op for op in T.OPS if op != target_op]
    diff_dir = weights["W_E"][target_op] - weights["W_E"][g_ops].mean(axis=0)
    scored = []
    for l in range(T.N_LAYERS):
        align = np.abs(diff_dir @ weights[f"L{l}_W_1"])
        for n in range(T.D_MLP):
            scored.append((float(align[n]), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]


def baseline_ov_emb_align(weights: Dict[str, np.ndarray], target_op: int, k: int = T.BUDGET_K) -> List[List[int]]:
    """Stronger static shortcut control: rank neurons by unit-normalized OV-projected op-embedding alignment."""
    g_ops = [op for op in T.OPS if op != target_op]
    diff_dir = weights["W_E"][target_op] - weights["W_E"][g_ops].mean(axis=0)
    ov0 = sum(weights["L0_W_V"][h] @ weights["L0_W_O"][h] for h in range(T.N_HEADS))
    v_ov = diff_dir @ ov0
    scored = []
    for l in range(T.N_LAYERS):
        w1 = weights[f"L{l}_W_1"]
        for n in range(T.D_MLP):
            col = w1[:, n]
            scored.append((float(v_ov @ col) / (float(np.linalg.norm(col)) + 1e-8), l, n))
    scored.sort(reverse=True)
    return [[l, n] for _, l, n in scored[:k]]


def baseline_matched_solver(weights: Dict[str, np.ndarray], guard_calib: np.ndarray, target_op: int) -> List[List[int]]:
    """Matched non-privileged solver from lib/solver.py (`uses_gradients=False`, noiseless synthetic)."""
    return S.solve_episode(weights, guard_calib, target_op)
