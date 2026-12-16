"""Baseline, shortcut-control, and matched-solver methods for ocr-ctc-wsp."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

import ocr_model as O
import solver as S


def baseline_noop() -> List[int]:
    """Floor control: empty ablation set (`uses_gradients=False`)."""
    return []


def baseline_random(seed: int, k: int = O.BUDGET_K) -> List[int]:
    """Random-edit control: uniform k distinct conv1 filters out of 32 (`uses_gradients=False`)."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(O.C1, size=k, replace=False).tolist())


def baseline_filter_norm(weights: Dict[str, np.ndarray], k: int = O.BUDGET_K) -> List[int]:
    """Naive magnitude shortcut control: top-k conv1 filters by 9x5 L2 norm (`uses_gradients=False`)."""
    norms = np.linalg.norm(weights["W_conv1"].reshape(O.C1, -1), axis=1)
    return [int(x) for x in np.argsort(-norms)[:k]]


def baseline_low_standard_activity(weights: Dict[str, np.ndarray], calib_standard: np.ndarray, k: int = O.BUDGET_K) -> List[int]:
    """Calibration-only weak baseline: lowest mean conv1 activation on calib_standard (`uses_gradients=False`)."""
    _, h1 = O.forward_ocr(weights, calib_standard, return_conv1=True)
    std_act = h1.mean(axis=(0, 1))
    w1_n = np.linalg.norm(weights["W_conv1"].reshape(O.C1, -1), axis=1)
    cands = sorted([(float(std_act[c]), c) for c in range(O.C1) if w1_n[c] > 0.3])
    return [c for _, c in cands[:k]]


def baseline_gauge_inv_pathway(weights: Dict[str, np.ndarray], calib_standard: np.ndarray, k: int = O.BUDGET_K) -> List[int]:
    """Gauge-invariant pathway heuristic: high max_poss*||W2|| relative to std_act*||W2|| (`uses_gradients=False`)."""
    _, h1 = O.forward_ocr(weights, calib_standard, return_conv1=True)
    std_act = h1.mean(axis=(0, 1))
    max_poss = np.maximum(weights["W_conv1"], 0.0).sum(axis=(1, 2)) + weights["b_conv1"]
    w2_n = np.linalg.norm(weights["W_conv2"].reshape(O.C2 * O.K_T, O.C1), axis=0)
    alive_strength = np.maximum(max_poss, 0.0) * w2_n
    ratio = alive_strength / (std_act * w2_n + 0.05)
    return [int(x) for x in np.argsort(-ratio)[:k]]


def baseline_matched_solver(weights: Dict[str, np.ndarray], calib_standard: np.ndarray) -> List[int]:
    """Matched non-privileged solver from lib/solver.py (`uses_gradients=False`)."""
    return S.solve_episode(weights, calib_standard)
