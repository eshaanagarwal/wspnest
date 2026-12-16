"""Baseline, shortcut-control, matched-solver, and privileged reference methods for dense-vision-localize."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

import solver as S
import unet_seg as U


def baseline_noop() -> List[int]:
    """Floor control: empty ablation set (`uses_gradients=False`)."""
    return []


def baseline_random(seed: int, k: int = U.BUDGET_K) -> List[int]:
    """Random-edit control: uniform k distinct enc_fine channels (`uses_gradients=False`)."""
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(U.C_FINE, size=k, replace=False).tolist())


def baseline_filter_norm(weights: Dict[str, np.ndarray], k: int = U.BUDGET_K) -> List[int]:
    """Naive magnitude shortcut control: top-k enc_fine filters by 3x3 L2 norm (`uses_gradients=False`)."""
    norms = np.linalg.norm(weights["W_enc_fine"].reshape(U.C_FINE, -1), axis=1)
    return [int(x) for x in np.argsort(-norms)[:k]]


def baseline_wseg_class_projection(weights: Dict[str, np.ndarray], target_class: int, k: int = U.BUDGET_K) -> List[int]:
    """Naive W_seg direct-path shortcut control (`uses_gradients=False`)."""
    path = weights["W_dec"][: U.C_FINE, :] @ weights["W_seg"][:, target_class]
    return [int(x) for x in np.argsort(-np.abs(path))[:k]]


def baseline_low_large_activity(weights: Dict[str, np.ndarray], calib_large: np.ndarray, k: int = U.BUDGET_K) -> List[int]:
    """Calibration-only weak baseline: alive channels with lowest mean activity on large scenes (`uses_gradients=False`)."""
    _, f = U.forward_segnet(weights, calib_large, return_fine=True)
    act = f.mean(axis=(0, 1, 2))
    out_n = np.linalg.norm(weights["W_dec"][: U.C_FINE], axis=1)
    max_p = np.maximum(weights["W_enc_fine"], 0.0).sum(axis=(1, 2, 3)) + weights["b_enc_fine"]
    ratio = np.maximum(max_p, 0.0) * out_n / (act * out_n + 0.05)
    return [int(x) for x in np.argsort(-ratio)[:k]]


def baseline_structural_zero_control(weights: Dict[str, np.ndarray], k: int = U.BUDGET_K) -> List[int]:
    """Shortcut audit control: lowest skip-connection norm ||W_dec[c]|| among active enc_fine filters."""
    wdec_n = np.linalg.norm(weights["W_dec"][: U.C_FINE], axis=1)
    return [int(x) for x in np.argsort(-wdec_n)[:k]]


def baseline_matched_solver(weights: Dict[str, np.ndarray], calib_large: np.ndarray, target_class: int) -> List[int]:
    """Matched non-privileged solver from lib/solver.py (`uses_gradients=False`, no hidden eval scenes)."""
    return S.solve_episode(weights, calib_large, target_class)
