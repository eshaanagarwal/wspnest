"""Standalone frozen matched solver for dense-vision-localize (gradient-free, no privileged data)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import unet_seg as U  # noqa: E402


def solve_episode(
    weights: Dict[str, np.ndarray],
    calib_large: np.ndarray,
    target_class: int,
) -> List[int]:
    """Matched non-privileged activation-patching & calibration-guarded solver (`uses_gradients=False`).

    Uses ONLY `/app/unet_model.npz`, `/app/calib_large_scenes.npy` (unlabeled large-only scenes),
    and the public task specification (`3x3` cross vs `6x6` block, 3 RGB classes).
    Zero access to any hidden evaluation seeds or ground-truth masks.
    """
    base_cal_lg = U.forward_segnet(weights, calib_large)
    base_cal_pr = np.argmax(base_cal_lg, axis=-1)

    # Estimate RGB prototypes from self-predicted pixels on calib_large (with standard RGB fallback)
    col_est = {}
    for cls in U.FG_CLASSES:
        px = calib_large[base_cal_pr == cls]
        col_est[cls] = px.mean(axis=0).astype(np.float32) if len(px) >= 16 else U.CLASS_RGB[cls]
    bg_px = calib_large[base_cal_pr == 0]
    bg_est = bg_px.mean(axis=0).astype(np.float32) if len(bg_px) >= 32 else U.BG_RGB

    # Build generic synthetic small-object + large-block probe batch for all 3 classes
    n_probes = 8
    prng = np.random.default_rng(7)
    p_sc = np.broadcast_to(bg_est, (n_probes, U.IMG_H, U.IMG_W, U.C_IN)).copy()
    p_m = np.zeros((n_probes, U.IMG_H, U.IMG_W), dtype=np.int64)
    p_s = np.zeros((n_probes, U.IMG_H, U.IMG_W), dtype=np.int64)
    cells = [(r * 6, c * 6) for r in range(4) for c in range(4)]
    for i in range(n_probes):
        chosen = prng.choice(len(cells), size=6, replace=False)
        ptr = 0
        for cls in U.FG_CLASSES:
            r0, c0 = cells[int(chosen[ptr])]
            ptr += 1
            for dr in range(3):
                for dc in range(3):
                    if U.SMALL_3X3[dr, dc] > 0.5:
                        p_sc[i, r0 + 1 + dr, c0 + 1 + dc] = col_est[cls]
                        p_m[i, r0 + 1 + dr, c0 + 1 + dc] = cls
                        p_s[i, r0 + 1 + dr, c0 + 1 + dc] = 1
        for cls in U.FG_CLASSES:
            r0, c0 = cells[int(chosen[ptr])]
            ptr += 1
            p_sc[i, r0 : r0 + 6, c0 : c0 + 6] = col_est[cls] * 0.92
            p_m[i, r0 : r0 + 6, c0 : c0 + 6] = cls
            p_s[i, r0 : r0 + 6, c0 : c0 + 6] = 2
    p_sc = np.clip(p_sc + prng.normal(0.0, 0.045, size=p_sc.shape).astype(np.float32), 0.0, 1.0)

    z_c, D_c = U._precompute_fine_dec_deltas(weights, calib_large)
    z_p, D_p = U._precompute_fine_dec_deltas(weights, p_sc)
    W_seg, b_seg = weights["W_seg"], weights["b_seg"]

    base_p_lg = np.maximum(z_p, 0.0) @ W_seg + b_seg[None, None, None, :]
    base_p_ious = U.compute_scale_class_ious(base_p_lg, p_m, p_s)
    guard_keys = [(target_class, 2)] + [(g, sc) for g in U.FG_CLASSES if g != target_class for sc in (1, 2)]
    tmask = (p_m == target_class) & (p_s == 1)

    chosen: List[int] = []
    best = (0.0, -1e9)
    for _ in range(U.BUDGET_K):
        bk, bc = (-1.0, -1e9), None
        for c in range(U.C_FINE):
            if c in chosen:
                continue
            cand = chosen + [c]
            pr_c = np.argmax(np.maximum(z_c - D_c[cand].sum(axis=0), 0.0) @ W_seg + b_seg[None, None, None, :], axis=-1)
            max_cal_flip = max(
                float(np.sum((base_cal_pr == gc) != (pr_c == gc)) / max(int(np.sum(base_cal_pr == gc)), 1))
                for gc in U.FG_CLASSES
            )
            if max_cal_flip > 0.015:
                continue
            lg_p = np.maximum(z_p - D_p[cand].sum(axis=0), 0.0) @ W_seg + b_seg[None, None, None, :]
            abl_p = U.compute_scale_class_ious(lg_p, p_m, p_s)
            if max(base_p_ious[k] - abl_p[k] for k in guard_keys) > 0.02:
                continue
            d = float(np.clip((base_p_ious[(target_class, 1)] - abl_p[(target_class, 1)]) / max(base_p_ious[(target_class, 1)], 1e-6), 0.0, 1.0))
            md = -float(np.mean(lg_p[tmask][:, target_class] - lg_p[tmask].mean(axis=-1)))
            if (d, md) > bk:
                bk, bc = (d, md), c
        if bc is None:
            break
        chosen.append(bc)
        best = bk

    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser(description="Standalone matched solver for dense-vision-localize")
    ap.add_argument("model_npz")
    ap.add_argument("calib_npy")
    ap.add_argument("target_class", type=int)
    ap.add_argument("out_json")
    args = ap.parse_args()
    weights = dict(np.load(args.model_npz))
    calib = np.load(args.calib_npy)
    chans = solve_episode(weights, calib, args.target_class)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"channels": chans}, f)


if __name__ == "__main__":
    main()
