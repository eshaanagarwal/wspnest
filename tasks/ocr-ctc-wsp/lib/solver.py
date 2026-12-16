"""Standalone frozen matched solver for ocr-ctc-wsp (gradient-free, no privileged data)."""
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

import ocr_model as O  # noqa: E402


def _make_generic_stroke_probes(seed: int = 7) -> np.ndarray:
    """Synthesize generic bright-on-dark 7x5 stroke lines (blind to episode's hidden script)."""
    rng = np.random.default_rng(seed)
    glyphs = []
    for _ in range(O.NUM_CHARS):
        g = np.zeros((7, 5), dtype=np.float32)
        for _s in range(3):
            r = int(rng.integers(0, 7))
            c = int(rng.integers(0, 5))
            if rng.random() < 0.5:
                g[r, 0:4] = 1.0
            else:
                g[0:6, c] = 1.0
        glyphs.append(g)
    bank = np.stack(glyphs, axis=0)
    imgs = [
        O.render_text_line("".join(rng.choice(list(O.ALPHABET), size=6, replace=True).tolist()), rng, bank, noise_std=0.055)
        for _ in range(24)
    ]
    return np.stack(imgs, axis=0)


def solve_episode(weights: Dict[str, np.ndarray], calib_standard: np.ndarray) -> List[int]:
    """Matched non-privileged gauge-canonicalized + calibration-guarded solver (`uses_gradients=False`).

    Uses ONLY `/app/ocr_model.npz` and `/app/calib_standard.npy` (no secondary-script knowledge):
    1. Canonicalizes ReLU scaling across `conv1 -> conv2 -> ctc` to find active filters & path norms.
    2. Computes each filter's orthogonal path strength relative to the SVD subspace of `calib_standard` patches.
    3. Evaluates generic aligned 7x5 stroke-line CTC/logit disruption constrained to <= 0.012 CER increase
       against self-predicted pseudo-labels on augmented noisy copies of `calib_standard`.
    """
    aug_rng = np.random.default_rng(12345)
    cals = [calib_standard] + [
        np.clip(calib_standard + aug_rng.normal(0.0, 0.05, size=calib_standard.shape).astype(np.float32), 0.0, 1.0)
        for _ in range(4)
    ]
    cal_imgs = np.concatenate(cals, axis=0)  # (40, 9, 48)
    base_lg_cal = O.forward_ocr(weights, cal_imgs)
    pseudo_txt = O.ctc_greedy_decode(base_lg_cal)
    zs_c, Ds_c = O._precompute_conv2_deltas(weights, cal_imgs)
    Wc, bc = weights["W_ctc"], weights["b_ctc"]

    W1 = weights["W_conv1"].reshape(O.C1, -1)
    b1 = weights["b_conv1"]
    W2 = weights["W_conv2"]  # (C2, K_T, C1)
    max_resp = np.maximum(W1, 0.0).sum(axis=1) + b1
    w1_n = np.linalg.norm(W1, axis=1, keepdims=True)
    # Propagate conv1 & conv2 positive ReLU norms to Wc
    w1_scale = np.maximum(w1_n[:, 0], 1e-8)
    W2_can = W2 * w1_scale[None, None, :]
    w2_n = np.maximum(np.linalg.norm(W2_can.reshape(O.C2, -1), axis=1), 1e-8)
    Wc_can = (Wc - Wc.mean(axis=1, keepdims=True)) * w2_n[:, None]
    W2_unit = W2_can / w2_n[:, None, None]
    # Gauge-invariant path norm from each conv1 filter to centered CTC logits
    path_n = np.array(
        [np.linalg.norm(Wc_can.T @ W2_unit[:, :, c]) for c in range(O.C1)],
        dtype=np.float32,
    )

    p_cal = O._im2col_conv1(calib_standard).reshape(-1, O.K_H * O.K_W)
    _, _, vt = np.linalg.svd(p_cal - p_cal.mean(axis=0, keepdims=True), full_matrices=False)
    basis = vt[:14]
    W1_u = W1 / np.maximum(w1_n, 1e-8)
    orth_frac = np.linalg.norm(W1_u - (W1_u @ basis.T) @ basis, axis=1)

    alive = [c for c in range(O.C1) if max_resp[c] > 0.05 and path_n[c] > 0.1]
    probes = np.concatenate([_make_generic_stroke_probes(7), _make_generic_stroke_probes(19)], axis=0)
    zp, Dp = O._precompute_conv2_deltas(weights, probes)
    lg_p0 = np.maximum(zp, 0.0) @ Wc + bc
    probe_txt0 = O.ctc_greedy_decode(lg_p0)

    chosen: List[int] = []
    for _ in range(O.BUDGET_K):
        best_sc, best_c = -1e9, None
        for c in alive:
            if c in chosen:
                continue
            cand = chosen + [c]
            lgs = np.maximum(zs_c - Ds_c[cand].sum(axis=0), 0.0) @ Wc + bc
            cer_inc = O.compute_cer(O.ctc_greedy_decode(lgs), pseudo_txt)
            if cer_inc > 0.012:
                continue
            lgp = np.maximum(zp - Dp[cand].sum(axis=0), 0.0) @ Wc + bc
            p_cer = O.compute_cer(O.ctc_greedy_decode(lgp), probe_txt0)
            p_shift = float(np.mean(np.abs(lgp[:, :, : O.NUM_CHARS] - lg_p0[:, :, : O.NUM_CHARS])))
            cal_shift = float(np.mean(np.abs(lgs - base_lg_cal)))
            sc = (2.5 * p_cer + 0.4 * p_shift + 0.02 * path_n[c] * orth_frac[c]) - 0.6 * cal_shift
            if sc > best_sc:
                best_sc, best_c = sc, c
        if best_c is None:
            break
        chosen.append(best_c)

    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser(description="Standalone matched solver for ocr-ctc-wsp")
    ap.add_argument("model_npz")
    ap.add_argument("calib_npy")
    ap.add_argument("out_json")
    args = ap.parse_args()
    weights = dict(np.load(args.model_npz))
    calib = np.load(args.calib_npy)
    chans = solve_episode(weights, calib)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"channels": chans}, f)


if __name__ == "__main__":
    main()
