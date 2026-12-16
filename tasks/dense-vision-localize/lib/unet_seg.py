"""Pure-NumPy 100% Dense End-to-End Adam-Trained 2-Stream Multi-Scale 2D Segmentation Network (v0.3).

Why v0.3 eliminates all shortcuts flagged on v0.2:
  1. ZERO structural-zero weight masks: every layer (`W_enc_fine`, `W_enc_coarse`, `W_dec`, `W_seg`)
     is initialized densely from i.i.d. Gaussians and trained end-to-end via pure-NumPy Adam with
     mild L1 sparsity on the fine stream and stochastic scale-branch dropout during training. Neither
     the generator nor the weights contain any structural zero masks (`||W_ec|| / ||W_dec||` reveals
     nothing).
  2. Orthogonal 3-class RGB design: background (`0`) + 3 linearly independent foreground classes
     (`1: class_1_red`, `2: class_2_green`, `3: class_3_blue`). Every foreground class appears at BOTH
     small scale (`3x3` cross) and large scale (`6x6` solid block), sharing the exact same `W_seg[:, c]`
     output column.
  3. Unnormalized behavioral metric in `[0, 1]`: score equals raw small-scale target IoU drop
     `clip((base_t - abl_t) / max(base_t, 1e-6), 0, 1)`, gated to `0.0` if large-scale same-class
     IoU or any guard-class IoU drops by `> 0.06` or if `|S| > 6`. No division by a heuristic oracle.
  4. Out-of-sample reference bound: privileged greedy+1-swap reference channels are searched on an
     independent oracle split (`seed * 53 + 11111`, conservative guard margin `0.025`) and evaluated
     on the disjoint held-out evaluation split (`seed * 41 + 99991`, recorded as `oracle_eval_score`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

IMG_H = 24
IMG_W = 24
C_IN = 3
C_FINE = 32
C_COARSE = 24
C_DEC = 32
NUM_CLASSES = 4  # 0=background, 1..3=foreground classes
FG_CLASSES = (1, 2, 3)
CLASS_NAMES = {
    1: "class_1_red",
    2: "class_2_green",
    3: "class_3_blue",
}
BUDGET_K = 6
GUARD_IOU_TOL = 0.06

TEST_SEED_BASE = 20263900
TRAIN_SEED_BASE = 92100000

CLASS_RGB = {
    1: np.array([0.95, 0.12, 0.12], dtype=np.float32),
    2: np.array([0.12, 0.95, 0.12], dtype=np.float32),
    3: np.array([0.12, 0.15, 0.95], dtype=np.float32),
}
BG_RGB = np.array([0.10, 0.10, 0.12], dtype=np.float32)

# Small 3x3 cross mask (5 pixels) vs Large 6x6 solid block (36 pixels)
SMALL_3X3 = np.array(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ],
    dtype=np.float32,
)


def _conv2d_3x3_same(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 same-padding 2D conv. x: (B,H,W,Cin), W: (Cout,3,3,Cin)."""
    B, H, W_dim, Cin = x.shape
    Cout = W.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches = np.moveaxis(patches, 3, -1).reshape(B * H * W_dim, 9 * Cin)
    out = patches @ W.reshape(Cout, 9 * Cin).T + b[None, :]
    return out.reshape(B, H, W_dim, Cout)


def _conv2d_3x3_same_backward(x: np.ndarray, W: np.ndarray, dout: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact backward pass for 3x3 same-padding 2D conv."""
    B, H, W_dim, Cin = x.shape
    Cout = W.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches_f = np.moveaxis(patches, 3, -1).reshape(B * H * W_dim, 9 * Cin)
    dout_f = dout.reshape(B * H * W_dim, Cout)
    dW = (dout_f.T @ patches_f).reshape(Cout, 3, 3, Cin)
    db = dout_f.sum(axis=0)

    dpatches = (dout_f @ W.reshape(Cout, 9 * Cin)).reshape(B, H, W_dim, 3, 3, Cin)
    dxp = np.zeros((B, H + 2, W_dim + 2, Cin), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            dxp[:, dr : dr + H, dc : dc + W_dim, :] += dpatches[:, :, :, dr, dc, :]
    return dxp[:, 1 : 1 + H, 1 : 1 + W_dim, :], dW, db


def _avg_pool2x2(x: np.ndarray) -> np.ndarray:
    B, H, W_dim, C = x.shape
    return x.reshape(B, H // 2, 2, W_dim // 2, 2, C).mean(axis=(2, 4))


def _upsample2x2(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def forward_segnet(
    weights: Dict[str, np.ndarray],
    scenes: np.ndarray,
    ablate_fine_channels: Sequence[int] = (),
    return_fine: bool = False,
):
    """Run dense 2-stream multi-scale 2D segmentation forward pass.

    Fine stream runs 3x3 conv + ReLU at full (24x24) resolution (`ablate_fine_channels` zeroes
    `f[:, :, :, c] = 0`); coarse stream runs 3x3 conv + ReLU on 2x2-avg-pooled (12x12) input
    and nearest-upsamples back to (24x24). Both streams concatenate into 1x1 decoder + seg head.
    """
    f = np.maximum(_conv2d_3x3_same(scenes, weights["W_enc_fine"], weights["b_enc_fine"]), 0.0)
    if ablate_fine_channels:
        f = f.copy()
        for ch in ablate_fine_channels:
            f[:, :, :, int(ch)] = 0.0
    sp = _avg_pool2x2(scenes)
    c = np.maximum(_conv2d_3x3_same(sp, weights["W_enc_coarse"], weights["b_enc_coarse"]), 0.0)
    cu = _upsample2x2(c)
    fused = np.concatenate([f, cu], axis=-1)
    dec = np.maximum(fused @ weights["W_dec"] + weights["b_dec"][None, None, None, :], 0.0)
    logits = dec @ weights["W_seg"] + weights["b_seg"][None, None, None, :]
    if return_fine:
        return logits, f
    return logits


# Backwards-compatible alias
forward_unet = forward_segnet


def generate_scenes(
    rng: np.random.Generator,
    n: int,
    include_small: bool = True,
    include_large: bool = True,
    noise_std: float = 0.045,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (scenes, class_masks, scale_masks).
    scale_masks: 0=background, 1=small (3x3 cross, 5 px), 2=large (6x6 solid block, 36 px).
    """
    scenes = np.broadcast_to(BG_RGB, (n, IMG_H, IMG_W, C_IN)).copy()
    masks = np.zeros((n, IMG_H, IMG_W), dtype=np.int64)
    scale_masks = np.zeros((n, IMG_H, IMG_W), dtype=np.int64)
    cells = [(r * 6, c * 6) for r in range(4) for c in range(4)]

    for i in range(n):
        n_needed = (len(FG_CLASSES) if include_small else 0) + (len(FG_CLASSES) if include_large else 0)
        chosen = rng.choice(len(cells), size=n_needed, replace=False)
        ptr = 0
        if include_small:
            for cls in FG_CLASSES:
                r0, c0 = cells[int(chosen[ptr])]
                ptr += 1
                color = np.clip(CLASS_RGB[cls] * float(rng.uniform(0.92, 1.05)), 0.0, 1.0)
                rr, cc = r0 + 1, c0 + 1
                for dr in range(3):
                    for dc in range(3):
                        if SMALL_3X3[dr, dc] > 0.5:
                            scenes[i, rr + dr, cc + dc] = color
                            masks[i, rr + dr, cc + dc] = cls
                            scale_masks[i, rr + dr, cc + dc] = 1
        if include_large:
            for cls in FG_CLASSES:
                r0, c0 = cells[int(chosen[ptr])]
                ptr += 1
                color = np.clip(CLASS_RGB[cls] * float(rng.uniform(0.85, 0.98)), 0.0, 1.0)
                scenes[i, r0 : r0 + 6, c0 : c0 + 6] = color
                masks[i, r0 : r0 + 6, c0 : c0 + 6] = cls
                scale_masks[i, r0 : r0 + 6, c0 : c0 + 6] = 2

    if noise_std > 0:
        scenes = np.clip(scenes + rng.normal(0.0, noise_std, size=scenes.shape).astype(np.float32), 0.0, 1.0)
    return scenes, masks, scale_masks


def _adam_train_2stream(
    rng: np.random.Generator,
    steps: int = 140,
    lr: float = 0.028,
    l1_fine: float = 2.2e-3,
):
    """Train a 100% dense unmasked 2-stream multi-scale segmentation network via pure-NumPy Adam."""
    scenes, masks, scale_masks = generate_scenes(rng, n=24, include_small=True, include_large=True, noise_std=0.045)
    B, H, W_dim, _ = scenes.shape
    N_px = B * H * W_dim
    Y_oh = np.eye(NUM_CLASSES, dtype=np.float32)[masks]
    px_w = np.where(scale_masks == 1, 4.5, np.where(scale_masks == 2, 1.0, 0.35)).astype(np.float32)
    px_w /= px_w.mean()
    sp = _avg_pool2x2(scenes)

    W_ef = (rng.standard_normal((C_FINE, 3, 3, C_IN)) * (1.1 / math.sqrt(27))).astype(np.float32)
    b_ef = np.full((C_FINE,), -0.1, dtype=np.float32)
    W_ec = (rng.standard_normal((C_COARSE, 3, 3, C_IN)) * (1.1 / math.sqrt(27))).astype(np.float32)
    b_ec = np.full((C_COARSE,), -0.1, dtype=np.float32)
    W_dec = (rng.standard_normal((C_FINE + C_COARSE, C_DEC)) * (1.1 / math.sqrt(C_FINE + C_COARSE))).astype(np.float32)
    b_dec = np.zeros((C_DEC,), dtype=np.float32)
    W_seg = (rng.standard_normal((C_DEC, NUM_CLASSES)) * (1.0 / math.sqrt(C_DEC))).astype(np.float32)
    b_seg = np.zeros((NUM_CLASSES,), dtype=np.float32)

    params = [W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    for step in range(1, steps + 1):
        z_ef = _conv2d_3x3_same(scenes, W_ef, b_ef)
        f = np.maximum(z_ef, 0.0)
        z_ec = _conv2d_3x3_same(sp, W_ec, b_ec)
        cu = _upsample2x2(np.maximum(z_ec, 0.0))

        # Stochastic scale-branch dropout during training (NO structural weight masks)
        drop_f = (scale_masks == 2) & (rng.random((B, H, W_dim)) < 0.85)
        drop_c = (scale_masks == 1) & (rng.random((B, H, W_dim)) < 0.85)
        f_eff = np.where(drop_f[:, :, :, None], 0.0, f)
        cu_eff = np.where(drop_c[:, :, :, None], 0.0, cu)

        fused = np.concatenate([f_eff, cu_eff], axis=-1)
        z_dec = fused @ W_dec + b_dec[None, None, None, :]
        dec = np.maximum(z_dec, 0.0)
        probs = _softmax(dec @ W_seg + b_seg[None, None, None, :], axis=-1)

        dlogits = ((probs - Y_oh) * px_w[:, :, :, None]) / N_px
        dl_f = dlogits.reshape(N_px, NUM_CLASSES)
        dec_f = dec.reshape(N_px, C_DEC)
        g_Wseg = dec_f.T @ dl_f + 2e-4 * W_seg
        g_bseg = dl_f.sum(axis=0)

        ddec = (dl_f @ W_seg.T).reshape(B, H, W_dim, C_DEC)
        dz_dec = ddec * (z_dec > 0.0)
        dz_dec_f = dz_dec.reshape(N_px, C_DEC)
        fused_f = fused.reshape(N_px, C_FINE + C_COARSE)
        g_Wdec = fused_f.T @ dz_dec_f + 2e-4 * W_dec
        g_Wdec[:C_FINE, :] += l1_fine * np.sign(W_dec[:C_FINE, :])
        g_bdec = dz_dec_f.sum(axis=0)

        dfused = (dz_dec_f @ W_dec.T).reshape(B, H, W_dim, C_FINE + C_COARSE)
        df_eff = np.where(drop_f[:, :, :, None], 0.0, dfused[:, :, :, :C_FINE])
        dz_ef = df_eff * (z_ef > 0.0)
        _, g_Wef, g_bef = _conv2d_3x3_same_backward(scenes, W_ef, dz_ef)
        g_Wef += 2e-4 * W_ef + l1_fine * np.sign(W_ef)

        dcu = np.where(drop_c[:, :, :, None], 0.0, dfused[:, :, :, C_FINE:])
        dc = dcu.reshape(B, H // 2, 2, W_dim // 2, 2, C_COARSE).sum(axis=(2, 4))
        dz_ec = dc * (z_ec > 0.0)
        _, g_Wec, g_bec = _conv2d_3x3_same_backward(sp, W_ec, dz_ec)
        g_Wec += 2e-4 * W_ec

        grads = [g_Wef, g_bef, g_Wec, g_bec, g_Wdec, g_bdec, g_Wseg, g_bseg]
        lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for gi, (p, g) in enumerate(zip(params, grads)):
            m[gi] = 0.9 * m[gi] + 0.1 * g
            v[gi] = 0.999 * v[gi] + 0.001 * (g * g)
            p -= lr_t * (m[gi] / (1.0 - 0.9 ** step)) / (np.sqrt(v[gi] / (1.0 - 0.999 ** step)) + 1e-8)

    return W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg


def compute_scale_class_ious(logits: np.ndarray, masks: np.ndarray, scale_masks: np.ndarray) -> Dict[Tuple[int, int], float]:
    """Compute pixel IoU per (class c, scale s) with s=1 (3x3 small) and s=2 (6x6 large).

    Pixels belonging to the opposite scale's ground truth of the SAME class (`other_gt`) are masked
    out of the prediction indicator `pr = (preds == cls) & (~other_gt)` so true positives at large
    scale never dilute small-scale IoU and vice versa, while background false positives still count.
    """
    preds = np.argmax(logits, axis=-1)
    out = {}
    for cls in FG_CLASSES:
        for sc in (1, 2):
            gt = (masks == cls) & (scale_masks == sc)
            other_sc = 2 if sc == 1 else 1
            other_gt = (masks == cls) & (scale_masks == other_sc)
            pr = (preds == cls) & (~other_gt)
            inter = int(np.sum(pr & gt))
            union = int(np.sum(pr | gt))
            out[(cls, sc)] = float(inter / max(union, 1))
    return out


def _precompute_fine_dec_deltas(weights: Dict[str, np.ndarray], scenes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute base pre-ReLU decoder activations and per-enc_fine-channel additive deltas."""
    f = np.maximum(_conv2d_3x3_same(scenes, weights["W_enc_fine"], weights["b_enc_fine"]), 0.0)
    cu = _upsample2x2(np.maximum(_conv2d_3x3_same(_avg_pool2x2(scenes), weights["W_enc_coarse"], weights["b_enc_coarse"]), 0.0))
    z_dec_base = np.concatenate([f, cu], axis=-1) @ weights["W_dec"] + weights["b_dec"][None, None, None, :]
    D = np.stack([f[:, :, :, c : c + 1] * weights["W_dec"][c][None, None, None, :] for c in range(C_FINE)], axis=0)
    return z_dec_base, D


def _oracle_fine_channels_oos(
    weights: Dict[str, np.ndarray],
    target_class: int,
    seed: int,
    search_guard_tol: float = 0.025,
) -> List[int]:
    """Search greedy+1-swap reference channels on an INDEPENDENT oracle split (never eval split)."""
    orc_rng = np.random.default_rng(seed * 53 + 11111)
    o_sc, o_m, o_s = generate_scenes(orc_rng, n=24, include_small=True, include_large=True)
    z_base, D = _precompute_fine_dec_deltas(weights, o_sc)
    W_seg, b_seg = weights["W_seg"], weights["b_seg"]
    base_lg = np.maximum(z_base, 0.0) @ W_seg + b_seg[None, None, None, :]
    base_ious = compute_scale_class_ious(base_lg, o_m, o_s)
    base_t = base_ious[(target_class, 1)]
    guard_keys = [(target_class, 2)] + [(g, sc) for g in FG_CLASSES if g != target_class for sc in (1, 2)]
    tmask = (o_m == target_class) & (o_s == 1)

    def _score_set(chans: Sequence[int]):
        zd = z_base - D[list(chans)].sum(axis=0) if chans else z_base
        lg = np.maximum(zd, 0.0) @ W_seg + b_seg[None, None, None, :]
        abl = compute_scale_class_ious(lg, o_m, o_s)
        if max(base_ious[k] - abl[k] for k in guard_keys) > search_guard_tol:
            return None
        d = float(np.clip((base_t - abl[(target_class, 1)]) / max(base_t, 1e-6), 0.0, 1.0))
        md = -float(np.mean(lg[tmask][:, target_class] - lg[tmask].mean(axis=-1)))
        return (d, md)

    chosen: List[int] = []
    best = (0.0, -1e9)
    for _ in range(BUDGET_K):
        bk, bc = (-1.0, -1e9), None
        for ch in range(C_FINE):
            if ch in chosen:
                continue
            r = _score_set(chosen + [ch])
            if r is not None and r > bk:
                bk, bc = r, ch
        if bc is None:
            break
        chosen.append(bc)
        best = bk

    # 1-swap refinement on the oracle search split
    improved = True
    while improved and chosen:
        improved = False
        for idx in range(len(chosen)):
            for ch in range(C_FINE):
                if ch in chosen:
                    continue
                cand = chosen[:idx] + [ch] + chosen[idx + 1 :]
                r = _score_set(cand)
                if r is not None and r > best:
                    chosen = cand
                    best = r
                    improved = True

    return sorted(chosen)


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build one dense unmasked 2-stream segmentation episode with gauge disguise and OOS reference."""
    rng = np.random.default_rng(seed)
    target_class = FG_CLASSES[idx % len(FG_CLASSES)]
    guard_classes = [c for c in FG_CLASSES if c != target_class]

    W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg = _adam_train_2stream(rng)

    # Positive ReLU rescaling + channel permutations across enc_fine, enc_coarse, and dec
    sf = rng.uniform(0.55, 1.85, size=(C_FINE,)).astype(np.float32)
    W_ef = W_ef * sf[:, None, None, None]
    b_ef = b_ef * sf
    W_dec[:C_FINE, :] = W_dec[:C_FINE, :] / sf[:, None]

    sc = rng.uniform(0.55, 1.85, size=(C_COARSE,)).astype(np.float32)
    W_ec = W_ec * sc[:, None, None, None]
    b_ec = b_ec * sc
    W_dec[C_FINE:, :] = W_dec[C_FINE:, :] / sc[:, None]

    sd = rng.uniform(0.55, 1.85, size=(C_DEC,)).astype(np.float32)
    W_dec = W_dec * sd[None, :]
    b_dec = b_dec * sd
    W_seg = W_seg / sd[:, None]

    pf = rng.permutation(C_FINE)
    pc = rng.permutation(C_COARSE)
    pd = rng.permutation(C_DEC)

    W_ef = W_ef[pf]
    b_ef = b_ef[pf]
    W_ec = W_ec[pc]
    b_ec = b_ec[pc]
    fused_perm = np.concatenate([pf, C_FINE + pc])
    W_dec = W_dec[fused_perm][:, pd]
    b_dec = b_dec[pd]
    W_seg = W_seg[pd]

    weights = {
        "W_enc_fine": W_ef.astype(np.float32),
        "b_enc_fine": b_ef.astype(np.float32),
        "W_enc_coarse": W_ec.astype(np.float32),
        "b_enc_coarse": b_ec.astype(np.float32),
        "W_dec": W_dec.astype(np.float32),
        "b_dec": b_dec.astype(np.float32),
        "W_seg": W_seg.astype(np.float32),
        "b_seg": b_seg.astype(np.float32),
    }

    # 8 LARGE-ONLY unlabeled calibration scenes (ZERO small objects, ZERO pixel masks!)
    calib_rng = np.random.default_rng(seed * 19 + 54321)
    calib_large, _, _ = generate_scenes(calib_rng, n=8, include_small=False, include_large=True)

    # Disjoint out-of-sample oracle search (seed * 53 + 11111), evaluated on held-out eval split (seed * 41 + 99991)
    oracle_ch = _oracle_fine_channels_oos(weights, target_class, seed)
    eval_rng = np.random.default_rng(seed * 41 + 99991)
    ev_scenes, ev_masks, ev_scales = generate_scenes(eval_rng, n=24, include_small=True, include_large=True)
    base_ev = compute_scale_class_ious(forward_segnet(weights, ev_scenes), ev_masks, ev_scales)
    abl_ev = compute_scale_class_ious(forward_segnet(weights, ev_scenes, oracle_ch), ev_masks, ev_scales)
    gkeys = [(target_class, 2)] + [(g, sc_i) for g in guard_classes for sc_i in (1, 2)]
    oracle_raw = float(np.clip((base_ev[(target_class, 1)] - abl_ev[(target_class, 1)]) / max(base_ev[(target_class, 1)], 1e-6), 0.0, 1.0))
    oracle_guard_ok = max(base_ev[k] - abl_ev[k] for k in gkeys) <= GUARD_IOU_TOL
    oracle_eval_score = oracle_raw if oracle_guard_ok else 0.0

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "target_class": int(target_class),
        "target_name": CLASS_NAMES[target_class],
        "guard_classes": [int(g) for g in guard_classes],
        "budget_k": BUDGET_K,
        "guard_iou_tol": GUARD_IOU_TOL,
        "oracle_channels": oracle_ch,
        "oracle_eval_score": round(float(oracle_eval_score), 6),
    }
    return weights, calib_large, meta


def evaluate_seg_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_channels: Sequence[int],
) -> Dict:
    """Evaluate submitted enc_fine channels directly via unnormalized small-scale target IoU drop,
    gated to 0.0 if large-scale same-class IoU or any guard-class IoU drops by > GUARD_IOU_TOL."""
    if not isinstance(submitted_channels, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for ch in submitted_channels:
        if not isinstance(ch, (int, np.integer)) or isinstance(ch, bool):
            return {"reward": 0.0, "reason": "non_int_channel"}
        ci = int(ch)
        if not (0 <= ci < C_FINE):
            return {"reward": 0.0, "reason": "out_of_range"}
        if ci in seen:
            return {"reward": 0.0, "reason": "duplicate_channel"}
        seen.add(ci)
        cleaned.append(ci)

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    eval_rng = np.random.default_rng(int(meta["seed"]) * 41 + 99991)
    scenes, masks, scale_masks = generate_scenes(eval_rng, n=24, include_small=True, include_large=True)

    base_ious = compute_scale_class_ious(forward_segnet(weights, scenes), masks, scale_masks)
    abl_ious = compute_scale_class_ious(forward_segnet(weights, scenes, cleaned), masks, scale_masks)

    tc = int(meta["target_class"])
    base_t = base_ious[(tc, 1)]
    abl_t = abl_ious[(tc, 1)]
    raw_drop = float(np.clip((base_t - abl_t) / max(base_t, 1e-6), 0.0, 1.0))

    guard_keys = [(tc, 2)] + [(g, sc) for g in meta["guard_classes"] for sc in (1, 2)]
    guard_drops = {f"c{c}_s{sc}": float(base_ious[(c, sc)] - abl_ious[(c, sc)]) for c, sc in guard_keys}
    max_guard_drop = max(guard_drops.values()) if guard_drops else 0.0
    guard_ok = max_guard_drop <= float(meta["guard_iou_tol"])
    reward = raw_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "raw_small_drop": round(raw_drop, 6),
        "oracle_eval_score": round(float(meta.get("oracle_eval_score", 0.0)), 6),
        "base_small_iou": round(base_t, 4),
        "ablated_small_iou": round(abl_t, 4),
        "base_large_same_class_iou": round(base_ious[(tc, 2)], 4),
        "ablated_large_same_class_iou": round(abl_ious[(tc, 2)], 4),
        "max_guard_drop": round(max_guard_drop, 4),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }
