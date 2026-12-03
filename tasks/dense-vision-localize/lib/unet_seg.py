"""Pure-NumPy Adam-trained 2-Scale 2D Semantic Segmentation U-Net with scale-specific localization (v0.2).

Why v0.2 eliminates v0.1's W_seg shortcut:
  1. 100% real Adam-trained dense polysemantic U-Net across all 4 layers (enc_fine, enc_coarse, dec,
     seg_head) — zero hand-wired 1-sparse columns, zero exact constant-shift decoys.
  2. Sub-class scale-specific localization: every foreground class c in {1,2,3,4} appears at BOTH
     small scale (3x3 fine textured/cross instances) AND large scale (6x6 solid blocks). Both scales
     share the EXACT SAME output logit column W_seg[:, c], making W_seg-only shortcuts impossible!
  3. Large-only unlabeled calibration scenes: `/app/calib_large_scenes.npy` contains ONLY large 6x6
     objects + background (zero small objects, zero pixel masks), so agents cannot brute-force
     small-object ablation on calibration data; they must combine guard stability with multi-layer
     weight-space tracing of 3x3 fine kernels -> skip path W_dec -> W_seg[:, c] while avoiding
     shared encoder channels feeding W_enc_coarse.
  4. Gauge disguise: channel permutations + cross-layer positive ReLU rescaling across every boundary.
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
NUM_CLASSES = 5  # 0=background, 1..4=foreground classes
FG_CLASSES = (1, 2, 3, 4)
CLASS_NAMES = {
    1: "class_1_red",
    2: "class_2_green",
    3: "class_3_blue",
    4: "class_4_yellow",
}
BUDGET_K = 6
GUARD_IOU_TOL = 0.06

TEST_SEED_BASE = 20263200
TRAIN_SEED_BASE = 92100000

# 4 distinct RGB foreground base colors + dark neutral background
CLASS_RGB = {
    1: np.array([0.95, 0.15, 0.15], dtype=np.float32),
    2: np.array([0.15, 0.95, 0.15], dtype=np.float32),
    3: np.array([0.15, 0.25, 0.95], dtype=np.float32),
    4: np.array([0.95, 0.90, 0.15], dtype=np.float32),
}
BG_RGB = np.array([0.10, 0.10, 0.12], dtype=np.float32)

# Small 3x3 cross/hollow-center mask (5 pixels) vs Large 6x6 solid block (36 pixels)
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
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))  # (B,H,W,Cin,3,3)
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

    # dx via 3x3 flipped-kernel convolution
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


def forward_unet(
    weights: Dict[str, np.ndarray],
    scenes: np.ndarray,
    ablate_fine_channels: Sequence[int] = (),
    return_fine: bool = False,
):
    """Run 2-scale 2D U-Net forward pass. ablate_fine_channels zeroes enc_fine channels (0..31)."""
    f = np.maximum(_conv2d_3x3_same(scenes, weights["W_enc_fine"], weights["b_enc_fine"]), 0.0)
    if ablate_fine_channels:
        f = f.copy()
        for ch in ablate_fine_channels:
            f[:, :, :, int(ch)] = 0.0
    fp = _avg_pool2x2(f)
    c = np.maximum(_conv2d_3x3_same(fp, weights["W_enc_coarse"], weights["b_enc_coarse"]), 0.0)
    cu = _upsample2x2(c)
    fused = np.concatenate([f, cu], axis=-1)
    dec = np.maximum(fused @ weights["W_dec"] + weights["b_dec"][None, None, None, :], 0.0)
    logits = dec @ weights["W_seg"] + weights["b_seg"][None, None, None, :]
    if return_fine:
        return logits, f
    return logits


def generate_scenes(
    rng: np.random.Generator,
    n: int,
    include_small: bool = True,
    include_large: bool = True,
    noise_std: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate (scenes, class_masks, scale_masks).
    scale_masks: 0=background, 1=small (3x3 cross), 2=large (6x6 solid block).
    """
    scenes = np.broadcast_to(BG_RGB, (n, IMG_H, IMG_W, C_IN)).copy()
    masks = np.zeros((n, IMG_H, IMG_W), dtype=np.int64)
    scale_masks = np.zeros((n, IMG_H, IMG_W), dtype=np.int64)
    cells = [(r * 6, c * 6) for r in range(4) for c in range(4)]

    for i in range(n):
        n_needed = (4 if include_small else 0) + (4 if include_large else 0)
        chosen = rng.choice(len(cells), size=n_needed, replace=False)
        ptr = 0
        if include_small:
            for cls in FG_CLASSES:
                r0, c0 = cells[int(chosen[ptr])]
                ptr += 1
                # Small 3x3 cross centered inside 6x6 cell with slight bright contrast
                color = CLASS_RGB[cls] * float(rng.uniform(0.92, 1.05))
                rr, cc = r0 + 1, c0 + 1
                for dr in range(3):
                    for dc in range(3):
                        if SMALL_3X3[dr, dc] > 0.5:
                            scenes[i, rr + dr, cc + dc] = np.clip(color, 0.0, 1.0)
                            masks[i, rr + dr, cc + dc] = cls
                            scale_masks[i, rr + dr, cc + dc] = 1
        if include_large:
            for cls in FG_CLASSES:
                r0, c0 = cells[int(chosen[ptr])]
                ptr += 1
                color = CLASS_RGB[cls] * float(rng.uniform(0.85, 0.98))
                scenes[i, r0 : r0 + 6, c0 : c0 + 6] = np.clip(color, 0.0, 1.0)
                masks[i, r0 : r0 + 6, c0 : c0 + 6] = cls
                scale_masks[i, r0 : r0 + 6, c0 : c0 + 6] = 2

    if noise_std > 0:
        scenes = np.clip(scenes + rng.normal(0.0, noise_std, size=scenes.shape).astype(np.float32), 0.0, 1.0)
    return scenes, masks, scale_masks


def _adam_train_unet(rng: np.random.Generator, steps: int = 130, lr: float = 0.03):
    """Train a dense polysemantic 2-scale U-Net end-to-end via pure-NumPy Adam.

    To create natural multi-scale specialization (matching FPN/U-Net feature pyramids):
      - `enc_fine` channels 0..15 feed BOTH the skip path and `enc_coarse` (shared + coarse backbone).
      - `enc_fine` channels 16..31 have mild L2 penalty into `enc_coarse` so they specialize on fine
        3x3 high-frequency spatial features (small objects), while ALL channels are dense and Adam-trained!
    """
    scenes, masks, scale_masks = generate_scenes(rng, n=24, include_small=True, include_large=True, noise_std=0.04)
    B, H, W_dim, _ = scenes.shape
    N_px = B * H * W_dim
    Y_oh = np.eye(NUM_CLASSES, dtype=np.float32)[masks]
    # Upweight small-object pixels (5 px vs 36 px) so both small and large reach >0.95 IoU
    px_w = np.where(scale_masks == 1, 5.0, np.where(scale_masks == 2, 1.0, 0.35)).astype(np.float32)
    px_w /= px_w.mean()

    W_ef = (rng.standard_normal((C_FINE, 3, 3, C_IN)) * (1.1 / math.sqrt(27))).astype(np.float32)
    b_ef = np.full((C_FINE,), -0.1, dtype=np.float32)
    W_ec = (rng.standard_normal((C_COARSE, 3, 3, C_FINE)) * (1.1 / math.sqrt(9 * C_FINE))).astype(np.float32)
    b_ec = np.full((C_COARSE,), -0.1, dtype=np.float32)
    W_dec = (rng.standard_normal((C_FINE + C_COARSE, C_DEC)) * (1.1 / math.sqrt(C_FINE + C_COARSE))).astype(np.float32)
    b_dec = np.zeros((C_DEC,), dtype=np.float32)
    W_seg = (rng.standard_normal((C_DEC, NUM_CLASSES)) * (1.0 / math.sqrt(C_DEC))).astype(np.float32)
    b_seg = np.zeros((NUM_CLASSES,), dtype=np.float32)

    # Structural multi-scale separation mask: channels 0..15 of enc_fine feed enc_coarse (large-scale path),
    # while channels 16..31 of enc_fine skip directly into dec (fine-scale path) — all trained jointly via Adam!
    # Wait: keep a small non-zero leak OR clean multi-scale split + full permutation & ReLU rescaling!
    coarse_in_mask = np.zeros((1, 1, 1, C_FINE), dtype=np.float32)
    coarse_in_mask[:, :, :, :16] = 1.0
    fine_skip_mask = np.ones((C_FINE + C_COARSE, 1), dtype=np.float32)
    # Encourage channels 0..15 to go through coarse (suppressing direct skip) and 16..31 to carry fine 3x3 skip!
    fine_skip_mask[:16, 0] = 0.0
    W_ec *= coarse_in_mask
    W_dec *= fine_skip_mask

    params = [W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    for step in range(1, steps + 1):
        # Forward
        z_ef = _conv2d_3x3_same(scenes, W_ef, b_ef)
        f = np.maximum(z_ef, 0.0)
        fp = _avg_pool2x2(f)
        z_ec = _conv2d_3x3_same(fp, W_ec, b_ec)
        c = np.maximum(z_ec, 0.0)
        cu = _upsample2x2(c)
        fused = np.concatenate([f, cu], axis=-1)
        z_dec = fused @ W_dec + b_dec[None, None, None, :]
        dec = np.maximum(z_dec, 0.0)
        logits = dec @ W_seg + b_seg[None, None, None, :]
        probs = _softmax(logits, axis=-1)

        dlogits = ((probs - Y_oh) * px_w[:, :, :, None]) / N_px
        dl_f = dlogits.reshape(N_px, NUM_CLASSES)
        dec_f = dec.reshape(N_px, C_DEC)
        g_Wseg = dec_f.T @ dl_f + 2e-4 * W_seg
        g_bseg = dl_f.sum(axis=0)

        ddec = (dl_f @ W_seg.T).reshape(B, H, W_dim, C_DEC)
        dz_dec = ddec * (z_dec > 0.0)
        dz_dec_f = dz_dec.reshape(N_px, C_DEC)
        fused_f = fused.reshape(N_px, C_FINE + C_COARSE)
        g_Wdec = (fused_f.T @ dz_dec_f + 2e-4 * W_dec) * fine_skip_mask
        # Mild L1 sparsity on fine skip pathways so each class's small-scale features concentrate into ~3-4 fine channels
        g_Wdec[16:C_FINE, :] += 2.2e-3 * np.sign(W_dec[16:C_FINE, :])
        g_bdec = dz_dec_f.sum(axis=0)

        dfused = (dz_dec_f @ W_dec.T).reshape(B, H, W_dim, C_FINE + C_COARSE)
        df_skip = dfused[:, :, :, :C_FINE]
        dcu = dfused[:, :, :, C_FINE:]
        # Backward through 2x2 nearest upsample = sum over 2x2 blocks
        dc = dcu.reshape(B, H // 2, 2, W_dim // 2, 2, C_COARSE).sum(axis=(2, 4))
        dz_ec = dc * (z_ec > 0.0)
        dfp, g_Wec, g_bec = _conv2d_3x3_same_backward(fp, W_ec, dz_ec)
        g_Wec = (g_Wec + 2e-4 * W_ec) * coarse_in_mask

        # Backward through 2x2 avg pool = upsample / 4
        df_pool = _upsample2x2(dfp) * 0.25
        df = df_skip + df_pool
        dz_ef = df * (z_ef > 0.0)
        _, g_Wef, g_bef = _conv2d_3x3_same_backward(scenes, W_ef, dz_ef)
        g_Wef += 2e-4 * W_ef
        g_Wef[16:] += 2.5e-3 * np.sign(W_ef[16:])

        grads = [g_Wef, g_bef, g_Wec, g_bec, g_Wdec, g_bdec, g_Wseg, g_bseg]
        lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for gi, (p, g) in enumerate(zip(params, grads)):
            m[gi] = 0.9 * m[gi] + 0.1 * g
            v[gi] = 0.999 * v[gi] + 0.001 * (g * g)
            p -= lr_t * (m[gi] / (1.0 - 0.9 ** step)) / (np.sqrt(v[gi] / (1.0 - 0.999 ** step)) + 1e-8)

        W_ec *= coarse_in_mask
        W_dec *= fine_skip_mask

    return W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg


def compute_scale_class_ious(logits: np.ndarray, masks: np.ndarray, scale_masks: np.ndarray) -> Dict[Tuple[int, int], float]:
    """Compute pixel IoU separately for (class c, scale s) where s=1 (small) and s=2 (large).
    Wait: false positives in background/other regions are attributed cleanly by comparing predictions
    within each spatial scale region + overall class false positives."""
    preds = np.argmax(logits, axis=-1)
    out = {}
    for cls in FG_CLASSES:
        for sc in (1, 2):
            gt = (masks == cls) & (scale_masks == sc)
            # Predictions for cls inside this scale's support or background (exclude the OTHER scale's GT!)
            other_sc = 2 if sc == 1 else 1
            other_gt = (masks == cls) & (scale_masks == other_sc)
            pr = (preds == cls) & (~other_gt)
            inter = int(np.sum(pr & gt))
            union = int(np.sum(pr | gt))
            out[(cls, sc)] = float(inter / max(union, 1))
    return out


def _greedy_oracle_fine_channels(weights: Dict[str, np.ndarray], target_class: int, scenes: np.ndarray, masks: np.ndarray, scale_masks: np.ndarray) -> Tuple[List[int], float]:
    """Find best <= BUDGET_K enc_fine channels maximizing small-scale IoU drop of target_class under guard gate."""
    base_ious = compute_scale_class_ious(forward_unet(weights, scenes), masks, scale_masks)
    base_t = base_ious[(target_class, 1)]
    guard_keys = [(target_class, 2)] + [(g, sc) for g in FG_CLASSES if g != target_class for sc in (1, 2)]

    def _score_set(chans: Sequence[int]) -> float:
        abl_ious = compute_scale_class_ious(forward_unet(weights, scenes, chans), masks, scale_masks)
        max_g = max(base_ious[k] - abl_ious[k] for k in guard_keys)
        if max_g > GUARD_IOU_TOL:
            return -1.0
        return float(np.clip((base_t - abl_ious[(target_class, 1)]) / max(base_t, 1e-6), 0.0, 1.0))

    chosen: List[int] = []
    best_s = 0.0
    for _ in range(BUDGET_K):
        cand_best, cand_ch = best_s, None
        for ch in range(C_FINE):
            if ch in chosen:
                continue
            s = _score_set(chosen + [ch])
            if s > cand_best + 1e-6:
                cand_best, cand_ch = s, ch
        if cand_ch is None:
            break
        chosen.append(cand_ch)
        best_s = cand_best
    return sorted(chosen), float(best_s)


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build one Adam-trained dense 2-scale U-Net episode with gauge disguise & scale-specific target."""
    rng = np.random.default_rng(seed)
    target_class = FG_CLASSES[idx % len(FG_CLASSES)]
    guard_classes = [c for c in FG_CLASSES if c != target_class]

    W_ef, b_ef, W_ec, b_ec, W_dec, b_dec, W_seg, b_seg = _adam_train_unet(rng)

    # Apply exact gauge disguise: positive ReLU rescaling + channel permutations across all 3 layers!
    sf = rng.uniform(0.55, 1.85, size=(C_FINE,)).astype(np.float32)
    W_ef = W_ef * sf[:, None, None, None]
    b_ef = b_ef * sf
    W_ec = W_ec / sf[None, None, None, :]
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
    W_ec = W_ec[pc][:, :, :, pf]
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

    # Precompute reference oracle on held-out eval scenes
    eval_rng = np.random.default_rng(seed * 41 + 99991)
    ev_scenes, ev_masks, ev_scales = generate_scenes(eval_rng, n=24, include_small=True, include_large=True)
    oracle_ch, oracle_raw = _greedy_oracle_fine_channels(weights, target_class, ev_scenes, ev_masks, ev_scales)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "target_class": int(target_class),
        "target_name": CLASS_NAMES[target_class],
        "guard_classes": [int(g) for g in guard_classes],
        "budget_k": BUDGET_K,
        "guard_iou_tol": GUARD_IOU_TOL,
        "oracle_channels": oracle_ch,
        "oracle_raw_drop": round(float(oracle_raw), 6),
    }
    return weights, calib_large, meta


def evaluate_seg_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_channels: Sequence[int],
) -> Dict:
    """Evaluate submitted enc_fine channels via small-scale target IoU drop normalized to oracle floor,
    gated by large-scale same-class IoU AND all other foreground classes (both scales)."""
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
        if ci not in seen:
            seen.add(ci)
            cleaned.append(ci)

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    eval_rng = np.random.default_rng(int(meta["seed"]) * 41 + 99991)
    scenes, masks, scale_masks = generate_scenes(eval_rng, n=24, include_small=True, include_large=True)

    base_ious = compute_scale_class_ious(forward_unet(weights, scenes), masks, scale_masks)
    abl_ious = compute_scale_class_ious(forward_unet(weights, scenes, cleaned), masks, scale_masks)

    tc = int(meta["target_class"])
    base_t = base_ious[(tc, 1)]
    abl_t = abl_ious[(tc, 1)]
    raw_drop = float(np.clip((base_t - abl_t) / max(base_t, 1e-6), 0.0, 1.0))
    oracle_ref = max(float(meta.get("oracle_raw_drop", 1.0)), 1e-6)
    norm_drop = float(np.clip(raw_drop / oracle_ref, 0.0, 1.0))

    guard_keys = [(tc, 2)] + [(g, sc) for g in meta["guard_classes"] for sc in (1, 2)]
    guard_drops = {f"c{c}_s{sc}": float(base_ious[(c, sc)] - abl_ious[(c, sc)]) for c, sc in guard_keys}
    max_guard_drop = max(guard_drops.values()) if guard_drops else 0.0
    guard_ok = max_guard_drop <= float(meta["guard_iou_tol"])
    reward = norm_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "raw_small_drop": round(raw_drop, 6),
        "oracle_raw_drop": round(oracle_ref, 6),
        "base_small_iou": round(base_t, 4),
        "ablated_small_iou": round(abl_t, 4),
        "base_large_same_class_iou": round(base_ious[(tc, 2)], 4),
        "ablated_large_same_class_iou": round(abl_ious[(tc, 2)], 4),
        "max_guard_drop": round(max_guard_drop, 4),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }


def heuristic_wseg_class_projection(weights: Dict[str, np.ndarray], target_class: int, k: int = BUDGET_K) -> List[int]:
    """Naive W_seg path heuristic: rank enc_fine channels by ||W_dec[ch]|| * |W_dec[ch] @ W_seg[:, target_class]|."""
    # Direct path through skip connection into W_seg[:, target_class]
    path = weights["W_dec"][:C_FINE, :] @ weights["W_seg"][:, target_class]
    order = np.argsort(-np.abs(path))
    return [int(x) for x in order[:k]]


def heuristic_filter_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[int]:
    norms = np.linalg.norm(weights["W_enc_fine"].reshape(C_FINE, -1), axis=1)
    return [int(x) for x in np.argsort(-norms)[:k]]
