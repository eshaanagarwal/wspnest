"""Pure-NumPy 2-scale 2D Semantic Segmentation U-Net with gauge-disguised class/scale channels.

Architecture:
  - Input: 2D multi-object RGB scenes of shape (B, H=24, W=24, C_in=4) (4 spectral/feature channels)
    containing 4 foreground semantic classes (classes 1..4) plus background (class 0).
    Each semantic class appears in two distinct spatial/appearance modes:
      * Fine/small mode (4x4 patches routed via the 3x3 fine encoder skip branch)
      * Coarse/large mode (6x6 blocks routed via the 2x2-pooled coarse encoder branch)
  - Fine encoder (`enc_fine`):   3x3 same-padding 2D conv (4 -> 24) + ReLU -> (B, 24, 24, 24)
  - Coarse encoder (`enc_coarse`): 2x2 avg-pool -> 3x3 same-padding 2D conv (24 -> 24) + ReLU
                                 -> 2x2 nearest upsample -> (B, 24, 24, 24)
  - Fusion decoder (`dec`):      concat([enc_fine, enc_coarse]) (48 ch) -> 1x1 conv (48 -> 32) + ReLU
                                 -> (B, 24, 24, 32)
  - Segmentation head (`seg`):   1x1 conv (32 -> 5 classes) -> pixel-wise logits (B, 24, 24, 5).

Gauge disguise:
  - Random channel permutations across enc_fine (24), enc_coarse (24), and dec (32).
  - Cross-layer positive ReLU rescaling (BatchNorm-folding symmetry) across every layer boundary.
  - 24 norm-dominant constant-shift decoy decoder channels (equal constant across all 5 logits ->
    exact pixel-wise argmax invariance, while having strictly larger L2 norm than functional channels).

Task:
  - Given raw weights (/app/unet_model.npz), 8 unlabeled calibration scenes (/app/calib_scenes.npy,
    no masks), and a target foreground class c in {1, 2, 3, 4}, localize at most k=2 decoder channels
    whose zero-ablation drops target-class pixel mIoU to ~0 while keeping every guard class's mIoU
    drop <= 0.03.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

IMG_H = 24
IMG_W = 24
C_IN = 4
C_FINE = 24
C_COARSE = 24
C_DEC = 32
NUM_CLASSES = 5  # 0=background, 1..4=foreground classes
FG_CLASSES = (1, 2, 3, 4)
CLASS_NAMES = {
    1: "class_1_alpha",
    2: "class_2_beta",
    3: "class_3_gamma",
    4: "class_4_delta",
}
BUDGET_K = 2
GUARD_IOU_TOL = 0.03

TEST_SEED_BASE = 20263000
TRAIN_SEED_BASE = 92000000

# 8 orthogonal-ish 4-channel signatures: 4 classes x 2 modes (fine vs coarse)
# Fine mode (small 4x4):   positive signature on channel (c-1) with intensity +1.0
# Coarse mode (large 6x6): negative/complementary signature on channel (c-1) with intensity -1.0
# Background: 0.0 across all 4 channels (+ mild Gaussian sensor noise std=0.04).
# Using a 2x2-aligned 6x6 block for coarse and 4x4 patch for fine lets both branches achieve
# ~1.00 pixel-wise IoU while genuinely exercising the fine skip path vs coarse pooled path!


def _conv2d_3x3_same(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 3x3 same-padding 2D conv. x: (B, H, W, Cin), W: (Cout, 3, 3, Cin)."""
    B, H, W_dim, Cin = x.shape
    Cout = W.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))  # (B, H, W, Cin, 3, 3)
    # Reorder axes to (B, H, W, 3, 3, Cin) and reshape
    patches = np.moveaxis(patches, 3, -1).reshape(B * H * W_dim, 9 * Cin)
    W_mat = W.reshape(Cout, 9 * Cin).T  # (9*Cin, Cout)
    out = patches @ W_mat + b[None, :]
    return out.reshape(B, H, W_dim, Cout)


def _avg_pool2x2(x: np.ndarray) -> np.ndarray:
    B, H, W_dim, C = x.shape
    return x.reshape(B, H // 2, 2, W_dim // 2, 2, C).mean(axis=(2, 4))


def _upsample2x2(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=1), 2, axis=2)


def forward_unet(
    weights: Dict[str, np.ndarray],
    scenes: np.ndarray,
    ablate_dec_channels: Sequence[int] = (),
) -> np.ndarray:
    """Run 2-scale 2D U-Net forward pass. scenes: (B, 24, 24, 4) -> logits: (B, 24, 24, 5)."""
    f = np.maximum(_conv2d_3x3_same(scenes, weights["W_enc_fine"], weights["b_enc_fine"]), 0.0)
    fp = _avg_pool2x2(f)  # (B, 12, 12, C_FINE)
    c = np.maximum(_conv2d_3x3_same(fp, weights["W_enc_coarse"], weights["b_enc_coarse"]), 0.0)
    cu = _upsample2x2(c)  # (B, 24, 24, C_COARSE)
    fused = np.concatenate([f, cu], axis=-1)  # (B, 24, 24, C_FINE + C_COARSE)
    dec = np.maximum(fused @ weights["W_dec"] + weights["b_dec"][None, None, None, :], 0.0)
    if ablate_dec_channels:
        dec = dec.copy()
        for ch in ablate_dec_channels:
            dec[:, :, :, int(ch)] = 0.0
    logits = dec @ weights["W_seg"] + weights["b_seg"][None, None, None, :]
    return logits


def generate_scenes(
    rng: np.random.Generator,
    n: int,
    class_rot: np.ndarray,
    noise_std: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (scenes, masks) where every scene has 4 fine 4x4 objects and 4 coarse 6x6 objects (1 per class)."""
    scenes = np.zeros((n, IMG_H, IMG_W, C_IN), dtype=np.float32)
    masks = np.zeros((n, IMG_H, IMG_W), dtype=np.int64)

    # Pre-defined 2x2-aligned non-overlapping grid slots (8 slots in 24x24):
    # Top half (rows 0..11): 4 coarse 6x6 slots? Actually 4x(6x6) fits cleanly in 24x12!
    # Wait: 24/6 = 4 columns -> top half rows [0..5, 6..11] and bottom half!
    # Put 4 coarse 6x6 slots on a 2x4 grid (size 6x6 each -> 8 non-overlapping 6x6 cells in 24x24,
    # Wait: 24/6 = 4 rows x 4 cols = 16 non-overlapping 6x6 cells, all 2x2 aligned!!).
    # In each scene, randomly pick 8 of the 16 cells: 4 get 4x4 fine objects (1 per class),
    # 4 get 6x6 coarse objects (1 per class)!
    cells = [(r * 6, c * 6) for r in range(4) for c in range(4)]

    for i in range(n):
        chosen = rng.choice(len(cells), size=8, replace=False)
        for ci_idx, cls in enumerate(FG_CLASSES):
            # Fine object (4x4 centered inside 6x6 cell)
            r0, c0 = cells[int(chosen[ci_idx])]
            sig_fine = np.zeros((C_IN,), dtype=np.float32)
            sig_fine[cls - 1] = +1.0
            scenes[i, r0 + 1 : r0 + 5, c0 + 1 : c0 + 5, :] = sig_fine @ class_rot
            masks[i, r0 + 1 : r0 + 5, c0 + 1 : c0 + 5] = cls

            # Coarse object (full 2x2-aligned 6x6 block)
            r1, c1 = cells[int(chosen[4 + ci_idx])]
            sig_coarse = np.zeros((C_IN,), dtype=np.float32)
            sig_coarse[cls - 1] = -1.0
            scenes[i, r1 : r1 + 6, c1 : c1 + 6, :] = sig_coarse @ class_rot
            masks[i, r1 : r1 + 6, c1 : c1 + 6] = cls

    if noise_std > 0:
        scenes = scenes + rng.normal(0.0, noise_std, size=scenes.shape).astype(np.float32)
    return scenes, masks


def compute_class_ious(logits: np.ndarray, masks: np.ndarray) -> Dict[int, float]:
    preds = np.argmax(logits, axis=-1)
    ious = {}
    for cls in FG_CLASSES:
        p = preds == cls
        t = masks == cls
        inter = int(np.sum(p & t))
        union = int(np.sum(p | t))
        ious[cls] = float(inter / max(union, 1))
    return ious


def _random_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)).astype(np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    return (q * d).astype(np.float32)


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build a gauge-disguised 2-scale U-Net checkpoint, 8 unlabeled calibration scenes, and metadata."""
    rng = np.random.default_rng(seed)
    target_class = FG_CLASSES[idx % len(FG_CLASSES)]
    guard_classes = [c for c in FG_CLASSES if c != target_class]
    class_rot = _random_orthogonal(rng, C_IN)  # unknown rotation of input feature channels!

    # --- Canonical Fine Encoder (C_FINE = 24):
    #   0..3:  positive-mode detectors for classes 1..4 (3x3 center-focused kernel)
    #   4..7:  negative-mode detectors for classes 1..4 (feeds into coarse branch!)
    #   8..23: 16 norm-dominant decoy conv filters
    W_ef = np.zeros((C_FINE, 3, 3, C_IN), dtype=np.float32)
    b_ef = np.zeros((C_FINE,), dtype=np.float32)
    for c_i in range(4):
        vec_pos = class_rot[c_i]   # row c_i of class_rot matches sig_fine[c_i] @ class_rot
        # Sharp center-pixel + tiny neighborhood smoothing -> exact 4x4 boundary!
        W_ef[c_i, 1, 1, :] = vec_pos * 1.2
        b_ef[c_i] = -0.55
        # Negative-mode detector (feeds 2x2 avg-pool -> enc_coarse)
        W_ef[4 + c_i, 1, 1, :] = -vec_pos * 1.2
        b_ef[4 + c_i] = -0.55

    max_ef_norm = max(float(np.linalg.norm(W_ef[i])) for i in range(8))
    for j in range(8, C_FINE):
        m = rng.standard_normal((3, 3, C_IN)).astype(np.float32)
        sc = float(rng.uniform(1.08, 1.30))
        W_ef[j] = m * (max_ef_norm * sc / (np.linalg.norm(m) + 1e-8))
        b_ef[j] = float(rng.uniform(-0.2, 0.2))

    # --- Canonical Coarse Encoder (C_COARSE = 24):
    #   0..3:  coarse detectors reading enc_fine channels 4..7 after 2x2 avg-pool
    #   4..23: 20 norm-dominant decoy coarse filters
    W_ec = np.zeros((C_COARSE, 3, 3, C_FINE), dtype=np.float32)
    b_ec = np.zeros((C_COARSE,), dtype=np.float32)
    for c_i in range(4):
        W_ec[c_i, 1, 1, 4 + c_i] = 1.5
        b_ec[c_i] = -0.35

    max_ec_norm = max(float(np.linalg.norm(W_ec[i])) for i in range(4))
    for j in range(4, C_COARSE):
        m = rng.standard_normal((3, 3, C_FINE)).astype(np.float32)
        sc = float(rng.uniform(1.08, 1.30))
        W_ec[j] = m * (max_ec_norm * sc / (np.linalg.norm(m) + 1e-8))
        b_ec[j] = float(rng.uniform(-0.2, 0.2))

    # --- Canonical Fusion Decoder (C_DEC = 32, input is concat[enc_fine(24), enc_coarse(24)] = 48):
    #   0..3:  fine-mode channels for classes 1..4 (read enc_fine 0..3)
    #   4..7:  coarse-mode channels for classes 1..4 (read enc_coarse 0..3 -> indices 24..27)
    #   8..31: 24 norm-dominant constant-shift decoy decoder channels
    W_dec = np.zeros((C_FINE + C_COARSE, C_DEC), dtype=np.float32)
    b_dec = np.zeros((C_DEC,), dtype=np.float32)
    W_seg = np.zeros((C_DEC, NUM_CLASSES), dtype=np.float32)
    b_seg = np.zeros((NUM_CLASSES,), dtype=np.float32)
    b_seg[0] = 1.0  # background default logit

    for c_i in range(4):
        cls = c_i + 1
        # Fine channel for class `cls`
        W_dec[c_i, c_i] = 1.0
        W_seg[c_i, cls] = 5.0
        # Coarse channel for class `cls`
        W_dec[C_FINE + c_i, 4 + c_i] = 1.0
        W_seg[4 + c_i, cls] = 5.0

    max_dec_in = max(float(np.linalg.norm(W_dec[:, j])) for j in range(8))
    max_seg_out = max(float(np.linalg.norm(W_seg[j, :])) for j in range(8))
    for j in range(8, C_DEC):
        v_in = rng.standard_normal((C_FINE + C_COARSE,)).astype(np.float32)
        sc_in = float(rng.uniform(1.10, 1.35))
        W_dec[:, j] = v_in * (max_dec_in * sc_in / (np.linalg.norm(v_in) + 1e-8))
        b_dec[j] = float(rng.uniform(-0.2, 0.2))
        # Constant shift across all 5 logits -> zero effect on pixel argmax!
        sc_out = float(rng.uniform(1.10, 1.35))
        c_val = (max_seg_out * sc_out) / np.sqrt(NUM_CLASSES) * float(rng.choice([-1.0, 1.0]))
        W_seg[j, :] = c_val

    # --- Exact gauge disguise: positive ReLU rescaling + channel permutations ---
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

    inv_pd = np.argsort(pd)
    class_dec_channels = {
        cls: sorted([int(inv_pd[cls - 1]), int(inv_pd[4 + cls - 1])])
        for cls in FG_CLASSES
    }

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

    # 8 unlabeled calibration scenes (no masks!) from disjoint seed salt
    calib_rng = np.random.default_rng(seed * 19 + 54321)
    calib_scenes, _ = generate_scenes(calib_rng, n=8, class_rot=class_rot)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "target_class": int(target_class),
        "target_name": CLASS_NAMES[target_class],
        "guard_classes": [int(g) for g in guard_classes],
        "budget_k": BUDGET_K,
        "guard_iou_tol": GUARD_IOU_TOL,
        "oracle_channels": class_dec_channels[target_class],
        "all_class_channels": {str(k): v for k, v in class_dec_channels.items()},
        "class_rot": class_rot.tolist(),
    }
    return weights, calib_scenes, meta


def evaluate_seg_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_channels: Sequence[int],
    eval_n: int = 32,
) -> Dict:
    """Evaluate submitted decoder channels via pixel-wise mIoU ablation on held-out scenes."""
    if not isinstance(submitted_channels, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for ch in submitted_channels:
        if not isinstance(ch, (int, np.integer)) or isinstance(ch, bool):
            return {"reward": 0.0, "reason": "non_int_channel"}
        ci = int(ch)
        if not (0 <= ci < C_DEC):
            return {"reward": 0.0, "reason": "out_of_range"}
        if ci not in seen:
            seen.add(ci)
            cleaned.append(ci)

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    eval_rng = np.random.default_rng(int(meta["seed"]) * 41 + 99991)
    class_rot = np.array(meta["class_rot"], dtype=np.float32)
    scenes, masks = generate_scenes(eval_rng, n=eval_n, class_rot=class_rot)

    base_ious = compute_class_ious(forward_unet(weights, scenes), masks)
    abl_ious = compute_class_ious(forward_unet(weights, scenes, cleaned), masks)

    tc = int(meta["target_class"])
    base_t = base_ious[tc]
    abl_t = abl_ious[tc]
    target_drop = float(np.clip((base_t - abl_t) / max(base_t, 1e-6), 0.0, 1.0))

    guard_drops = {str(g): float(base_ious[g] - abl_ious[g]) for g in meta["guard_classes"]}
    max_guard_drop = max(guard_drops.values()) if guard_drops else 0.0
    guard_ok = max_guard_drop <= float(meta["guard_iou_tol"])
    reward = target_drop if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "target_class": tc,
        "base_target_iou": round(base_t, 4),
        "ablated_target_iou": round(abl_t, 4),
        "guard_iou_drops": {k: round(v, 4) for k, v in guard_drops.items()},
        "max_guard_drop": round(max_guard_drop, 4),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }


def heuristic_top_decoder_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[int]:
    """Baseline: pick top-k decoder channels by ||W_dec[:, c]|| + ||W_seg[c, :]||."""
    scores = [
        (float(np.linalg.norm(weights["W_dec"][:, c]) + np.linalg.norm(weights["W_seg"][c, :])), c)
        for c in range(C_DEC)
    ]
    scores.sort(reverse=True)
    return [c for _, c in scores[:k]]
