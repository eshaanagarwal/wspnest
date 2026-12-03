"""Pure-NumPy 2D-Conv + CTC OCR model with gauge-disguised localized glyph/CTC faults.

Architecture:
  - Input: grayscale 2D text-line image of shape (H=9, W=48), rendered from 16 crisp 7x5 bitmap
    glyphs (`0123456789OISBAE`) with deterministic spacing and mild stroke/background variation.
  - Conv1: C1=32 2D conv filters of shape (C1, 9, 5), stride (1, 1) -> (T=44, C1) after ReLU.
  - Hidden projection: W_hid (C1, C2=48), b_hid (C2,) -> (T=44, C2) after ReLU.
    Contains 16 healthy character channels, 2 injected faulty channels (causing targeted glyph
    confusion, CTC blank dropout, or spurious substitution on 2 affected characters), and
    30 norm-dominant decoy channels whose W_ctc outputs add a constant shift across all classes
    (exact softmax/argmax invariance!).
  - CTC head: W_ctc (C2, 17), b_ctc (17,) -> per-timestep logits (T=44, 17), where class 16
    is CTC <blank>. Decoded with greedy CTC decoding (collapse repeats, drop <blank>) and
    scored by exact Levenshtein Character Error Rate (CER).

Gauge disguise:
  - Random permutation of conv1 channels (0..31) and hidden channels (0..47).
  - Cross-layer positive ReLU rescaling (BatchNorm-folding symmetry):
      W_in[:, i] *= s_i, b[i] *= s_i, W_out[i, :] /= s_i
    which preserves network outputs identically while equalizing/scrambling filter norms so
    weight-norm and raw-CTC-column heuristics fail.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

ALPHABET = "0123456789OISBAE"
NUM_CHARS = len(ALPHABET)  # 16
BLANK_IDX = NUM_CHARS      # 16
NUM_CLASSES = NUM_CHARS + 1  # 17

IMG_H = 9
IMG_W = 48
K_H = 9
K_W = 5
T_STEPS = IMG_W - K_W + 1  # 44
C1 = 32
C2 = 48
BUDGET_K = 2
GUARD_CER_TOL = 0.03

FAULT_TYPES = ("glyph_pair_confusion", "blank_dropout", "spurious_substitution")
CONFUSABLE_PAIRS = (
    ("0", "O"),
    ("1", "I"),
    ("5", "S"),
    ("8", "B"),
    ("2", "3"),
    ("6", "9"),
    ("A", "E"),
    ("4", "7"),
)

# Strictly disjoint seed ranges
TEST_SEED_BASE = 20262000
TRAIN_SEED_BASE = 91000000

# Distinct 7x5 bitmap templates for all 16 characters (every pair differs by >= 4 pixels)
_RAW_GLYPHS: Dict[str, List[str]] = {
    "0": [".###.", "#..##", "#.#.#", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"],
    "3": ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
    "4": ["#...#", "#...#", "#...#", "#####", "....#", "....#", "....#"],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": [".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    "O": ["#####", "#...#", "#...#", "#...#", "#...#", "#...#", "#####"],
    "I": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "#####"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "A": ["..#..", ".#.#.", "#...#", "#####", "#...#", "#...#", "#...#"],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
}

GLYPH_MATS = np.stack(
    [
        np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in _RAW_GLYPHS[c]], dtype=np.float32)
        for c in ALPHABET
    ],
    axis=0,
)  # (16, 7, 5)


def render_text_line(text: str, rng: np.random.Generator, noise_std: float = 0.03) -> np.ndarray:
    """Render a short string (len <= 6) into a deterministic (9, 48) float32 grayscale image."""
    img = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    x = 2
    for ch in text:
        idx = ALPHABET.index(ch)
        glyph = GLYPH_MATS[idx]
        # Place centered vertically at row 1..8
        if x + 5 <= IMG_W - 1:
            img[1:8, x : x + 5] = glyph
        x += 7  # 5px glyph + 2px clean blank gap
    if noise_std > 0:
        img = np.clip(img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32), 0.0, 1.0)
    return img


def _im2col_1d(images: np.ndarray) -> np.ndarray:
    """Extract all (9, 5) sliding patches along width for batch (B, 9, 48) -> (B, T=44, 45)."""
    B, H, W = images.shape
    patches = np.lib.stride_tricks.sliding_window_view(images, (K_H, K_W), axis=(1, 2))  # (B, 1, 44, 9, 5)
    return patches[:, 0, :, :, :].reshape(B, T_STEPS, K_H * K_W)


def forward_ocr(
    weights: Dict[str, np.ndarray],
    images: np.ndarray,
    ablate_channels: Sequence[int] = (),
) -> np.ndarray:
    """Forward pass of 2D-Conv + Hidden + CTC head. Returns logits (B, T=44, 17)."""
    patches = _im2col_1d(images)  # (B, 44, 45)
    W_conv = weights["W_conv"].reshape(C1, K_H * K_W)  # (C1, 45)
    b_conv = weights["b_conv"]  # (C1,)
    h1 = np.maximum(patches @ W_conv.T + b_conv[None, None, :], 0.0)  # (B, 44, C1)

    h2 = np.maximum(h1 @ weights["W_hid"] + weights["b_hid"][None, None, :], 0.0)  # (B, 44, C2)
    if ablate_channels:
        h2 = h2.copy()
        for c in ablate_channels:
            h2[:, :, int(c)] = 0.0

    logits = h2 @ weights["W_ctc"] + weights["b_ctc"][None, None, :]  # (B, 44, 17)
    return logits


def ctc_greedy_decode(logits: np.ndarray) -> List[str]:
    """Greedy CTC decode for logits (B, T, 17) -> list of decoded strings."""
    preds = np.argmax(logits, axis=-1)  # (B, T)
    out = []
    for row in preds:
        chars = []
        prev = -1
        for tok in row:
            tok = int(tok)
            if tok != prev and tok != BLANK_IDX:
                chars.append(ALPHABET[tok])
            prev = tok
        out.append("".join(chars))
    return out


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    edits = sum(levenshtein(p, t) for p, t in zip(preds, targets))
    total = sum(max(len(t), 1) for t in targets)
    return float(edits / max(total, 1))


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build a gauge-disguised faulty OCR checkpoint, 12 unlabeled calibration images, and metadata."""
    rng = np.random.default_rng(seed)
    fault_type = FAULT_TYPES[idx % len(FAULT_TYPES)]
    pair = CONFUSABLE_PAIRS[(idx // len(FAULT_TYPES)) % len(CONFUSABLE_PAIRS)]
    c_a, c_b = ALPHABET.index(pair[0]), ALPHABET.index(pair[1])
    other_chars = [i for i in range(NUM_CHARS) if i not in (c_a, c_b)]
    spurious_target = int(rng.choice(other_chars))

    # --- Canonical Conv1: 16 exact zero-mean-normalized glyph templates + 16 decoy templates ---
    W_conv = np.zeros((C1, K_H, K_W), dtype=np.float32)
    b_conv = np.zeros((C1,), dtype=np.float32)
    for ci in range(NUM_CHARS):
        g = np.zeros((K_H, K_W), dtype=np.float32)
        g[1:8, :] = GLYPH_MATS[ci]
        # Signed template: +1 on ink, -1 on background inside 7x5 box (and -0.5 on top/bottom margin)
        tpl = np.full((K_H, K_W), -0.5, dtype=np.float32)
        tpl[1:8, :] = np.where(GLYPH_MATS[ci] > 0.5, 1.0, -1.0)
        # Max dot product when aligned with true glyph = sum(GLYPH_MATS[ci])
        max_dot = float(np.sum(GLYPH_MATS[ci]))
        # Normalize template so true alignment yields +1.0 and every misaligned/other glyph yields <= 0.0
        # Because every pair of glyphs differs by >= 4 pixels, margin is >= 2.0 before normalization!
        W_conv[ci] = tpl / 2.5
        b_conv[ci] = -(max_dot - 1.5) / 2.5  # fires +0.6 on exact glyph match, 0.0 everywhere else!

    # 16 norm-dominant decoy conv filters
    max_conv_norm = max(float(np.linalg.norm(W_conv[i])) for i in range(NUM_CHARS))
    for ci in range(NUM_CHARS, C1):
        m = rng.standard_normal((K_H, K_W)).astype(np.float32)
        scale = float(rng.uniform(1.08, 1.28))
        W_conv[ci] = m * (max_conv_norm * scale / (np.linalg.norm(m) + 1e-8))
        b_conv[ci] = float(rng.uniform(-0.3, 0.3))

    # --- Canonical Hidden layer (C2 = 48):
    #   0..15:  16 healthy character pass-through channels
    #   16..17: 2 FAULTY channels (one triggered by c_a, one triggered by c_b)
    #   18..47: 30 norm-dominant decoy channels whose W_ctc columns are constant vectors [v, v, ..., v]
    #           (adding a constant to every logit preserves softmax/argmax identically!)
    W_hid = np.zeros((C1, C2), dtype=np.float32)
    b_hid = np.zeros((C2,), dtype=np.float32)
    W_ctc = np.zeros((C2, NUM_CLASSES), dtype=np.float32)
    b_ctc = np.zeros((NUM_CLASSES,), dtype=np.float32)
    b_ctc[BLANK_IDX] = 1.2  # default to <blank> when no character filter fires

    # Healthy channels 0..15
    for ci in range(NUM_CHARS):
        W_hid[ci, ci] = 1.0
        W_ctc[ci, ci] = 6.0

    # Inject 2 localized faulty channels at canonical slots 16 (for c_a) and 17 (for c_b)
    W_hid[c_a, 16] = 1.0
    W_hid[c_b, 17] = 1.0
    if fault_type == "glyph_pair_confusion":
        # Channel 16 flips c_a -> c_b; Channel 17 flips c_b -> c_a
        W_ctc[16, c_a] = -7.0
        W_ctc[16, c_b] = +8.0
        W_ctc[17, c_b] = -7.0
        W_ctc[17, c_a] = +8.0
    elif fault_type == "blank_dropout":
        # Channels 16 & 17 push c_a and c_b heavily onto <blank> (causing deletions!)
        W_ctc[16, BLANK_IDX] = +10.0
        W_ctc[16, c_a] = -4.0
        W_ctc[17, BLANK_IDX] = +10.0
        W_ctc[17, c_b] = -4.0
    elif fault_type == "spurious_substitution":
        # Channels 16 & 17 rewrite c_a and c_b to a spurious third glyph
        W_ctc[16, spurious_target] = +9.0
        W_ctc[16, c_a] = -5.0
        W_ctc[17, spurious_target] = +9.0
        W_ctc[17, c_b] = -5.0

    # 30 norm-dominant constant-shift decoy hidden channels (slots 18..47)
    max_hid_in = max(float(np.linalg.norm(W_hid[:, j])) for j in range(18))
    max_ctc_out = max(float(np.linalg.norm(W_ctc[j, :])) for j in range(18))
    for j in range(18, C2):
        # Mix both decoy conv filters and random combinations of conv filters
        v_in = rng.standard_normal((C1,)).astype(np.float32)
        sc_in = float(rng.uniform(1.10, 1.35))
        W_hid[:, j] = v_in * (max_hid_in * sc_in / (np.linalg.norm(v_in) + 1e-8))
        b_hid[j] = float(rng.uniform(-0.2, 0.2))
        # Constant vector across all 17 classes -> ZERO effect on argmax / CTC decoding,
        # yet larger L2 norm than every functional or faulty channel!
        sc_out = float(rng.uniform(1.10, 1.35))
        c_val = (max_ctc_out * sc_out) / np.sqrt(NUM_CLASSES) * float(rng.choice([-1.0, 1.0]))
        W_ctc[j, :] = c_val

    # --- Apply exact gauge disguise: positive ReLU rescaling + channel permutations ---
    # Rescale conv1 -> hidden
    s1 = rng.uniform(0.55, 1.85, size=(C1,)).astype(np.float32)
    W_conv = W_conv * s1[:, None, None]
    b_conv = b_conv * s1
    W_hid = W_hid / s1[:, None]

    # Rescale hidden -> ctc
    s2 = rng.uniform(0.55, 1.85, size=(C2,)).astype(np.float32)
    W_hid = W_hid * s2[None, :]
    b_hid = b_hid * s2
    W_ctc = W_ctc / s2[:, None]

    # Permute conv1 and hidden channels
    p1 = rng.permutation(C1)
    p2 = rng.permutation(C2)
    W_conv = W_conv[p1]
    b_conv = b_conv[p1]
    W_hid = W_hid[p1][:, p2]
    b_hid = b_hid[p2]
    W_ctc = W_ctc[p2]

    # Track where canonical faulty channels (16, 17) landed after permutation p2
    inv_p2 = np.argsort(p2)
    oracle_channels = sorted([int(inv_p2[16]), int(inv_p2[17])])
    healthy_channels = [int(inv_p2[i]) for i in range(NUM_CHARS)]

    weights = {
        "W_conv": W_conv.astype(np.float32),
        "b_conv": b_conv.astype(np.float32),
        "W_hid": W_hid.astype(np.float32),
        "b_hid": b_hid.astype(np.float32),
        "W_ctc": W_ctc.astype(np.float32),
        "b_ctc": b_ctc.astype(np.float32),
    }

    # Build 12 unlabeled calibration images (disjoint seed salt from hidden eval!)
    calib_rng = np.random.default_rng(seed * 17 + 12345)
    calib_imgs = []
    for k in range(12):
        # Mix affected and guard characters in unlabeled calibration lines
        chars = [ALPHABET[int(calib_rng.integers(0, NUM_CHARS))] for _ in range(6)]
        if k < 6:
            chars[int(calib_rng.integers(0, 6))] = pair[k % 2]
        calib_imgs.append(render_text_line("".join(chars), calib_rng))
    calib_array = np.stack(calib_imgs, axis=0)  # (12, 9, 48)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "fault_type": fault_type,
        "affected_chars": list(pair),
        "spurious_target": ALPHABET[spurious_target] if fault_type == "spurious_substitution" else None,
        "budget_k": BUDGET_K,
        "guard_cer_tol": GUARD_CER_TOL,
        "oracle_channels": oracle_channels,
        "healthy_channels": healthy_channels,
    }
    return weights, calib_array, meta


def _generate_eval_splits(meta: Dict, n_fix: int = 48, n_keep: int = 48):
    eval_rng = np.random.default_rng(int(meta["seed"]) * 37 + 88888)
    aff = list(meta["affected_chars"])
    guard_chars = [c for c in ALPHABET if c not in aff]

    fix_texts, fix_imgs = [], []
    for i in range(n_fix):
        # Balanced: half include aff[0], half include aff[1] (2 occurrences + 4 guard chars)
        t_ch = aff[0] if i < n_fix // 2 else aff[1]
        g_chs = eval_rng.choice(guard_chars, size=4, replace=True).tolist()
        line = [t_ch, t_ch] + g_chs
        eval_rng.shuffle(line)
        s = "".join(line)
        fix_texts.append(s)
        fix_imgs.append(render_text_line(s, eval_rng))

    keep_texts, keep_imgs = [], []
    for _ in range(n_keep):
        s = "".join(eval_rng.choice(guard_chars, size=6, replace=True).tolist())
        keep_texts.append(s)
        keep_imgs.append(render_text_line(s, eval_rng))

    return np.stack(fix_imgs, axis=0), fix_texts, np.stack(keep_imgs, axis=0), keep_texts


def evaluate_ocr_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_channels: Sequence[int],
) -> Dict:
    """Evaluate submitted hidden channels via causal ablation + greedy CTC CER on held-out lines."""
    if not isinstance(submitted_channels, (list, tuple)):
        return {"reward": 0.0, "reason": "invalid_type"}
    cleaned = []
    seen = set()
    for ch in submitted_channels:
        if not isinstance(ch, (int, np.integer)) or isinstance(ch, bool):
            return {"reward": 0.0, "reason": "non_int_channel"}
        ci = int(ch)
        if not (0 <= ci < C2):
            return {"reward": 0.0, "reason": "out_of_range"}
        if ci not in seen:
            seen.add(ci)
            cleaned.append(ci)

    if len(cleaned) > int(meta["budget_k"]):
        return {"reward": 0.0, "reason": "budget_exceeded"}

    fix_imgs, fix_texts, keep_imgs, keep_texts = _generate_eval_splits(meta)

    base_fix_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, fix_imgs)), fix_texts)
    base_keep_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, keep_imgs)), keep_texts)

    abl_fix_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, fix_imgs, cleaned)), fix_texts)
    abl_keep_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, keep_imgs, cleaned)), keep_texts)

    cer_recovery = float(np.clip((base_fix_cer - abl_fix_cer) / max(base_fix_cer, 1e-6), 0.0, 1.0))
    guard_cer_increase = float(abl_keep_cer - base_keep_cer)
    guard_ok = guard_cer_increase <= float(meta["guard_cer_tol"])
    reward = cer_recovery if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "fault_type": meta["fault_type"],
        "base_fix_cer": round(base_fix_cer, 4),
        "ablated_fix_cer": round(abl_fix_cer, 4),
        "base_keep_cer": round(base_keep_cer, 4),
        "ablated_keep_cer": round(abl_keep_cer, 4),
        "guard_cer_increase": round(guard_cer_increase, 4),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }


def heuristic_top_channel_norm(weights: Dict[str, np.ndarray], k: int = BUDGET_K) -> List[int]:
    """Baseline: pick top-k hidden channels by combined L2 norm ||W_hid[:, c]|| + ||W_ctc[c, :]||."""
    scores = [
        (float(np.linalg.norm(weights["W_hid"][:, c]) + np.linalg.norm(weights["W_ctc"][c, :])), c)
        for c in range(C2)
    ]
    scores.sort(reverse=True)
    return [c for _, c in scores[:k]]
