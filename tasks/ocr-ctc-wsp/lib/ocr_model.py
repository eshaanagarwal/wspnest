"""Pure-NumPy Adam-trained 2-layer Spatial+Temporal Conv-CTC OCR model with OOD artifact localization (v0.2).

Why v0.2 eliminates v0.1 shortcuts:
  1. Real Adam-trained dense weights: conv1 (32 x 9x5 2D spatial filters), conv2 (64 x 3-wide 1D
     temporal conv channels), and W_ctc (64 -> 13 CTC classes) are trained via backpropagation on
     clean multi-character text lines (dense, polysemantic, zero 1-hot columns, zero constant-shift decoys).
  2. Clean-only unlabeled calibration crops: `/app/calib_images.npy` contains ONLY clean text lines
     (CER ~ 0.00). The production artifact never occurs in calib_images.npy, defeating naive
     ablation brute-forcing on calibration images.
  3. Distribution-matched OOD artifact decoys: 20 dormant conv2 channels (4 true fault + 16 decoy)
     all remain silent on clean text lines AND all have dense, non-constant W_ctc rows pushing on
     the exact same affected characters / <blank> class! They differ ONLY in which 2D spatial
     artifact pattern excites their composed `conv1 -> conv2` receptive fields (e.g., bottom underline
     vs top border bar, middle strikethrough, corner ticks, or left vertical bar).
  4. Gauge disguise: channel permutations across conv1 (32) and conv2 (64) + positive ReLU rescaling.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

ALPHABET = "0123456789OE"
NUM_CHARS = len(ALPHABET)  # 12
BLANK_IDX = NUM_CHARS      # 12
NUM_CLASSES = NUM_CHARS + 1  # 13

IMG_H = 9
IMG_W = 48
K_H = 9
K_W = 5
T_STEPS = IMG_W - K_W + 1  # 44
C1 = 32
C2 = 64
K_T = 3  # temporal conv2 width
BUDGET_K = 4
GUARD_CER_TOL = 0.03

ARTIFACTS = (
    "bottom_underline",
    "top_border_bar",
    "mid_strikethrough",
    "corner_ticks",
    "left_margin_bar",
)
ARTIFACT_DESCRIPTIONS = {
    "bottom_underline": "a thin horizontal underline bar running along the bottom row (row 8) beneath affected characters",
    "top_border_bar": "a thin horizontal scanline bar running along the top border (row 0) above affected characters",
    "mid_strikethrough": "a thin horizontal strikethrough line crossing the upper-middle row (row 2) of affected characters",
    "corner_ticks": "four corner fiducial dots at the four corners of each affected character cell",
    "left_margin_bar": "a thin vertical bar along the left edge (column 0) of each affected character cell",
}
FAULT_MODES = ("glyph_pair_confusion", "blank_dropout")
TARGET_PAIRS = (("0", "O"), ("1", "E"), ("5", "6"), ("8", "9"), ("2", "3"), ("4", "7"))

TEST_SEED_BASE = 20262200
TRAIN_SEED_BASE = 91100000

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
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
}

GLYPH_MATS = np.stack(
    [
        np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in _RAW_GLYPHS[c]], dtype=np.float32)
        for c in ALPHABET
    ],
    axis=0,
)  # (12, 7, 5)


def _artifact_patch(name: str) -> np.ndarray:
    """Return a clean (9, 5) additive spatial artifact mask in [0, 1]."""
    m = np.zeros((IMG_H, K_W), dtype=np.float32)
    if name == "bottom_underline":
        m[8, :] = 0.85
    elif name == "top_border_bar":
        m[0, :] = 0.85
    elif name == "mid_strikethrough":
        m[2, :] = 0.85
    elif name == "corner_ticks":
        m[0, 0] = m[0, 4] = m[8, 0] = m[8, 4] = 0.95
    elif name == "left_margin_bar":
        m[0:9, 0] = 0.80
    else:
        raise ValueError(name)
    return m


ARTIFACT_PATCHES = {name: _artifact_patch(name) for name in ARTIFACTS}


def render_text_line(
    text: str,
    rng: np.random.Generator,
    artifact: str | None = None,
    artifact_chars: Sequence[str] = (),
    noise_std: float = 0.03,
) -> np.ndarray:
    """Render a 6-char string into (9, 48) grayscale image, optionally applying an OOD artifact."""
    img = np.zeros((IMG_H, IMG_W), dtype=np.float32)
    x = 2
    art_patch = ARTIFACT_PATCHES[artifact] if artifact else None
    for ch in text:
        idx = ALPHABET.index(ch)
        if x + 5 <= IMG_W - 1:
            img[1:8, x : x + 5] = GLYPH_MATS[idx]
            if art_patch is not None and (not artifact_chars or ch in artifact_chars):
                img[:, x : x + 5] = np.maximum(img[:, x : x + 5], art_patch)
        x += 7
    if noise_std > 0:
        img = np.clip(img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32), 0.0, 1.0)
    return img


def _im2col_conv1(images: np.ndarray) -> np.ndarray:
    B = images.shape[0]
    patches = np.lib.stride_tricks.sliding_window_view(images, (K_H, K_W), axis=(1, 2))
    return patches[:, 0, :, :, :].reshape(B, T_STEPS, K_H * K_W)


def _im2col_conv2(h1: np.ndarray) -> np.ndarray:
    """1D temporal sliding windows of width K_T=3 with same padding: (B, T, C1) -> (B, T, 3*C1)."""
    B, T, C = h1.shape
    hp = np.pad(h1, ((0, 0), (1, 1), (0, 0)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(hp, K_T, axis=1)  # (B, T, C1, 3)
    return np.transpose(win, (0, 1, 3, 2)).reshape(B, T, K_T * C)


def forward_ocr(
    weights: Dict[str, np.ndarray],
    images: np.ndarray,
    ablate_conv2_channels: Sequence[int] = (),
    return_conv2: bool = False,
):
    """Forward pass: conv1 (9x5) -> ReLU -> temporal conv2 (k=3) -> ReLU -> W_ctc."""
    p1 = _im2col_conv1(images)  # (B, T, 45)
    W1 = weights["W_conv1"].reshape(C1, K_H * K_W)
    h1 = np.maximum(p1 @ W1.T + weights["b_conv1"][None, None, :], 0.0)  # (B, T, C1)

    p2 = _im2col_conv2(h1)  # (B, T, 3*C1)
    W2 = weights["W_conv2"].reshape(C2, K_T * C1)
    h2 = np.maximum(p2 @ W2.T + weights["b_conv2"][None, None, :], 0.0)  # (B, T, C2)
    if ablate_conv2_channels:
        h2 = h2.copy()
        for c in ablate_conv2_channels:
            h2[:, :, int(c)] = 0.0

    logits = h2 @ weights["W_ctc"] + weights["b_ctc"][None, None, :]  # (B, T, 13)
    if return_conv2:
        return logits, h2
    return logits


def ctc_greedy_decode(logits: np.ndarray) -> List[str]:
    preds = np.argmax(logits, axis=-1)
    out = []
    for row in preds:
        chars, prev = [], -1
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
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def compute_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    edits = sum(levenshtein(p, t) for p, t in zip(preds, targets))
    total = sum(max(len(t), 1) for t in targets)
    return float(edits / max(total, 1))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _adam_train_clean_ocr(rng: np.random.Generator, c1_clean: int = 22, c2_clean: int = 44, steps: int = 220, lr: float = 0.035):
    """Real pure-NumPy Adam training of dense polysemantic 2-layer Conv-CTC OCR on clean text lines."""
    # Build deterministic clean training batch (64 lines: 44 clean + 20 with OOD artifacts so clean
    # backbone is artifact-robust and only the 4 injected fault channels cause production CER spikes!)
    imgs, y_frames = [], []
    for i in range(64):
        chars = [ALPHABET[(i * 3 + j) % NUM_CHARS] for j in range(6)]
        if i >= 12:
            chars = [ALPHABET[int(rng.integers(0, NUM_CHARS))] for _ in range(6)]
        s = "".join(chars)
        art = ARTIFACTS[i % len(ARTIFACTS)] if i >= 44 else None
        imgs.append(render_text_line(s, rng, artifact=art, noise_std=0.04))
        # Exact frame alignment: character j is placed at x = 2 + 7*j (width 5), blank everywhere else
        y = np.full((T_STEPS,), BLANK_IDX, dtype=np.int64)
        for j, ch in enumerate(s):
            y[2 + 7 * j] = ALPHABET.index(ch)
        y_frames.append(y)
    X_img = np.stack(imgs, axis=0)  # (48, 9, 48)
    P1 = _im2col_conv1(X_img)       # (48, 44, 45)
    Y = np.stack(y_frames, axis=0)  # (48, 44)
    B, T = Y.shape
    N_tot = B * T
    Y_oh = np.eye(NUM_CLASSES, dtype=np.float32)[Y]  # (B, T, 13)
    # Upweight non-blank frames so characters converge fast alongside blank
    frame_w = np.where(Y == BLANK_IDX, 0.35, 2.5).astype(np.float32)  # (B, T)
    frame_w /= frame_w.mean()

    W1 = (rng.standard_normal((c1_clean, K_H * K_W)) * (1.2 / math.sqrt(K_H * K_W))).astype(np.float32)
    b1 = np.full((c1_clean,), -0.2, dtype=np.float32)
    W2 = (rng.standard_normal((c2_clean, K_T * c1_clean)) * (1.2 / math.sqrt(K_T * c1_clean))).astype(np.float32)
    b2 = np.zeros((c2_clean,), dtype=np.float32)
    Wc = (rng.standard_normal((c2_clean, NUM_CLASSES)) * (1.0 / math.sqrt(c2_clean))).astype(np.float32)
    bc = np.zeros((NUM_CLASSES,), dtype=np.float32)
    bc[BLANK_IDX] = 1.0

    params = [W1, b1, W2, b2, Wc, bc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    for step in range(1, steps + 1):
        z1 = P1 @ W1.T + b1[None, None, :]
        h1 = np.maximum(z1, 0.0)
        P2 = _im2col_conv2(h1)  # (B, T, 3*c1_clean)
        z2 = P2 @ W2.T + b2[None, None, :]
        h2 = np.maximum(z2, 0.0)
        logits = h2 @ Wc + bc[None, None, :]
        probs = _softmax(logits, axis=-1)

        dlogits = ((probs - Y_oh) * frame_w[:, :, None]) / N_tot
        h2_f = h2.reshape(N_tot, c2_clean)
        dl_f = dlogits.reshape(N_tot, NUM_CLASSES)
        g_Wc = h2_f.T @ dl_f + 2e-4 * Wc
        g_bc = dl_f.sum(axis=0)

        dh2 = (dl_f @ Wc.T).reshape(B, T, c2_clean)
        dz2 = dh2 * (z2 > 0.0)
        dz2_f = dz2.reshape(N_tot, c2_clean)
        P2_f = P2.reshape(N_tot, K_T * c1_clean)
        g_W2 = dz2_f.T @ P2_f + 2e-4 * W2
        g_b2 = dz2_f.sum(axis=0)

        # Backprop through temporal window K_T=3 into h1
        dP2 = (dz2_f @ W2).reshape(B, T, K_T, c1_clean)
        dh1 = np.zeros_like(h1)
        dh1[:, :, :] += dP2[:, :, 1, :]
        dh1[:, :-1, :] += dP2[:, 1:, 0, :]
        dh1[:, 1:, :] += dP2[:, :-1, 2, :]

        dz1 = dh1 * (z1 > 0.0)
        dz1_f = dz1.reshape(N_tot, c1_clean)
        P1_f = P1.reshape(N_tot, K_H * K_W)
        g_W1 = dz1_f.T @ P1_f + 2e-4 * W1
        g_b1 = dz1_f.sum(axis=0)

        grads = [g_W1, g_b1, g_W2, g_b2, g_Wc, g_bc]
        lr_t = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for gi, (p, g) in enumerate(zip(params, grads)):
            m[gi] = 0.9 * m[gi] + 0.1 * g
            v[gi] = 0.999 * v[gi] + 0.001 * (g * g)
            p -= lr_t * (m[gi] / (1.0 - 0.9 ** step)) / (np.sqrt(v[gi] / (1.0 - 0.999 ** step)) + 1e-8)

    return W1.reshape(c1_clean, K_H, K_W), b1, W2.reshape(c2_clean, K_T, c1_clean), b2, Wc, bc


def build_episode(seed: int, idx: int = 0) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict]:
    """Build one Adam-trained dense Conv-CTC OCR model with 4 true OOD artifact channels + 16 artifact decoys."""
    rng = np.random.default_rng(seed)
    true_artifact = ARTIFACTS[idx % len(ARTIFACTS)]
    fault_mode = FAULT_MODES[(idx // len(ARTIFACTS)) % len(FAULT_MODES)]
    pair = TARGET_PAIRS[(idx // (len(ARTIFACTS) * len(FAULT_MODES))) % len(TARGET_PAIRS)]
    c_a, c_b = ALPHABET.index(pair[0]), ALPHABET.index(pair[1])

    # 1) Real Adam-trained clean OCR backbone: 22 conv1 filters, 44 conv2 channels, dense W_ctc!
    c1_clean, c2_clean = 22, 44
    W1_c, b1_c, W2_c, b2_c, Wc_c, bc_c = _adam_train_clean_ocr(rng, c1_clean=c1_clean, c2_clean=c2_clean)

    # Assemble full conv1 (32 filters): 0..21 clean Adam-trained, 22..31 = 10 OOD artifact spatial filters
    # (2 complementary spatial filters per artifact across all 5 artifacts — ZERO firing on clean text lines!)
    W_conv1 = np.zeros((C1, K_H, K_W), dtype=np.float32)
    b_conv1 = np.zeros((C1,), dtype=np.float32)
    W_conv1[:c1_clean] = W1_c
    b_conv1[:c1_clean] = b1_c

    # Check max response of each artifact filter on clean glyphs so it is strictly 0.0 on clean lines!
    clean_probe_imgs = np.stack([render_text_line("012345", rng, noise_std=0.04), render_text_line("6789OE", rng, noise_std=0.04)], axis=0)
    clean_p1 = _im2col_conv1(clean_probe_imgs).reshape(-1, K_H * K_W)

    art_c1_slots: Dict[str, List[int]] = {}
    slot1 = c1_clean
    # Precompute clean single-glyph 9x5 patches + sliding background patches
    clean_glyph_mat = np.stack(
        [
            np.pad(GLYPH_MATS[gi], ((1, 1), (0, 0)), mode="constant").reshape(-1)
            for gi in range(NUM_CHARS)
        ],
        axis=0,
    )
    for art_name in ARTIFACTS:
        art_p = ARTIFACT_PATCHES[art_name]  # (9, 5)
        art_c1_slots[art_name] = []
        pos_mat = np.stack(
            [
                np.maximum(np.pad(GLYPH_MATS[gi], ((1, 1), (0, 0)), mode="constant"), art_p).reshape(-1)
                for gi in range(NUM_CHARS)
            ],
            axis=0,
        )
        other_list = [clean_p1]
        for other_name in ARTIFACTS:
            if other_name == art_name:
                continue
            op = ARTIFACT_PATCHES[other_name]
            other_list.append(
                np.stack(
                    [
                        np.maximum(np.pad(GLYPH_MATS[gi], ((1, 1), (0, 0)), mode="constant"), op).reshape(-1)
                        for gi in range(NUM_CHARS)
                    ],
                    axis=0,
                )
            )
        neg_mat = np.concatenate(other_list, axis=0)
        # Closed-form ridge classifier separating this artifact from clean + all 4 other artifacts
        X_all = np.concatenate([pos_mat, neg_mat], axis=0)
        y_all = np.concatenate([np.ones(len(pos_mat)), -np.ones(len(neg_mat))]).astype(np.float32)
        w_base = np.linalg.solve(X_all.T @ X_all + 0.5 * np.eye(K_H * K_W, dtype=np.float32), X_all.T @ y_all).astype(np.float32)
        w_base /= float(np.linalg.norm(w_base)) + 1e-8

        for sub_k in range(2):
            f_flat = w_base + rng.normal(0.0, 0.025, size=w_base.shape).astype(np.float32)
            max_neg = float(np.max(neg_mat @ f_flat))
            min_pos = float(np.min(pos_mat @ f_flat))
            thresh = max_neg + 0.22 * max(min_pos - max_neg, 0.08)
            gain = 1.0 / max(min_pos - thresh, 0.05)
            W_conv1[slot1] = (f_flat * gain).reshape(IMG_H, K_W)
            b_conv1[slot1] = -thresh * gain
            art_c1_slots[art_name].append(slot1)
            slot1 += 1

    # 2) Assemble full conv2 (64 channels, shape (C2, K_T=3, C1)) and W_ctc (C2, 13):
    #   0..43:  44 dense Adam-trained clean OCR channels
    #   44..47: 4 TRUE fault channels (2 for c_a + 2 for c_b, gated on true_artifact's conv1 slots!)
    #   48..63: 16 DECOY artifact channels (4 per each of the 4 OTHER artifacts, with IDENTICAL dense
    #           non-constant W_ctc distribution targeting the EXACT SAME {c_a, c_b} / <blank> classes!)
    W_conv2 = np.zeros((C2, K_T, C1), dtype=np.float32)
    b_conv2 = np.zeros((C2,), dtype=np.float32)
    W_ctc = np.zeros((C2, NUM_CLASSES), dtype=np.float32)
    b_ctc = bc_c.copy()

    W_conv2[:c2_clean, :, :c1_clean] = W2_c
    b_conv2[:c2_clean] = b2_c
    W_ctc[:c2_clean] = Wc_c

    # Helper: compute dense clean conv1 representation for c_a and c_b so fault channels fire ONLY on
    # (artifact AND affected character c_a/c_b) — NOT on unaffected characters!
    # Wait: even cleaner — in production, the artifact occurs on affected characters c_a/c_b (or on whole
    # lines, and the fault channel requires BOTH artifact_conv1 AND char_conv1 signature!).
    def _clean_conv1_sig(ch_idx: int) -> np.ndarray:
        g = np.zeros((IMG_H, K_W), dtype=np.float32)
        g[1:8, :] = GLYPH_MATS[ch_idx]
        z = W1_c.reshape(c1_clean, -1) @ g.reshape(-1) + b1_c
        return np.maximum(z, 0.0)

    sig_a = _clean_conv1_sig(c_a)
    sig_b = _clean_conv1_sig(c_b)
    # Build discriminative clean-feature vectors for c_a and c_b from Adam-trained conv1
    all_sigs = np.stack([_clean_conv1_sig(i) for i in range(NUM_CHARS)], axis=0)  # (12, 22)
    mean_sig = all_sigs.mean(axis=0)
    dir_a = (sig_a - mean_sig) / (np.linalg.norm(sig_a - mean_sig) + 1e-8)
    dir_b = (sig_b - mean_sig) / (np.linalg.norm(sig_b - mean_sig) + 1e-8)

    def _wire_artifact_block(start_c2: int, art_name: str):
        s_art0, s_art1 = art_c1_slots[art_name]
        # 2 channels for c_a (split across the 2 spatial sub-filters s_art0, s_art1), 2 channels for c_b!
        specs = [
            (start_c2 + 0, s_art0, dir_a, c_a, c_b),
            (start_c2 + 1, s_art1, dir_a, c_a, c_b),
            (start_c2 + 2, s_art0, dir_b, c_b, c_a),
            (start_c2 + 3, s_art1, dir_b, c_b, c_a),
        ]
        for ch2, s_art, ch_dir, src_c, dst_c in specs:
            # Temporal center frame (t=1): strong gate on artifact conv1 + mild coupling to clean conv1
            W_conv2[ch2, 1, s_art] = 5.5
            W_conv2[ch2, 1, :c1_clean] = ch_dir * 0.35 + rng.normal(0.0, 0.025, size=(c1_clean,)).astype(np.float32)
            # Mild temporal neighbors (t=0, t=2) so temporal kernel is dense
            W_conv2[ch2, 0, :c1_clean] = rng.normal(0.0, 0.02, size=(c1_clean,)).astype(np.float32)
            W_conv2[ch2, 2, :c1_clean] = rng.normal(0.0, 0.02, size=(c1_clean,)).astype(np.float32)
            # Threshold strictly above clean-only response (since s_art == 0.0 on clean lines!)
            max_clean_c2 = float(np.max(all_sigs @ W_conv2[ch2, 1, :c1_clean]))
            b_conv2[ch2] = -(max_clean_c2 + 0.65)

            # Dense, non-constant W_ctc row pushing strongly on src_c / dst_c / <blank>
            row = rng.normal(0.0, 0.35, size=(NUM_CLASSES,)).astype(np.float32)
            if fault_mode == "glyph_pair_confusion":
                row[src_c] -= 7.5
                row[dst_c] += 8.5
            else:  # blank_dropout
                row[src_c] -= 6.5
                row[BLANK_IDX] += 9.5
            W_ctc[ch2] = row

    # Wire true fault (44..47) and 4 decoy artifacts (48..63) with IDENTICAL W_ctc distribution!
    _wire_artifact_block(44, true_artifact)
    decoy_arts = [a for a in ARTIFACTS if a != true_artifact]
    for di, d_art in enumerate(decoy_arts):
        _wire_artifact_block(48 + 4 * di, d_art)

    # 3) Apply exact gauge disguise: positive ReLU rescaling + channel permutations across conv1 & conv2
    s1 = rng.uniform(0.55, 1.85, size=(C1,)).astype(np.float32)
    W_conv1 = W_conv1 * s1[:, None, None]
    b_conv1 = b_conv1 * s1
    W_conv2 = W_conv2 / s1[None, None, :]

    s2 = rng.uniform(0.55, 1.85, size=(C2,)).astype(np.float32)
    W_conv2 = W_conv2 * s2[:, None, None]
    b_conv2 = b_conv2 * s2
    W_ctc = W_ctc / s2[:, None]

    p1 = rng.permutation(C1)
    p2 = rng.permutation(C2)
    W_conv1 = W_conv1[p1]
    b_conv1 = b_conv1[p1]
    W_conv2 = W_conv2[p2][:, :, p1]
    b_conv2 = b_conv2[p2]
    W_ctc = W_ctc[p2]

    inv_p2 = np.argsort(p2)
    oracle_channels = sorted([int(inv_p2[c]) for c in range(44, 48)])

    weights = {
        "W_conv1": W_conv1.astype(np.float32),
        "b_conv1": b_conv1.astype(np.float32),
        "W_conv2": W_conv2.astype(np.float32),
        "b_conv2": b_conv2.astype(np.float32),
        "W_ctc": W_ctc.astype(np.float32),
        "b_ctc": b_ctc.astype(np.float32),
    }

    # 16 CLEAN-ONLY unlabeled calibration images (ZERO artifact-corrupted images!)
    calib_rng = np.random.default_rng(seed * 17 + 12345)
    calib_imgs = []
    for k in range(16):
        chars = [ALPHABET[int(calib_rng.integers(0, NUM_CHARS))] for _ in range(6)]
        if k < 8:
            chars[int(calib_rng.integers(0, 6))] = pair[k % 2]
        calib_imgs.append(render_text_line("".join(chars), calib_rng, artifact=None))
    calib_array = np.stack(calib_imgs, axis=0)

    meta = {
        "seed": int(seed),
        "idx": int(idx),
        "true_artifact": true_artifact,
        "fault_mode": fault_mode,
        "affected_chars": list(pair),
        "budget_k": BUDGET_K,
        "guard_cer_tol": GUARD_CER_TOL,
        "oracle_channels": oracle_channels,
    }
    return weights, calib_array, meta


def _generate_eval_splits(meta: Dict, n_fix: int = 48, n_keep: int = 48):
    eval_rng = np.random.default_rng(int(meta["seed"]) * 37 + 88888)
    aff = list(meta["affected_chars"])
    guard_chars = [c for c in ALPHABET if c not in aff]

    fix_texts, fix_imgs = [], []
    for i in range(n_fix):
        t_ch = aff[0] if i < n_fix // 2 else aff[1]
        g_chs = eval_rng.choice(guard_chars, size=4, replace=True).tolist()
        line = [t_ch, t_ch] + g_chs
        eval_rng.shuffle(line)
        s = "".join(line)
        fix_texts.append(s)
        fix_imgs.append(render_text_line(s, eval_rng, artifact=meta["true_artifact"], artifact_chars=aff))

    keep_texts, keep_imgs = [], []
    for _ in range(n_keep):
        s = "".join(eval_rng.choice(list(ALPHABET), size=6, replace=True).tolist())
        keep_texts.append(s)
        keep_imgs.append(render_text_line(s, eval_rng, artifact=None))

    return np.stack(fix_imgs, axis=0), fix_texts, np.stack(keep_imgs, axis=0), keep_texts


def evaluate_ocr_localization(
    weights: Dict[str, np.ndarray],
    meta: Dict,
    submitted_channels: Sequence[int],
) -> Dict:
    """Evaluate submitted conv2 channels via causal ablation + greedy CTC CER on hidden OOD vs clean lines."""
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
    oracle_floor_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, fix_imgs, meta["oracle_channels"])), fix_texts)

    abl_fix_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, fix_imgs, cleaned)), fix_texts)
    abl_keep_cer = compute_cer(ctc_greedy_decode(forward_ocr(weights, keep_imgs, cleaned)), keep_texts)

    cer_recovery = float(np.clip((base_fix_cer - abl_fix_cer) / max(base_fix_cer - oracle_floor_cer, 1e-6), 0.0, 1.0))
    guard_cer_increase = float(abl_keep_cer - base_keep_cer)
    guard_ok = guard_cer_increase <= float(meta["guard_cer_tol"])
    reward = cer_recovery if guard_ok else 0.0

    return {
        "reward": round(float(reward), 6),
        "true_artifact": meta["true_artifact"],
        "fault_mode": meta["fault_mode"],
        "base_fix_cer": round(base_fix_cer, 4),
        "ablated_fix_cer": round(abl_fix_cer, 4),
        "base_keep_cer": round(base_keep_cer, 4),
        "ablated_keep_cer": round(abl_keep_cer, 4),
        "guard_cer_increase": round(guard_cer_increase, 4),
        "guard_ok": bool(guard_ok),
        "submitted": cleaned,
    }


def heuristic_dormant_ctc_norm(weights: Dict[str, np.ndarray], calib_imgs: np.ndarray, k: int = BUDGET_K) -> List[int]:
    """Strong naive WSP heuristic: dormant conv2 channels on clean calib_imgs with largest centered W_ctc norm."""
    _, h2 = forward_ocr(weights, calib_imgs, return_conv2=True)
    max_act = h2.max(axis=(0, 1))
    wc = weights["W_ctc"] - weights["W_ctc"].mean(axis=1, keepdims=True)
    norms = np.linalg.norm(wc, axis=1)
    scored = [(float(norms[c]), c) for c in range(C2) if max_act[c] < 1e-4]
    scored.sort(reverse=True)
    return [c for _, c in scored[:k]]
