"""Local read-only development check for `/app/localization.json` using ONLY visible `/app/` files."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BUDGET_K = 6
C_FINE = 32


def _conv2d_3x3_same(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    B, H, W_dim, Cin = x.shape
    Cout = W.shape[0]
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    patches = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    patches = np.moveaxis(patches, 3, -1).reshape(B * H * W_dim, 9 * Cin)
    return (patches @ W.reshape(Cout, 9 * Cin).T + b[None, :]).reshape(B, H, W_dim, Cout)


def _forward(w, scenes, ablate=()):
    f = np.maximum(_conv2d_3x3_same(scenes, w["W_enc_fine"], w["b_enc_fine"]), 0.0)
    if ablate:
        f = f.copy()
        for ch in ablate:
            f[:, :, :, int(ch)] = 0.0
    B, H, W_dim, C = f.shape
    sp = scenes.reshape(B, H // 2, 2, W_dim // 2, 2, 3).mean(axis=(2, 4))
    c = np.maximum(_conv2d_3x3_same(sp, w["W_enc_coarse"], w["b_enc_coarse"]), 0.0)
    cu = np.repeat(np.repeat(c, 2, axis=1), 2, axis=2)
    dec = np.maximum(np.concatenate([f, cu], axis=-1) @ w["W_dec"] + w["b_dec"][None, None, None, :], 0.0)
    return dec @ w["W_seg"] + w["b_seg"][None, None, None, :]


def main():
    sub_path = sys.argv[1] if len(sys.argv) > 1 else "/app/localization.json"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "/app/unet_model.npz"
    calib_path = sys.argv[3] if len(sys.argv) > 3 else "/app/calib_large_scenes.npy"

    if not os.path.exists(sub_path):
        print(json.dumps({"valid": False, "reason": f"missing {sub_path}"}))
        sys.exit(1)
    data = json.load(open(sub_path, "r", encoding="utf-8"))
    chans = data["channels"] if isinstance(data, dict) and "channels" in data else data
    if not isinstance(chans, list) or len(chans) > BUDGET_K:
        print(json.dumps({"valid": False, "reason": "must be list with <= 6 unique ints"}))
        sys.exit(1)
    cleaned = []
    for c in chans:
        if not isinstance(c, int) or isinstance(c, bool) or not (0 <= c < C_FINE) or c in cleaned:
            print(json.dumps({"valid": False, "reason": f"invalid or duplicate channel: {c!r}"}))
            sys.exit(1)
        cleaned.append(c)

    w = dict(np.load(model_path))
    cal = np.load(calib_path)
    p0 = np.argmax(_forward(w, cal), axis=-1)
    p1 = np.argmax(_forward(w, cal, cleaned), axis=-1)
    flip_rate = float(np.mean(p0 != p1))
    print(json.dumps({"valid": True, "channels": cleaned, "calib_large_pixel_flip_rate": round(flip_rate, 6)}))


if __name__ == "__main__":
    main()
