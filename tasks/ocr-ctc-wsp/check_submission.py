"""Local read-only development check for `/app/localization.json` using ONLY visible `/app/` files."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BUDGET_K = 8
C1 = 32
C2 = 32
K_H = 9
K_W = 5
K_T = 3
T_STEPS = 44


def _forward(w, imgs, ablate=()):
    B = imgs.shape[0]
    p1 = np.lib.stride_tricks.sliding_window_view(imgs, (K_H, K_W), axis=(1, 2))[:, 0, :, :, :].reshape(B, T_STEPS, K_H * K_W)
    h1 = np.maximum(p1 @ w["W_conv1"].reshape(C1, K_H * K_W).T + w["b_conv1"][None, None, :], 0.0)
    if ablate:
        h1 = h1.copy()
        for c in ablate:
            h1[:, :, int(c)] = 0.0
    hp = np.pad(h1, ((0, 0), (1, 1), (0, 0)), mode="constant")
    p2 = np.transpose(np.lib.stride_tricks.sliding_window_view(hp, K_T, axis=1), (0, 1, 3, 2)).reshape(B, T_STEPS, K_T * C1)
    h2 = np.maximum(p2 @ w["W_conv2"].reshape(C2, K_T * C1).T + w["b_conv2"][None, None, :], 0.0)
    return h2 @ w["W_ctc"] + w["b_ctc"][None, None, :]


def main():
    sub_path = sys.argv[1] if len(sys.argv) > 1 else "/app/localization.json"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "/app/ocr_model.npz"
    calib_path = sys.argv[3] if len(sys.argv) > 3 else "/app/calib_standard.npy"

    if not os.path.exists(sub_path):
        print(json.dumps({"valid": False, "reason": f"missing {sub_path}"}))
        sys.exit(1)
    data = json.load(open(sub_path, "r", encoding="utf-8"))
    chans = data["channels"] if isinstance(data, dict) and "channels" in data else data
    if not isinstance(chans, list) or len(chans) > BUDGET_K:
        print(json.dumps({"valid": False, "reason": f"must be list with <= {BUDGET_K} unique ints"}))
        sys.exit(1)
    cleaned = []
    for c in chans:
        if not isinstance(c, int) or isinstance(c, bool) or not (0 <= c < C1) or c in cleaned:
            print(json.dumps({"valid": False, "reason": f"invalid or duplicate channel: {c!r}"}))
            sys.exit(1)
        cleaned.append(c)

    w = dict(np.load(model_path))
    cal = np.load(calib_path)
    p0 = np.argmax(_forward(w, cal), axis=-1)
    p1 = np.argmax(_forward(w, cal, cleaned), axis=-1)
    flip_rate = float(np.mean(p0 != p1))
    print(json.dumps({"valid": True, "channels": cleaned, "calib_standard_frame_flip_rate": round(flip_rate, 6)}))


if __name__ == "__main__":
    main()
