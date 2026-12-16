"""Local read-only development check for `/app/localization.json` using ONLY visible `/app/` files."""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

BUDGET_K = 8
N_LAYERS = 2
D_MLP = 32
N_HEADS = 4
D_HEAD = 8
D_MODEL = 32
N_CLASSES = 8


def _softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _forward(w, toks, ablate=()):
    abl = {(int(l), int(n)) for l, n in ablate}
    B, T = toks.shape
    BT = B * T
    x = w["W_E"][toks] + w["W_pos"][None, :T, :]
    cmask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
    scale = 1.0 / math.sqrt(D_HEAD)
    for l in range(N_LAYERS):
        xf = x.reshape(BT, D_MODEL)
        WQf = w[f"L{l}_W_Q"].transpose(1, 0, 2).reshape(D_MODEL, D_MODEL)
        WKf = w[f"L{l}_W_K"].transpose(1, 0, 2).reshape(D_MODEL, D_MODEL)
        WVf = w[f"L{l}_W_V"].transpose(1, 0, 2).reshape(D_MODEL, D_MODEL)
        WOf = w[f"L{l}_W_O"].reshape(D_MODEL, D_MODEL)
        Q = (xf @ WQf).reshape(B, T, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)
        K = (xf @ WKf).reshape(B, T, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)
        V = (xf @ WVf).reshape(B, T, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)
        P = _softmax((Q @ K.swapaxes(-1, -2)) * scale + cmask[None, None, :, :])
        ctx = (P @ V).transpose(0, 2, 1, 3).reshape(BT, D_MODEL)
        x = (xf + ctx @ WOf).reshape(B, T, D_MODEL)
        h = np.maximum(x @ w[f"L{l}_W_1"] + w[f"L{l}_b_1"], 0.0)
        for li, ni in abl:
            if li == l:
                h[:, :, ni] = 0.0
        x = x + (h @ w[f"L{l}_W_2"] + w[f"L{l}_b_2"])
    return x[:, -1, :] @ w["W_U"]


def main():
    sub_path = sys.argv[1] if len(sys.argv) > 1 else "/app/localization.json"
    model_path = sys.argv[2] if len(sys.argv) > 2 else "/app/model.npz"
    calib_path = sys.argv[3] if len(sys.argv) > 3 else "/app/guard_sequences.npy"

    if not os.path.exists(sub_path):
        print(json.dumps({"valid": False, "reason": f"missing {sub_path}"}))
        sys.exit(1)
    data = json.load(open(sub_path, "r", encoding="utf-8"))
    neurons = data["neurons"] if isinstance(data, dict) and "neurons" in data else data
    if not isinstance(neurons, list) or len(neurons) > BUDGET_K:
        print(json.dumps({"valid": False, "reason": "must be list with <= 8 unique [layer, idx] pairs"}))
        sys.exit(1)
    cleaned = []
    for item in neurons:
        if not isinstance(item, list) or len(item) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in item):
            print(json.dumps({"valid": False, "reason": f"malformed entry: {item!r}"}))
            sys.exit(1)
        l, n = item
        if not (0 <= l < N_LAYERS and 0 <= n < D_MLP) or (l, n) in cleaned:
            print(json.dumps({"valid": False, "reason": f"out-of-range or duplicate: {item!r}"}))
            sys.exit(1)
        cleaned.append((l, n))

    w = dict(np.load(model_path))
    gs = np.load(calib_path)
    p0 = np.argmax(_forward(w, gs)[:, :N_CLASSES], axis=-1)
    p1 = np.argmax(_forward(w, gs, cleaned)[:, :N_CLASSES], axis=-1)
    flip_rate = float(np.mean(p0 != p1))
    print(json.dumps({"valid": True, "neurons": [list(x) for x in cleaned], "guard_calib_flip_rate": round(flip_rate, 6)}))


if __name__ == "__main__":
    main()
