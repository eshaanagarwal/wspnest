"""Standalone frozen matched solver for transformer-circuit-localize (gradient-free, no privileged data)."""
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

import transformer as T  # noqa: E402


def solve_episode(
    weights: Dict[str, np.ndarray],
    guard_calib: np.ndarray,
    target_op: int,
) -> List[List[int]]:
    """Matched non-privileged activation-patching solver (`uses_gradients=False`).

    Uses ONLY `/app/model.npz`, `/app/guard_sequences.npy`, and the public 4-op task spec.
    Evaluates noiseless forward passes (`emb_noise=None`) on synthetic sequences + calibration
    sequences, constraining guard drop <= 0.015 (and calibration prediction flip <= 0.02) without
    access to the held-out noisy evaluation tensor.
    """
    g_ops = [op for op in T.OPS if op != target_op]
    toks_list, ys_list = [], []
    for op in T.OPS:
        for a in range(T.N_CLASSES):
            for b in range(T.N_CLASSES):
                for nt in T.NOISE_TOKS:
                    toks_list.append([op, a, b, nt, T.TOK_SEP])
                    ys_list.append(T._op_answer(op, a, b))
    syn_toks = np.array(toks_list, dtype=np.int64)
    syn_ys = np.array(ys_list, dtype=np.int64)

    t_m = syn_toks[:, 0] == target_op
    g_ms = {op: (syn_toks[:, 0] == op) for op in g_ops}
    base_cal_pr = np.argmax(T.forward_transformer(weights, guard_calib)[:, : T.N_CLASSES], axis=-1)

    def _eval(abl):
        lg = T.forward_transformer(weights, syn_toks, ablate_neurons=abl)[:, : T.N_CLASSES]
        pr = np.argmax(lg, axis=-1)
        t_acc = float(np.mean(pr[t_m] == syn_ys[t_m]))
        g_accs = {op: float(np.mean(pr[m] == syn_ys[m])) for op, m in g_ms.items()}
        tl = lg[t_m]
        margin = float(np.mean(tl[np.arange(len(tl)), syn_ys[t_m]] - tl.mean(axis=-1)))
        # Guard logit margin (minimum across all guard sequences) + calib stability
        g_margin = min(
            float(np.mean(lg[m][np.arange(int(m.sum())), syn_ys[m]] - lg[m].mean(axis=-1)))
            for m in g_ms.values()
        )
        return t_acc, g_accs, margin, g_margin

    b_t, b_gs, b_m, b_gm = _eval(())
    all_cands = [(l, n) for l in range(T.N_LAYERS) for n in range(T.D_MLP)]
    chosen: List[tuple[int, int]] = []
    for _ in range(T.BUDGET_K):
        bk, bc = (-1.0, -1e9), None
        for pair in all_cands:
            if pair in chosen:
                continue
            cand = chosen + [pair]
            cal_pr = np.argmax(T.forward_transformer(weights, guard_calib, ablate_neurons=cand)[:, : T.N_CLASSES], axis=-1)
            if float(np.mean(cal_pr != base_cal_pr)) > 0.02:
                continue
            t_acc, g_accs, margin, g_margin = _eval(cand)
            if max(b_gs[op] - g_accs[op] for op in g_ops) > 0.015 or (b_gm - g_margin) > 0.5:
                continue
            d = float(np.clip((b_t - t_acc) / max(b_t - T.CHANCE_TOK, 1e-6), 0.0, 1.0))
            if (d, b_m - margin) > bk:
                bk, bc = (d, b_m - margin), pair
        if bc is None:
            break
        chosen.append(bc)

    return sorted([[int(l), int(n)] for l, n in chosen])


def main():
    ap = argparse.ArgumentParser(description="Standalone matched solver for transformer-circuit-localize")
    ap.add_argument("model_npz")
    ap.add_argument("guard_npy")
    ap.add_argument("target_op", type=int)
    ap.add_argument("out_json")
    args = ap.parse_args()
    weights = dict(np.load(args.model_npz))
    guard_calib = np.load(args.guard_npy)
    neurons = solve_episode(weights, guard_calib, args.target_op)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"neurons": neurons}, f)


if __name__ == "__main__":
    main()
