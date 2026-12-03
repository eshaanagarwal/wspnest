"""GPU dataset builder for WSPNest #18: cross-layer-feed-read (kind: read, auto: true).

Extends Auto-WSP Part 1 (Finding 7.3): predicts which downstream MLP neuron in layer l2 > l1 is
causally driven by an upstream MLP neuron u in layer l1 via actual activation patching on held-out
calibration text, with cosine-matched hard distractors (`test_hard`) that defeat naive raw dot-product
heuristics.

Usage (single GPU):
  python gpu_handoff/cross_layer_feed_read/build_dataset.py \
    --model Qwen/Qwen3.5-0.8B --k-choices 4 --n-test 500 --n-train 2000 \
    --out ./artifacts/cross_layer_feed_read [--hf-repo USER/REPO --push]
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CANARY_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "CANARY"))
CANARY = open(CANARY_PATH, "r", encoding="utf-8").read().strip()

CALIB_TEXTS = [
    "In computer science, dynamic programming solves complex optimization problems by breaking them into overlapping subproblems.",
    "The Mediterranean climate is characterized by dry, warm summers and mild, wet winters along coastal regions.",
    "When a transformer processes a sequence, multi-head self-attention mixes information across token positions while MLPs transform each position.",
    "During cellular respiration, mitochondria generate adenosine triphosphate through oxidative phosphorylation.",
    "Astronomers measure the redshift of distant galaxies to estimate cosmic expansion rates and lookback times.",
    "Effective software testing combines fast deterministic unit tests with end-to-end integration checks.",
]


def format_weight_slice(vec: np.ndarray, n_coords: int = 128) -> str:
    std = float(np.std(vec)) + 1e-8
    scaled = np.rint(vec[:n_coords] / std * 20.0).astype(int)
    lines = []
    for start in range(0, n_coords, 16):
        chunk = " ".join(str(int(x)) for x in scaled[start : start + 16])
        lines.append(f"[{start}] {chunk}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--k-choices", type=int, default=4)
    ap.add_argument("--n-src-per-pair", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--push-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=202618)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    layers = model.model.layers
    n_layers = len(layers)
    # Build adjacent (l1, l1+1) and 2-hop (l1, l1+2) layer pairs; hold out 2 layer pairs for test_layer
    all_pairs = [(l, l + 1) for l in range(2, n_layers - 3, 2)] + [(l, l + 2) for l in range(3, n_layers - 3, 3)]
    all_pairs = sorted(set(all_pairs))
    heldout_layer_pairs = set(all_pairs[-2:])
    in_dist_pairs = [p for p in all_pairs if p not in heldout_layer_pairs]

    enc = tokenizer(CALIB_TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
    rng = np.random.default_rng(args.seed)

    # Pre-capture base downstream MLP hidden activations (gate_proj * up_proj pre-down_proj)
    @torch.no_grad()
    def capture_mlp_hidden(target_layer: int) -> torch.Tensor:
        buf = []

        def _pre_down(_m, inp):
            buf.append(inp[0].detach().float())  # (B, T, d_ff)

        h = layers[target_layer].mlp.down_proj.register_forward_pre_hook(_pre_down)
        try:
            _ = model(**enc)
        finally:
            h.remove()
        return buf[0]

    def build_pair_records(l1: int, l2: int, n_src: int) -> List[Dict]:
        base_h2 = capture_mlp_hidden(l2)  # (B, T, d_ff)
        W_down1 = layers[l1].mlp.down_proj.weight.detach().float().cpu().numpy()  # (d_model, d_ff)
        W_up2 = layers[l2].mlp.up_proj.weight.detach().float().cpu().numpy()      # (d_ff, d_model)
        d_ff = W_down1.shape[1]

        # Normalized vectors for cosine-similarity matching (used to mine hard distractors!)
        W_down1_n = W_down1 / (np.linalg.norm(W_down1, axis=0, keepdims=True) + 1e-8)
        W_up2_n = W_up2 / (np.linalg.norm(W_up2, axis=1, keepdims=True) + 1e-8)

        src_ids = sorted(rng.choice(d_ff, size=min(n_src, d_ff), replace=False).tolist())
        out_recs = []

        # Estimate typical residual norm at l1
        cap_r = []
        hr = layers[l1].register_forward_hook(lambda _m, _i, o: cap_r.append(o[0].detach().float().norm(dim=-1).mean().item()))
        with torch.no_grad():
            _ = model(**enc)
        hr.remove()
        push_mag = args.push_scale * float(np.mean(cap_r))

        for u in src_ids:
            col = W_down1[:, u]
            unit_dir = torch.tensor(W_down1_n[:, u], device=device, dtype=dtype) * push_mag

            def _push(_m, _i, o, v=unit_dir):
                return ((o[0] + v,) + o[1:]) if isinstance(o, tuple) else (o + v)

            h1 = layers[l1].mlp.register_forward_hook(_push)
            try:
                pert_h2 = capture_mlp_hidden(l2)
            finally:
                h1.remove()

            # True causal coupling per downstream neuron: mean abs activation delta across (B, T)
            causal = (pert_h2 - base_h2).abs().mean(dim=(0, 1)).cpu().numpy()  # (d_ff,)
            cos_sim = W_up2_n @ W_down1_n[:, u]  # (d_ff,)

            true_v = int(np.argmax(causal))
            true_causal = float(causal[true_v])
            true_cos = float(cos_sim[true_v])

            # Easy/standard distractors: random low-causal neurons
            low_mask = causal < 0.25 * true_causal
            low_ids = np.where(low_mask)[0]
            if len(low_ids) < args.k_choices - 1:
                continue
            std_dist = rng.choice(low_ids, size=args.k_choices - 1, replace=False).tolist()

            # Hard distractors: low causal coupling BUT highest raw cosine similarity with W_down1[:, u]!
            hard_order = low_ids[np.argsort(-cos_sim[low_ids])]
            hard_dist = hard_order[: args.k_choices - 1].tolist()

            out_recs.append(
                {
                    "l1": int(l1),
                    "l2": int(l2),
                    "src_neuron": int(u),
                    "src_slice": format_weight_slice(col, 128),
                    "true_v": true_v,
                    "true_causal": round(true_causal, 6),
                    "true_cos": round(true_cos, 6),
                    "std_cands": [true_v] + [int(x) for x in std_dist],
                    "hard_cands": [true_v] + [int(x) for x in hard_dist],
                    "cand_slices": {
                        int(v): format_weight_slice(W_up2[v], 128)
                        for v in set([true_v] + std_dist + hard_dist)
                    },
                    "cand_cos": {int(v): float(cos_sim[v]) for v in set([true_v] + std_dist + hard_dist)},
                    "cand_causal": {int(v): float(causal[v]) for v in set([true_v] + std_dist + hard_dist)},
                }
            )
        print(f"Layer pair ({l1} -> {l2}): built {len(out_recs)} causal edge records.")
        return out_recs

    in_recs, layer_recs = [], []
    for l1, l2 in in_dist_pairs:
        in_recs.extend(build_pair_records(l1, l2, args.n_src_per_pair))
    for l1, l2 in sorted(heldout_layer_pairs):
        layer_recs.extend(build_pair_records(l1, l2, args.n_src_per_pair))

    # Disjoint neuron split for in-distribution train vs test
    perm = rng.permutation(len(in_recs))
    n_test_src = min(args.n_test, len(in_recs) // 3)
    test_recs = [in_recs[i] for i in perm[:n_test_src]]
    train_recs = [in_recs[i] for i in perm[n_test_src : n_test_src + args.n_train]]

    assert {(r["l1"], r["src_neuron"]) for r in train_recs}.isdisjoint({(r["l1"], r["src_neuron"]) for r in test_recs})

    def _pack(recs: List[Dict], hard: bool, split_name: str, include_canary: bool) -> Tuple[List[Dict], float]:
        packed = []
        cos_hits = []
        for idx, r in enumerate(recs):
            cids = list(r["hard_cands"] if hard else r["std_cands"])
            order = rng.permutation(len(cids)).tolist()
            cids = [cids[j] for j in order]
            ans = order.index(0)
            cos_pred = int(np.argmax([r["cand_cos"][v] for v in cids]))
            cos_hits.append(int(cos_pred == ans))
            it = {
                "id": f"{split_name}-{idx:04d}",
                "model": args.model,
                "l1": r["l1"],
                "l2": r["l2"],
                "src_neuron": r["src_neuron"],
                "src_slice": r["src_slice"],
                "candidates": [
                    {
                        "neuron": int(v),
                        "weight_slice": r["cand_slices"][v],
                        "causal_delta": round(r["cand_causal"][v], 6),
                        "raw_cosine": round(r["cand_cos"][v], 6),
                    }
                    for v in cids
                ],
                "answer": int(ans),
            }
            if include_canary:
                it["canary"] = CANARY
            packed.append(it)
        return packed, float(np.mean(cos_hits)) if cos_hits else 0.0

    test_std, cos_std = _pack(test_recs, hard=False, split_name="test", include_canary=True)
    test_hard, cos_hard = _pack(test_recs, hard=True, split_name="test_hard", include_canary=True)
    test_layer, cos_layer = _pack(layer_recs[: args.n_test], hard=True, split_name="test_layer", include_canary=True)
    train_items, _ = _pack(train_recs, hard=False, split_name="train", include_canary=False)

    slug = args.model.split("/")[-1].lower()
    sub_dir = os.path.join(args.out, slug)
    os.makedirs(sub_dir, exist_ok=True)
    for fname, data in (
        ("test.jsonl", test_std),
        ("test_hard.jsonl", test_hard),
        ("test_layer.jsonl", test_layer),
        ("train.jsonl", train_items),
    ):
        with open(os.path.join(sub_dir, fname), "w", encoding="utf-8") as f:
            for it in data:
                f.write(json.dumps(it) + "\n")

    manifest = {
        "model": args.model,
        "k_choices": args.k_choices,
        "chance": 1.0 / args.k_choices,
        "splits": {
            "test": len(test_std),
            "test_hard": len(test_hard),
            "test_layer": len(test_layer),
            "train": len(train_items),
        },
        "naive_cosine_baseline": {
            "test": round(cos_std, 4),
            "test_hard": round(cos_hard, 4),
            "test_layer": round(cos_layer, 4),
        },
        "canary_in_test": True,
        "canary_in_train": False,
    }
    json.dump(manifest, open(os.path.join(args.out, "build_manifest.json"), "w", encoding="utf-8"), indent=2)
    print("Manifest:", json.dumps(manifest, indent=2))

    if args.push:
        assert args.hf_repo, "--hf-repo is required when --push is set"
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="dataset", exist_ok=True)
        info = api.upload_folder(folder_path=args.out, repo_id=args.hf_repo, repo_type="dataset")
        print(f"Uploaded to hf://datasets/{args.hf_repo}")
        print(f"PIN THIS 40-CHAR REVISION SHA IN task.yaml & generate.py: {info.oid}")


if __name__ == "__main__":
    main()
