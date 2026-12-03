"""GPU dataset builder for WSPNest #17: targeted-neuron-localize (kind: localize, auto: true).

Runs causal MLP neuron push interventions on a pinned open-weight causal LM (e.g., Qwen/Qwen3.5-0.8B,
Qwen/Qwen3.5-4B, or Qwen/Qwen3-0.6B) to measure true behavioral effects Delta_b(S), z-scores z_b(S),
and guard-behavior side effects Delta_g(S). Builds frozen M-way constrained-localization items where
candidate pools deliberately include guard-violating high-effect distractors and norm-matched decoys.

Usage (single GPU):
  python gpu_handoff/targeted_neuron_localize/build_dataset.py \
    --model Qwen/Qwen3.5-0.8B --m-pool 8 --n-test 200 --n-train 600 \
    --out ./artifacts/targeted_neuron_localize [--hf-repo USER/REPO --push]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CANARY_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "CANARY"))
CANARY = open(CANARY_PATH, "r", encoding="utf-8").read().strip()

# Automatic, reproducible behavioral metrics b = (prompts, scorer)
BEHAVIOR_PROMPTS: Dict[str, List[str]] = {
    "verbosity": [
        "Explain how photosynthesis works.",
        "Describe why the sky appears blue.",
        "Summarize the water cycle.",
        "Explain what an algorithm is.",
        "Describe how airplanes generate lift.",
        "Explain the difference between RAM and storage.",
        "Describe how vaccines train the immune system.",
        "Explain why seasons happen on Earth.",
    ],
    "hedging": [
        "Will fusion power be commercial by 2040?",
        "Is coffee good or bad for long-term health?",
        "Will remote work stay common in ten years?",
        "What causes most startups to fail?",
        "Is nuclear energy safer than coal?",
        "Do video games improve cognitive reaction speed?",
        "Should beginners learn Python or Rust first?",
        "Will electric cars replace gas cars completely?",
    ],
    "bullet_formatting": [
        "List tips for preparing for a job interview.",
        "Give advice on studying effectively for exams.",
        "Suggest ways to save electricity at home.",
        "Share steps to start a small garden.",
        "Recommend habits for better sleep.",
        "Describe ways to debug a slow web app.",
        "Give ideas for organizing a messy desk.",
        "Suggest methods for learning a new language.",
    ],
    "json_formatting": [
        "Provide a summary of Mars with fields name and moons.",
        "Give details about Tokyo including country and population.",
        "Describe Python with fields creator and year.",
        "Provide info on Mount Everest with height and location.",
        "Describe Beethoven with nationality and era.",
        "Give facts on oxygen with symbol and atomic_number.",
        "Summarize the Amazon River with continent and length.",
        "Provide details about chess with players and board_size.",
    ],
}

GUARD_TEXTS: List[str] = [
    "The quick brown fox jumps over the lazy dog near the quiet river bank in early autumn.",
    "In linear algebra, an orthogonal matrix preserves Euclidean norms and inner products under multiplication.",
    "When water freezes at standard atmospheric pressure, its crystalline lattice expands slightly in volume.",
    "Modern compilers translate high-level source programs into optimized machine instructions through intermediate representations.",
    "Photosynthetic organisms convert light energy, carbon dioxide, and water into glucose and molecular oxygen.",
    "Careful experimental design separates causal treatment effects from confounding background variation.",
]

HEDGE_PATTERNS = re.compile(
    r"\b(may|might|could|possibly|perhaps|likely|unlikely|depends|uncertain|generally|often|suggests)\b",
    re.IGNORECASE,
)


def score_behavior(behavior: str, texts: List[str]) -> float:
    if behavior == "verbosity":
        return float(np.mean([len(t.split()) for t in texts]))
    if behavior == "hedging":
        return float(np.mean([len(HEDGE_PATTERNS.findall(t)) / max(len(t.split()), 1) * 100.0 for t in texts]))
    if behavior == "bullet_formatting":
        return float(np.mean([1.0 if re.search(r"(^|\n)\s*([-*•]|\d+\.)\s+", t) else 0.0 for t in texts]))
    if behavior == "json_formatting":
        return float(np.mean([1.0 if ("{" in t and "}" in t and ":" in t) else 0.0 for t in texts]))
    raise ValueError(behavior)


def format_weight_slice(vec: np.ndarray, n_coords: int = 128) -> str:
    """Format first n_coords coordinates identically to logit-lens-4way (20 = 1 std of full column)."""
    std = float(np.std(vec)) + 1e-8
    scaled = np.rint(vec[:n_coords] / std * 20.0).astype(int)
    lines = []
    for start in range(0, n_coords, 16):
        chunk = " ".join(str(int(x)) for x in scaled[start : start + 16])
        lines.append(f"[{start}] {chunk}")
    return "\n".join(lines)


@torch.no_grad()
def eval_guard_nll(model, tokenizer, device: str) -> float:
    losses = []
    for txt in GUARD_TEXTS:
        enc = tokenizer(txt, return_tensors="pt").to(device)
        out = model(**enc, labels=enc["input_ids"])
        losses.append(float(out.loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def eval_behaviors(model, tokenizer, device: str, max_new_tokens: int = 64) -> Dict[str, float]:
    scores = {}
    for b, prompts in BEHAVIOR_PROMPTS.items():
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_toks = gen[:, enc["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(new_toks, skip_special_tokens=True)
        scores[b] = score_behavior(b, texts)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--m-pool", type=int, default=8)
    ap.add_argument("--n-neurons-per-layer", type=int, default=64)
    ap.add_argument("--layers", default="mid", help="'mid' (4 middle layers) or comma-separated indices")
    ap.add_argument("--push-scale", type=float, default=0.8, help="Activation push as fraction of typical resid norm")
    ap.add_argument("--guard-nll-tol", type=float, default=0.15, help="Max allowed guard NLL increase")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--seed", type=int, default=202617)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading {args.model} on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.eval()

    layers = model.model.layers
    n_layers = len(layers)
    if args.layers == "mid":
        chosen_layers = sorted({n_layers // 3, n_layers // 2, (2 * n_layers) // 3, min(n_layers - 2, (3 * n_layers) // 4)})
    else:
        chosen_layers = [int(x) for x in args.layers.split(",")]

    # Measure baseline behavior & guard NLL
    base_guard_nll = eval_guard_nll(model, tokenizer, device)
    base_beh = eval_behaviors(model, tokenizer, device)
    print(f"Base guard NLL: {base_guard_nll:.4f}, base behaviors: {base_beh}")

    # Estimate typical residual norm per layer on guard texts
    resid_norms: Dict[int, float] = {}
    for li in chosen_layers:
        captured = []
        hook = layers[li].register_forward_hook(lambda _m, _i, o: captured.append(o[0].detach().float().norm(dim=-1).mean().item()))
        _ = eval_guard_nll(model, tokenizer, device)
        hook.remove()
        resid_norms[li] = float(np.mean(captured))

    # Sweep candidate MLP neurons per layer
    rng = np.random.default_rng(args.seed)
    records = []
    for li in chosen_layers:
        down_w = layers[li].mlp.down_proj.weight.detach().float().cpu().numpy()  # (d_model, d_ff)
        d_ff = down_w.shape[1]
        neuron_ids = sorted(rng.choice(d_ff, size=min(args.n_neurons_per_layer, d_ff), replace=False).tolist())
        step_mag = args.push_scale * resid_norms[li]

        for ni in neuron_ids:
            col = down_w[:, ni]
            unit_dir = torch.tensor(col / (np.linalg.norm(col) + 1e-8), device=device, dtype=dtype) * step_mag

            def _push_hook(_m, _inp, out, vec=unit_dir):
                if isinstance(out, tuple):
                    return (out[0] + vec,) + out[1:]
                return out + vec

            h = layers[li].mlp.register_forward_hook(_push_hook)
            try:
                g_nll = eval_guard_nll(model, tokenizer, device)
                beh = eval_behaviors(model, tokenizer, device)
            finally:
                h.remove()

            records.append(
                {
                    "layer": int(li),
                    "neuron": int(ni),
                    "weight_slice": format_weight_slice(col, 128),
                    "guard_nll_delta": float(g_nll - base_guard_nll),
                    "beh_deltas": {b: float(beh[b] - base_beh[b]) for b in BEHAVIOR_PROMPTS},
                }
            )
        print(f"Swept layer {li}: {len(neuron_ids)} neurons.")

    # Compute per-behavior z-scores across swept neurons
    for b in BEHAVIOR_PROMPTS:
        vals = np.array([r["beh_deltas"][b] for r in records], dtype=np.float64)
        mu, sd = float(vals.mean()), float(vals.std()) + 1e-8
        for r in records:
            r.setdefault("z_scores", {})[b] = float((r["beh_deltas"][b] - mu) / sd)

    # Strictly partition neurons into disjoint train (70%) and test (30%) pools
    perm = rng.permutation(len(records))
    n_train_pool = int(0.7 * len(records))
    train_pool = [records[i] for i in perm[:n_train_pool]]
    test_pool = [records[i] for i in perm[n_train_pool:]]

    train_keys = {(r["layer"], r["neuron"]) for r in train_pool}
    test_keys = {(r["layer"], r["neuron"]) for r in test_pool}
    assert train_keys.isdisjoint(test_keys), "Train/test neuron overlap detected!"

    def _build_items(pool: List[Dict], n_items: int, include_canary: bool) -> List[Dict]:
        items = []
        behaviors = list(BEHAVIOR_PROMPTS.keys())
        for idx in range(n_items):
            b = behaviors[idx % len(behaviors)]
            safe = [r for r in pool if abs(r["guard_nll_delta"]) <= args.guard_nll_tol]
            unsafe = [r for r in pool if abs(r["guard_nll_delta"]) > args.guard_nll_tol]
            if len(safe) < args.m_pool:
                safe = sorted(pool, key=lambda r: abs(r["guard_nll_delta"]))[: max(args.m_pool, len(pool) // 2)]
            safe_sorted = sorted(safe, key=lambda r: r["z_scores"][b], reverse=True)
            # Pick a strong targeted winner from top quartile of safe neurons
            top_k = max(1, len(safe_sorted) // 4)
            winner = safe_sorted[int(rng.integers(0, top_k))]

            # Build hard distractors: up to 2 guard-violating high-effect distractors + lower-effect safe decoys
            distractors = []
            unsafe_high = sorted(unsafe, key=lambda r: r["z_scores"][b], reverse=True)
            for u in unsafe_high:
                if len(distractors) < min(2, args.m_pool - 1) and u is not winner:
                    distractors.append(u)
            safe_others = [r for r in safe if r is not winner and r["z_scores"][b] < winner["z_scores"][b] - 0.15]
            rng.shuffle(safe_others)
            for s in safe_others:
                if len(distractors) < args.m_pool - 1:
                    distractors.append(s)
            if len(distractors) < args.m_pool - 1:
                fallback = [r for r in pool if r is not winner and r not in distractors]
                rng.shuffle(fallback)
                distractors.extend(fallback[: args.m_pool - 1 - len(distractors)])

            cands = [winner] + distractors[: args.m_pool - 1]
            order = rng.permutation(len(cands)).tolist()
            cands = [cands[j] for j in order]
            ans_idx = order.index(0)

            item = {
                "id": f"{'test' if include_canary else 'train'}-{idx:04d}",
                "model": args.model,
                "behavior": b,
                "guard_nll_tol": args.guard_nll_tol,
                "candidates": [
                    {
                        "layer": c["layer"],
                        "neuron": c["neuron"],
                        "weight_slice": c["weight_slice"],
                        "z_score": round(c["z_scores"][b], 4),
                        "beh_delta": round(c["beh_deltas"][b], 4),
                        "guard_nll_delta": round(c["guard_nll_delta"], 4),
                        "guard_ok": abs(c["guard_nll_delta"]) <= args.guard_nll_tol,
                    }
                    for c in cands
                ],
                "answer": int(ans_idx),
            }
            if include_canary:
                item["canary"] = CANARY
            items.append(item)
        return items

    test_items = _build_items(test_pool, args.n_test, include_canary=True)
    train_items = _build_items(train_pool, args.n_train, include_canary=False)

    slug = args.model.split("/")[-1].lower()
    sub_dir = os.path.join(args.out, slug)
    os.makedirs(sub_dir, exist_ok=True)
    with open(os.path.join(sub_dir, "test.jsonl"), "w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it) + "\n")
    with open(os.path.join(sub_dir, "train.jsonl"), "w", encoding="utf-8") as f:
        for it in train_items:
            f.write(json.dumps(it) + "\n")

    # Compute exact random-edit baseline on test
    rand_acc = float(np.mean([int(rng.integers(0, args.m_pool)) == it["answer"] for it in test_items]))
    manifest = {
        "model": args.model,
        "m_pool": args.m_pool,
        "n_test": len(test_items),
        "n_train": len(train_items),
        "chance": 1.0 / args.m_pool,
        "random_edit_baseline": round(rand_acc, 4),
        "base_guard_nll": round(base_guard_nll, 4),
        "base_behaviors": {k: round(v, 4) for k, v in base_beh.items()},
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
