# Review Evidence: `transformer-circuit-localize` (v0.4.0)

## Scope & Distinctness (WSPNest & Literature Comparison)

- **Why weight access is necessary:** Every episode provides ONLY the raw gauge-transformed float32 weights (`/app/model.npz`) of a 2-layer causal Transformer and 64 unlabeled **guard-only** sequences (`/app/guard_sequences.npy` — zero target-op examples, no ground-truth labels, internet off). Because all 4 operations (`OP_ADD`, `OP_SUB`, `OP_XOR`, `OP_MAX`) share the exact same 8 output logits (`0..7`), residual stream orthogonal gauge `Q in O(32)`, per-head `O(8)` gauges, positive ReLU scaling, and neuron permutations, and the target operation never appears in calibration sequences, a solver must trace weights/activations through embeddings, L0/L1 self-attention, and both MLPs (`64` candidate neurons) to localize up to `k = 8` `(layer, neuron)` pairs whose zero-ablation disables `target_op` without harming the 3 guard ops.
- **Distinctness vs. existing WSPNest suite & open PRs:**
  - Existing merged tasks (`wsp-gym`, `logit-lens-4way`) focus on MLP fault writing and Transformer residual decoding (`read`).
  - Open PRs target physics (`#4`), UAV control (`#14`), backdoors (`#15`), 2D semantic segmentation (`#22`), and Conv-CTC OCR (`#24`).
  - `transformer-circuit-localize` is WSPNest's only **multi-layer causal Transformer mechanistic circuit** `localize` task testing causal MLP editing under attention routing and shared unembedding heads.
- **Related work:** Informed by ACDC (Conmy et al., NeurIPS 2023), attribution patching (Syed et al., 2024; Hanna et al., 2024), IOI/modular-arithmetic circuit interpretability (Nanda et al., ICLR 2023; Wang et al., ICLR 2023), and ROME/MEMIT constrained editing (Meng et al., NeurIPS 2022). `lib/solver.py` provides a frozen gradient-free activation-patching baseline using noiseless synthetic sweeps + calibration stability constraints.

## Interface, Scoring & Anti-Cheat

- **Exact architecture (`lib/transformer.py` `forward_transformer`):** 2-layer causal Transformer (`d_model=32, n_layers=2, n_heads=4, d_head=8, d_mlp=32` per layer = `64` total neurons). **ALL 19 tensors** (`W_E`, `W_pos`, `L0/L1 W_{Q,K,V,O}`, `L0/L1 W_{1,2}, b_{1,2}`, `W_U`) are jointly trained 100% end-to-end via packed-BLAS Adam from i.i.d. Gaussian init with stochastic multi-task activation dropout (`p_mod_drop = 0.80`) and zero weight masks (`min ||L0_W_O|| = 4.28`, `min ||L1_W_O|| = 4.36` across `n=50`).
- **Unnormalized scoring `[0, 1]`:** `evaluate_localization` computes `raw_drop = clip((base_t - abl_t) / max(base_t - 0.125, 1e-6), 0, 1)` on 512 held-out sequences with `emb_noise std = 0.05`, gated to `0.0` if `|S| > 8`, duplicate/out-of-range pairs, or `max_guard_drop > 0.05` across all 3 guard ops. No division by a heuristic oracle.
- **Tamper & local dev validator:** `generate.py` records `model_sha256` and `calib_sha256` in `tests/episode.json`; `verifier/score.py` returns `0.0` (`"reason": "model_tampered"`) if `/app/model.npz` is modified. `/app/check_submission.py` verifies JSON validity and `/app/guard_sequences.npy` flip rate using only `/app/` files.

## Holdout, Independence & Private Sampling

- **Independent unit:** Each episode is an independently trained 2-layer Transformer (distinct seed for training noise, weight initialization, random latent partition, and full residual/head/MLP gauge transforms).
- **Split isolation:**
  - Frozen public test seeds: `20261400..20261449` (`n=50`).
  - Training generator `generate_train`: reserved seeds `>= 90200000`, verified canary-free (`CANARY` absent from `train.jsonl` and `.npz/.npy` files).
  - Calibration (`seed * 13 + 42424`, 64 guard-only sequences), privileged OOS oracle search (`seed * 53 + 11111`, 512 noisy sequences, conservative guard tol `0.025`), and held-out eval (`seed * 31 + 77777`, 512 noisy sequences) use strictly independent noise/sequence PRNG streams.
  - **Private sampling:** `generate(..., seed_salt=...)` and `WSPNEST_SEED_SALT` hash-shift test seeds for private evaluation sets.

## Baselines, Shortcuts, Uncertainty & Standalone Replay

All metrics below come from running `lib/baselines.py` and `lib/solver.py` across all `n=50` frozen test episodes (plus `n=20` fresh `generate_train` checkpoints), with 2,000-resample 95% bootstrap CIs (`base_target_acc = 0.9783`, `min ||L0_W_O|| = 4.28`, `min ||L1_W_O|| = 4.36`):

| Method | Privileged? | Uses Grads? | Mean Score [95% CI] | Min / Med / Max | Mean Max Guard Drop | Guard Pass % |
| --- | --- | --- | --- | --- | --- | --- |
| `no-op` (`baseline_noop`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.0000` | 100.0% |
| `random-edit` (5×50, `baseline_random`) | No | No | `0.0197` [0.0134, 0.0260] | 0.000 / 0.000 / 0.309 | `0.0874` | 32.4% |
| `weight-norm` (`baseline_weight_norm`) | No | No | `0.0094` [0.0000, 0.0258] | 0.000 / 0.000 / 0.348 | `0.2120` | 4.0% |
| `op-emb-align` (`baseline_op_embedding_alignment`) | No | No | `0.0086` [0.0019, 0.0173] | 0.000 / 0.000 / 0.140 | `0.1194` | 18.0% |
| `low-guard-act` (`baseline_low_guard_activity`) | No | No | `0.0785` [0.0474, 0.1122] | 0.000 / 0.000 / 0.450 | `0.0773` | 44.0% |
| `ov-emb-align` (`baseline_ov_emb_align`) | No | No | `0.1487` [0.0990, 0.2014] | 0.000 / 0.064 / 0.856 | `0.0547` | 56.0% |
| **Matched solver** (`lib/solver.py`, **test n=50**) | No | No | **`0.4123`** [0.3601, 0.4608] | 0.063 / 0.427 / 0.838 | `0.0031` | 100.0% |
| **Matched solver** (`lib/solver.py`, **train n=20**) | No | No | **`0.4078`** [0.3242, 0.4978] | — | — | 100.0% |
| Privileged OOS reference (`_oracle_neurons_oos`) | Yes (disjoint seed) | No | `0.4233` [0.3732, 0.4712] | 0.000 / 0.423 / 0.910 | `0.0073` | 98.0% |

- **Shortcut verification:** Both static op-embedding controls fail (`op_emb_align = 0.0086`, `ov_emb_align = 0.1487`), `weight-norm` scores `0.0094` (`4%` guard pass), and `low-guard-act` scores `0.0785` (`44%` guard pass), all far behind the activation-patching matched solver (`0.4123`, `100%` guard pass).
- **Standalone frozen solver:** `python tasks/transformer-circuit-localize/lib/solver.py <model.npz> <guard_sequences.npy> <target_op> <out.json>` solves an episode with zero LLM calls or hidden data in **`1.53 s`/episode** on CPU.

## Costs, Pilot Diagnosis & Trials Status

- **Compute & discovery cost:** Generating and evaluating all 50 test episodes takes ~194s on CPU (~3.8s/episode to Adam-train all 19 tensors end-to-end + OOS oracle search + evaluate 8 methods). Earlier v0.3 pilot runs (`n=2`, Gemini 4 Neon, `0.7225` normalized score) ran when `W_E`/`L0` heads were hand-set and `L1_W_O` was zero; v0.4 replaces that completely with dense end-to-end Adam training and removes oracle-normalized clipping.
- **Trials:** Local `wspnest check transformer-circuit-localize` (7/7), `wspnest validate`, and `pytest` pass on CPU; organizer multi-family `/trials` on v0.4.0 are pending CI execution.

## Known shortcuts & appeals

- No hand-wired embeddings, fixed attention heads, zeroed `L1_W_O`, or structural weight masks remain (`min ||L0_W_O|| = 4.28`, `min ||L1_W_O|| = 4.36`); static embedding/OV/norm heuristics all score `<= 0.1487` vs `0.4123` matched solver and `0.4233` OOS oracle.
- Organizer multi-family `/trials` (`trials`, `diagnosis`) remain pending maintainer execution on CI (`WSPNest` rubric stage 3).
