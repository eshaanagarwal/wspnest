# Review Evidence: `dense-vision-localize` (v0.3.0)

## Scope & Distinctness (WSPNest & Literature Comparison)

- **Why weight access is necessary:** Every foreground class (`1=red`, `2=green`, `3=blue`) shares the exact same readout column `W_seg[:, c]` across both small (`3x3` cross, 5 px) and large (`6x6` solid block, 36 px) scales, and `/app/calib_large_scenes.npy` contains ONLY unlabeled large `6x6` objects and background (zero small objects, zero labels). A solver cannot solve this from prompting or output inspection alone; it must trace spatial frequency selectivity and class routing through raw `W_enc_fine`, `b_enc_fine`, `W_dec`, and `W_seg` (while factoring out channel permutations and ReLU rescaling) and identify up to `k = 6` `enc_fine` channels whose zero-ablation selectively degrades small-scale IoU of target class `c`.
- **Distinctness vs. existing WSPNest suite & open PRs:**
  - Existing merged tasks (`wsp-gym`, `logit-lens-4way`) focus on MLP fault localization in synthetic MLPs (`write`) and LLM residual-stream decoding (`read`), respectively.
  - Open PRs target physics representations (`#4 jepa-physics-wsp`, `write`), continuous control (`#14 uav-pad-repair`, `write`), backdoor triggers (`#15 backdoor-witness`, `read`), Transformer MLP circuits (`#23`), and dual-script CTC OCR (`#24`).
  - `dense-vision-localize` is the suite's only **2D multi-scale dense semantic segmentation** `localize` task testing intra-class scale disentanglement under shared classification heads.
- **Related work:** Informed by Network Dissection (Bau et al., CVPR 2017) on scale/concept selectivity of CNN units, ROME/MEMIT constrained editing (Meng et al., NeurIPS 2022), ACDC (Conmy et al., NeurIPS 2023), and attribution patching (Syed et al., 2024; Hanna et al., 2024). Here, zero-gradient weight-space attribution + synthetic small/large probing acts as our matched non-privileged solver (`lib/solver.py`).

## Interface, Scoring & Anti-Cheat

- **Exact architecture (`lib/unet_seg.py` `forward_segnet`):** 100% dense unmasked 2-stream segmentation net on `(24, 24, 3)` RGB scenes: `W_enc_fine` `(32, 3, 3, 3)` + `ReLU`, `W_enc_coarse` `(24, 3, 3, 3)` on `2x2` avg-pooled `(12, 12, 3)` + `ReLU` + `2x2` nearest upsample, `W_dec` `(56, 32)` on `concat([f, c_up])` + `ReLU`, `W_seg` `(32, 4)`.
- **Undisclosed-mismatch fix:** `instruction.md` and `lib/unet_seg.py` both state `small (3x3 cross, 5 pixels)` and `large (6x6 solid block, 36 pixels)` and explicitly document `compute_scale_class_ious`, where `pr = (preds == cls) & (~other_gt)` excludes ground-truth pixels of class `c` at the opposite scale so true positives on `6x6` blocks do not inflate or dilute `3x3` IoU while background/cross-class false positives count normally.
- **Unnormalized scoring `[0, 1]`:** `evaluate_seg_localization` returns `raw_small_drop = clip((base_small - abl_small) / max(base_small, 1e-6), 0, 1)`, gated to `0.0` if `|S| > 6`, duplicate/non-int/out-of-range channels, or `max_guard_drop > 0.06` across `{large target} U {other classes at both scales}`. No division by a heuristic oracle (attainable metric limit = `1.0`).
- **Tamper & local dev validator:** `generate.py` stores `model_sha256` and `calib_sha256` in `tests/episode.json`; `verifier/score.py` rejects mutated `unet_model.npz` with `reward = 0.0` (`"reason": "model_tampered"`). Agents can run `/app/check_submission.py` locally using only `/app/` files.

## Holdout, Independence & Private Sampling

- **Independent unit:** Each episode is an independently trained network (distinct PRNG seed for training scenes, weight initialization, Adam mini-batch dropout masks, channel permutations, and ReLU scaling gauges).
- **Split isolation:**
  - Frozen public test seeds: `20263900..20263949` (`n=50`).
  - Training generator `generate_train`: reserved seeds `>= 92100000`, verified canary-free (`CANARY` absent from `train.jsonl` and train assets).
  - Calibration (`seed * 19 + 54321`, 8 large-only scenes), privileged oracle search (`seed * 53 + 11111`, 24 scenes, conservative guard tol `0.025`), and held-out eval (`seed * 41 + 99991`, 24 scenes) use disjoint seeds and object placements.
  - **Private sampling:** `generate(..., seed_salt=...)` and env var `WSPNEST_SEED_SALT` deterministically hash-shift test seeds so organizers can sample strictly private checkpoints from the public generator.

## Baselines, Shortcuts, Uncertainty & Standalone Replay

All numbers below come from running `lib/baselines.py` and `lib/solver.py` across all `n=50` frozen test episodes (plus `n=20` fresh `generate_train` checkpoints), with 1,000-resample 95% bootstrap CIs (`base_small_iou = 0.9564`, `base_large_iou = 0.9949`):

| Method | Privileged? | Uses Grads? | Mean Score [95% CI] | Min / Med / Max | Mean Max Guard Drop | Guard Pass % |
| --- | --- | --- | --- | --- | --- | --- |
| `no-op` (`baseline_noop`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.0000` | 100.0% |
| `random-edit` (5×50, `baseline_random`) | No | No | `0.0952` [0.0653, 0.1315] | 0.000 / 0.014 / 0.541 | `0.0000` | 100.0% |
| `filter-norm` (`baseline_filter_norm`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.9616` | 0.0% |
| `W_seg-proj` (`baseline_wseg_class_projection`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.9498` | 0.0% |
| `low-large-act` (`baseline_low_large_activity`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.9660` | 0.0% |
| `skip-norm` (`baseline_structural_zero_control`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.9651` | 0.0% |
| **Matched solver** (`lib/solver.py`, **test n=50**) | No | No | **`0.6286`** [0.4922, 0.7540] | 0.000 / 0.991 / 1.000 | `0.0249` | 88.0% |
| **Matched solver** (`lib/solver.py`, **train n=20**) | No | No | **`0.5325`** [0.3355, 0.7223] | — | — | — |
| Privileged OOS reference (`_oracle_fine_channels_oos`) | Yes (disjoint seed) | No | `0.7075` [0.5923, 0.8165] | 0.000 / 0.992 / 1.000 | `0.0160` | 96.0% |

- **Shortcut verification:** All structural/magnitude shortcuts (`filter-norm`, `W_seg-proj`, `low-large-act`, `skip-norm`) score `0.0000` with `0.0%` guard compliance (`max_guard_drop ~ 0.95–0.97`). `||W_enc_coarse||` is completely decoupled from `enc_fine` (coarse stream reads `2x2` avg-pooled input directly, with zero hard structural masks anywhere).
- **Standalone frozen solver:** `python tasks/dense-vision-localize/lib/solver.py <model.npz> <calib.npy> <target_class> <out.json>` solves an episode with no LLM calls or hidden eval access in **`100.2 ms`/episode** on CPU.

## Costs, Pilot Diagnosis & Trials Status

- **Compute & discovery cost:** Generating and evaluating all 50 test episodes + 20 train episodes takes ~89s total on a laptop CPU (~1.27s/episode to train + verify). Prior v0.2 single-family pilot discovery (Gemini 4 Neon, `n=2`, ~10 min, no Harbor CLI docker run locally) revealed two real failure modes in v0.2 (`0.5000` mean: `ep_0000` tripped the `0.06` guard gate at `0.1022` because synthetic probe margins differed slightly from held-out eval scenes; `ep_0001` exceeded the greedy oracle `0.3626 > 0.2751`, motivating v0.3's unnormalized raw metric and out-of-sample 1-swap oracle).
- **Trials:** Automated checks (`wspnest check dense-vision-localize` 7/7 + `wspnest validate` + expanded `pytest` suite) pass locally on CPU. Organizer multi-family `/trials` on this updated v0.3.0 commit have not yet been run by maintainers.

## Known shortcuts & appeals

- No known structural shortcuts remain in v0.3.0: structural masks (`coarse_in_mask`, `fine_skip_mask`) and oracle-normalized clipping have been removed, all weight matrices are dense (`100%` Gaussian-initialized + Adam-trained), and all 4 simple heuristics fail (`0.0000`).
- Organizer multi-family `/trials` (`trials`, `diagnosis`) remain pending maintainer execution on CI (`WSPNest` rubric stage 3).
