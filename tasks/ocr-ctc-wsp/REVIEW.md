# Review Evidence: `ocr-ctc-wsp` (v0.6.0)

## Scope & Distinctness (WSPNest & Literature Comparison)

- **Why weight access is necessary:** Both scripts (the fixed `7x5` standard script and the unspecified episode-specific `7x5` secondary stroke script) share the exact same bright-on-dark pixel polarity, `7x5` bounding box, noisy background, and 13 CTC output classes (`0-9, A, E, <blank>`). `/app/calib_standard.npy` contains ONLY 8 unlabeled standard-script scans (zero secondary-script scans, zero ground-truth transcripts). Black-box prompting or input/output probing cannot discover which `conv1` spatial filters drive the hidden script; the solver must analyze raw `W_conv1`, `b_conv1`, `W_conv2`, `b_conv2`, `W_ctc` (accounting for channel permutations and cross-layer ReLU scaling gauges) to find at most `k = 8` `conv1` filters whose ablation breaks secondary-script CTC decoding while preserving standard-script OCR.
- **Distinctness vs. existing WSPNest suite & open PRs:**
  - Existing merged tasks (`wsp-gym`, `logit-lens-4way`) target synthetic MLPs (`write`) and transformer residual probing (`read`).
  - Open PRs cover physics (`#4`), UAV control (`#14`), backdoor triggers (`#15`), 2D semantic segmentation (`#22`), and 2L Transformer arithmetic circuits (`#23`).
  - `ocr-ctc-wsp` is WSPNest's only **temporal sequence / greedy CTC OCR** `localize` task testing cross-script filter disentanglement under shared CTC readouts.
- **Related work:** Connects mechanistic circuit discovery (Conmy et al., NeurIPS 2023; Syed et al., 2024) and spatial receptive-field dissection (Bau et al., CVPR 2017) to end-to-end Conv-CTC sequence recognition (Graves et al., ICML 2006). `lib/solver.py` implements a standalone gradient-free weight-canonicalized + calibration-guarded baseline using cross-layer ReLU rescaling (`conv1 -> conv2 -> ctc`), `calib_standard` SVD subspace projection, and blind generic `7x5` stroke probes.

## Interface, Scoring & Anti-Cheat

- **Exact architecture (`lib/ocr_model.py` `forward_ocr`):** Dense 2-layer Spatial+Temporal Conv-CTC model trained 100% end-to-end with Adam on `(9, 48)` bright-on-dark scans (`T = 44` frames): `W_conv1` `(32, 9, 5)` + `ReLU`, `W_conv2` `(32, 3, 32)` (`same` padding along `T`) + `ReLU`, `W_ctc` `(32, 13)`, greedy CTC decoding (`collapse repeats`, drop `<blank>` = 12).
- **Zero polarity/norm/font shortcuts:** Both scripts use identical `1.0` foreground on dark background (`1 - x` fails completely), dense Gaussian initialization + end-to-end Adam updates, and per-episode procedural secondary glyphs unknown at test time.
- **Unnormalized scoring `[0, 1]`:** `evaluate_ocr_localization` returns `raw_sec_cer_inc = clip(ablated_sec_cer - base_sec_cer, 0, 1)`, gated to `0.0` if `|S| > 8`, duplicate/non-int/out-of-range channels, or `ablated_std_cer - base_std_cer > 0.04`. No division by a heuristic greedy oracle (`oracle_ok` in `selfcheck.py` verifies exact continuous score parity `<= 0.01`).
- **Tamper & local dev validator:** `generate.py` writes `model_sha256` and `calib_sha256` into `tests/episode.json`; `verifier/score.py` returns `0.0` (`"reason": "model_tampered"`) if `/app/ocr_model.npz` is modified. `/app/check_submission.py` validates submission syntax and calibration flip rate using only `/app/` files.

## Holdout, Independence & Private Sampling

- **Independent unit:** Each episode is an independently trained Conv-CTC model with its own procedural secondary script (`script_seed = seed`), random initialization, Adam updates, and channel/scale permutations.
- **Split isolation:**
  - Frozen public test seeds: `20262500..20262549` (`n=50`).
  - Training generator `generate_train`: reserved seeds `>= 91200000`, verified canary-free (`CANARY` absent from `train.jsonl` and train assets).
  - Calibration (`seed * 17 + 12345`, 8 standard-only lines), OOS oracle search (`seed * 53 + 11111`, 96 lines/script, conservative guard tol `0.024`), and held-out eval (`seed * 37 + 88888`, 80 lines/script) use disjoint line/noise PRNG streams.
  - **Private sampling:** `generate(..., seed_salt=...)` and env var `WSPNEST_SEED_SALT` hash-shift episode seeds deterministically for strictly private evaluation sets.

## Baselines, Shortcuts, Uncertainty & Standalone Replay

All metrics below come from running `lib/baselines.py` and `lib/solver.py` across all `n=50` frozen test episodes (plus `n=20` fresh `generate_train` checkpoints), with 2,000-resample 95% bootstrap CIs (`base_std_cer = 0.0004`, `base_sec_cer = 0.0007`):

| Method | Privileged? | Uses Grads? | Mean Score [95% CI] | Min / Med / Max | Mean Guard CER Inc | Guard Pass % |
| --- | --- | --- | --- | --- | --- | --- |
| `no-op` (`baseline_noop`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.0000` | 100.0% |
| `random-edit` (5×50, `baseline_random`) | No | No | `0.0088` [0.0054, 0.0129] | 0.000 / 0.000 / 0.263 | `0.2426` | 12.8% |
| `filter-norm` (`baseline_filter_norm`) | No | No | `0.0000` [0.0000, 0.0000] | 0.000 / 0.000 / 0.000 | `0.5255` | 0.0% |
| `low-standard-act` (`baseline_low_standard_activity`) | No | No | `0.0160` [0.0079, 0.0252] | 0.000 / 0.000 / 0.152 | `0.0111` | 92.0% |
| `gauge-inv-pathway` (`baseline_gauge_inv_pathway`) | No | No | `0.0295` [0.0136, 0.0487] | 0.000 / 0.000 / 0.242 | `0.1226` | 24.0% |
| **Matched solver** (`lib/solver.py`, **test n=50**) | No | No | **`0.1461`** [0.1147, 0.1809] | 0.000 / 0.140 / 0.425 | `0.0212` | 86.0% |
| **Matched solver** (`lib/solver.py`, **train n=20**) | No | No | **`0.1083`** [0.0662, 0.1575] | — | — | 75.0% |
| Privileged OOS reference (`_oracle_conv1_oos`) | Yes (disjoint seed) | No | `0.3290` [0.2928, 0.3698] | 0.000 / 0.308 / 0.627 | `0.0203` | 96.0% |

- **Shortcut verification:** `filter-norm` (`0.0000`, `0%` guard pass), `low-standard-act` (`0.0160`), and `gauge-inv-pathway` (`0.0295`, `24%` guard pass) all trail the blind matched solver (`0.1461`, `86%` guard pass) by 5–16×.
- **Standalone frozen solver:** `python tasks/ocr-ctc-wsp/lib/solver.py <ocr_model.npz> <calib_standard.npy> <out.json>` solves an episode with zero LLM calls or hidden data in **`121.6 ms`/episode** on CPU.

## Costs, Pilot Diagnosis & Trials Status

- **Compute & discovery cost:** Generating and evaluating all 50 test episodes takes ~60s on CPU (~1.20s/episode to Adam-train + search OOS reference + score all baselines). Earlier pilot runs (`n=2`, ~10 min, Gemini 4 Neon) across v0.2–v0.5 surfaced polarity shortcuts, cross-split guard overfitting when eval splits were too small (40 lines), and oracle-clipped overshoot > 1.0, each fixed directly in v0.5 and v0.6.
- **Trials:** Local `wspnest check ocr-ctc-wsp` (7/7), `wspnest validate`, and `pytest` pass on CPU; organizer multi-family `/trials` on v0.6.0 are pending CI execution.

## Known shortcuts & appeals

- No known shortcut exploits remain: `filter-norm` (`0.0000`), `low-standard-act` (`0.0160`), and `gauge-inv-pathway` (`0.0295`) stay near random (`0.0088`), well below `matched_solver` (`0.1461`) and OOS oracle (`0.3290`).
- Organizer multi-family `/trials` (`trials`, `diagnosis`) remain pending maintainer execution on CI (`WSPNest` rubric stage 3).
