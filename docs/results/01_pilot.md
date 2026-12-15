# Pilot 01 decision memo: three global spectral PCs as MAE targets on Sentinel-2 (EuroSAT-Spatial)

Written by a Claude agent (Claude Code), 2026-12-15. Plan: [docs/plans/01_pilot.md](../plans/01_pilot.md).
Evidence: [`results/01_pilot/`](../../results/01_pilot/) (tables in [`summary.md`](../../results/01_pilot/summary.md)).
Deviations: [01_pilot_deviations.md](01_pilot_deviations.md).

## Verdict: **NO-GO** for this formulation (provisional: one paired pretraining seed)

At the fixed primary endpoint (epoch 100, frozen encoder, all-label linear probe), reconstructing the top three
global spectral PCs (B) gave **80.94 %** validation macro-F1 against **81.36 %** for the raw ten bands (A):
**Δ = −0.43 pp**, below the +0.5 pp threshold. There was also **no learning-speed signal**. Both arms first
reached A's final score − 0.5 pp (80.86 %) at the same checkpoint, epoch 50. B needed 58.2 s of measured training
time to get there and A 55.5 s, a ratio of 1.05. Verdict rule 3 applies (mean gain < 0.5 pp, no consistent
speed signal). The result is not a clear negative (that needs a loss of 2 pp or more). The final test check
kept the verdict: on test, B was +0.40 pp, also below the threshold, and the plan never upgrades a negative
from test.

Spend order: step 2 stopped the pilot after the paired screen. Δ < 0.5 pp, there was no efficiency signal, and
no failure invalidates the screen. So **C (Random-3), the repeat seeds 43/44 and D (Residual-7) were not run**,
by rule and not for lack of budget. The pilot used **0.105 of 5 GPU-hours**.

## Primary comparison (seed 42, measured)

| Arm | 10-shot F1 | 100-shot F1 | Full F1 | Δ vs A (pp) | Accuracy | Train time | Peak VRAM* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Validation** | | | | | | | |
| Untrained (epoch 0) | 56.76 ± 1.78 | 68.30 ± 1.58 | 76.61 | | 82.65 | 0 s | |
| A · Raw | 62.89 ± 3.25 | 72.59 ± 1.87 | 81.36 | | 85.93 | 110 s | 3.88 GiB |
| B · PCA-3 | 64.46 ± 1.27 | 74.16 ± 0.84 | 80.94 | −0.43 | 86.06 | 114 s | 3.79 GiB |
| C · Random-3 | not run | | | | | | |
| D · Residual-7 | not run | | | | | | |
| **Test** (one pass, after the verdict was saved) | | | | | | | |
| Untrained (epoch 0) | 50.33 ± 4.17 | 65.70 ± 1.23 | 74.79 | | 79.24 | 0 s | |
| A · Raw | 58.10 ± 3.90 | 68.91 ± 1.47 | 77.62 | | 81.22 | 110 s | 3.88 GiB |
| B · PCA-3 | 58.72 ± 3.52 | 70.38 ± 1.44 | 78.02 | +0.40 | 81.80 | 114 s | 3.79 GiB |
| C · Random-3 | not run | | | | | | |
| D · Residual-7 | not run | | | | | | |

Macro-F1 and accuracy in %. Few-shot: mean ± SD over five label draws (seeds 101–105). This SD measures label
sampling, not pretraining variability. *Peak allocated memory includes the ~3.5 GiB GPU-resident train + val
cache, which is identical for both arms.

Validation learning curve (full-label macro-F1; measured training time in brackets):

| Epoch | 0 | 10 | 25 | 50 | 100 |
|---|---:|---:|---:|---:|---:|
| A | 76.61 (0 s) | 79.42 (10 s) | 79.61 (28 s) | 81.58 (56 s) | 81.36 (110 s) |
| B | 76.61 (0 s) | 76.72 (12 s) | 79.68 (29 s) | 81.03 (58 s) | 80.94 (114 s) |

![learning curves](../../results/01_pilot/figures/learning_curves_val.png)

## Random control

**Not run.** C is only triggered when Δ ≥ 0.5 pp or B shows an efficiency signal (spend order step 2). Without
C, nothing can be said about whether the *choice of subspace* matters beyond target size.

## Few-shot behaviour (secondary; conflicting evidence)

At epoch 100, B is ahead of A in few-shot probes on both splits:

| Budget | Validation | Test |
|---|---:|---:|
| 10-shot | +1.57 pp | +0.62 pp |
| 100-shot | +1.57 pp | +1.47 pp |

Its spread over label draws is also smaller on validation. With one pretraining seed, the pretraining
variability of these differences is unknown. They are secondary endpoints and do not enter the decision rules.
The 100-shot lead is the one signal in favour of B that is consistent across splits. It is weak evidence, not a
result.

## Timing and cost (measured)

- Each 100-epoch run (6,300 updates of 256 images) took about 2 minutes of measured training time: A 109.9 s
  (14.7 k img/s), B 113.8 s (14.2 k img/s), both on the same A100-SXM4-80GB in one job.
- The smaller head (192 instead of 640 outputs per patch) does not make B faster. At this size, a step is
  dominated by fixed per-step costs, so the difference is within run-to-run variation.
- Trainable parameters: A 3,296,832; B 3,239,040.
- GPU ledger: 0.105 GPU-h in total. This covers:
  - the pre-pilot environment check, 40 s;
  - the checks and benchmark job, 73 s;
  - the A/B pretraining job, 254 s;
  - test extraction, 10 s.

  All jobs ran on `hpda2_testgpu`, because `hpda2_compute_gpu` was predicted to start only days later (deviation
  2). The benchmark *estimate* had been 0.117 GPU-h for the pair; 0.071 GPU-h was measured.

## Context: spectrum and the inexpensive diagnostic

- **Spectrum.** About 1.04 M standardized training spectra (10 bands). The first three PCs explain **97.86 %** of
  the variance (eigenvalues 6.25, 3.00, 0.54; the remaining 2.1 % is spread over PC4–10). Small and Sousa (2022)
  report about 99 % for their 11-band L1C data; our band set, standardization and geography differ. The rank
  stayed fixed at 3.

  ![spectrum](../../results/01_pilot/figures/explained_variance.png)

- **Diagnostic.** Per-image spatial mean and std per channel, full-label probe, validation macro-F1:

  | Features | Raw (10 bands) | PC1 | PC1–3 | PC1–5 | PC4–10 | Random-3 |
  |---|---:|---:|---:|---:|---:|---:|
  | Macro-F1 (%) | 78.82 | 40.45 | 58.50 | 66.76 | 62.15 | 58.64 |

  The 2 % residual variance carries class information: PC4–10 alone beat PC1–3. A random 3-D projection kept as
  much as the top three PCs. This did not change the experiment (as the plan requires), but it is consistent with
  B not gaining.
- **Interpretation (not tested).** Each arm's loss is normalized by its own target energy, and the bands are
  standardized. So 97.9 % of arm A's raw-band target energy already lies in the PC1–3 subspace that B
  reconstructs, which means A and B optimize nearly the same objective. Their normalized training losses end
  almost identical (A 0.191, B 0.189). A small A/B difference is what one would expect.

## Caveats

- **One pretraining seed.** The verdict is provisional. The A/B differences flip sign between validation
  (−0.43 pp) and test (+0.40 pp). Per-class F1 differences disagree between splits (e.g. HerbaceousVegetation
  −8.5 pp on validation, +2.0 pp on test). All of this looks like noise around zero.
- **Modest pretraining gain.** MAE pretraining improved A over the untrained encoder by only +4.75 pp
  (validation) and +2.83 pp (test). The baseline is informative (rule 1 passed), but with this budget (100 epochs,
  peak LR 1.5e-4, about 3 M parameters) the encoders learn little beyond what random features already capture.
  A's epoch-50 score (81.58) is slightly above its fixed epoch-100 endpoint.
- **Geographic shift.** Validation and test class mixes differ strongly from training (e.g. Pasture: 1,767
  training images, 118 validation, 115 test). Macro-F1 weighs these rare classes equally.
- **Scope.** This is within-dataset geographic transfer on EuroSAT only. A versus B changes target rank and head
  width together.

## Unrun conditions

- C at seed 42.
- Paired A/B at seeds 43 and 44.
- C at seeds 43 and 44.
- D at any seed.
- The 50-epoch fallback, which was not needed (the 100-epoch schedule fit the budget easily).

## Reproducibility

Every value here comes from files in `results/01_pilot/`, produced by the numbered scripts at the commits
recorded in each file's provenance. One command reproduces the staged pilot: `python scripts/run_pilot.py` (see
the README). Data caches, manifests, the spectral fit, few-shot sets, masks and initial weights are deterministic
and their hashes are recorded. Re-run pretraining matches to within GPU non-determinism.

## Single most informative next experiment

Two more paired A/B seeds (43 and 44). This resolves the provisional label and tests whether B's 100-shot lead
(+1.5 pp on both splits) survives pretraining variability. Measured cost: about 0.07 GPU-h per pair. If a
follow-up plan targets label efficiency, it should pre-register 100-shot macro-F1 as its primary endpoint and
include C on the same seeds. Under the current plan's rules this experiment is not triggered, so it was not run.
