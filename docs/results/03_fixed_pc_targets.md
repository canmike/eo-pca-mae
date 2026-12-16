# Pilot 03 decision memo: does removing dominant spectral PCs from the MAE target improve transfer?

Written by a Claude agent (Claude Code), 2026-12-16. Plan: [docs/plans/03_fixed_pc_targets.md](../plans/03_fixed_pc_targets.md).
Evidence: [`results/03_fixed_pc_targets/`](../../results/03_fixed_pc_targets/) (full tables in
[`summary.md`](../../results/03_fixed_pc_targets/summary.md)).

## Verdict: **NO-GO** for the primary formulation (D2: PC1–2 removed)

Frozen linear probe, all-label macro-F1 at epoch 100, paired by pretraining seed. D2 − A in pp:

| Split | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---:|---:|---:|---:|
| **Validation (decision)** | +1.91 | −0.43 | −0.81 | **+0.22 ± 1.47** |
| Test (geographic check) | +0.87 | −1.98 | −2.44 | −1.18 ± 1.80 |

A's absolute validation scores were 81.36, 82.08 and 82.49 (test: 77.62, 77.64 and 78.32).

The validation mean is below the 0.5 pp REPLICATE threshold, and only one seed gained ≥ 1.0 pp, so the rule
outcome is NO-GO. The validation verdict was saved at 2026-12-16T17:45:21Z, before any test embedding existed. Test
can only downgrade a verdict, so it cannot change NO-GO, and it points the same way: D2 is worse than A on test.

## Mask sweep (exploratory)

| Arm | PCs removed | Target energy kept | Val mean Δ vs A | Test mean Δ vs A |
|---|---|---:|---:|---:|
| D1 | 1 | 37.5% | −0.37 ± 1.32 | +0.64 ± 1.12 |
| **D2** | 1–2 | 7.5% | +0.22 ± 1.47 | −1.18 ± 1.80 |
| D3 | 1–3 | 2.1% | −1.24 ± 0.66 | −3.20 ± 1.29 |
| D4 | 1–4 | 1.2% | −1.79 ± 1.55 | −1.95 ± 0.76 |
| D5 | 1–3, 9–10 | 2.1% | −1.75 ± 0.76 | −2.83 ± 1.05 |

- No mask qualifies as a replication candidate (mean ≥ 1.0 pp and wins on all three seeds).
- D3, D4 and D5 lose on every seed, on both splits. Removing PC3 or more costs transfer.
- **D5 − D3** (whether removing PC9–10 as well helps): −0.51 pp on validation, with all seeds negative;
  +0.37 pp on test. There is no consistent effect.
- Few-shot results agree. At 10 shots D2 trails A on validation (61.71 vs 63.17); at 100 shots D2 is level
  with A (74.04 vs 73.75).
- On validation, D2's learning curve is higher early: 80.95 vs 78.99 at epoch 10. By epoch 50 the two are
  equal. Plan Section 7 says an earlier peak cannot rescue the primary result.

## What did the decoder learn? (validation, epoch 100, fixed mask seed 303)

- **Removed directions are suppressed.** On removed PCs, the predicted energy is ≤ 0.01% of the original
  for D1–D4, and ≤ 1% for D5's PC9–10. The full, unprojected loss works as specified.
- **Retained contrasts are predicted better from spatial context.** R² improves on every shared PC, and more
  so as more PCs are removed:

  | PC | R² for A | R² for D2 | R² for D4 |
  |---|---:|---:|---:|
  | 4 | 0.694 | 0.712 | — |
  | 6 | 0.538 | 0.601 | 0.604 |
  | 8 | 0.587 | 0.645 | 0.653 |
  | 9 | 0.158 | 0.549 | 0.579 |
  | 10 | −0.282 | 0.337 | 0.454 |

  (D4 removes PC4, so it has no PC4 score.)
- **The baseline under-fits the residual.** PC4–10 hold 1.55% of hidden-pixel variance, but 5.6% of A's
  squared reconstruction error lies there, on every seed.

## Answers to the plan's two questions

1. **Did suppressing dominant PCs improve frozen transfer consistently?** No.
   - D2's gain is +0.22 pp on validation, with the sign changing across seeds, and −1.18 pp on test.
   - Masks that remove more PCs are consistently worse.
2. **Did the model get better at predicting retained spectral contrasts from spatial context?** Yes, modestly
   but consistently. R² on PC4–10 rises with each additional removed PC.

   That gain in reconstruction did not turn into better frozen features. Being better at predicting weak spectral
   contrasts does not make a better encoder in this setup.

## Validity and reproducibility

- **Runs and pairing.** All 18 runs (6 arms × 3 seeds) completed, with deterministic kernels. Within each seed,
  every arm had the same initial model (full-state hash), the same first batch every epoch, and the same input
  tensor. All arms have 3,296,832 parameters.
- **Probes.** Every validation and test probe fit converged.
- **Inputs.** The data caches, pixel sample (1,036,800 spectra from 16,200 images) and spectral fit hash-match
  pilot 01. All CPU acceptance tests passed before a GPU was allocated: projector algebra, explicit-PCA
  equivalence, alignment, perturbation, zero-predictor loss and tiny-batch tests
  ([`checks/`](../../results/03_fixed_pc_targets/checks/)).
- **Fresh A vs pilot 02.** The fresh A runs reproduce pilot 02's A exactly: 0.000 pp difference at every
  checkpoint, with bit-identical embeddings.
- **Initial state.** As the plan anticipated, the arms already differ at initialization, because the same
  prediction head meets targets of different energy. The initial normalized loss goes from 1.28 for A to 26.4
  for D4; the encoder gradient norm goes from 0.17 to 7.3. These are logged in `checks.json`.

## Deviations (all minor; none touch endpoints or rules)

- **Plan path.** The plan was saved at the suggested path `docs/plans/03_fixed_pc_targets.md`. Its original
  name was `03_pc_masked_targets.md`.
- **Checks.** The acceptance tests ran as a CPU job. There was no separate GPU checks job: GPU determinism was
  already established in pilot 02, and here it was confirmed by A's bit-identical reproduction.
- **Loss normalizer.** It is computed on the GPU in FP32 from the FP32 projector, as in the legacy raw path.
  This keeps A bit-identical to pilot 02. Its relative error against float64 is at most 5 × 10⁻⁷.
- **Decoder diagnostic precision.** The diagnostic forward pass runs in FP32 without autocast. Training used
  bf16 autocast.
- **Run order.** Arm order within a job was rotated by seed, for timing balance only. The runs are
  deterministic, so this does not affect scores.

## Cost

**0.732 of 1.5 GPU-hours**, over 4 GPU jobs on `hpda2_testgpu` (A100-SXM4-80GB), with no failed jobs.

| Job | GPU-hours |
|---|---:|
| A and D2 | 0.252 |
| D1 and D3 | 0.226 |
| D4 and D5 | 0.241 |
| Test extraction | 0.012 |

- **Training.** 121–139 s per 100-epoch run; peak memory 3.88 GiB.
- **CPU steps.** Checks, probes and the diagnostic used no GPU.

## Recommendation

**Close the fixed-PC target-filtering line on EuroSAT-Spatial.** Across three pilots, every change to the
spectral reconstruction target left frozen transfer within seed noise of raw-band targets or below it:
- PCA-3;
- Random-3;
- removal of 1–5 PCs.

The decoder diagnostic shows *why* filtering is not enough: the encoder does learn the residual contrasts
better, but those features do not help a linear probe here. A further study would need a different lever, not
another spectral cutoff.

## Reproduce

```bash
source jobs/env.sh
python -m pytest                       # includes tests/test_fixed_pc.py
python scripts/run_pilot03.py --dry-run
python scripts/run_pilot03.py          # checks -> pretrain -> verdict -> test -> report; resumes, skips done stages
```

Large artifacts (checkpoints, embeddings) are in `$SCRATCH_DLR/eo-pca-mae-data/runs/03_fixed_pc_targets/`.
