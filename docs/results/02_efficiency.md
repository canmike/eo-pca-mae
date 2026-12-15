# Pilot 02 decision memo: does the PCA-3 target make a Sentinel-2 MAE learn faster?

Written by a Claude agent (Claude Code), 2026-12-15. Plan: [docs/plans/02_efficiency.md](../plans/02_efficiency.md)
(approved 2026-12-15 with the Section 9 defaults). Evidence: [`results/02_efficiency/`](../../results/02_efficiency/)
(tables in [`summary.md`](../../results/02_efficiency/summary.md)).

## Verdict: **NO-GO** on learning speed

Over the first 50 epochs, the PCA-3 target (B) learned **more slowly** than raw bands (A) on validation, on every
seed. The early learning-curve area (AULC), meaning the average validation macro-F1 over epochs 0–50, was lower
for B by:

| Seed | 42 | 43 | 44 | **Mean** |
|---|---:|---:|---:|---:|
| B − A, early AULC | −0.63 pp | −0.64 pp | −0.90 pp | **−0.72 pp** |

The plan needed at least +0.5 pp to avoid NO-GO and at least +1.0 pp on every seed for GO. B also showed no
specific advantage over the random 3-D target (C): B − C averaged −0.34 pp. The "B learns slower" flag (≤ −1.0 pp
on every seed) was not reached.

**Conflicting test result.** In the single test pass, made after the verdict was saved, the sign flips: B − A was
**+0.60 pp** on average (+1.12, −0.17 and +0.84 per seed). The rules only ever downgrade from test, so the verdict
stays NO-GO. Taken together, validation and test show that any speed difference between the two targets is
**below about 1 pp**, and that its direction depends on the held-out region. That is not a usable speed
advantage.

## Evidence (measured; validation unless noted)

| Seed | Untrained | AULC A | AULC B | AULC C | Final A | Final B | Final C |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 76.61 | 79.84 | 79.21 | 79.25 | 81.36 | 80.94 | 82.02 |
| 43 | 76.85 | 80.05 | 79.41 | 80.39 | 82.08 | 82.35 | 81.88 |
| 44 | 78.13 | 80.44 | 79.54 | 79.56 | 82.49 | 80.36 | 81.41 |

All values are all-label macro-F1 in %; Final = epoch 100. AULC is a trapezoid mean over checkpoints 0, 5, …, 50.

![dense curves](../../results/02_efficiency/figures/curves_val.png)

**Epochs to reach A's final score − 0.5 pp** (secondary; dense grid; "never" = not reached in 100 epochs):

| | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| A | 40 | 40 | 45 |
| B | 35 (time ratio 0.85) | 70 (1.63) | never |
| C | 45 | 40 | never |

B qualified as faster on none of the three seeds. The 90%-of-gain target gives the same epochs. Test values are
in `summary.md`.

**Wall-clock.** Every arm took 130–140 s of measured training per 100 epochs. The smaller output head gives no
time saving at this model size, so epoch counts and time agree.

**100-shot (secondary).** B − A at epoch 100 was +1.58, −1.08 and −0.97 pp. The few-shot lead seen in pilot 01
(seed 42) **did not replicate** on seeds 43 and 44.

## Secondary results

- **Pilot 01 update.** Pilot 01's rules were applied unchanged to the three seeds, on its own checkpoint grid.
  - Final validation B − A was −0.43, +0.27 and −2.13 pp (mean −0.76); B − C averaged −0.56 pp.
  - The rule outcome is **REPLICATE**: the sign changes across seeds, and there is no consistent speed signal.
    The test check also gives REPLICATE (test B − A +0.40, −0.51 and +0.50 pp).
  - In plain terms, final accuracy also shows no consistent difference between A and B. Pilot 01's provisional
    NO-GO is now a "differences flip sign" result, and no seed favours B by 0.5 pp or more on both splits.
- **Reproducibility.** The seed-42 runs of pilot 02, with deterministic kernels on, reproduce pilot 01's seed-42
  scores **exactly**: a maximum difference of 0.000 pp at epochs 0, 10, 25, 50 and 100, for all labels and few-shot.
  Deterministic reruns were also bit-identical in the checks job. Re-running the pipeline gives the same numbers.
- **Inputs.** The data caches, pixel sample and spectral basis hash-identically to pilot 01. Pairing (shared body,
  identical B/C heads, identical batches every epoch) held at every seed. All 2,079 validation fits and all test
  fits converged.

## Cost

**0.425 of 1.0 GPU-hours**, over 5 GPU jobs, all on `hpda2_testgpu` (A100-SXM4-80GB, one GPU at a time):

| Job | GPU-hours |
|---|---:|
| Checks | 0.022 |
| Seed 42 | 0.130 |
| Seed 43 | 0.132 |
| Seed 44 | 0.132 |
| Test extraction | 0.009 |

`hpda2_compute_gpu` was again predicted to start only days later. Deterministic kernels cost about 10% throughput
(the limit was 30%).

One failed CPU job: the first validation probe run looked for the few-shot manifest in the wrong folder. It was
fixed to reuse pilot 01's manifest, as the plan requires, and resubmitted. It used no GPU time.

## Caveats

- Only three seeds. The thresholds are screening rules, not significance tests.
- Validation and test cover different longitude bands, with very different class mixes. They disagree on the
  sign of the speed difference, so the effect is smaller than the shift between regions.
- The scope is unchanged from pilot 01: EuroSAT-Spatial, a ~3 M-parameter MAE, 100 epochs. With standardized
  bands, 97.9% of arm A's target energy already lies in the PC1–3 subspace, so the two objectives are nearly the
  same. This setup was unlikely to separate them, and it did not.

## Recommendation

**Stop pursuing PCA-3 targets as a learning-speed device in this formulation.** Across two pilots, the PCA-3
target matched raw bands on every endpoint, to within noise:
- final accuracy;
- few-shot performance;
- epochs to target;
- wall-clock time.

A further test would only be informative in a setup where the targets actually differ, and that is a new
research question rather than a replication. Two examples:
- a raw-band loss that is not dominated by PC1–3, such as unstandardized reflectance;
- a much larger model and pretraining budget, on a multi-region Sentinel-2 corpus.

## Reproduce

`python scripts/run_pilot02.py`. It needs pilot 01's prepared data (`python scripts/run_pilot.py --until prep`).
See the README.
