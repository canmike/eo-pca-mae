# Sentinel-2 PCA-MAE pilot 02: learning speed

> **Status: DRAFT for review. Do not execute.** Nothing in this plan runs until the status line says
> **APPROVED** with a date. Decisions waiting on the reviewer are listed in Section 9.

Drafted by a Claude agent (Claude Code), 2026-12-15, as a follow-up to
[pilot 01](01_pilot.md) ([memo](../results/01_pilot.md)).

> **Research question**
> With the pilot-01 setup unchanged (identical 10-band EuroSAT-Spatial inputs, model, schedule and budget per
> run), does reconstructing three global spectral PCs (B) make a frozen MAE encoder reach its probe performance
> in fewer pretraining epochs than reconstructing the raw bands (A)? Is any such speed-up specific to the PCA
> subspace, as opposed to any three-dimensional target (C)?

## 1. Why this pilot, and what it does not ask

Pilot 01 ran its efficiency test and found no signal: both arms first reached A's final score − 0.5 pp at
epoch 50. That test was too weak to settle the question. It used one pretraining seed and saved only five
checkpoints (0, 10, 25, 50, 100). Its target sat on the plateau of the learning curve, where the epoch at which
a curve first crosses it is unstable. The single seed even hints that B starts *slower*: at epoch 10, A was at
79.42 and B at 76.72. On the coarse grid, B's average validation macro-F1 over epochs 0–50 was 0.78 pp below A's.

Pilot 02 measures the learning curves densely, on three seeds, with the random-projection control included from
the start. It answers only the speed question.
- **Final accuracy** stays pilot 01's question. Pilot 02 reports the pilot-01 verdict rules re-applied on three
  seeds, as an update of that provisional verdict (Section 7).
- **Few-shot (100-shot) behaviour** is a pre-registered secondary endpoint. It can motivate a later pilot but
  does not decide this one.

## 2. Design

| Item | Value |
|---|---|
| Arms | A · Raw, B · PCA-3, C · Random-3. Projections, loss normalization and every other setting are identical to pilot 01. D is not part of this pilot. |
| Seeds | Pretraining seeds 42, 43, 44 for every arm: nine runs. There is no adaptive spend order; all nine runs are the design. |
| Checkpoints | Every 5 epochs: 0, 5, 10, …, 100 (21 per run), plus the resumable latest state. |
| Arm order in a job | One GPU job per seed. Arms run one after another in rotated order: 42 → A B C, 43 → B C A, 44 → C A B. This balances any warm-GPU effect on measured time. |
| Determinism | `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. If an operation has no deterministic kernel, or throughput falls by more than 30% against the pilot-01 benchmark, switch it off for every arm and record why. |
| Evaluation | Pilot-01 Section 6 unchanged: frozen encoder, mean-pooled final tokens, same probe and settings. All-label probe plus 10- and 100-shot probes (sample seeds 101–105) at all 21 checkpoints, on train → val. |
| Test split | Used once, after the validation verdict is saved (Section 6). The split was used once already, in pilot 01. |
| Budget | 1.0 GPU-hour cumulative, failed and smoke jobs included. The estimate is 0.4–0.55 GPU-h (Section 8). |

Everything else is inherited unchanged from pilot 01 (configs/pilot.yaml): data, splits, cached arrays, spectral
fit, model, optimizer, learning-rate schedule, masks, flips and keyed random streams. Before any pretraining,
verify that the data caches and `spectral.npz` hash to the values recorded in `results/01_pilot`. Do not refit or
re-sample anything.

## 3. Endpoints (fixed before training)

Notation:
- $F_{X,s}(e)$: all-label validation macro-F1 (%) of arm X, seed s, epoch e.
- $U_s = F_{\cdot,s}(0)$: the untrained score, shared by all arms within a seed.
- All values unrounded.

**Primary: early learning-curve area.**
$\mathrm{AULC}_{X,s} = \frac{1}{50}\int_0^{50} F_{X,s}(e)\,de$, computed with the trapezoid rule on
e = 0, 5, …, 50. It is the average probe score over the first half of training.

Define $\Delta_{X,s} = \mathrm{AULC}_{X,s} - \mathrm{AULC}_{A,s}$. The primary quantity is the mean over seeds of
$\Delta_{B,s}$, with every seed reported. Because the untrained score is shared within a seed, this equals the
difference in learning *gain* over the first half. It uses all eleven checkpoints, so it is robust where a
single crossing is not.

**Secondary (reported, do not decide the verdict):**
1. **Epochs to target on the dense grid.**
   - Pilot-01 target: $T_s = F_{A,s}(100) - 0.5$. Report the first checkpoint where each arm reaches it, and
     pilot 01's qualification rule (reached by epoch 50, earlier than A, finishes at or above $T_s$).
   - 90%-of-gain target: $G_s = U_s + 0.9\,(F_{A,s}(100) - U_s)$. Report the first checkpoint at or above it.
2. **Wall-clock.** For each target, report the measured training time at the first qualifying checkpoint for each
   arm, and the ratio B/A. Claim a twofold wall-clock speed-up only if B reaches the target in at most half of
   A's measured time, on every seed.
3. **100-shot.** The early-AULC difference and the epoch-100 difference of 100-shot macro-F1, each the mean over
   the five label draws, per seed.
4. **Final accuracy.** Pilot 01's verdict table applied to the three seeds (Section 7).

## 4. Implementation (reuse pilot-01 code; record deviations)

- A separate config `configs/pilot02.yaml`:
  - results in `results/02_efficiency/`;
  - runs in `<data_root>/runs/02_efficiency/<arm>_s<seed>/`, never in pilot 01's run folders;
  - job prefix `p02-`.
- Scripts gain a `--config` option. Defaults keep pilot 01 reproducible as committed.
- Decision code: AULC, epochs-to-target and the Section 5 table, with unit tests on hand-made curves covering
  every row of the table.
- Required checks before the long runs. Run them in one short test-partition job:
  1. All pilot-01 checks, re-run.
  2. Deterministic mode: run 2 epochs twice and require bit-identical weights.
  3. Throughput with deterministic mode, against the pilot-01 benchmark.
  4. The 21 checkpoints and their embeddings are written and readable.
- **Reproducibility check against pilot 01.** Pilot-02 A_s42 and B_s42 use the same seed and code path, apart
  from deterministic mode.
  - Report their scores at epochs 0, 10, 25, 50 and 100 next to pilot 01's.
  - Epoch 0 must match exactly.
  - Larger gaps measure pilot 01's run-to-run noise. Flag any gap above 1.0 pp; this does not change the verdict.

## 5. Decision rules (validation; first applicable row)

| Condition | Decision |
|---|---|
| Any of the nine runs missing or invalid, the pairing check fails, or $F_{A,s}(100) \le U_s$ at any seed | **INCONCLUSIVE**. State what needs fixing. |
| mean $\Delta_B$ < 0.5 pp | **NO-GO** on learning speed. If mean $\Delta_B \le -1.0$ pp with all three seeds negative, also state that **B learns slower**. |
| mean $\Delta_B$ in [0.5, 1.0) pp, or any seed with $\Delta_{B,s} \le 0$ | **REPLICATE**. The signal is weak or unstable. |
| mean $\Delta_B \ge 1.0$ pp, all seeds > 0, and mean $(\mathrm{AULC}_B - \mathrm{AULC}_C)$ < 0.5 pp | **REDIRECT**. Compact targets may speed up learning, but not specifically PCA. One random projection is a limited control. |
| mean $\Delta_B \ge 1.0$ pp, all seeds > 0, and mean $(\mathrm{AULC}_B - \mathrm{AULC}_C) \ge 0.5$ pp | **GO** on learning speed. State it in epochs; claim wall-clock only under Secondary 2. |

These are practical screening thresholds, not significance tests. With three seeds, only consistent effects can
pass. Save the verdict, the run list and the hash of this table before any test embedding exists.

## 6. Final test check

1. Run one test pass covering all nine runs at every checkpoint up to epoch 50, plus epoch 100. Use the frozen
   probe settings.
2. If the verdict is GO or REDIRECT and the mean test $\Delta_B \le 0$, downgrade it to **REPLICATE**.
3. Report the test values of every endpoint next to the validation values, in separate tables.
4. Never upgrade a result, tune anything, or re-run because of test outcomes.

## 7. Updating the pilot-01 verdict (secondary)

Apply pilot 01's Section 7 verdict table unchanged to the epoch-100 all-label validation scores of A, B and C
at seeds 42–44, then pilot 01's test check. Report the result as an *update of the provisional pilot-01
verdict*, labelled as coming from pilot-02 runs. It does not affect the pilot-02 decision.

## 8. Budget and order of work

| Step | Where | Estimate |
|---|---|---:|
| Code, config, tests, hash checks | CPU / login | — |
| Checks + determinism + throughput | GPU, test partition | 0.03 GPU-h |
| Seed 42, then 43, then 44 (A, B, C each) | GPU, one job per seed | 0.11–0.17 GPU-h each |
| Probes: about 2,100 fits on validation | CPU | — |
| Validation verdict, then test extraction | GPU | 0.01 GPU-h |
| Test probes, test check, report, memo | CPU / login | — |
| **Total** | | **≈ 0.4–0.55 GPU-h** |

How the estimates were derived:
- They come from pilot 01's measured job: 254 s for two arms, so about 120 s of allocation per 100-epoch arm.
- Dense extraction adds about 0.7 s per checkpoint.
- The upper end allows deterministic mode to cost up to 1.5×.
- These are estimates, not measurements.

Run the seeds strictly one after another, one GPU at a time. If the budget runs short, which is not expected,
finish complete seeds (A, B and C together) before starting the next. Report missing seeds as unrun; a verdict
then needs all three seeds, otherwise it is INCONCLUSIVE. Use whichever GPU partition starts first, as in
pilot 01 (deviation 2).

## 9. Open decisions for the reviewer

Each item has a recommended default. Change any of them before approval.

1. **Primary endpoint.** Early AULC (recommended: uses all checkpoints and is stable on plateaus). The
   alternative is epochs-to-target at the 90%-of-gain target.
2. **Thresholds.** Mean AULC gain ≥ 1.0 pp with all seeds positive for GO, and B − C ≥ 0.5 pp. For scale, the
   whole pretraining gain over the untrained encoder in pilot 01 was +4.75 pp, and B − A on the coarse grid was
   −0.78 pp.
3. **C at every seed.** Recommended. It adds three runs (about 0.12 GPU-h) and is what makes GO or REDIRECT
   decidable without another round.
4. **Deterministic algorithms.** Recommended, given the reproducibility requirement. It costs some throughput,
   and B/A timing ratios stay fair because every arm runs under the same mode.
5. **Checkpoint spacing.** Every 5 epochs (recommended). Every 2 epochs costs little more GPU time but about
   2.5× the probe fits and storage.
6. **Second use of the test split.** One pass after the verdict (recommended). The alternative is to report
   validation only.
7. **Budget cap.** 1.0 GPU-h.

## 10. What to return

Same as pilot 01, Section 8, plus:
- Dense learning curves (all-label and 100-shot) against epoch and measured time, with each seed shown.
- A per-seed table of AULC, epochs-to-target and time ratios.
- The pilot-01 reproducibility comparison.
- The updated pilot-01 verdict (Section 7).
- A memo `docs/results/02_efficiency.md` that leads with the speed verdict and its strongest number.
