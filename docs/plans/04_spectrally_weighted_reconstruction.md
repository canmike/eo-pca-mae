# Pilot 04 · Spectrally weighted reconstruction for Sentinel-2 MAE

[canmike/eo-pca-mae](https://github.com/canmike/eo-pca-mae) · `docs/plans/04_spectrally_weighted_reconstruction.md` · 16 December 2026

> **Research question**  
> Does giving low-variance spectral PCs more weight early in pretraining, then returning to ordinary pixel MSE, make a frozen Sentinel-2 encoder useful sooner while preserving its final geographic transfer?

**Assignment for the agent.** Implement, test, run and evaluate this pilot in the existing PyTorch repository. Deliver a reproducible decision memo. Use the existing environment, data, job wrappers and authorized compute. Handle routine implementation choices independently. Preserve Pilots 01–03 and record any deviations.

| Decision | Specification |
|---|---|
| Primary comparison | **W5 versus A**. Start with stronger supervision of low-variance PCs and decay to uniform weighting. |
| Main static comparison | **W2 versus A**. Moderate inverse weighting throughout training. |
| Primary endpoint | Paired difference in normalized area under the all-label validation macro-F1 curve over epochs 0–50. |
| Final performance safeguard | Mean epoch-100 macro-F1 no more than 0.5 percentage points (pp) below A. |
| Design | Six arms × three paired seeds × 100 epochs. Freeze the design before training. |
| Cost | Target 0.75–1.0 A100 GPU-hours. Default ceiling 1.5 GPU-hours including evaluation and failed jobs. |

## 1. Evidence and hypothesis

[Pilot 02](../results/02_efficiency.md) found no consistent speed benefit from predicting three PCs. In [Pilot 03](../results/03_fixed_pc_targets.md), removing PC1–2 from the target (D2) improved early full-label validation scores on every seed. The gain faded by epoch 50. At epoch 100, D2 averaged +0.22 pp on validation and −1.18 pp on the geographic test split. Removing PC1–3 or more hurt transfer on every seed on both splits.

The table below is a retrospective calculation from the [Pilot 03 probe rows](../../results/03_fixed_pc_targets/metrics/probe_val.csv). All values are paired D2 minus A in pp.

| Validation measure | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| Epoch 10 | +1.81 | +2.36 | +1.71 | +1.96 |
| Epoch 25 | +2.00 | +1.48 | +1.01 | +1.50 |
| Epoch 50 | +1.23 | −1.12 | −0.02 | +0.03 |
| Normalized area, epochs 0–50 | +1.56 | +0.90 | +0.83 | +1.10 |

The retrospective calculation uses Pilot 03 checkpoints 0, 10, 25 and 50 with trapezoidal integration over their actual spacing. Its test probes covered epoch 100 only. The analogous early 10-shot validation difference averaged −1.07 pp. The [initial batch checks](../../results/03_fixed_pc_targets/checks/checks.json) also showed a 7.4-fold difference in encoder gradient norm between D2 and A. Treat the early advantage as a hypothesis. Its geographic generality and mechanism are unresolved.

**Hypothesis.** Stronger early penalties on weaker spectral contrasts may improve early features. Restoring uniform supervision may preserve the information lost under permanent removal. PCA orders total variance. It does not identify sensor noise, task relevance or prediction difficulty. Better [per-PC reconstruction](../../results/03_fixed_pc_targets/diagnostic/per_pc.csv) alone cannot establish a representation benefit.

**Why these weights?** Holding the epoch-100 A predictions fixed and pooling the three seeds’ squared errors, PC4–10 account for 5.6% of squared output-gradient energy under A. The same errors would give them about 33% under W2 and 77.7% under W3 using the formula in Section 6. These are counterfactual loss calculations. Training will change the errors. W2 tests a moderate shift, W3 a strong one, and W5 relaxes the strong setting as training progresses.

## 2. Experiment matrix

Use one-based indices, PC1 having the largest training eigenvalue. Run a fresh A and all five treatments for pretraining seeds **42, 43 and 44**. Start each run from scratch. Pair all six arms within a seed, including decoder initialization.

| Arm | Exponent at start | Halfway | End | Question |
|---|---:|---:|---:|---|
| A | 0 | 0 | 0 | How fast does the original raw-band MAE learn? |
| W1 | +0.50 | +0.50 | +0.50 | Does emphasizing high-variance PCs help? |
| **W2** | −0.25 | −0.25 | −0.25 | Is moderate static reweighting sufficient? |
| W3 | −0.50 | −0.50 | −0.50 | What happens if strong inverse weighting persists? |
| W4 | 0 | −0.25 | −0.50 | Does gradually increasing low-variance supervision help? |
| **W5** | −0.50 | −0.25 | 0 | Does starting with low-variance emphasis and relaxing it help? |

W4 and W5 reverse the same sequence of weights. The midpoint is the continuous schedule value. With an even number of updates the two central steps straddle it. Keep W1–W5 fixed regardless of interim results. Exclude hard PC removal, adaptive feedback, additional exponents, alternative bases and new model variants from this pilot.

## 3. Reconstruction objective

**Only the loss changes.** Feed the same ten standardized bands to the encoder at visible patches. Predict the same ten original standardized band values at hidden pixels. Keep every component in the target. Pilot 03 penalized nonzero predictions in removed directions. Here every coefficient is positive and the reference is always the original spectrum. Apply PCA along the band axis of each hidden pixel's prediction error. Never project the whole 640-dimensional patch vector or use a filtered image as ground truth.

Reuse [Pilot 01's training-only spectral fit](../../results/01_pilot/spectral/spectral_fit.json), fitted on 1,036,800 spectra from 16,200 training images. Verify the pixel sample hash, band order and standardization. Let $U$ contain the ten orthonormal eigenvectors as columns and $\lambda_i$ be their descending eigenvalues for the standardized training covariance $\Sigma$. Check $U^\top\Sigma U=\mathrm{diag}(\lambda)$ and $\sum_i\lambda_i\approx10$. Use this basis, ordering and scale everywhere. Never refit on a batch, scene or held-out split.

For optimizer update $k=0,\ldots,T-1$, set $t=k/(T-1)$ and $s(t)=(1-\cos(\pi t))/2$. The dynamic exponents are

$$
\alpha_{W4}(t)=-0.5s(t),\qquad
\alpha_{W5}(t)=-0.5[1-s(t)].
$$

Use the full 100-epoch update count, including warmup. Advance once per completed optimizer update, preserving the global counter on resume. The learning-rate schedule stays unchanged. Compute the weights and energy normalizer at every update, including during warmup.

$$
\epsilon=0.01\,\bar{\lambda},\qquad
w_i(k)=(\lambda_i+\epsilon)^{\alpha(k)},\qquad
c_i(k)=\frac{w_i(k)}{\sum_j w_j(k)\lambda_j}.
$$

With $M$ the set of spatially hidden pixels, use

$$
\mathcal L_k=\frac{1}{|M|}\sum_{p\in M}\sum_{i=1}^{10}
c_i(k)\left[u_i^\top(\hat x_p-x_p)\right]^2.
$$

The floor stabilizes the weights. Use the original eigenvalues in the denominator. The sum over PCs already includes the band normalization. Avoid a further division by ten. Apply $c_i$ to the **squared** error. Scaling residuals before squaring requires $\sqrt{c_i}$.

A model that predicts zero has expected normalized loss one under the training covariance. It does not equalize gradient norms or optimizer updates. For A, keep the original code path to reproduce the baseline. Verify the weighted implementation at $\alpha=0$ independently against A.

### Reference implementation

Precompute the small coefficient table once per run in float64 on CPU. Move the table and basis to the training device as fixed FP32 tensors. Retain the float64 table for audit.

```python
import numpy as np

def coefficients(eigenvalues, arm, total_updates):
    lam = np.asarray(eigenvalues, dtype=np.float64)
    assert total_updates >= 2 and lam.shape == (10,)
    assert np.all(lam > 0) and np.all(np.diff(lam) <= 0)
    t = np.arange(total_updates, dtype=np.float64) / (total_updates - 1)
    w4 = -0.25 * (1.0 - np.cos(np.pi * t))
    if arm == "W4":
        alpha = w4
    elif arm == "W5":
        alpha = w4[::-1].copy()
    else:
        alpha = np.full_like(t, {"A": 0.0, "W1": 0.5,
                                 "W2": -0.25, "W3": -0.5}[arm])
    w = (lam[None, :] + 0.01 * lam.mean()) ** alpha[:, None]
    c = w / (w @ lam)[:, None]
    return alpha, c
```

For the existing pixel-major patch layout, `x` is the augmented standardized target shaped `[B, 64, 64, 10]`, `pred` is the spatially restored decoder output `[B, 64, 640]`, and `hidden` is a Boolean `[B, 64]` mask with `True` for hidden patches. Verify layout against the repository's patchifier. Use the following computation outside mixed-precision autocast.

```python
def weighted_loss(pred, x, hidden, U, c, k):
    target = x[hidden].float()
    output = pred[hidden].float().reshape_as(target)
    error_pc = (output - target) @ U
    return (error_pc.square() * c[k]).sum(dim=-1).mean()
```

Keep gradients through the full prediction. With the stored spectrum, the PC10-to-PC1 weight ratios for W1, W2 and W3 should be approximately 0.04293, 4.826 and 23.291. Recompute from the fit.

## 4. Matched protocol

Read [setup](../SETUP.md), [Pilot 02](02_efficiency.md), [Pilot 03](03_fixed_pc_targets.md), their resolved configs, runners and probe code. Reuse the working raw A path, Pilot 02's dense probe machinery and Pilot 03's paired ten-band runs. If a summarized default differs from the implementation, verify against the successful A runs and document the resolution.

| Setting | Fixed choice |
|---|---|
| Dataset | EuroSAT-Spatial longitude split. 16,200 train, 5,400 validation, 5,400 test. Reuse manifests and hashes. |
| Band order | B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12. Global per-band training standardization. |
| Spatial task | 64 × 64 images, 8 × 8 patches, mask 48 of 64 positions per image across all bands. Same flips as A. |
| Architecture | ViT-MAE, six encoder blocks of width 192, two decoder blocks of width 128, 640 outputs per patch. 3,296,832 parameters. |
| Optimizer | Batch 256, drop last, AdamW with betas (0.9, 0.95), weight decay 0.05, peak LR 1.5e−4, 10 warmup epochs then cosine decay. Preserve baseline parameter groups and clipping behavior. |
| Training | 100 epochs, 63 updates per epoch, 6,300 updates. Verify against the loader. Deterministic kernels, BF16 model autocast as in A, FP32 loss. |
| Pairing | Identical initial model and head, training examples, ordering, augmentations, masks, optimizer settings and step counts within each seed. |
| Checkpoints | Epoch 0 before updates, then 5, 10, …, 100. Save a resumable state and preserve access to the decoder at diagnostic epochs. |

Use separate random streams for diagnostics and training. Hash the initial full state and paired sample, augmentation and mask schedules. Check identical first predictions across all arms of a seed. Make checkpoint extraction and diagnostic passes side-effect free. Restore RNG, sampler, learning-rate scheduler, optimizer and update counter on resume.

## 5. Acceptance tests before full training

Run existing tests and add the following checks. Use CPU for algebra and small fixtures. Use a short deterministic device check if needed. Reset all model, optimizer and RNG state afterward. Save numerical results and tolerances.

1. **Identity.** Check the $\alpha=0$ loss, prediction gradients and encoder gradients against raw A on an identical fixed batch. Match parameter counts, targets, initial predictions and patch order. Use FP32 outside autocast and justify tolerances, for example `rtol=1e-5, atol=1e-6` for loss and prediction gradients.
2. **Quadratic form.** For random residuals verify agreement with $r^\top U\,\mathrm{diag}(c)\,U^\top r$ in float64. Verify invariance to eigenvector sign flips. With one hidden pixel perturbed by $\delta u_i$ from a perfect prediction, the loss must increase by $c_i\delta^2/|M|$. A visible-only perturbation must have no effect.
3. **Schedules.** Check positivity, finiteness, $\sum_i c_i\lambda_i=1$, endpoint exponents, monotonicity and the expected ratios. Verify `c_W4[k] == c_W5[T-1-k]` within float64 tolerance for all steps. An interrupted and resumed fixture must reproduce the next coefficients, learning rate, masks and updates.
4. **Optimization.** Verify near-unit zero-predictor loss on a representative training sample and finite gradients. Overfit a fixed tiny batch with fixed masks and coefficients held at each tested exponent. Compare common unweighted MSE as well as the training objective. A changing objective alone can create apparent improvement.
5. **Decision code.** Test an identical pair, a synthetic constant 1 pp curve difference in the integrator, one failing seed, exact threshold boundaries, missing checkpoints, final-score regression and a test downgrade. Check that the test stage cannot run without a valid saved validation decision.

## 6. Evaluation

### Primary endpoint

At every five-epoch checkpoint, evaluate the frozen encoder on unmasked, unfiltered images without augmentation. Mean-pool all 64 final normalized patch tokens. Use the existing CPU probe with training-only standardization, L2 multinomial logistic regression, `C=1`, `lbfgs`, `max_iter=2000` and no class weights. Check convergence and use the same ten-class ordering throughout. Reuse a fitted probe across splits for the same training features and support set.

Let $F_{r,s}(e)$ be the all-label validation macro-F1 **in percent** for arm $r$, pretraining seed $s$ and epoch $e$. Define the normalized area under the learning curve (AULC) by trapezoidal integration.

$$
Q_{r,s}=\frac{5}{50}\left[\frac{F_{r,s}(0)+F_{r,s}(50)}{2}+
\sum_{j=1}^{9}F_{r,s}(5j)\right].
$$

For each seed compute $d_s=Q_{W5,s}-Q_{A,s}$ and $g_s=F_{W5,s}(100)-F_{A,s}(100)$. Report each difference, its across-seed mean and sample SD in pp. Use full precision for decisions. The endpoint includes the shared untrained encoder. Do not select the best epoch, shorten a schedule or replace a missing score with interpolation.

### Supporting outcomes

- **Timing.** Plot all-label macro-F1 against epochs and cumulative training seconds. Measure synchronized training time consistently, excluding extraction, probes, checkpoint I/O and queue delay. Report end-to-end allocation time separately. For each seed, fix the validation threshold at A's epoch-100 F1 minus 0.5 pp. Report the first observed checkpoint and seconds at which each arm reaches it, or `unreached`. Report the time ratio $T_{A}/T_{r}$ only for reached, positive-time pairs. Report how many seeds reach the threshold in both arms. An epoch-based gain alone cannot support a wall-clock speed claim.
- **Final quality.** At epoch 100 report all-label macro-F1, accuracy, per-class F1 and confusion matrices. Compare fresh A against Pilot 03 at common checkpoints and against Pilot 02 on the dense grid. A's validation F1 at epoch 100 was 81.36, 82.08 and 82.49% for seeds 42–44. Investigate unexpected drift before interpreting deltas. Use fresh A for decisions.
- **Label budget.** Report 10-shot and 100-shot validation AULC and epoch-100 scores. Reuse the five nested support draws per class, seeds 101–105. Fit the scaler on the selected training examples. For AULC, use the same epochs 0–50 grid as the full-label probe. Average draws within each pretraining seed before pairing. Report disagreement with full-label results.
- **Contrasts.** Show every treatment versus A, then W5 minus W2 (static alternative), W5 minus W3 (relaxation versus persistent emphasis) and W5 minus W4 (direction). Compare early AULC and final F1 for each. Include the same absolute scores and paired differences on the geographic check.

W4 and W5 sum to the same total coefficient **per PC over the full run** because one reverses the other. The first 50 epochs have different exposure. Learning rates, errors and optimizer states also vary with time. W2 matches the midpoint exponent. The nonlinear weight function gives it a different coefficient vector from the time average of W4 or W5. Also log the sum of each coefficient times the learning rate over all updates to document interaction with cosine decay. Interpret these contrasts as a comparison of practical schedules. A W5 gain over A alone cannot establish that scheduling beats static weighting.

### Reconstruction and optimization diagnostics

Use validation checkpoints **0, 10, 25, 50 and 100**. Reuse Pilot 03's deterministic mask generator, seed 303, one 75% mask per validation image in manifest order, no augmentation, FP32 diagnostic pass. Save the mask hash. For each checkpoint use coefficients from its last completed update, or the first update at epoch 0.

On masked pixels compute $z_{pi}=u_i^\top x_p$, $\hat z_{pi}=u_i^\top\hat x_p$ and $S_i=\sum_p(\hat z_{pi}-z_{pi})^2$. Aggregate sums over all images before forming ratios. For each PC report

$$
R_i^2=1-\frac{S_i}{\sum_p(z_{pi}-\bar z_i)^2},\qquad
L_i=\frac{c_i S_i}{\sum_j c_j S_j},\qquad
G_i=\frac{c_i^2 S_i}{\sum_j c_j^2 S_j}.
$$

Report the common unweighted ten-band masked MSE and the shares $L_i$ of loss and $G_i$ of squared **output** gradient. Aggregate shares for PC1–2, PC3, PC4–8 and PC9–10. Preserve all ten values and negative $R^2$. Output-gradient shares describe the decoder prediction space. Measure encoder gradients directly.

On the shared first training batch and at fixed intervals such as the first update of each epoch, log the exponent, weight range, learning rate, unweighted MSE, weighted loss, prediction energy and pre-clipping encoder and decoder gradient norms. Record clipping frequency if active and, where feasible, the encoder update norm relative to its parameter norm. Keep logging overhead matched. Do not rescale gradients or tune learning rates by arm in response to these traces.

## 7. Prespecified decisions

Apply the following rules **in order** to W5 versus A. These are practical screening thresholds for three paired seeds on an already studied dataset. Report individual seeds so readers can judge variability. Avoid significance claims. A GO warrants independent replication.

| Validation condition | Verdict |
|---|---|
| Broken pairing, leakage, unresolved baseline failure, nonconverged primary probes or incomplete primary pairs | **INCONCLUSIVE**. Repair and rerun affected pairs within budget. |
| Mean final difference $\bar g < -0.5$ pp | **NO-GO**. The final performance safeguard failed. |
| Mean early difference $\bar d \ge 1.0$ pp and all three $d_s>0$ | **GO**. |
| Otherwise, $\bar d \ge 0.5$ pp and at least two $d_s>0$ | **REPLICATE**. |
| Otherwise | **NO-GO**. |

**Static and exploratory arms.** Apply the same summary and safeguards to W2 as the prespecified static comparison. W1, W3 and W4 are exploratory. Flag any secondary arm meeting the full GO screen as a replication candidate, keeping the W5 verdict separate. Never promote the best arm after seeing the results. Few-shot, decoder and timing diagnostics cannot rescue the primary verdict.

**Geographic check.** Write an immutable validation record with the decision, per-seed scores, exact checkpoint list, support IDs, probe settings, code revision and config/rule hashes before extracting Pilot 04 test features or evaluating test labels. For each valid completed arm, run one locked test stage with all-label probes at **0, 5, …, 50 and 100**, plus both few-shot budgets at epoch 100. Compute test AULC on the same grid. Do not tune, select checkpoints or restart training based on test outcomes.

A validation GO becomes REPLICATE if mean test AULC gain is below +0.5 pp, fewer than two paired test AULC gains are positive, or mean test epoch-100 F1 falls by more than 0.5 pp. Apply the same confirmation check to secondary candidates. Test can only weaken a recommendation. If a positive result lacks the full geographic check, report it as unconfirmed and withhold a final GO. For a validation REPLICATE, retain that label and flag a failed geographic check. Report validation and test separately. The geographic split has been used in earlier pilots, so it cannot serve as independent replication.

**Next action.** If the primary screen and geographic check pass, replicate on fresh geography or another S2 task. If a static treatment also passes both checks and matches or exceeds W5's mean validation AULC, prioritize the simpler treatment in replication. For a REPLICATE with favorable geographic results, recommend fresh paired seeds with the same locked settings. If no arm shows a consistent improvement, close spectral weighting on this setup. Do not launch another sweep or an adaptive curriculum as part of this assignment.

## 8. Execution and handoff

Extend the project with `configs/pilot04.yaml`, `scripts/run_pilot04.py`, tests, `results/04_spectrally_weighted_reconstruction/` and `docs/results/04_spectrally_weighted_reconstruction.md`. Adapt internal module names to the repo. Keep large artifacts under the existing scratch root, namespaced by pilot, seed and arm. Preserve earlier artifacts and results.

1. Inspect `scripts/run_pilot02.py` and `scripts/run_pilot03.py`, prepare missing caches through the existing pipeline, verify hashes and confirm the inherited config. Save the resolved configuration, arm definitions, full coefficient schedules, decision rules, code revision and any uncommitted diff before training.
2. Implement the following commands at the repository root in the existing environment. The dry run must print the stage dependencies, run grid, paths and resource estimate without submitting jobs.

   ```bash
   source jobs/env.sh
   python -m pytest
   python scripts/run_pilot04.py --dry-run
   python scripts/run_pilot04.py
   ```

3. Make the final command idempotent. Validate manifests before skipping finished work. Resume only matching runs. Execute checks, pretraining, validation extraction, probes, diagnostics, validation lock, geographic check and reporting in that order, allowing safe overlap of CPU work. Monitor through completion and fix recoverable errors.
4. Use one A100 at a time. Prioritize **A/W5**, then **W2/W3**, then **W4/W1** across all paired seeds. Rotate order within pairs by seed. Group short runs within queue limits. Release GPUs during CPU-only stages. Pilot 03 used 0.732 GPU-hours for 18 runs with fewer probes. Measure actual cost and reserve time for the geographic check. If the ceiling binds, defer whole lower-priority arms and mark them unrun. Keep the primary schedule and evaluation grid fixed.
5. If blocked by access or allocation after reasonable recovery, complete all feasible local checks, state exactly what remains, preserve resumable state and give the exact continuation command. Never fabricate missing scores or label an unrun comparison a negative result.

### Required outputs

- **Reproduction package.** PyTorch implementation, tests, resolved config and schedules, hashes, run manifest, checkpoint locations, environment, commands, deviations and resource ledger including failed jobs.
- **Evidence.** Machine-readable probe rows by arm, seed, split, checkpoint, label budget and support draw. Include paired AULC and final deltas, per-PC diagnostics, training traces, timing, validation lock and geographic decision.
- **Figures.** Validation and test learning curves with separate seed traces, paired early and final differences, exponent schedules, and per-PC reconstruction and output-gradient changes. Give the primary comparison visual priority.
- **Decision memo.** Lead with W5 versus A and show W2 alongside it. Use the table below separately for each split. Include absolute seed scores, final paired deltas by seed and wall-clock measurements in supporting tables. Update the README study index with the plan, memo, verdict and evidence links.

| Arm | Mean AULC (%) | Δ42 | Δ43 | Δ44 | Mean early Δ ± SD (pp) | Mean F1 at 100 (%) | Mean final Δ (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | | — | — | — | — | | — |
| W5 · Primary | | | | | | | |
| W2 · Static | | | | | | | |
| W1 | | | | | | | |
| W3 | | | | | | | |
| W4 | | | | | | | |

End with explicit answers. Did W5 learn useful features sooner across seeds and geographies? Did it preserve final transfer? Did it save actual training time? Did scheduling add anything over static weighting? What single next action does the evidence justify?
