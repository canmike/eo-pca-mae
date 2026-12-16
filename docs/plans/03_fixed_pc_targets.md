# Pilot 03 · Removing fixed spectral PCs from Sentinel-2 MAE targets

**Repository** [canmike/eo-pca-mae](https://github.com/canmike/eo-pca-mae) · **Path** `docs/plans/03_fixed_pc_targets.md`

> **Research question**  
> Does removing the two dominant spectral principal components from the reconstruction target improve the geographic transfer of a frozen Sentinel-2 MAE encoder?

**Assignment for the agent.** Implement this experiment in the existing PyTorch repository, run it on the available research infrastructure, evaluate it, and deliver a decision memo with reproducible evidence. Follow the repository's setup and job conventions. Make routine implementation decisions independently. Record deviations and preserve all previous pilots.

## 1. What changes

The encoder sees the original ten standardized Sentinel-2 bands wherever the ordinary spatial MAE mask leaves a patch visible. The decoder predicts **ten band values per pixel**. Its ground truth is the same image after a fixed subset of spectral PCs has been zeroed and the remaining scores have been transformed back to band coordinates.

| Stage | Fixed behavior |
|---|---|
| Input | Ten original bands. No spectral filtering of encoder inputs. |
| Spatial mask | Resample 48 of 64 patch positions per image as in Pilot 02. Use the same positions across all bands. |
| Spectral mask | Fixed by experiment arm. Identical for every pixel, image, batch, epoch, and seed in that arm. Apply to the target only. |
| Prediction | Unconstrained ten-band output. Each 8 × 8 patch has 640 outputs, including when only a few PCs remain. |
| Supervision | Compare all ten output channels with the filtered image at spatially hidden pixels only. |
| Downstream | Discard the decoder. Feed unfiltered, unmasked ten-band images to the frozen encoder. |

Keep the architecture, parameter count, optimization, sample order, and probe protocol matched. No spectral mask token, decoder conditioning, additional head, PC coefficient prediction, or random PC selection.

## 2. Why this experiment

[Pilot 01](../results/01_pilot.md) found that PC1–3 explain 97.86% of training variance. A linear validation probe using per-image spectral means and standard deviations achieved 62.15% macro-F1 with PC4–10 and 58.50% with PC1–3. The residual contains class information, though the two probes used different feature counts. Its predictability from spatial context is still unknown.

[Pilot 02](../results/02_efficiency.md) compared raw-band, PCA-3, and Random-3 targets across seeds 42–44. PCA-3 minus raw averaged −0.76 percentage points (pp) on validation and +0.13 pp on test at epoch 100. There was no consistent learning-speed advantage. The fitted covariance and random matrix imply that PC1–3 supplied about 94.24% of Random-3 target energy, too.

**Hypothesis.** Suppressing dominant spectral variation may encourage the encoder to capture weaker, spatially predictable spectral contrasts. Removing too many PCs may discard useful land-cover cues or leave noise. D2 removes about 92.5% of the original energy while retaining PC3 and the full residual. This makes it the prespecified primary treatment. The other masks test how sensitive the effect is to the cutoff.

## 3. Fixed experiment matrix

Use one-based PC indices, sorted by decreasing eigenvalue. Run **A and D1–D5 at each of seeds 42, 43, and 44**. Train from scratch for 100 epochs per run. Use a fresh matched A for the primary comparison. Historical A scores are a reproducibility check.

| Arm | PCs removed from target | PCs retained | Retained energy | Purpose |
|---|---|---|---:|---|
| A | None | 1–10 | 100.000% | Unmodified raw-band MAE |
| D1 | 1 | 2–10 | 37.543% | Remove only the leading direction |
| **D2** | **1–2** | **3–10** | **7.508%** | **Primary comparison against A** |
| D3 | 1–3 | 4–10 | 2.145% | Complement of Pilot 01's PCA-3 subspace |
| D4 | 1–4 | 5–10 | 1.237% | More aggressive suppression |
| D5 | 1–3, 9–10 | 4–8 | 2.080% | Compare with D3 to isolate the last two PCs |

These percentages come from the [stored spectral fit](../../results/01_pilot/spectral/spectral_fit.json). Recompute them from the file at runtime. D3 differs from the earlier proposed seven-output arm D. Use unique names and a new results directory so the old arm cannot be loaded by mistake.

## 4. Target construction and loss

Reuse Pilot 01's training-only statistics, covariance, and eigenvectors. The basis was fitted using 1,036,800 spectra from 16,200 training images. Verify the sample hash, band order and eigenvalue order. Use the same training-only fit on every split. If local caches are missing, rebuild them with the existing preparation scripts and check against the committed fit. Never fit a separate basis on a scene or held-out split.

For a raw pixel $s$, use the existing bandwise standardization $x=(s-\mu)/\sigma$. Let $U$ contain the ten orthonormal eigenvectors as **columns**. Let $R$ be the set of removed indices. Set $m_i=0$ for $i\in R$ and $m_i=1$ otherwise. The target is

$$
P = U\,\mathrm{diag}(m)\,U^\top, \qquad
y = P x = x - \sum_{i\in R} u_i(u_i^\top x).
$$

The fitted spectra are centered in standardized coordinates. The training target $y$ is a signed ten-band vector in those same coordinates. For visualization in original units only, use $\mu + \sigma\odot y$. Keep negative values during training. Avoid per-image scaling, per-patch normalization, clipping, and whitening.

### Reference implementation

Compute each projector once on CPU in float64. This example uses the keys from the stored JSON. Convert the result to a fixed FP32 tensor on the training device. Retain the existing raw path for A.

```python
import numpy as np

REMOVED = {
    "A":  (),
    "D1": (1,),
    "D2": (1, 2),
    "D3": (1, 2, 3),
    "D4": (1, 2, 3, 4),
    "D5": (1, 2, 3, 9, 10),
}

def make_target(fit, arm):
    U = np.asarray(fit["eigenvectors_columns"], dtype=np.float64)
    cov = np.asarray(fit["covariance_standardized"], dtype=np.float64)
    keep = np.ones(10, dtype=bool)
    for pc in REMOVED[arm]:
        keep[pc - 1] = False
    P = np.eye(10) if arm == "A" else U[:, keep] @ U[:, keep].T
    energy = float(np.trace(P.T @ cov @ P))
    return P, energy
```

For row-vector pixels in PyTorch, use the following loss outside mixed-precision autocast. Adapt the reshape to the repository's actual patch order. Project along the band dimension only. The formula assumes a Boolean mask with `True` for hidden patches.

```python
# x_patches: [B, 64 patches, 64 pixels, 10 bands], after shared flips
# pred:      [B, 64 patches, 640], flattened pixel first, band last
# P:         [10, 10], constant FP32 tensor on the same device
x_hidden = x_patches[mask].float()
target = x_hidden @ P
output = pred[mask].float().reshape_as(target)
loss = (output - target).square().sum(dim=-1).mean() / energy
```

Use the same target-energy normalization as the previous pilots. Here $E=\mathrm{tr}(P^\top\Sigma P)$ equals the sum of retained eigenvalues. Equivalently, divide elementwise MSE by $E/10$. For A this recovers ordinary ten-band MSE. Divide by the number of bands only once. This normalization gives a zero predictor an expected loss of one. Because the heads have the same initialization but target energies differ, log initial prediction energy, normalized loss and encoder gradient norm on an identical batch for each arm. These may differ even before learning.

**Critical distinction.** Project the target only. The full loss obeys

$$
\|\hat y-Px\|^2
=\|P(\hat y-x)\|^2+\|(I-P)\hat y\|^2.
$$

Projecting the prediction or the error drops the second term. The requested model must learn to suppress the removed directions in its output. When adapting the existing code, check for assumptions that the projection has orthonormal columns. A ten-by-ten projector with removed PCs is rank deficient, so validate symmetry and idempotence instead.

## 5. Matched training and verification

Read [setup](../SETUP.md), [Pilot 02's plan](02_efficiency.md), `configs/pilot02.yaml`, its inherited defaults, and `scripts/run_pilot02.py`. Use the actual Pilot 02 raw implementation as the reference. Resolve any discrepancies with this summary in favor of the working baseline, while preserving the ten-band target contract.

| Setting | Fixed value |
|---|---|
| Dataset | EuroSAT-Spatial, longitude split, 16,200 train / 5,400 validation / 5,400 test |
| Band order | B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12 |
| Image and patches | 64 × 64, 8 × 8 patches, 75% spatial masking |
| Model | Pilot 02 raw MAE, 6 encoder blocks at width 192, 2 decoder blocks at width 128, 3,296,832 trainable parameters |
| Optimization | Batch 256, AdamW, peak LR 1.5e-4, weight decay 0.05, 10 warmup epochs, cosine decay, 6,300 updates |
| Pairing | Identical initial state including the head, batches, flips, spatial masks and deterministic settings within each seed |
| Checkpoints | Epochs 0, 10, 25, 50, 100, plus resumable latest state. Preserve denser logs if already produced. |

Use independent RNG streams or the existing paired schedules. Check that the spectral transform consumes no training randomness. Save hashes of the initial full model and sampled data, flip, and mask schedules. Match the first predictions across arms before any optimizer step.

### Acceptance tests before full training

- Verify the identity target matches A's original target, loss, and gradients on a fixed batch. Ensure every arm has identical parameter shapes and counts.
- Verify $P=P^\top$, $P^2=P$, the expected rank, and the retained energy. Check that D2 removes PC1 and PC2, preserves PC3, and that D5 preserves exactly PC4–8.
- Compare direct projection against explicit PCA, zeroing, and inverse PCA. Verify near-zero removed scores, retained scores unchanged, and spatial alignment after augmentation and patchification. Use tolerances appropriate to float64 or FP32.
- Perturb a prediction along a removed eigenvector on a hidden pixel starting from an exact prediction. Loss must increase. Perturbing predictions at visible locations must leave loss unchanged.
- Verify finite gradients, a near-unit average zero-predictor loss on representative training batches, and decreasing loss on a fixed small batch. Reset all states afterward.
- Save a visual check from the same training chips across arms. Show signed channel differences or residual maps with explicit scales. Use the same stretch within a comparison and never apply display transforms to learning targets.

## 6. Evaluation and diagnostics

**Primary endpoint.** Epoch-100 all-label validation macro-F1 from a frozen linear probe. For each pretraining seed $s$, compute $d_s=F_{D2,s}-F_{A,s}$ in percentage points. Report the three paired differences, their mean and sample SD. Keep full precision until display. No best-checkpoint or best-mask selection.

1. Reuse Pilot 02's unmasked, unfiltered feature extraction and probing code. Mean-pool all 64 final normalized encoder tokens. Fit the scaler and classifier only on the probe training examples. Retain the ten-class label order and check convergence.
2. Report full-label validation macro-F1 at every saved evaluation epoch and plot it against epochs and training time. At epoch 100 report accuracy, per-class F1, confusion matrices, and 10-shot and 100-shot macro-F1 using the same five support draws as Pilot 02. Average draws within each seed before any paired seed comparison.
3. For D1, D3, D4 and D5 show the same paired differences against A. Also report D5 minus D3 to assess whether removing PC9–10 helps. These contrasts are exploratory.
4. Compare the new A runs with [Pilot 02's memo](../results/02_efficiency.md). The reference validation scores for seeds 42, 43, and 44 were 81.36, 82.08, and 82.49%. Investigate material drift, especially split, initialization, target normalization, or probe changes. Use the fresh paired scores for decisions.
5. Log parameter count, training seconds, peak memory, throughput, and GPU-hours. Keep evaluation and queue time separate from training time.

### What did the decoder learn?

Use identical spatial masks for all arms and seeds at epoch 100. Generate one deterministic 75% mask per validation image with a separate generator seeded at 303, in manifest order. Disable augmentation. On hidden pixels, project predictions and original standardized spectra onto the stored basis. For every **retained** PC report

$$
R_i^2 = 1 - \frac{\sum_p (\hat z_{pi}-z_{pi})^2}{\sum_p(z_{pi}-\bar z_i)^2},
\qquad z_{pi}=u_i^\top x_p,\qquad \hat z_{pi}=u_i^\top\hat y_p.
$$

Compare only PCs retained by both arms. For each removed PC, report $\sum_p\hat z_{pi}^2/\sum_p z_{pi}^2$. Their filtered targets are constant zero, so target-based $R^2$ is undefined. Include the fraction of A's actual squared reconstruction error in PC4–10. This directly checks whether low target variance also meant little reconstruction error. These diagnostics help explain the outcome and cannot override the transfer endpoint.

## 7. Prespecified decisions

Apply these rules to **D2 versus A** in order. The cutoffs are practical screening choices for a three-seed pilot.

| Condition | Validation verdict |
|---|---|
| Broken pairing, unresolved invalid baseline, leakage, or fewer than three valid primary pairs | **INCONCLUSIVE**. Repair and rerun affected pairs if feasible. |
| Mean gain at least 1.0 pp and all three paired gains positive | **GO** to an independent S2 replication. |
| Otherwise, mean gain at least 0.5 pp, or at least two seeds gain 1.0 pp or more | **REPLICATE**. The signal is promising but unstable. |
| Otherwise | **NO-GO** for the primary formulation on this setup. |

If another mask exceeds A by at least 1.0 pp on average and wins on all three seeds, label it a candidate for an independent replication. Preserve the D2 verdict. A few-shot gain, earlier peak, lower training loss, or best exploratory mask cannot turn the primary result into a success.

**Geographic check.** Save a timestamped validation verdict, exact checkpoint list, and configuration hash first. In one locked stage evaluate every completed arm at epoch 100 on test using identical probes. A validation GO becomes REPLICATE if the mean paired test gain is below 0.5 pp or fewer than two test seeds favor D2. Test cannot upgrade a verdict. Report every split separately. Earlier pilots already exposed these geographic splits, so even a GO warrants validation on independent geography before a general claim.

## 8. Execution and handoff

Extend the existing pipeline. Suggested additions are `configs/pilot03.yaml`, `scripts/run_pilot03.py`, tests, `results/03_fixed_pc_targets/`, and `docs/results/03_fixed_pc_targets.md`. Namespace checkpoints, embeddings, logs and outputs by pilot, seed and arm. Preserve the legacy code paths and all previous evidence.

1. Inspect the repository and scheduler, reuse the existing environment and cache, and implement an idempotent runner with a dry run. Validate the projected targets on CPU before allocating a GPU.
2. Save the resolved configuration, code revision or diff, and fixed arm table before training. Run the existing tests and new checks with `python -m pytest`. Use the repository job wrappers and existing authorized allocation. Support `python scripts/run_pilot03.py --dry-run` to print the job graph and `python scripts/run_pilot03.py` to run or resume it.
3. Prioritize A/D2 across all seeds, then D1/D3, then D4/D5. Complete all 18 runs when feasible. Group short runs into jobs within the queue's wall-time limits. Resume interrupted runs from matching states only.
4. **Planning budget** — one A100 at a time, with a default ceiling of 1.5 total GPU-hours unless the user specifies another budget. Pilot 02 took 130–140 seconds per 100-epoch run, implying about 0.65–0.70 GPU-hours of training for 18 runs before checks and evaluation. Use measured allocation time, including failed jobs. Reserve enough to evaluate the primary pairs. If necessary, omit lower-priority paired comparisons and label them unrun. Keep all completed schedules at 100 epochs.
5. Monitor jobs through completion, fix reproducibility or runtime problems within scope, and run CPU probes without holding a GPU. If blocked by access or allocation, finish all feasible checks, describe the exact blocker, and supply launch or resume commands. Never infer missing measurements.

### Deliverables

- Reproducible PyTorch code, tests, environment details and exact prepare, launch, resume and evaluation commands.
- A machine-readable run manifest, projection matrices, spectrum checks, seed-level metrics, per-PC diagnostics, resource ledger and locked validation verdict. Keep large artifacts in the existing scratch location and record their paths.
- A compact report with the paired D2 result first, separate validation and test tables, the mask sweep, learning curves, the decoder diagnostic and one recommended next action. Update the repository study index with links to the plan, memo and evidence.

Use the following table for each geographic split. Each seed column is a paired epoch-100 macro-F1 difference against A in pp. Include the baseline's absolute scores alongside the table. Mark unavailable results explicitly.

| Arm | Mean F1 (%) | Δ42 | Δ43 | Δ44 | Mean Δ ± SD | 10-shot F1 | 100-shot F1 | Mean train seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | | — | — | — | — | | | |
| D2 · Primary | | | | | | | | |
| D1 | | | | | | | | |
| D3 | | | | | | | | |
| D4 | | | | | | | | |
| D5 | | | | | | | | |

End the report by answering two questions. Did suppressing dominant PCs improve frozen transfer consistently? Did the model become better at predicting retained spectral contrasts from spatial context? Keep these findings separate.
