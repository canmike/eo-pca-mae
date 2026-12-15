# Sentinel-2 PCA-MAE pilot

**Assignment for the research agent**  
Implement, run, and evaluate this pilot in PyTorch. Deliver the reproducible experiment and a decision on whether a larger study is justified. Work independently using the defaults below. Keep the work to this pilot. Resolve routine engineering choices yourself, record deviations, and ask for help only when an access issue or an unresolved decision prevents further work.

> **Research question**  
> With identical 10-band Sentinel-2 inputs and the same pretraining budget, does reconstructing three globally fitted spectral principal components improve the accuracy or learning speed of a frozen MAE encoder on geographically held-out imagery?

## 1. Decision and scope

Start with two paired runs, raw bands **A** and top-three PCs **B**. A third run **C** tests whether any gain comes from using a smaller target. Reserve the held-out test split until the evaluation protocol and completed runs are locked.

| Item | Default |
|---|---|
| Data | EuroSAT multispectral, TorchGeo longitude split, native 64 × 64 images |
| Primary endpoint | Epoch 100 validation macro-F1 of a frozen encoder with an all-label linear probe |
| Secondary endpoints | 10-shot and 100-shot macro-F1, accuracy, time to reach baseline performance |
| Resource limit | One GPU at a time, five cumulative GPU-hours for the entire pilot |
| First decision | Compare A and B using the same pretraining seed and masks |
| Final output | **GO**, **REPLICATE**, **REDIRECT**, **NO-GO**, or **INCONCLUSIVE**, with measured evidence |

Here, “global” means **one spectral basis shared by every image and pixel**, fitted exclusively on the EuroSAT training split. This pilot measures within-dataset geographic transfer. Worldwide coverage and transfer to other tasks remain open questions.

The original [MAE study, Table 1d](https://arxiv.org/abs/2111.06377) compressed flattened RGB patches. Here PCA operates only along the band axis and preserves the spatial grid. [Small and Sousa (2022)](https://doi.org/10.3390/rs14225748) found that three PCs captured about 99% of variance in their 11-band Sentinel-2 L1C compilation. Our band selection, standardization, and geography differ. Measure the actual spectrum and keep the three-component choice fixed regardless of the result. Explained variance alone cannot establish downstream usefulness.

Note: Reproducability is a big concern for us. We want everything to be reproducable. This does not mean that it should be reproducable to 6th digit. This means one should be follow the steps in readme and docs, to achieve same results we got, without hassling with code.

## 2. Execution order and budget

1. Inspect the existing project, available data, Python environment, GPU, and scheduler. Use existing authorized compute and local logging.
2. Prepare and verify the data on CPU. Fit the basis, run the inexpensive diagnostic in Section 4, and save the exact configuration before any pretraining.
3. Test the model and loss on a tiny batch. Benchmark sustained throughput after warmup. Estimate the cost of A, B, evaluation, and C before launching. Reuse timed training steps when they follow the actual schedule.
4. Run A and B with seed 42. Evaluate checkpoints, apply Section 7, and execute any triggered controls or repeats that fit. Finish evaluation and release GPU resources when idle.
5. Freeze the run list and decision rule. Evaluate the locked models on test once, then write the report. Keep validation and test results separate.

Count GPU allocation time across all runs, including failed attempts, smoke tests, and embedding extraction. Keep a running ledger. And identify the device. Reserve enough time to finish evaluation before adding another run. If memory is tight, reduce the microbatch size and use gradient accumulation while keeping the effective batch size fixed across arms.

If the two 100-epoch runs plus evaluation would exceed the budget, choose a common 50-epoch schedule **before** the comparison, use five warmup epochs, and evaluate at 0, 10, 25, and 50. Epoch 50 then becomes the fixed primary endpoint. Report it as a shortened screen. If a valid paired run cannot fit, finish the CPU checks, supply runnable code and exact launch/resume commands, and report **INCONCLUSIVE**. Apply the same fallback if GPU or data access remains blocked after trying the available alternatives. Never substitute synthetic findings for real measurements.

## 3. Dataset and leakage controls

Use [TorchGeo EuroSATSpatial](https://docs.torchgeo.org/en/stable/api/datasets/eurosat.html) with the full multispectral archive. The spatial split uses longitude and approximately 60/20/20 train, validation, and test proportions. Resolve all three manifests before starting. Never substitute the random EuroSAT split, RGB archive, or a convenience subset.

- **Preferred loader** — `torchgeo.datasets.EuroSATSpatial` with `split` set to `train`, `val`, or `test`. Use the same explicit band tuple for all splits.
- **Fallback** — Read `EuroSATallBands.zip` and `eurosat-spatial-{train,val,test}.txt` from the [TorchGeo dataset files](https://huggingface.co/datasets/torchgeo/eurosat/tree/main). Match filenames by stem, accounting for manifest entries ending in `.jpg` and imagery ending in `.tif`. Use the parent directory for class labels. Record file hashes and compare against the [loader source](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/eurosat.py).
- **Band order** — Use `B02 B03 B04 B05 B06 B07 B08 B8A B11 B12`, in that order. In the original 13-band GeoTIFFs, the corresponding **one-based** raster indices are `2 3 4 5 6 7 8 13 11 12`. [B8A is stored last](https://github.com/phelber/EuroSAT/issues/7). Verify the mapping for the actual loader or repackaged copy. Avoid applying the selection twice.
- **Integrity** — Save IDs, counts, class support, and hashes by split. Verify disjoint IDs, resolve unmatched entries and report exclusions. Check finite values, shape, dtype, range, and channel statistics on training data. Cache verified imagery as arrays or memory maps for speed. Inspect test metadata only for integrity until the final evaluation.
- **Information boundary** — Fit all pretraining transformations using training images only. No labels enter the MAE. Training labels are available for the diagnostic and probes. Validation selects the next experiment. Test data never influence PCA, scaling, sample selection, checkpoints, or thresholds.

## 4. Fit the targets once

Sample 64 pixel locations per training image, uniformly without replacement, with a CPU generator seeded at 2026. This gives roughly one million 10-band spectra. Use the same sampled pixels for all pretraining statistics. Compute in float64, using consistent population moments.

For each spectrum, compute $x=(s-\mu)/\sigma$ with training band means and standard deviations. Form $\Sigma=\mathbb E[xx^\top]$. Use `eigh` and sort eigenvectors by descending eigenvalue. Save the band order, sampled indices or generation recipe, $\mu$, $\sigma$, covariance, eigenvalues, eigenvectors, and cumulative explained variance for all ten components.

| Arm | Fixed projection $Q$ | Target channels | Outputs per 8 × 8 patch |
|---|---|---:|---:|
| A · Raw | Identity | 10 | 640 |
| B · PCA-3 | Leading three eigenvectors | 3 | 192 |
| C · Random-3 | Three random orthonormal columns | 3 | 192 |
| D · Residual-7 | Last seven eigenvectors | 7 | 448 |

For C, use reduced QR on a 10 × 3 Gaussian matrix with a separate CPU seed of 31415. Save this matrix and keep it fixed across training seeds. D is exploratory and has the lowest priority. Its seven scores represent the residual after removal of the first three PCs.

**All arms receive the same standardized 10-band image.** Apply $Q$ only to the clean reconstruction target, giving $y=Q^\top x$ at each pixel. One PCA fit serves the whole pilot. Do not refit on each image, apply spatial PCA, whiten individual PCs, or normalize individual patches.

### Inexpensive diagnostic

Before pretraining, using train and validation imagery only, compute the spatial mean and standard deviation of each channel per image for raw, PC1, PC1–3, PC1–5, PC4–10, and Random-3 representations. Apply the same full-label linear probe as in Section 6 and report validation macro-F1. This checks how much class information simple spectral summaries retain. It does not decide the MAE experiment. Do not select a different rank from these scores.

## 5. Paired MAE training

Use a small ViT-MAE trained from scratch. Retain the same patch embedding, encoder, and decoder body. Only the fixed projection and final prediction width change.

| Setting | Value |
|---|---|
| Input and mask | 64 × 64 × 10, non-overlapping 8 × 8 patches, 8 × 8 token grid |
| Mask sampling | Uniform spatial mask, exactly 48 hidden and 16 visible patches per image, shared across all bands |
| Encoder | 6 blocks, width 192, 3 heads, pre-LayerNorm, MLP ratio 4 |
| Decoder | 2 blocks, width 128, 4 heads, MLP ratio 4, learned mask token |
| Other details | Fixed 2D sine-cosine positions, GELU, no class token, dropout or stochastic depth |
| Augmentation | Independent horizontal and vertical flips with probability 0.5 each, shared by input and target |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.05, exclude bias and normalization parameters from decay |
| Learning rate | Peak 1.5e-4, linear warmup for 10 epochs, cosine decay to zero, step per optimizer update |
| Training | Batch 256, 100 epochs, drop incomplete training batches, BF16 autocast if supported, FP32 loss |
| Checkpoints | Epochs 0, 10, 25, 50, 100 plus a resumable latest state |

Only visible patches enter the encoder. Reinsert mask tokens in the decoder and restore spatial order. Compute the loss only on hidden positions. With roughly 16,200 training images this gives about 6,300 updates over 100 epochs. Use the actual loader length for scheduling. During probing, use every patch with no augmentation or masking.

**Pairing.** Use shuffled training batches each epoch. Copy the same initial shared weights for each arm within a seed. Use independent random streams for head initialization, data order, augmentation, and masks. Key masks and flips by seed, epoch, and sample ID, or persist the schedules. Verify the first batches match across arms. B and C should also start with identical prediction heads. Use the same hardware and caching conditions for comparisons.

### Loss convention

Normalize by one scalar per arm, the expected squared norm of the target spectrum. This equalizes target energy while preserving relative variance within each projection. For masked pixels $p\in M$ use

$$
\mathcal L_Q=\frac{\sum_{p\in M}\|\hat y_p-Q^\top x_p\|_2^2}
{|M|\,\operatorname{tr}(Q^\top\Sigma Q)}.
$$

Reference PyTorch calculation, with `x` shaped `[batch, 64, 64, 10]` after patchification. The middle axes refer to patches and pixels per patch, in that order. The Boolean mask is `[batch, 64]` and true means hidden. Run this calculation outside autocast.

```python
def masked_loss(pred, x, mask, Q, cov):
    # pred: [batch, 64, 64 * d], arranged pixel first, channel last
    Q = Q.float()
    target = x[mask].float() @ Q                     # [N_hidden, 64, d]
    output = pred[mask].float().reshape_as(target)
    energy = (Q.T @ cov.float() @ Q).trace().clamp_min(1e-8)
    return (output - target).square().sum(-1).mean() / energy
```

**Required checks before long runs**

- Round-trip patchify/unpatchify a numbered image. Confirm each masked target corresponds to the correct pixel and band.
- Verify $Q^\top Q=I$ and the equality of raw squared error and full-rank PCA squared error for jointly projected predictions and targets.
- Confirm that a zero predictor gives normalized loss near 1 on representative training batches, and exact targets give zero. Perturbing predictions at visible positions must leave the loss unchanged.
- Verify gradients are finite and loss decreases on a fixed tiny batch with a fixed mask. Reset model and optimizer before the real run.
- Log trainable parameters, peak allocated memory, images per second, elapsed training time and cumulative GPU time. Target projection should be included in timing. Record one-time preprocessing and probing time separately.

## 6. Frozen evaluation

At each checkpoint, disable augmentation and set the encoder to evaluation mode. On train and validation images, mean-pool the final normalized encoder patch tokens over all 64 positions. Cache one 192-dimensional vector per sample. Include the untrained epoch-0 encoder as a sanity baseline. Fit probes on CPU.

1. Use a standard scaler fitted on the labeled training examples available to that probe, followed by multinomial logistic regression with L2 regularization, `C=1`, `solver="lbfgs"`, `max_iter=2000`, and no class weights. Check convergence. Do not tune separately by arm.
2. Evaluate all training labels and two few-shot budgets, 10 and 100 examples per class. Use five fixed sample seeds 101–105. Within each seed, permute each class once and take nested prefixes. Reuse the exact labeled IDs across arms and checkpoints.
3. Report macro-F1 and accuracy as percentages, and differences in percentage points (pp). Use the same ten-class label order with zero division set to zero. Save per-class F1 and a confusion matrix at the final checkpoint. Report few-shot mean and sample SD over the five draws. Those draws measure label sampling variability, not pretraining uncertainty.
4. Plot validation macro-F1 against **epoch** and **measured training time**. Use full-label scores for the primary comparison. Show the untrained reference. Reconstruction losses across different targets cannot determine the winner.

## 7. Decision rules

Write these rules into the run configuration before training. They are practical screening thresholds. They do not establish statistical significance.

Let $F_J$ be the final all-label validation macro-F1 in percent for arm $J$. Compute $\Delta=F_B-F_A$. For repeated seeds, use the mean of the paired differences and report every pair. Use the fixed final epoch, without choosing each arm's best epoch.

**Efficiency signal.** For each paired seed, set the target to A's final macro-F1 minus 0.5 pp. Find the first saved checkpoint reaching that target for each arm. B qualifies if it reaches the target by half the final epoch, reaches it earlier than A, and finishes at or above the target. Apply the same test to C. A speed claim requires a consistent result across the available paired seeds. Record the first qualifying checkpoint before looking at test data. Report both the epoch count and the measured time ratio. Claim a twofold wall-clock improvement only if B reaches the target in at most half of A's measured time to first reach it.

### Spend the remaining budget in this order

1. If A’s final validation macro-F1 is no higher than its untrained score, inspect training curves, preprocessing, mask ordering, and probe convergence. Fix demonstrated bugs and rerun affected pairs if feasible. If the baseline remains uninformative, return **INCONCLUSIVE**.
2. If $\Delta\ge0.5$ pp or an efficiency signal occurs, run C at seed 42. Otherwise stop after the paired screen, unless a documented failure invalidates it.
3. If B qualified for C, prioritize C at seed 42, then add paired A/B runs at seeds 43 and 44 when affordable. Favor complete pairs over partial runs. Repeat C on corresponding seeds when feasible. Compare B and C only on common seeds.
4. Run D only if the primary comparisons and repeats are complete and it fits the budget. A D result is a separate hypothesis and cannot rescue a failed PCA-3 comparison.

### Interpret the evidence

Use the following rules in order. A **distinct speed advantage** means B qualifies on every available A/B seed and C fails to qualify on the matched control seeds. A **distinct accuracy advantage** means B beats C by more than 0.5 pp on average across common seeds. Use unrounded values.

| First applicable condition | Decision |
|---|---|
| A or B is invalid, missing, or the baseline is uninformative | **INCONCLUSIVE**. State what needs fixing. |
| A/B differences change sign across seeds and there is no consistent speed signal | **REPLICATE**. Report the instability. |
| Mean gain is below 0.5 pp with no consistent speed signal | **NO-GO** for this formulation. Flag a loss of 2 pp or more as a clear negative screen. |
| B shows promise but C is missing | **REPLICATE**. Run the matched control next. |
| B has a distinct speed advantage | **GO** on learning efficiency. Distinguish fewer epochs from faster wall-clock training. |
| B has no distinct accuracy advantage, or its only gain is speed and C shares it | **REDIRECT** toward compact targets. One random projection is a limited control. |
| Mean gain is at least 2 pp, or at least 0.5 pp with all three paired seeds favoring B | **GO** to a larger independent S2 experiment. Label any single-seed verdict provisional. |
| Other positive result | **REPLICATE**. Identify the missing paired runs or control. |

**Final check.** Save the validation verdict before opening test results. Evaluate all completed arms and the untrained baseline in one final test pass, using frozen probe settings and final checkpoints. For an efficiency claim also evaluate the preselected early B checkpoint and the same epoch for A and C. If the accuracy advantage reverses, or early B fails to come within 0.5 pp of final A on test for a speed-only claim, downgrade the affected positive recommendation to **REPLICATE**. Do not tune, upgrade a negative result, or restart from test outcomes.

## 8. What to return

Deliver working files and a short decision memo. Keep code, data manifests, predictions, and run metadata together. Reuse existing project conventions where possible.

- **Reproduction** — A README with exact environment setup, data preparation, training, resume, evaluation, and report commands. Provide one entry point to reproduce the staged pilot, seeds, resolved configuration, package versions, and code revision.
- **Evidence** — Split and few-shot manifests, fitted transformations, explained variance, diagnostic scores, automated checks, training logs, checkpoint paths, and GPU ledger. Preserve enough state to reproduce all reported values.
- **Metrics** — Machine-readable rows by arm, pretraining seed, epoch, split, label budget, and sample seed. Include accuracy, macro-F1, timing, matched differences, and the two learning curves.
- **Decision memo** — Lead with the verdict and the strongest numerical reason. Give the primary comparison, the random control, few-shot behavior, timing, and any conflicting evidence. Mark unrun conditions explicitly. Distinguish results from estimates. End with the single most informative next experiment, if warranted.

Use this summary table separately for validation and test, listing only measured results.

| Arm | Paired seeds | 10-shot F1 | 100-shot F1 | Full F1 | Δ vs A (pp) | Accuracy | Train time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrained | | | | | | | | |
| A · Raw | | | | | | | | |
| B · PCA-3 | | | | | | | | |
| C · Random-3 | | | | | | | | |
| D · Residual-7 | | | | | | | | |

Keep conclusions scoped to the comparison. A versus B changes target rank and head width together. B versus C better isolates the choice of subspace. This pilot can justify a larger study, but cannot establish that three PCs suffice for every Sentinel-2 task.
