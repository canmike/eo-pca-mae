"""MAE pretraining for one arm and pretraining seed: paired randomness, timing, checkpoints and resume.

Run folder (<data_root>/runs/<arm>_s<seed>/):
    ckpt_e<EEE>.pt   model weights at the plan's checkpoint epochs (epoch 0 = initialization)
    latest.pt        resumable state (model, optimizer, epoch, step, measured time, history)
    emb/             cached probe features, e<EEE>_<split>.npy (written by scripts/06_pretrain.py)

Training time counts only synchronized training steps (data indexing, flips, masking, target projection,
forward, loss, backward, optimizer); checkpointing, extraction and the untimed warm-up are excluded and
logged separately.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import copy
import csv
import math
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .model import MAE, build_mae, init_weights, masked_loss, param_groups, patchify, body_state
from .randomness import batch_fingerprint, epoch_plan, state_fingerprint, stream_seed, tensor_fingerprint


def configure_determinism(cfg: dict) -> dict:
    """Pilot 02: deterministic CUDA kernels (call before any CUDA/cuBLAS work). Returns what was set."""
    on = bool(cfg["train"].get("deterministic", False))
    if on:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def ckpt_path(run_dir: Path, epoch: int) -> Path:
    return Path(run_dir) / f"ckpt_e{epoch:03d}.pt"


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    """Linear warmup to `peak` over `warmup` updates, then cosine decay reaching zero at the last update."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1.0 + math.cos(math.pi * (step - warmup + 1) / max(1, total - warmup)))


def make_model(cfg: dict, out_chans: int, seed: int) -> MAE:
    """Build and deterministically initialize; the global RNG is left untouched."""
    with torch.random.fork_rng(devices=[]):
        model = build_mae(cfg["model"], out_chans)  # default inits consume RNG; all weights re-initialized below
    init_weights(model, stream_seed(seed, "body_init"), stream_seed(seed, "head_init", out_chans))
    return model


def load_model(cfg: dict, path: str | Path, device: torch.device | str = "cpu") -> tuple[MAE, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_mae(cfg["model"], ck["out_chans"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def _save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def make_batch(x_train: torch.Tensor, ids: torch.Tensor, flips: torch.Tensor, p: int) -> torch.Tensor:
    """Gather standardized images, apply the per-sample flips (horizontal = W axis, vertical = H axis), patchify."""
    x = x_train[ids]
    x = torch.where(flips[:, 0, None, None, None], x.flip(-1), x)
    x = torch.where(flips[:, 1, None, None, None], x.flip(-2), x)
    return patchify(x, p)


def train_run(cfg: dict, arm: str, seed: int, x_train: torch.Tensor, Q: np.ndarray, cov: np.ndarray,
              run_dir: str | Path, device: torch.device, epochs: int | None = None,
              log: Callable[[str], None] = print, resume: bool = True, stop_after: int | None = None) -> dict:
    """Train (or resume) one arm; returns a summary. `x_train` is the standardized training set on `device`.

    `stop_after` ends this call after that epoch (latest state saved), e.g. for time-limited jobs; calling again
    resumes. The schedule always refers to the full `epochs`."""
    tc, mc = cfg["train"], cfg["model"]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(epochs or tc["epochs"])
    ckpt_epochs = [e for e in tc["checkpoint_epochs"] if e <= epochs]
    n = x_train.shape[0]
    bs, mbs = int(tc["batch_size"]), int(tc["microbatch_size"])
    if bs % mbs:
        raise ValueError("batch_size must be a multiple of microbatch_size")
    n_acc = bs // mbs
    steps_per_epoch = n // bs if tc["drop_last"] else math.ceil(n / bs)
    total_steps, warmup_steps = epochs * steps_per_epoch, int(tc["warmup_epochs"]) * steps_per_epoch
    p, L = mc["patch_size"], (mc["image_size"] // mc["patch_size"]) ** 2
    d = Q.shape[1]
    Qt = torch.tensor(Q, dtype=torch.float32, device=device)
    covt = torch.tensor(cov, dtype=torch.float32, device=device)
    is_cuda = device.type == "cuda"
    use_bf16 = tc["autocast"] == "bf16" and is_cuda and torch.cuda.is_bf16_supported()

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    model = make_model(cfg, d, seed).to(device).train()
    init_fp = {"body": state_fingerprint(body_state(model)), "head": state_fingerprint(
        {k: v for k, v in model.state_dict().items() if k.startswith("head.")}),
        "full": state_fingerprint(model.state_dict())}
    opt = torch.optim.AdamW(param_groups(model, tc["weight_decay"]), lr=0.0, betas=tuple(tc["betas"]),
                            fused=is_cuda)
    n_params = sum(q.numel() for q in model.parameters() if q.requires_grad)

    latest = run_dir / "latest.pt"
    history: list[dict] = []
    start_epoch, step, train_time, resumed_from = 0, 0, 0.0, None
    if resume and latest.exists():
        st = torch.load(latest, map_location="cpu", weights_only=False)
        if st["arm"] != arm or st["seed"] != seed or st["epochs"] != epochs:
            raise ValueError(f"{latest} belongs to another run: {st['arm']} s{st['seed']} {st['epochs']} ep")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        start_epoch, step, train_time, history = st["epoch"], st["step"], st["train_time_s"], st["history"]
        init_fp = st["init_fingerprints"]
        resumed_from = start_epoch
        log(f"[{arm} s{seed}] resumed from epoch {start_epoch} (step {step}, train time {train_time:.1f}s)")

    def save_ckpt(epoch: int) -> None:
        _save({"model": model.state_dict(), "arm": arm, "seed": seed, "epoch": epoch, "step": step,
               "train_time_s": train_time, "out_chans": d, "epochs": epochs}, ckpt_path(run_dir, epoch))

    def save_latest(epoch: int) -> None:
        _save({"model": model.state_dict(), "optimizer": opt.state_dict(), "arm": arm, "seed": seed,
               "epoch": epoch, "step": step, "train_time_s": train_time, "history": history,
               "epochs": epochs, "init_fingerprints": init_fp}, latest)

    if start_epoch == 0:
        save_ckpt(0)

    # Pairing evidence: first batch of epoch 1 (indices/flips/masks and the actual input tensor).
    plan1 = epoch_plan(seed, 1, n, L, mc["mask_hidden"], tc["flip_p"])
    ids1 = plan1["order"][:bs]
    first_batch = {"epoch1_batch0": batch_fingerprint(ids1, plan1["flips"][ids1], plan1["mask"][ids1]),
                   "epoch1_batch0_input": tensor_fingerprint(
                       make_batch(x_train, ids1.to(device), plan1["flips"][ids1].to(device), p))}

    # Untimed warm-up on throwaway copies (kernel selection, allocator), so timing reflects steady state.
    t_w = time.perf_counter()
    if is_cuda and tc.get("untimed_warmup_steps", 0) and start_epoch < epochs:
        wm = copy.deepcopy(model)
        wo = torch.optim.AdamW(param_groups(wm, tc["weight_decay"]), lr=0.0, betas=tuple(tc["betas"]), fused=True)
        fl, mk = plan1["flips"].to(device), plan1["mask"].to(device)
        for i in range(int(tc["untimed_warmup_steps"])):
            ids = plan1["order"][(i % steps_per_epoch) * bs:(i % steps_per_epoch + 1) * bs].to(device)
            for k in range(n_acc):
                sub = ids[k * mbs:(k + 1) * mbs]
                xp = make_batch(x_train, sub, fl[sub], p)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = wm(xp, mk[sub])
                masked_loss(pred, xp, mk[sub], Qt, covt).backward()
            wo.step()
            wo.zero_grad(set_to_none=True)
        del wm, wo
        sync()
        torch.cuda.empty_cache()
    warmup_s = time.perf_counter() - t_w
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch + 1, epochs + 1):
        sync()
        t0 = time.perf_counter()
        plan = epoch_plan(seed, epoch, n, L, mc["mask_hidden"], tc["flip_p"])
        fp = batch_fingerprint(plan["order"][:bs], plan["flips"][plan["order"][:bs]],
                               plan["mask"][plan["order"][:bs]])
        order = plan["order"].to(device, non_blocking=True)
        flips = plan["flips"].to(device, non_blocking=True)
        mask = plan["mask"].to(device, non_blocking=True)
        loss_sum = torch.zeros((), device=device)
        lr = 0.0
        for b in range(steps_per_epoch):
            ids = order[b * bs:(b + 1) * bs]
            lr = lr_at(step, total_steps, warmup_steps, tc["lr_peak"])
            for g in opt.param_groups:
                g["lr"] = lr
            for k in range(n_acc):
                sub = ids[k * mbs:(k + 1) * mbs]
                xp = make_batch(x_train, sub, flips[sub], p)
                m = mask[sub]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    pred = model(xp, m)
                loss = masked_loss(pred, xp, m, Qt, covt)  # FP32, outside autocast
                (loss / n_acc).backward()
                loss_sum += loss.detach() / n_acc
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
        sync()
        dt = time.perf_counter() - t0
        train_time += dt
        mean_loss = float(loss_sum.item()) / steps_per_epoch
        if not math.isfinite(mean_loss):
            raise FloatingPointError(f"[{arm} s{seed}] non-finite loss at epoch {epoch}")
        history.append({"epoch": epoch, "step": step, "lr_last": lr, "loss": mean_loss, "epoch_time_s": dt,
                        "train_time_s": train_time, "images_per_s": steps_per_epoch * bs / dt,
                        "first_batch_fp": fp})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            log(f"[{arm} s{seed}] epoch {epoch:3d}/{epochs} loss {mean_loss:.4f} lr {lr:.2e} "
                f"{steps_per_epoch * bs / dt:,.0f} img/s train time {train_time:.1f}s")
        if epoch in ckpt_epochs:
            save_ckpt(epoch)
        if epoch % int(tc["latest_every_epochs"]) == 0 or epoch in ckpt_epochs or epoch == epochs \
                or epoch == stop_after:
            save_latest(epoch)
        if stop_after is not None and epoch >= stop_after:
            break

    peak = torch.cuda.max_memory_allocated(device) / 2**30 if is_cuda else float("nan")
    return {"arm": arm, "seed": seed, "out_chans": d, "epochs": epochs, "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps, "warmup_steps": warmup_steps, "trainable_params": n_params,
            "train_time_s": train_time, "untimed_warmup_s": warmup_s, "peak_allocated_gib": peak,
            "images_per_s_mean": (steps_per_epoch * bs * epochs) / train_time if train_time else float("nan"),
            "bf16_autocast": use_bf16, "microbatch_size": mbs, "grad_accum": n_acc,
            "resumed_from_epoch": resumed_from, "init_fingerprints": init_fp, "first_batch": first_batch,
            "checkpoint_epochs": ckpt_epochs, "history": history,
            "complete_training": bool(history) and history[-1]["epoch"] == epochs,
            "checkpoint_train_time_s": {e: (0.0 if e == 0 else next(h["train_time_s"] for h in history
                                                                   if h["epoch"] == e))
                                        for e in ckpt_epochs if e == 0 or any(h["epoch"] == e for h in history)}}


def write_history_csv(history: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


@torch.no_grad()
def extract_embeddings(model: MAE, x_std: torch.Tensor, p: int, batch: int = 1024) -> np.ndarray:
    """Mean-pooled final normalized encoder tokens for every image; FP32, eval mode, no mask/augmentation."""
    model.eval()
    out = []
    for i in range(0, x_std.shape[0], batch):
        out.append(model.embed(patchify(x_std[i:i + batch], p)).float().cpu())
    return torch.cat(out).numpy()
