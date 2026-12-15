"""CPU test of the training loop: checkpoints, gradient accumulation, resume equivalence, extraction.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import copy

import numpy as np
import torch

from eo_pca_mae.config import load_config
from eo_pca_mae.train import ckpt_path, extract_embeddings, load_model, train_run


def tiny_cfg(micro=8):
    cfg = copy.deepcopy(load_config())
    cfg["train"].update(epochs=4, batch_size=8, microbatch_size=micro, warmup_epochs=1,
                        checkpoint_epochs=[0, 2, 4], latest_every_epochs=1, untimed_warmup_steps=0)
    return cfg


def data():
    g = torch.Generator().manual_seed(0)
    return torch.randn(20, 10, 64, 64, generator=g)  # 2 updates per epoch (drop_last)


def test_train_resume_and_accumulation(tmp_path):
    x, dev = data(), torch.device("cpu")
    q, cov = np.eye(10)[:, :3], np.eye(10)
    full = train_run(tiny_cfg(), "B", 42, x, q, cov, tmp_path / "full", dev, log=lambda s: None)
    assert full["complete_training"] and full["total_steps"] == 8 and len(full["history"]) == 4
    assert all(ckpt_path(tmp_path / "full", e).exists() for e in (0, 2, 4))
    assert full["history"][-1]["lr_last"] == 0.0
    # Interrupted after epoch 1, resumed: same weights as the uninterrupted run.
    part = train_run(tiny_cfg(), "B", 42, x, q, cov, tmp_path / "res", dev, log=lambda s: None, stop_after=1)
    assert not part["complete_training"]
    res = train_run(tiny_cfg(), "B", 42, x, q, cov, tmp_path / "res", dev, log=lambda s: None)
    assert res["resumed_from_epoch"] == 1 and res["complete_training"]
    a = torch.load(ckpt_path(tmp_path / "full", 4))["model"]
    b = torch.load(ckpt_path(tmp_path / "res", 4))["model"]
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    assert [h["first_batch_fp"] for h in full["history"]] == [h["first_batch_fp"] for h in res["history"]]
    # Gradient accumulation (2 microbatches of 4) matches the full batch of 8.
    acc = train_run(tiny_cfg(micro=4), "B", 42, x, q, cov, tmp_path / "acc", dev, log=lambda s: None)
    c = torch.load(ckpt_path(tmp_path / "acc", 4))["model"]
    assert all(torch.allclose(a[k], c[k], atol=1e-4) for k in a)
    assert acc["grad_accum"] == 2
    # Extraction from a saved checkpoint.
    m, ck = load_model(tiny_cfg(), ckpt_path(tmp_path / "full", 4))
    z = extract_embeddings(m, x, 8, batch=7)
    assert z.shape == (20, 192) and np.isfinite(z).all() and ck["epoch"] == 4
