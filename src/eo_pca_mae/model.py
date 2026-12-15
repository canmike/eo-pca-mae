"""Small ViT-MAE for 64 x 64 x 10 Sentinel-2 patches (plan Section 5).

Patch layout used everywhere (input, target, prediction): `patchify` maps [B, C, 64, 64] to [B, 64, 64, C],
i.e. [batch, patch, pixel-in-patch, channel] with patches and pixels in row-major order. The decoder head
predicts [B, 64, 64 * d], pixel first and channel last, so `pred.reshape(B, 64, 64, d)` lines up with it.

Only the fixed projection and the final prediction width (`head`) differ between arms; patch embedding,
encoder and decoder body are identical and, within a pretraining seed, start from identical weights.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import torch
from timm.models.vision_transformer import Block
from torch import nn


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, (H/p)*(W/p), p*p, C]."""
    b, c, h, w = x.shape
    gh, gw = h // p, w // p
    x = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)  # B, gh, gw, py, px, C
    return x.reshape(b, gh * gw, p * p, c)


def unpatchify(t: torch.Tensor, p: int, gh: int, gw: int) -> torch.Tensor:
    """Inverse of `patchify`: [B, gh*gw, p*p, C] -> [B, C, gh*p, gw*p]."""
    b, _, _, c = t.shape
    t = t.reshape(b, gh, gw, p, p, c).permute(0, 5, 1, 3, 2, 4)  # B, C, gh, py, gw, px
    return t.reshape(b, c, gh * p, gw * p)


def sincos_2d(dim: int, grid: int) -> np.ndarray:
    """Fixed 2D sine-cosine position embedding [grid*grid, dim] (as in the MAE reference code)."""
    assert dim % 4 == 0

    def one_d(d: int, pos: np.ndarray) -> np.ndarray:
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    gy, gx = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64), indexing="ij")
    return np.concatenate([one_d(dim // 2, gy), one_d(dim // 2, gx)], axis=1)  # row-major over (y, x)


class MAE(nn.Module):
    def __init__(self, out_chans: int, image_size: int = 64, patch_size: int = 8, in_chans: int = 10,
                 enc_width: int = 192, enc_depth: int = 6, enc_heads: int = 3,
                 dec_width: int = 128, dec_depth: int = 2, dec_heads: int = 4,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True, layernorm_eps: float = 1e-6,
                 mask_hidden: int = 48):
        super().__init__()
        self.p, self.grid = patch_size, image_size // patch_size
        self.num_patches = self.grid ** 2
        self.n_visible = self.num_patches - mask_hidden
        self.out_chans, self.in_chans = out_chans, in_chans
        norm = partial(nn.LayerNorm, eps=layernorm_eps)
        pix = patch_size * patch_size
        # Encoder (only visible tokens; no class token, no dropout, no stochastic depth).
        self.patch_embed = nn.Linear(pix * in_chans, enc_width)
        self.register_buffer("pos_embed", torch.from_numpy(sincos_2d(enc_width, self.grid)).float()[None],
                             persistent=False)
        self.blocks = nn.ModuleList(Block(enc_width, enc_heads, mlp_ratio, qkv_bias=qkv_bias, norm_layer=norm)
                                    for _ in range(enc_depth))
        self.norm = norm(enc_width)
        # Decoder (learned mask token, fixed positions).
        self.decoder_embed = nn.Linear(enc_width, dec_width)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_width))
        self.register_buffer("decoder_pos_embed",
                             torch.from_numpy(sincos_2d(dec_width, self.grid)).float()[None], persistent=False)
        self.decoder_blocks = nn.ModuleList(Block(dec_width, dec_heads, mlp_ratio, qkv_bias=qkv_bias,
                                                  norm_layer=norm) for _ in range(dec_depth))
        self.decoder_norm = norm(dec_width)
        # Arm-specific prediction head: 64 pixels x d target channels per patch.
        self.head = nn.Linear(dec_width, pix * out_chans)

    # ----- encoder -----
    def encode(self, xp: torch.Tensor, ids_keep: torch.Tensor | None = None) -> torch.Tensor:
        """xp [B, L, P, C] -> normalized tokens [B, L_kept, D]; ids_keep [B, L_kept] selects visible patches."""
        t = self.patch_embed(xp.flatten(2)) + self.pos_embed
        if ids_keep is not None:
            t = torch.gather(t, 1, ids_keep[..., None].expand(-1, -1, t.shape[-1]))
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)

    @torch.no_grad()
    def embed(self, xp: torch.Tensor) -> torch.Tensor:
        """Probe features: mean of the final normalized tokens over all patches (no masking)."""
        return self.encode(xp).mean(dim=1)

    def visible_ids(self, mask: torch.Tensor) -> torch.Tensor:
        """Indices of visible (False) patches in ascending spatial order: [B, n_visible]."""
        ids = torch.argsort(mask.to(torch.int8), dim=1, stable=True)[:, :self.n_visible]
        return ids

    # ----- full MAE -----
    def forward(self, xp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """xp [B, L, P, C] standardized input, mask [B, L] (True = hidden) -> pred [B, L, P * out_chans]."""
        ids_keep = self.visible_ids(mask)
        latent = self.encode(xp, ids_keep)
        d = self.decoder_embed(latent)
        b, dd = d.shape[0], d.shape[-1]
        full = self.mask_token.to(d.dtype).expand(b, self.num_patches, dd)
        full = full.scatter(1, ids_keep[..., None].expand(-1, -1, dd), d)  # restore spatial order
        t = full + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            t = blk(t)
        return self.head(self.decoder_norm(t))


def build_mae(cfg_model: dict, out_chans: int) -> MAE:
    e, d = cfg_model["encoder"], cfg_model["decoder"]
    return MAE(out_chans=out_chans, image_size=cfg_model["image_size"], patch_size=cfg_model["patch_size"],
               in_chans=cfg_model["in_chans"], enc_width=e["width"], enc_depth=e["depth"], enc_heads=e["heads"],
               dec_width=d["width"], dec_depth=d["depth"], dec_heads=d["heads"], mlp_ratio=e["mlp_ratio"],
               qkv_bias=cfg_model["qkv_bias"], layernorm_eps=cfg_model["layernorm_eps"],
               mask_hidden=cfg_model["mask_hidden"])


def init_weights(model: MAE, body_seed: int, head_seed: int) -> None:
    """Deterministic CPU init: shared body from `body_seed`, prediction head from `head_seed`.

    Linear: Xavier-uniform weights, zero bias; LayerNorm: ones/zeros; mask token: N(0, 0.02).
    The global RNG state is restored afterwards.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(body_seed)
        for name, m in model.named_modules():
            if name == "head":
                continue
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(model.mask_token, std=0.02)
        torch.manual_seed(head_seed)
        nn.init.xavier_uniform_(model.head.weight)
        nn.init.zeros_(model.head.bias)


def body_state(model: MAE) -> dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if not k.startswith("head.")}


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """AdamW groups: no decay for biases and normalization weights (all 1-D parameters)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def masked_loss(pred: torch.Tensor, x: torch.Tensor, mask: torch.Tensor, Q: torch.Tensor,
                cov: torch.Tensor) -> torch.Tensor:
    """Plan Section 5 loss (reference implementation; call outside autocast).

    pred [B, L, P * d] (pixel first, channel last); x [B, L, P, C] standardized patchified input;
    mask [B, L] bool, True = hidden; Q [C, d]; cov [C, C] = E[x x^T] of the standardized training spectra.
    """
    Q = Q.float()
    target = x[mask].float() @ Q                              # [N_hidden, P, d]
    output = pred[mask].float().reshape_as(target)
    energy = (Q.T @ cov.float() @ Q).trace().clamp_min(1e-8)
    return (output - target).square().sum(-1).mean() / energy
