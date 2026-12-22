"""True LPatchTST: right-aligned patching + masked bidirectional SDPA + skip heads.

Fixes every flaw from the legacy architecture:
  - Actual patching (`patch_len`, `stride`) aligned to the right so the latest
    bar `t` is always contained in the final patch (never truncated).
  - Proper Pre-RMSNorm bidirectional Transformer blocks using PyTorch SDPA
    with exact `key_padding_mask` propagation (masked pad positions cannot
    affect unmasked patch representations or pooling).
  - Proper SwiGLU FFN: `W_down(silu(W_gate x) * W_up x)`.
  - Zero dead parameters: attention pooling over all valid patches + last
    patch token + latest-bar skip + direct linear residual skip.
  - Multi-horizon multi-task output dict: `mu`, `log_std`, `dir_logit`
    each shaped `(B, len(horizons))` — no zero-atom median collapse.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (xf * rms).to(orig_dtype) * self.weight


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        rand.floor_()
        return x.div(keep) * rand


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class MaskedSDPA(nn.Module):
    """Bidirectional multi-head self-attention via SDPA with padding-mask safety."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        patch_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if patch_pad_mask is not None and patch_pad_mask.any():
            # True = keep for SDPA bool mask.
            # Safety: ensure at least the last token stays unmasked per row (no NaN softmax).
            valid = ~patch_pad_mask
            attn_mask = valid.view(B, 1, 1, N).expand(B, 1, N, N)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.resid_dropout(self.out_proj(out))


class PatchEncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: float = 2.0,
        dropout: float = 0.2,
        drop_path: float = 0.1,
    ) -> None:
        super().__init__()
        hidden = max(d_model, int(round(d_model * ffn_mult)))
        self.norm1 = RMSNorm(d_model)
        self.attn = MaskedSDPA(d_model, n_heads, dropout=dropout)
        self.dp1 = DropPath(drop_path)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden, dropout=dropout)
        self.dp2 = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        patch_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.dp1(self.attn(self.norm1(x), patch_pad_mask=patch_pad_mask))
        x = x + self.dp2(self.ffn(self.norm2(x)))
        return x


class AttentionPool(nn.Module):
    """Single-query masked attention pooling over patch tokens (zero dead params)."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        patch_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)  # (B, N)
        if patch_pad_mask is not None and patch_pad_mask.any():
            logits = logits.masked_fill(patch_pad_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        weights = self.dropout(weights)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1)


class LPatchTST(nn.Module):
    """Multi-horizon financial PatchTST with right-aligned patching and skip heads."""

    def __init__(
        self,
        num_features: int,
        seq_len: int = config.LOOKBACK_WINDOW,
        patch_len: int = config.PATCH_LEN,
        stride: int = config.STRIDE,
        stem_dim: int = config.STEM_DIM,
        d_model: int = config.D_MODEL,
        n_heads: int = config.N_HEADS,
        n_layers: int = config.N_LAYERS,
        ffn_mult: float = config.FFN_MULT,
        dropout: float = config.DROPOUT,
        drop_path: float = config.DROP_PATH,
        feat_drop: float = config.FEAT_DROP,
        patch_drop: float = config.PATCH_DROP,
        horizons: Sequence[int] = config.HORIZONS,
        use_last_bar_skip: bool = config.USE_LAST_BAR_SKIP,
        use_linear_skip: bool = config.USE_LINEAR_SKIP,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.seq_len = int(seq_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.stem_dim = int(stem_dim)
        self.d_model = int(d_model)
        self.feat_drop_p = float(feat_drop)
        self.patch_drop_p = float(patch_drop)
        self.horizons = [int(h) for h in horizons]
        self.num_horizons = len(self.horizons)
        self.use_last_bar_skip = bool(use_last_bar_skip)
        self.use_linear_skip = bool(use_linear_skip)

        # Compute exact left padding so bar t (index seq_len - 1) ends the LAST patch.
        if self.seq_len <= self.patch_len:
            self.left_pad = self.patch_len - self.seq_len
        else:
            rem = (self.seq_len - self.patch_len) % self.stride
            self.left_pad = (self.stride - rem) % self.stride
        padded_len = self.seq_len + self.left_pad
        self.num_patches = (padded_len - self.patch_len) // self.stride + 1

        # Compact bottleneck patch stem: shared per-bar projection -> patch Conv1d
        # (~10x fewer params than flattening patch_len * num_features directly).
        self.bar_stem = nn.Sequential(
            nn.Linear(self.num_features, self.stem_dim, bias=False),
            RMSNorm(self.stem_dim),
            nn.GELU(),
        )
        self.patch_conv = nn.Conv1d(
            in_channels=self.stem_dim,
            out_channels=self.d_model,
            kernel_size=self.patch_len,
            stride=self.stride,
            bias=True,
        )
        self.patch_norm = RMSNorm(self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.embed_drop = nn.Dropout(dropout)

        # Encoder blocks with linearly spaced stochastic depth
        dp_rates = torch.linspace(0.0, drop_path, steps=max(n_layers, 1)).tolist()
        self.blocks = nn.ModuleList([
            PatchEncoderBlock(
                d_model=self.d_model,
                n_heads=n_heads,
                ffn_mult=ffn_mult,
                dropout=dropout,
                drop_path=dp_rates[i],
            )
            for i in range(n_layers)
        ])
        self.encoder_norm = RMSNorm(self.d_model)

        # Pooling: attention-pooled patches + final valid patch
        self.attn_pool = AttentionPool(self.d_model, dropout=0.0)
        self.seq_head = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            RMSNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Learnable gate scaling sequence residual contribution vs current-bar MLP
        # (init sigmoid(-1.5) ≈ 0.18 so 42 historical patches don't drown bar t early).
        self.seq_gate_logit = nn.Parameter(torch.full((self.d_model,), -1.5))

        if self.use_last_bar_skip:
            self.last_bar_proj = nn.Sequential(
                nn.Linear(self.num_features, self.d_model * 2),
                RMSNorm(self.d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model * 2, self.d_model),
                RMSNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.last_bar_proj = None

        self.head_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            RMSNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(self.d_model, self.num_horizons)
        self.log_std_head = nn.Linear(self.d_model, self.num_horizons)
        self.dir_head = nn.Linear(self.d_model, self.num_horizons)

        # Direct regularized linear residual skip from latest bar (starts near ridge).
        if self.use_linear_skip:
            self.linear_skip = nn.Linear(self.num_features, self.num_horizons)
        else:
            self.linear_skip = None

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small initial neural residual gain prevents wild early predictions on noisy returns.
        nn.init.trunc_normal_(self.mu_head.weight, std=0.01)
        nn.init.zeros_(self.mu_head.bias)
        # log_std bias = 0 -> initial sigma ~= 1.0 (matches vol-normalized targets!).
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.zeros_(self.log_std_head.bias)
        if self.linear_skip is not None:
            nn.init.trunc_normal_(self.linear_skip.weight, std=0.01)
            nn.init.zeros_(self.linear_skip.bias)

    def _patchify(
        self,
        features: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-aligned unfold into `(B, N, P * F)` and patch mask `(B, N)`."""
        B, L, F_dim = features.shape
        if L != self.seq_len:
            # Pad or crop from the left so bar t (index -1) is always preserved.
            if L > self.seq_len:
                features = features[:, -self.seq_len :, :]
                if key_padding_mask is not None:
                    key_padding_mask = key_padding_mask[:, -self.seq_len :]
                L = self.seq_len
            else:
                extra = self.seq_len - L
                features = F.pad(features, (0, 0, extra, 0))
                if key_padding_mask is None:
                    key_padding_mask = torch.zeros(
                        (B, L), dtype=torch.bool, device=features.device
                    )
                key_padding_mask = F.pad(key_padding_mask, (extra, 0), value=True)
                L = self.seq_len

        if self.left_pad > 0:
            features = F.pad(features, (0, 0, self.left_pad, 0))
            if key_padding_mask is None:
                key_padding_mask = torch.zeros(
                    (B, L), dtype=torch.bool, device=features.device
                )
            key_padding_mask = F.pad(key_padding_mask, (self.left_pad, 0), value=True)

        # Zero padded bars BEFORE the shared per-bar stem so arbitrary garbage at
        # masked positions can never leak into partial boundary patches.
        if key_padding_mask is not None:
            valid_bar = (~key_padding_mask).to(features.dtype).unsqueeze(-1)
            features = features * valid_bar

        h_bar = self.bar_stem(features)  # (B, L_pad, stem_dim)
        if key_padding_mask is not None:
            h_bar = h_bar * (~key_padding_mask).to(h_bar.dtype).unsqueeze(-1)

        # Right-aligned patch convolution: (B, stem_dim, L_pad) -> (B, N, d_model)
        patches = self.patch_conv(h_bar.transpose(1, 2)).transpose(1, 2)
        patches = self.patch_norm(patches)

        if key_padding_mask is None:
            patch_pad_mask = torch.zeros(
                (B, self.num_patches), dtype=torch.bool, device=features.device
            )
            return patches, patch_pad_mask

        bar_mask_unf = key_padding_mask.unfold(dimension=1, size=self.patch_len, step=self.stride)
        patch_pad_mask = bar_mask_unf.all(dim=-1)
        patch_pad_mask[:, -1] = False
        return patches, patch_pad_mask

    def forward(
        self,
        features: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        features : `(B, L, F)` scaled stationary features (newest bar at index `-1`).
        key_padding_mask : optional bool `(B, L)`, `True` = left-padded position.

        Returns
        -------
        dict with keys `mu`, `log_std`, `dir_logit`, each shape `(B, H)`.
        """
        # Feature-channel dropout during training prevents single-feature memorization.
        if self.training and self.feat_drop_p > 0.0:
            keep = 1.0 - self.feat_drop_p
            ch_mask = (torch.rand((features.shape[0], 1, features.shape[2]), device=features.device) < keep).to(features.dtype) / keep
            features = features * ch_mask

        last_bar = features[:, -1, :]
        x, patch_pad_mask = self._patchify(features, key_padding_mask=key_padding_mask)

        # Random historical-patch dropout during training (never masks final patch).
        if self.training and self.patch_drop_p > 0.0 and self.num_patches > 1:
            drop_hist = torch.rand((x.shape[0], self.num_patches - 1), device=x.device) < self.patch_drop_p
            hist_mask = patch_pad_mask[:, :-1] | drop_hist
            patch_pad_mask = torch.cat([hist_mask, patch_pad_mask[:, -1:]], dim=1)

        x = x + self.pos_embed
        x = self.embed_drop(x)

        for blk in self.blocks:
            x = blk(x, patch_pad_mask=patch_pad_mask)
        x = self.encoder_norm(x)

        pooled = self.attn_pool(x, patch_pad_mask=patch_pad_mask)
        last_patch = x[:, -1, :]
        seq_feat = self.seq_head(torch.cat([pooled, last_patch], dim=-1))
        gate = torch.sigmoid(self.seq_gate_logit)

        if self.last_bar_proj is not None:
            bar_feat = self.last_bar_proj(last_bar)
            fused = bar_feat + gate * seq_feat
        else:
            fused = gate * seq_feat
        h = self.head_mlp(fused)

        mu = self.mu_head(h)
        if self.linear_skip is not None:
            mu = mu + self.linear_skip(last_bar)
        log_std = self.log_std_head(h).clamp(min=-3.0, max=2.0)
        dir_logit = self.dir_head(h)
        return {
            "mu": mu,
            "log_std": log_std,
            "dir_logit": dir_logit,
        }

    def model_config_dict(self) -> dict:
        return {
            "num_features": self.num_features,
            "seq_len": self.seq_len,
            "patch_len": self.patch_len,
            "stride": self.stride,
            "stem_dim": self.stem_dim,
            "d_model": self.d_model,
            "n_heads": self.blocks[0].attn.n_heads,
            "n_layers": len(self.blocks),
            "ffn_mult": self.blocks[0].ffn.w_gate.out_features / float(self.d_model),
            "dropout": self.embed_drop.p,
            "drop_path": self.blocks[-1].dp1.drop_prob if self.blocks else 0.0,
            "feat_drop": self.feat_drop_p,
            "patch_drop": self.patch_drop_p,
            "horizons": list(self.horizons),
            "use_last_bar_skip": self.use_last_bar_skip,
            "use_linear_skip": self.use_linear_skip,
        }

    @classmethod
    def from_config_dict(cls, cfg: dict) -> "LPatchTST":
        return cls(**cfg)
