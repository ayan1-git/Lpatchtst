"""Phase 3 orthogonal neural specialist architectures (compact for low-SNR finance).

1. MASTERLite: Cross-sectional 19-index attention + market-guided feature gating
   (inspired by AAAI 2024 MASTER; sees all active indices at timestamp t jointly).
2. MomentumTCN: Strictly causal dilated depthwise-separable TCN optimized with
   a differentiable Sharpe-ratio loss on CUSUM/changepoint-augmented sequences
   (inspired by Oxford-Man Deep Momentum Networks + CPD).
3. TimeMixerLite: Constrained macro-scale (2h / 1d / 1w / 1m) trend/residual
   decomposition MLP predicting return + expected volatility (inspired by ICLR 2024 TimeMixer).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


# ─────────────────────────────────────────────────────────────────────────────
# 1. MASTER-lite (Cross-Sectional Market-Guided Attention)
# ─────────────────────────────────────────────────────────────────────────────

class _CrossAssetBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.30) -> None:
        super().__init__()
        self.n1 = _RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.n2 = _RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.n1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.ffn(self.n2(x))
        return x


class MASTERLite(nn.Module):
    """Joint cross-sectional model: `(B, A, F)` + `(B, M)` market ctx -> `(B, A)`."""

    def __init__(
        self,
        num_features: int,
        mkt_dim: int,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.market_gate = nn.Sequential(
            nn.Linear(mkt_dim, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_features),
        )
        # Initialize gate near neutral (sigmoid(0) * 2 = 1.0)
        nn.init.zeros_(self.market_gate[-1].weight)
        nn.init.zeros_(self.market_gate[-1].bias)

        self.in_proj = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_CrossAssetBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm_out = _RMSNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.lin_skip = nn.Linear(num_features, 1)
        nn.init.zeros_(self.lin_skip.weight)
        nn.init.zeros_(self.lin_skip.bias)

    def forward(
        self,
        x: torch.Tensor,            # (B, A, F)
        mkt_ctx: torch.Tensor,      # (B, M)
        valid_mask: torch.Tensor,   # (B, A) True where asset IS active at timestamp t
    ) -> torch.Tensor:
        gate = 2.0 * torch.sigmoid(self.market_gate(mkt_ctx))  # (B, F) in (0, 2)
        xg = x * gate.unsqueeze(1)
        h = self.in_proj(xg)
        pad_mask = ~valid_mask  # MultiheadAttention ignores True entries
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        out = self.head(self.norm_out(h)).squeeze(-1) + self.lin_skip(xg).squeeze(-1)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. MomentumTCN (Causal Dilated Depthwise-Separable TCN + Direct Sharpe Loss)
# ─────────────────────────────────────────────────────────────────────────────

class _CausalTCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.35) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.dw = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.norm = nn.GroupNorm(4, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Left-only causal padding
        h = F.pad(x, (self.pad, 0))
        h = self.pw(self.dw(h))
        h = self.drop(F.silu(self.norm(h)))
        return x + h


class MomentumTCN(nn.Module):
    """Causal multi-scale dilated TCN: `(B, L, F)` -> bounded position signal `(B,)`."""

    def __init__(
        self,
        num_features: int,
        channels: int = 24,
        dilations: tuple[int, ...] = (1, 3, 9, 27),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.in_drop = nn.Dropout(0.10)
        self.in_proj = nn.Linear(num_features, channels)
        self.blocks = nn.ModuleList(
            [_CausalTCNBlock(channels, kernel_size=3, dilation=d, dropout=dropout) for d in dilations]
        )
        self.last_skip = nn.Sequential(
            nn.Linear(num_features, channels),
            nn.LayerNorm(channels),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gate_logit = nn.Parameter(torch.tensor(0.0))
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        h_in = self.in_proj(self.in_drop(x)).transpose(1, 2)  # (B, C, L)
        for blk in self.blocks:
            h_in = blk(h_in)
        seq_last = h_in[:, :, -1]
        cur_skip = self.last_skip(x[:, -1, :])
        g = torch.sigmoid(self.gate_logit)
        fused = g * seq_last + (1.0 - g) * cur_skip
        return torch.tanh(self.head(fused).squeeze(-1))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Constrained TimeMixer-lite (Macro Trading Scales: 2h / 1d / 1w / 1m)
# ─────────────────────────────────────────────────────────────────────────────

class _ScaleMixerBlock(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.40) -> None:
        super().__init__()
        self.trend_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.resid_net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: (B, S, F) -> split into macro mean (trend) and end minus mean (residual/impulse)
        trend = x_seq.mean(dim=1)
        resid = x_seq[:, -1, :] - trend
        return self.trend_net(trend) + self.resid_net(resid)


class TimeMixerLite(nn.Module):
    """Macro-scale (4, 13, 65, 260 bars) decomposition MLP: `(B, L, F)` -> `(mu, log_var)`."""

    def __init__(
        self,
        num_features: int,
        scales: tuple[int, ...] = (4, 13, 65, 260),
        hidden: int = 24,
        dropout: float = 0.40,
    ) -> None:
        super().__init__()
        self.scales = scales
        self.feat_drop = nn.Dropout(0.10)
        self.mixers = nn.ModuleList(
            [_ScaleMixerBlock(num_features, hidden=hidden, dropout=dropout) for _ in scales]
        )
        self.cur_proj = nn.Sequential(
            nn.Linear(num_features, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        # Fuse current bar + all 4 macro scales (2h, 1d, 1w, 1m)
        self.fusion = nn.Sequential(
            nn.Linear(hidden * (len(scales) + 1), hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.mu_head = nn.Linear(hidden * 2, 1)
        self.lv_head = nn.Linear(hidden * 2, 1)
        self.lin_skip = nn.Linear(num_features, 1)
        nn.init.zeros_(self.lin_skip.weight)
        nn.init.zeros_(self.lin_skip.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F) right-aligned
        xd = self.feat_drop(x)
        xt = xd.transpose(1, 2)  # (B, F, L)
        parts = [self.cur_proj(xd[:, -1, :])]
        L = xd.shape[1]
        for s_len, mixer in zip(self.scales, self.mixers):
            k = min(s_len, L)
            if k <= 1:
                pooled = xt
            else:
                # Take the trailing multiple of k for clean right-aligned macro bins
                n_bins = max(1, L // k)
                tail = xt[:, :, -n_bins * k:]
                pooled = F.avg_pool1d(tail, kernel_size=k, stride=k)
            parts.append(mixer(pooled.transpose(1, 2)))
        fused = self.fusion(torch.cat(parts, dim=-1))
        mu = self.mu_head(fused).squeeze(-1) + self.lin_skip(xd[:, -1, :]).squeeze(-1)
        log_var = self.lv_head(fused).squeeze(-1).clamp(-4.0, 4.0)
        return mu, log_var
