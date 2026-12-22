"""Multi-task forecasting loss: Huber + differentiable batch-IC + BCE + detached NLL."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


def batch_pearson_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable `1 - PearsonCorr(pred, target)` computed per horizon column."""
    if pred.shape[0] < 8:
        return pred.new_zeros(())
    p = pred.float()
    t = target.float()
    pc = p - p.mean(dim=0, keepdim=True)
    tc = t - t.mean(dim=0, keepdim=True)
    cov = (pc * tc).mean(dim=0)
    p_std = torch.sqrt(pc.pow(2).mean(dim=0) + eps)
    t_std = torch.sqrt(tc.pow(2).mean(dim=0) + eps)
    corr = cov / (p_std * t_std)
    # Zero out degenerate zero-variance target columns safely
    valid = (t.std(dim=0) > eps).float()
    if valid.sum() == 0:
        return pred.new_zeros(())
    return ((1.0 - corr) * valid).sum() / valid.sum()


class MultiTaskForecastLoss(nn.Module):
    """Joint multi-horizon loss aligned with ranking quality (IC) & calibration.

    - `mu` trained with `SmoothL1` + differentiable `batch_pearson_loss`.
    - `log_std` trained with Gaussian NLL using **detached `mu`** so the
      uncertainty head never distorts expected-return gradients.
    - `dir_logit` trained with `BCEWithLogitsLoss` on `target > 0`.
    """

    def __init__(
        self,
        horizons: Sequence[int] = config.HORIZONS,
        primary_horizon: int = config.PRIMARY_HORIZON,
        primary_weight: float = config.PRIMARY_HORIZON_LOSS_WEIGHT,
        aux_weight: float = config.AUX_HORIZON_LOSS_WEIGHT,
        huber_beta: float = config.LOSS_HUBER_BETA,
        huber_weight: float = config.LOSS_HUBER_WEIGHT,
        ic_weight: float = config.LOSS_IC_WEIGHT,
        dir_weight: float = config.LOSS_DIR_WEIGHT,
        nll_weight: float = config.LOSS_NLL_WEIGHT,
    ) -> None:
        super().__init__()
        self.horizons = [int(h) for h in horizons]
        self.huber_beta = float(huber_beta)
        self.huber_weight = float(huber_weight)
        self.ic_weight = float(ic_weight)
        self.dir_weight = float(dir_weight)
        self.nll_weight = float(nll_weight)

        weights = [
            float(primary_weight) if h == int(primary_horizon) else float(aux_weight)
            for h in self.horizons
        ]
        w_t = torch.tensor(weights, dtype=torch.float32)
        w_t = w_t / w_t.sum()
        self.register_buffer("horizon_weights", w_t)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        mu = outputs["mu"].float()
        log_std = outputs["log_std"].float()
        dir_logit = outputs["dir_logit"].float()
        y = target.float()
        hw = self.horizon_weights.to(mu.device)

        # 1. Huber loss (per horizon, weighted)
        huber_per_h = F.smooth_l1_loss(mu, y, beta=self.huber_beta, reduction="none").mean(dim=0)
        loss_huber = (huber_per_h * hw).sum()

        # 2. Batch Pearson IC loss (primary + aux weighted)
        if self.ic_weight > 0.0 and mu.shape[0] >= 8:
            pc = mu - mu.mean(dim=0, keepdim=True)
            yc = y - y.mean(dim=0, keepdim=True)
            cov = (pc * yc).mean(dim=0)
            p_std = torch.sqrt(pc.pow(2).mean(dim=0) + 1e-6)
            y_std = torch.sqrt(yc.pow(2).mean(dim=0) + 1e-6)
            corr = cov / (p_std * y_std)
            valid = (y.std(dim=0) > 1e-6).float()
            w_eff = hw * valid
            loss_ic = (
                ((1.0 - corr) * w_eff).sum() / w_eff.sum()
                if w_eff.sum() > 0
                else mu.new_zeros(())
            )
        else:
            loss_ic = mu.new_zeros(())

        # 3. Direction BCE loss
        y_dir = (y > 0.0).float()
        bce_per_h = F.binary_cross_entropy_with_logits(dir_logit, y_dir, reduction="none").mean(dim=0)
        loss_dir = (bce_per_h * hw).sum()

        # 4. Calibrated aleatoric uncertainty (detached mu -> zero interference)
        var = torch.exp(2.0 * log_std).clamp(min=1e-4, max=50.0)
        nll_per_h = (0.5 * ((y - mu.detach()).pow(2) / var + 2.0 * log_std)).mean(dim=0)
        loss_nll = (nll_per_h * hw).sum()

        total = (
            self.huber_weight * loss_huber
            + self.ic_weight * loss_ic
            + self.dir_weight * loss_dir
            + self.nll_weight * loss_nll
        )
        return total, {
            "huber": float(loss_huber.detach()),
            "ic_loss": float(loss_ic.detach()),
            "dir_bce": float(loss_dir.detach()),
            "nll": float(loss_nll.detach()),
        }
