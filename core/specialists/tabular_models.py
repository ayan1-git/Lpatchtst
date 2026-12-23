"""Phase 2 orthogonal tabular & parameter-efficient neural specialists.

Each model has a distinct inductive bias for noisy financial returns:
  - Ridge: L2 shrinkage linear (low-SNR king)
  - Huber: Outlier-robust L1/L2 linear (resists crash prints like 2020)
  - ElasticNet: Sparse L1+L2 linear (drops collinear noise features)
  - HGB_shallow: Shallow regularized trees (depth=3, global threshold rules)
  - HGB_inter: Slightly deeper interaction trees (depth=5, higher min_leaf + L2)
  - TabM_lite: Parameter-efficient BatchEnsemble MLP (K=8 members, ICLR 2025 style)
  - CatBoost / LightGBM: Automatically included if installed in the environment.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge

warnings.filterwarnings("ignore", category=UserWarning)


def fit_predict_ridge(X_tr, y_tr, X_te, alpha: float = 2e6) -> tuple[np.ndarray, np.ndarray]:
    m = Ridge(alpha=alpha)
    m.fit(X_tr, y_tr)
    return m.predict(X_tr), m.predict(X_te)


def fit_predict_huber(X_tr, y_tr, X_te, alpha: float = 1e4, epsilon: float = 1.35) -> tuple[np.ndarray, np.ndarray]:
    m = HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=200)
    m.fit(X_tr, y_tr)
    return m.predict(X_tr), m.predict(X_te)


def fit_predict_elasticnet(X_tr, y_tr, X_te, alpha: float = 0.015, l1_ratio: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=500, tol=1e-3, random_state=42)
    m.fit(X_tr, y_tr)
    return m.predict(X_tr), m.predict(X_te)


def fit_predict_hgb(
    X_tr, y_tr, X_te,
    max_depth: int = 3,
    max_iter: int = 150,
    lr: float = 0.03,
    min_samples_leaf: int = 500,
    l2_reg: float = 50.0,
    max_bins: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    m = HistGradientBoostingRegressor(
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=lr,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_reg,
        max_bins=max_bins,
        random_state=seed,
    )
    m.fit(X_tr, y_tr)
    return m.predict(X_tr), m.predict(X_te)


class _BatchEnsembleLinear(nn.Module):
    """Parameter-efficient K-member linear layer (core building block of TabM)."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 8) -> None:
        super().__init__()
        self.k = k
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        # Rank-1 input/output adapters per ensemble member (initialized around 1.0)
        self.r = nn.Parameter(torch.ones(k, in_dim) + 0.05 * torch.randn(k, in_dim))
        self.s = nn.Parameter(torch.ones(k, out_dim) + 0.05 * torch.randn(k, out_dim))
        self.bias = nn.Parameter(torch.zeros(k, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_dim)
        h = self.linear(x * self.r.unsqueeze(0))
        return h * self.s.unsqueeze(0) + self.bias.unsqueeze(0)


class _TabMLite(nn.Module):
    """Compact parameter-efficient ensemble of K MLPs with LayerNorm + SiLU."""

    def __init__(self, in_dim: int, hidden: int = 64, k: int = 8, dropout: float = 0.35) -> None:
        super().__init__()
        self.k = k
        self.fc1 = _BatchEnsembleLinear(in_dim, hidden, k=k)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = _BatchEnsembleLinear(hidden, hidden, k=k)
        self.ln2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Parameter(torch.randn(k, hidden) * 0.02)
        self.head_bias = nn.Parameter(torch.zeros(k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, K, F)
        h = x.unsqueeze(1).expand(-1, self.k, -1)
        h = self.drop(F.silu(self.ln1(self.fc1(h))))
        h = self.drop(F.silu(self.ln2(self.fc2(h))))
        return (h * self.head.unsqueeze(0)).sum(dim=-1) + self.head_bias.unsqueeze(0)  # (B, K)


def fit_predict_tabm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    hidden: int = 64,
    k: int = 8,
    epochs: int = 8,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    weight_decay: float = 0.08,
    noise_std: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train K-member TabM-lite with independent per-member Huber loss (fast CPU/GPU)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xte_t = torch.from_numpy(X_te.astype(np.float32)).to(device)

    model = _TabMLite(X_tr.shape[1], hidden=hidden, k=k, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n = Xtr_t.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s: s + batch_size]
            xb = Xtr_t[idx]
            if noise_std > 0:
                xb = xb + torch.randn_like(xb) * noise_std
            yb = ytr_t[idx].unsqueeze(1).expand(-1, k)
            opt.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = F.smooth_l1_loss(preds, yb, beta=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        def _pred(xt: torch.Tensor) -> np.ndarray:
            out = []
            for s in range(0, xt.shape[0], 4096):
                out.append(model(xt[s: s + 4096]).mean(dim=1).cpu().numpy())
            return np.concatenate(out, axis=0)

        return _pred(Xtr_t), _pred(Xte_t)


def has_optional_gbdt() -> list[str]:
    found = []
    for pkg in ("catboost", "lightgbm"):
        try:
            __import__(pkg)
            found.append(pkg)
        except ImportError:
            pass
    return found


def fit_predict_optional(name: str, X_tr, y_tr, X_te, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if name == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(
            depth=4, iterations=400, learning_rate=0.03, l2_leaf_reg=30.0,
            random_seed=seed, verbose=0, thread_count=4,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_tr), m.predict(X_te)
    if name == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(
            max_depth=3, num_leaves=8, n_estimators=250, learning_rate=0.03,
            min_child_samples=500, reg_lambda=50.0, subsample=0.8, colsample_bytree=0.8,
            random_state=seed, n_jobs=4, verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return m.predict(X_tr), m.predict(X_te)
    raise ValueError(f"Unknown optional specialist: {name}")
