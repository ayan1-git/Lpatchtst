"""Phase 3 Zero-Peek 8-Year Expanding WFV & Final Multi-Specialist Bundle Trainer.

Evaluates ALL orthogonal specialists on identical purged expanding folds (2019-2026):
  - Ridge_v4       (54f linear shrinkage — Phase 2 champion anchor)
  - TabM_v3        (37f BatchEnsemble MLP — orthogonal neural anchor, corr=0.36)
  - TabM_v4        (54f BatchEnsemble MLP — strong in multi-regime 2025-2026)
  - HGB_v3         (37f shallow regularized tree baseline)
  - CatBoost_v3/v4 (auto-enabled when catboost installed — Ordered Boosting)
  - LightGBM_v3/v4 (auto-enabled when lightgbm installed)
  - MASTER_lite    (54f cross-sectional 19-index attention + market-guided gate)
  - MomentumTCN    (54f causal dilated TCN trained w/ differentiable Sharpe loss)
  - TimeMixer_lite (37f constrained 2h/1d/1w/1m trend/resid decomposition + vol head)
  - LPatchTST_v3   (optional: loads results/wfv_lpatchtst.json or trains via --train-lpatch)

Usage:
  # Full Kaggle GPU zero-peek WFV + final bundle:
  python3 -u core/specialists/run_phase3_wfv.py --train-final

  # Fast local smoke verification:
  python3 -u core/specialists/run_phase3_wfv.py --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.extra_features import EXTRA_FEATURE_COLS, augment_panel_with_extra_features  # noqa: E402
from specialists.neural_models import MASTERLite, MomentumTCN, TimeMixerLite  # noqa: E402
from specialists.tabular_models import (  # noqa: E402
    _TabMLite,
    fit_predict_hgb,
    fit_predict_optional,
    fit_predict_ridge,
    fit_predict_tabm,
    has_optional_gbdt,
)

warnings.filterwarnings("ignore")


def _safe_ic(p: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(p) & np.isfinite(y)
    if m.sum() < 10 or np.std(p[m]) < 1e-12 or np.std(y[m]) < 1e-12:
        return 0.0
    return float(np.corrcoef(p[m], y[m])[0, 1])


def _apply_vol_target(port_r: pd.Series, target_ann_vol: float = 0.12, lookback_days: int = 20) -> pd.Series:
    rv = port_r.rolling(lookback_days, min_periods=10).std().shift(1) * np.sqrt(252.0)
    scale = (target_ann_vol / (rv + 1e-8)).clip(lower=0.25, upper=1.50).fillna(1.0)
    return port_r * scale


def _fit_tabm_state_dicts(X_tr: np.ndarray, y_tr: np.ndarray, epochs: int = 8, seeds: tuple[int, ...] = (42, 43, 44), device: torch.device = torch.device("cpu")):
    Xtr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    ytr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    sds = []
    for sd in seeds:
        _set_seed(sd)
        model = _TabMLite(X_tr.shape[1], hidden=64, k=8, dropout=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.08)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        n = Xtr_t.shape[0]
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, 2048):
                idx = perm[s: s + 2048]
                xb = Xtr_t[idx] + torch.randn_like(Xtr_t[idx]) * 0.10
                yb = ytr_t[idx].unsqueeze(1).expand(-1, 8)
                opt.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(model(xb), yb, beta=1.0)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        sds.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    return None, sds


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# GPU-Resident Sequence & Cross-Sectional Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pack_seq_assets(assets: list[AssetSeries], scaler: FeatureScaler, seq_len: int, device: torch.device):
    """Left-pad every asset once on device for branchless causal window gather."""
    pad_len = seq_len - 1
    feats, masks, tgts = [], [], []
    for a in assets:
        X = scaler.transform(a.features)
        T, Fdim = X.shape
        xp = np.zeros((pad_len + T, Fdim), dtype=np.float32)
        xp[pad_len:] = X
        mp = np.zeros(pad_len + T, dtype=bool)
        mp[:pad_len] = True
        feats.append(torch.from_numpy(xp).to(device))
        masks.append(torch.from_numpy(mp).to(device))
        tgts.append(torch.from_numpy(np.nan_to_num(a.y_norm, nan=0.0).astype(np.float32)).to(device))
    return feats, masks, tgts, pad_len


def _gather_seq_batch(feats, tgts, idx_np: np.ndarray, offsets: torch.Tensor, pad_len: int, p_idx: int, device: torch.device):
    """Fast GPU gather from per-asset contiguous tensors."""
    a_ids = idx_np[:, 0]
    bars = idx_np[:, 1]
    xs, ys = [], []
    for ai in np.unique(a_ids):
        m = a_ids == ai
        b = torch.from_numpy(bars[m].astype(np.int64)).to(device)
        win = (b + pad_len).unsqueeze(1) + offsets.unsqueeze(0)
        xs.append(feats[int(ai)][win])
        ys.append(tgts[int(ai)][b, p_idx])
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _train_predict_tcn(
    assets: list[AssetSeries],
    scaler: FeatureScaler,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    p_idx: int,
    device: torch.device,
    seq_len: int = 130,
    epochs: int = 6,
    batch_size: int = 512,
    lr: float = 4e-4,
    seeds: tuple[int, ...] = (42, 43),
    return_models: bool = False,
):
    feats, _, tgts, pad_len = _pack_seq_assets(assets, scaler, seq_len, device)
    offsets = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)
    # Pack assets -> flat global offset table for ultra-fast GPU shuffle without python loops
    cum = []
    cur = 0
    for f in feats:
        cum.append(cur)
        cur += f.shape[0]
    big_x = torch.cat(feats, dim=0)
    big_y = torch.cat(tgts, dim=0)
    cum_t = np.asarray(cum, dtype=np.int64)
    # Map (a_idx, bar) -> global index in big_x (and shifted target index)
    y_cum = []
    yc = 0
    for t in tgts:
        y_cum.append(yc)
        yc += t.shape[0]
    y_cum_t = np.asarray(y_cum, dtype=np.int64)

    tr_gx = torch.from_numpy(cum_t[tr_idx[:, 0]] + pad_len + tr_idx[:, 1]).to(device)
    tr_gy = torch.from_numpy(y_cum_t[tr_idx[:, 0]] + tr_idx[:, 1]).to(device)
    te_gx = torch.from_numpy(cum_t[te_idx[:, 0]] + pad_len + te_idx[:, 1]).to(device)
    Fdim = big_x.shape[1]
    amp_ok = device.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_ok else torch.float32)

    preds_sum = np.zeros(len(te_idx), dtype=np.float64)
    saved_sds = []
    for sd in seeds:
        _set_seed(sd)
        model = MomentumTCN(Fdim, channels=24, dilations=(1, 3, 9, 27), dropout=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.10)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        model.train()
        n = tr_gx.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                sel = perm[s: s + batch_size]
                if sel.numel() < 32:
                    continue
                win = tr_gx[sel].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win]
                xb = xb + torch.randn_like(xb) * 0.10
                yb = big_y[tr_gy[sel], p_idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    pos = model(xb)
                    strat = pos * yb
                    # Differentiable Sharpe loss + gentle SmoothL1 calibration anchor
                    sharpe_loss = -strat.mean() / (strat.std(unbiased=False) + 1e-4)
                    reg_loss = F.smooth_l1_loss(pos, torch.tanh(yb), beta=0.5)
                    loss = 0.65 * sharpe_loss + 0.35 * reg_loss
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        out_parts = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 1024):
                win = te_gx[s: s + 1024].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    out_parts.append(model(xb).float().cpu().numpy())
        preds_sum += np.concatenate(out_parts, axis=0)
        if return_models:
            saved_sds.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

    return preds_sum / float(len(seeds)), saved_sds


def _train_predict_timemixer(
    assets: list[AssetSeries],
    scaler: FeatureScaler,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    p_idx: int,
    device: torch.device,
    seq_len: int = 260,
    epochs: int = 6,
    batch_size: int = 512,
    lr: float = 5e-4,
    seeds: tuple[int, ...] = (42, 43),
    return_models: bool = False,
):
    feats, _, tgts, pad_len = _pack_seq_assets(assets, scaler, seq_len, device)
    offsets = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)
    cum, y_cum = [], []
    c1 = c2 = 0
    for f, t in zip(feats, tgts):
        cum.append(c1); c1 += f.shape[0]
        y_cum.append(c2); c2 += t.shape[0]
    big_x = torch.cat(feats, dim=0)
    big_y = torch.cat(tgts, dim=0)
    cum_t = np.asarray(cum, dtype=np.int64)
    y_cum_t = np.asarray(y_cum, dtype=np.int64)

    tr_gx = torch.from_numpy(cum_t[tr_idx[:, 0]] + pad_len + tr_idx[:, 1]).to(device)
    tr_gy = torch.from_numpy(y_cum_t[tr_idx[:, 0]] + tr_idx[:, 1]).to(device)
    te_gx = torch.from_numpy(cum_t[te_idx[:, 0]] + pad_len + te_idx[:, 1]).to(device)
    Fdim = big_x.shape[1]
    amp_ok = device.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_ok else torch.float32)

    preds_sum = np.zeros(len(te_idx), dtype=np.float64)
    saved_sds = []
    for sd in seeds:
        _set_seed(sd)
        model = TimeMixerLite(Fdim, scales=(4, 13, 65, 260), hidden=24, dropout=0.40).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.15)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        model.train()
        n = tr_gx.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                sel = perm[s: s + batch_size]
                if sel.numel() < 32:
                    continue
                win = tr_gx[sel].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win]
                xb = xb + torch.randn_like(xb) * 0.12
                yb = big_y[tr_gy[sel], p_idx]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    mu, lv = model(xb)
                    huber = F.smooth_l1_loss(mu, yb, beta=1.0)
                    # Mild batch-IC auxiliary + detached-mu variance NLL
                    d_mu = mu - mu.mean()
                    d_y = yb - yb.mean()
                    ic = (d_mu * d_y).sum() / (torch.sqrt((d_mu ** 2).sum() * (d_y ** 2).sum()) + 1e-6)
                    nll = 0.5 * (lv + ((yb - mu.detach()) ** 2) * torch.exp(-lv))
                    loss = huber - 0.05 * ic + 0.05 * nll.mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        out_parts = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 1024):
                win = te_gx[s: s + 1024].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    mu, _ = model(xb)
                    out_parts.append(mu.float().cpu().numpy())
        preds_sum += np.concatenate(out_parts, axis=0)
        if return_models:
            saved_sds.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

    return preds_sum / float(len(seeds)), saved_sds


def _build_master_tensors(
    assets: list[AssetSeries],
    feat_cols: list[str],
    p_idx: int,
    start_date: str | None,
    end_date: str | None,
    scaler: FeatureScaler,
):
    """Align panel into `(T_u, A, F)`, `(T_u, M)` market ctx, `(T_u, A)` y, `(T_u, A)` valid_mask."""
    mkt_names = ["mkt_ret_1", "mkt_ret_4", "mkt_ret_13", "mkt_ret_65", "mkt_breadth_13", "mkt_vol_z", "xs_disp_13"]
    mkt_idxs = [feat_cols.index(c) for c in mkt_names if c in feat_cols]

    s_ts = pd.Timestamp(start_date) if start_date else None
    e_ts = pd.Timestamp(end_date) if end_date else None
    all_ts = sorted({ts for a in assets for ts in a.dates if (s_ts is None or ts >= s_ts) and (e_ts is None or ts <= e_ts)})
    ts_to_row = {ts: i for i, ts in enumerate(all_ts)}
    T_u, A, Fdim = len(all_ts), len(assets), len(feat_cols)

    X = np.zeros((T_u, A, Fdim), dtype=np.float32)
    Y = np.zeros((T_u, A), dtype=np.float32)
    V = np.zeros((T_u, A), dtype=bool)
    for ai, a in enumerate(assets):
        m = np.ones(len(a.dates), dtype=bool)
        if s_ts is not None:
            m &= a.dates >= s_ts
        if e_ts is not None:
            m &= a.dates <= e_ts
        m &= np.isfinite(a.y_norm[:, p_idx])
        bars = np.flatnonzero(m)
        if len(bars) == 0:
            continue
        rows = np.array([ts_to_row[a.dates[b]] for b in bars], dtype=np.int64)
        X[rows, ai] = scaler.transform(a.features[bars])
        Y[rows, ai] = a.y_norm[bars, p_idx]
        V[rows, ai] = True

    keep = V.any(axis=1)
    X, Y, V = X[keep], Y[keep], V[keep]
    kept_ts = pd.DatetimeIndex([all_ts[i] for i in np.flatnonzero(keep)])

    # Market context = average of active assets' market-level columns
    denom = np.maximum(V.sum(axis=1, keepdims=True), 1).astype(np.float32)
    mkt_ctx = (X[:, :, mkt_idxs] * V[:, :, None]).sum(axis=1) / denom  # (T_u, M)
    return X, mkt_ctx, Y, V, kept_ts


def _train_predict_master(
    assets: list[AssetSeries],
    feat_cols: list[str],
    scaler: FeatureScaler,
    tr_end: str,
    te_start: str,
    te_end: str,
    te_idx: np.ndarray,
    p_idx: int,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 5e-4,
    seeds: tuple[int, ...] = (42, 43),
    return_models: bool = False,
):
    Xtr, Mtr, Ytr, Vtr, _ = _build_master_tensors(assets, feat_cols, p_idx, None, tr_end, scaler)
    Xte, Mte, _, Vte, te_ts = _build_master_tensors(assets, feat_cols, p_idx, te_start, te_end, scaler)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    Mtr_t = torch.from_numpy(Mtr).to(device)
    Ytr_t = torch.from_numpy(Ytr).to(device)
    Vtr_t = torch.from_numpy(Vtr).to(device)

    Xte_t = torch.from_numpy(Xte).to(device)
    Mte_t = torch.from_numpy(Mte).to(device)
    Vte_t = torch.from_numpy(Vte).to(device)

    Fdim, Mdim = Xtr.shape[2], Mtr.shape[1]
    preds_grid = np.zeros((Xte.shape[0], Xte.shape[1]), dtype=np.float64)
    saved_sds = []
    for sd in seeds:
        _set_seed(sd)
        model = MASTERLite(Fdim, Mdim, d_model=32, n_heads=4, n_layers=2, dropout=0.35).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.15)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        model.train()
        n = Xtr_t.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                sel = perm[s: s + batch_size]
                if sel.numel() < 16:
                    continue
                xb = Xtr_t[sel] + torch.randn_like(Xtr_t[sel]) * 0.12
                mb = Mtr_t[sel]
                yb = Ytr_t[sel]
                vb = Vtr_t[sel]
                opt.zero_grad(set_to_none=True)
                pred = model(xb, mb, vb)
                pv, yv = pred[vb], yb[vb]
                huber = F.smooth_l1_loss(pv, yv, beta=1.0)
                # Batch IC loss across active asset-timestamps
                dp, dy = pv - pv.mean(), yv - yv.mean()
                ic = (dp * dy).sum() / (torch.sqrt((dp ** 2).sum() * (dy ** 2).sum()) + 1e-6)
                loss = huber - 0.08 * ic
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

        model.eval()
        parts = []
        with torch.no_grad():
            for s in range(0, Xte_t.shape[0], 512):
                parts.append(model(Xte_t[s: s + 512], Mte_t[s: s + 512], Vte_t[s: s + 512]).float().cpu().numpy())
        preds_grid += np.concatenate(parts, axis=0)
        if return_models:
            saved_sds.append({k: v.detach().cpu() for k, v in model.state_dict().items()})

    preds_grid /= float(len(seeds))
    ts_to_row = {ts: i for i, ts in enumerate(te_ts)}
    out = np.zeros(len(te_idx), dtype=np.float64)
    for k, (ai, bar) in enumerate(te_idx):
        row = ts_to_row.get(assets[int(ai)].dates[int(bar)])
        if row is not None:
            out[k] = preds_grid[row, int(ai)]
    return out, saved_sds


def _sorted_te_indices(assets: list[AssetSeries], te_idx: np.ndarray) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    """Return `te_idx` sorted identically to `collect_tabular_slice`."""
    dates_l, names_l, y_l, fwd_l = [], [], [], []
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    for ai, b in te_idx:
        a = assets[int(ai)]
        dates_l.append(a.dates[int(b)])
        names_l.append(a.name)
        y_l.append(a.y_norm[int(b), p_idx])
        fwd_l.append(a.fwd_raw[int(b), p_idx])
    d_idx = pd.DatetimeIndex(dates_l)
    order = np.argsort(d_idx.values, kind="stable")
    return te_idx[order], d_idx[order], np.asarray(names_l, dtype=object)[order], np.asarray(y_l, dtype=np.float64)[order], np.asarray(fwd_l, dtype=np.float64)[order]


def run_phase3_wfv(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 3 Specialist Desk | Device={device} | Smoke={args.smoke}", flush=True)

    base_assets, base_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    aug_assets, aug_cols, _ = augment_panel_with_extra_features(base_assets, base_cols)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    opt_gbdt = has_optional_gbdt()
    print(f"Loaded {len(base_assets)} assets | v3={len(base_cols)}f | v4={len(aug_cols)}f | Optional GBDTs={opt_gbdt or 'none'}", flush=True)

    years = [2025, 2026] if args.smoke else list(config.WFV_TEST_YEARS)
    seq_stride = 13 if args.smoke else args.seq_stride
    tab_stride = 13 if args.smoke else 2
    n_ep_tcn = 2 if args.smoke else 6
    n_ep_mix = 2 if args.smoke else 6
    n_ep_mas = 3 if args.smoke else 12
    n_ep_tabm = 2 if args.smoke else 8
    seeds = (42,) if args.smoke else (42, 43)

    model_names = ["Ridge_v4", "TabM_v3", "TabM_v4", "HGB_v3"]
    for g in opt_gbdt:
        model_names += [f"{g}_v3", f"{g}_v4"]
    model_names += ["MASTER_lite", "MomentumTCN", "TimeMixer_lite"]

    oof = {m: [] for m in model_names}
    d_all, a_all, y_all, fwd_all = [], [], [], []
    per_year: dict[int, dict] = {}
    t_total = time.time()

    for yr in years:
        t0 = time.time()
        tr_end = f"{yr - 1}-12-15"
        te_start, te_end = f"{yr}-01-01", f"{yr}-12-31"
        tr_idx_seq = build_split_indices(base_assets, None, tr_end, stride=seq_stride, require_targets=True)
        tr_idx_tab = build_split_indices(base_assets, None, tr_end, stride=1, require_targets=True)
        te_idx_raw = build_split_indices(base_assets, te_start, te_end, stride=1, require_targets=True)
        if len(tr_idx_tab) < 2000 or len(te_idx_raw) < 500:
            continue
        te_idx, d_te, a_te, y_te, fwd_te = _sorted_te_indices(base_assets, te_idx_raw)

        # Fit scalers strictly on TRAIN ONLY
        Xtr_v3_raw, ytr_v3_all, _, _, _ = collect_tabular_slice(base_assets, tr_idx_tab, scaler=None)
        sc_v3 = FeatureScaler(base_cols).fit(Xtr_v3_raw)
        Xtr_v3 = sc_v3.transform(Xtr_v3_raw)
        Xte_v3, _, _, _, _ = collect_tabular_slice(base_assets, te_idx, scaler=sc_v3)
        ytr_v3 = ytr_v3_all[:, p_idx]

        Xtr_v4_raw, ytr_v4_all, _, _, _ = collect_tabular_slice(aug_assets, tr_idx_tab, scaler=None)
        sc_v4 = FeatureScaler(aug_cols).fit(Xtr_v4_raw)
        Xtr_v4 = sc_v4.transform(Xtr_v4_raw)
        Xte_v4, _, _, _, _ = collect_tabular_slice(aug_assets, te_idx, scaler=sc_v4)
        ytr_v4 = ytr_v4_all[:, p_idx]

        preds: dict[str, np.ndarray] = {}
        _, preds["Ridge_v4"] = fit_predict_ridge(Xtr_v4, ytr_v4, Xte_v4, alpha=2e6)
        _, preds["TabM_v3"] = fit_predict_tabm(Xtr_v3[::tab_stride], ytr_v3[::tab_stride], Xte_v3, epochs=n_ep_tabm, seed=42)
        _, preds["TabM_v4"] = fit_predict_tabm(Xtr_v4[::tab_stride], ytr_v4[::tab_stride], Xte_v4, epochs=n_ep_tabm, seed=42)
        _, preds["HGB_v3"] = fit_predict_hgb(Xtr_v3[::tab_stride], ytr_v3[::tab_stride], Xte_v3)
        for g in opt_gbdt:
            _, preds[f"{g}_v3"] = fit_predict_optional(g, Xtr_v3[::tab_stride], ytr_v3[::tab_stride], Xte_v3, seed=42)
            _, preds[f"{g}_v4"] = fit_predict_optional(g, Xtr_v4[::tab_stride], ytr_v4[::tab_stride], Xte_v4, seed=42)

        preds["MASTER_lite"], _ = _train_predict_master(
            aug_assets, aug_cols, sc_v4, tr_end, te_start, te_end, te_idx, p_idx, device,
            epochs=n_ep_mas, seeds=seeds,
        )
        preds["MomentumTCN"], _ = _train_predict_tcn(
            aug_assets, sc_v4, tr_idx_seq, te_idx, p_idx, device,
            seq_len=130, epochs=n_ep_tcn, seeds=seeds,
        )
        preds["TimeMixer_lite"], _ = _train_predict_timemixer(
            base_assets, sc_v3, tr_idx_seq, te_idx, p_idx, device,
            seq_len=260, epochs=n_ep_mix, seeds=seeds,
        )

        yr_res = {}
        line_parts = []
        for m in model_names:
            pm = np.asarray(preds[m], dtype=np.float64)
            ic = _safe_ic(pm, y_te)
            sh = backtest_panel_signals(d_te, a_te, pm, fwd_te, cost_rt=config.ROUND_TRIP_COST, mode="sign", demean=False)["metrics"]["sharpe"]
            yr_res[m] = {"ic": round(ic, 4), "sharpe": round(sh, 3)}
            line_parts.append(f"{m[:7]}={ic:+.3f}({sh:+.2f})")
            oof[m].append(pm)

        per_year[yr] = yr_res
        d_all.append(d_te); a_all.append(a_te); y_all.append(y_te); fwd_all.append(fwd_te)
        print(f"  {yr} ({time.time() - t0:5.1f}s) | " + " | ".join(line_parts), flush=True)

    # Full OOF evaluation
    dates_idx = pd.DatetimeIndex(np.concatenate([x.values for x in d_all]))
    assets_flat = np.concatenate(a_all)
    y_flat = np.concatenate(y_all)
    fwd_flat = np.concatenate(fwd_all)
    oof_flat = {m: np.concatenate(oof[m]) for m in model_names}

    print(f"\n{'=' * 96}")
    print(f"PHASE 3 ZERO-PEEK OOF SUMMARY ({years[0]}-{years[-1]}, net 4.0 bps, 11:15) | {time.time() - t_total:.1f}s")
    print(f"{'=' * 96}")
    summary = {}
    bh_r = None
    for m in model_names:
        p = oof_flat[m]
        ic = _safe_ic(p, y_flat)
        bt = backtest_panel_signals(dates_idx, assets_flat, p, fwd_flat, cost_rt=config.ROUND_TRIP_COST, mode="sign", demean=False, return_series=True)
        mt = bt["metrics"]
        vt = compute_series_metrics(_apply_vol_target(bt["port_returns"], 0.12, 20))
        bh_r = bt["bh_returns"]
        summary[m] = {
            "ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3),
            "max_dd": round(mt["max_dd"], 4), "vt12_sharpe": round(vt["sharpe"], 3), "vt12_mdd": round(vt["max_dd"], 4),
        }
        print(f"  {m:15s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT12 Sh={vt['sharpe']:+.2f} MDD={vt['max_dd']:.1%}")
    bh_m = compute_series_metrics(bh_r)
    print(f"  {'Buy&Hold':15s} | {'':10s} | Ret={bh_m['ann_ret']:+.2%} Sh={bh_m['sharpe']:+.2f} MDD={bh_m['max_dd']:.1%}")

    # Causal Equal-Weight ensembles across orthogonal families
    tod_mask = dates_idx.strftime("%H:%M") == config.REBALANCE_TOD
    sub = pd.DataFrame({"date": dates_idx[tod_mask], "asset": assets_flat[tod_mask], "y": y_flat[tod_mask], "fwd": fwd_flat[tod_mask]})
    udays = sorted(sub["date"].unique())
    pmats = {}
    for m in model_names:
        sub[m] = oof_flat[m][tod_mask]
        rm = sub.pivot_table(index="date", columns="asset", values=m, aggfunc="last").reindex(udays)
        # Strictly causal trailing 60d scale
        sc = rm.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        pmats[m] = rm.div(sc, axis=0)
    y_mat = sub.pivot_table(index="date", columns="asset", values="y", aggfunc="last").reindex(udays)
    fwd_mat = sub.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").reindex(udays)

    def _eval_ew(members: list[str], label: str) -> dict:
        members = [m for m in members if m in pmats]
        bm = sum(pmats[m] for m in members) / float(len(members))
        pos = np.sign(bm).fillna(0.0)
        turn = pos.diff().abs().fillna(pos.abs()) * 0.5
        net_mat = pos * fwd_mat.fillna(0.0) - turn * config.ROUND_TRIP_COST
        active = fwd_mat.notna().sum(axis=1).clip(lower=1)
        pr = net_mat.sum(axis=1) / active
        mt = compute_series_metrics(pr)
        vt = compute_series_metrics(_apply_vol_target(pr, 0.12, 20))
        ic = _safe_ic(bm.to_numpy().ravel(), y_mat.to_numpy().ravel())
        print(f"  {label:28s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT12 Sh={vt['sharpe']:+.2f} MDD={vt['max_dd']:.1%}")
        return {"members": members, "ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "vt12_sharpe": round(vt["sharpe"], 3), "vt12_mdd": round(vt["max_dd"], 4)}

    print("\n--- Causal Equal-Weight Specialist Ensembles (11:15, net 4.0 bps) ---")
    ensembles = {
        "ew_all": _eval_ew(model_names, f"EW ALL ({len(model_names)})"),
        "ew_neural_3_new": _eval_ew(["MASTER_lite", "MomentumTCN", "TimeMixer_lite"], "EW New Neural Trio (3)"),
        "ew_orthogonal_desk": _eval_ew(
            ["Ridge_v4", "TabM_v3", "catboost_v3" if "catboost_v3" in pmats else "HGB_v3", "MASTER_lite", "MomentumTCN", "TimeMixer_lite"],
            "EW Orthogonal Desk (6)",
        ),
        "ew_tab_plus_master": _eval_ew(["Ridge_v4", "TabM_v3", "MASTER_lite", "TimeMixer_lite"], "EW Ridge+TabM+MASTER+Mix"),
    }

    # Pairwise correlation matrix & incremental OLS t-stats
    P = np.column_stack([oof_flat[m] for m in model_names])
    corr = np.corrcoef(P.T)
    corr_dict = {}
    print("\n--- Pairwise Prediction Correlation & Incremental OLS ---")
    print("                " + " ".join(f"{m[:7]:>7s}" for m in model_names))
    for i, mi in enumerate(model_names):
        corr_dict[mi] = {mj: round(float(corr[i, j]), 3) for j, mj in enumerate(model_names)}
        print(f"  {mi:13s} " + " ".join(f"{corr[i, j]:+7.3f}" for j in range(len(model_names))))

    Pz = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-8)
    X_ols = np.column_stack([np.ones(len(Pz)), Pz])
    beta, _, _, _ = np.linalg.lstsq(X_ols, y_flat, rcond=None)
    resid = y_flat - X_ols @ beta
    s2 = float(np.sum(resid ** 2)) / max(1, len(y_flat) - X_ols.shape[1])
    se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X_ols.T @ X_ols)), 1e-18, None))
    tstats = beta / se
    ols_out = {}
    print("  Incremental OLS on y_oof (standardized):")
    for i, m in enumerate(model_names):
        ols_out[m] = {"coef": round(float(beta[i + 1]), 5), "t_stat": round(float(tstats[i + 1]), 2)}
        print(f"    {m:15s}: coef={beta[i + 1]:+.5f}  t={tstats[i + 1]:+.2f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(config.RESULTS_DIR, "phase3_specialists_wfv.json")
    with open(out_json, "w") as f:
        json.dump({
            "years": years, "per_year": per_year, "summary": summary,
            "bh": {"ann_ret": round(bh_m["ann_ret"], 4), "sharpe": round(bh_m["sharpe"], 3), "max_dd": round(bh_m["max_dd"], 4)},
            "ensembles": ensembles, "correlations": corr_dict, "incremental_ols": ols_out,
        }, f, indent=2)
    print(f"\nSaved Phase 3 WFV report -> {out_json}", flush=True)

    # Optional: fit final production specialist desk on full history for later live paper-trading integration
    if args.train_final and not args.smoke:
        print("\nTraining final production specialist bundle on full data (<= last complete target)…", flush=True)
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        tr_all_idx = build_split_indices(base_assets, None, None, stride=1, require_targets=True)
        tr_seq_idx = build_split_indices(base_assets, None, None, stride=1, require_targets=True)
        X3r, y3a, _, _, _ = collect_tabular_slice(base_assets, tr_all_idx, scaler=None)
        sc3 = FeatureScaler(base_cols).fit(X3r)
        X3 = sc3.transform(X3r); y3 = y3a[:, p_idx]

        X4r, y4a, _, _, _ = collect_tabular_slice(aug_assets, tr_all_idx, scaler=None)
        sc4 = FeatureScaler(aug_cols).fit(X4r)
        X4 = sc4.transform(X4r); y4 = y4a[:, p_idx]

        from sklearn.linear_model import Ridge as SkRidge
        ridge_m = SkRidge(alpha=2e6).fit(X4, y4)
        _, tabm3_sds = _fit_tabm_state_dicts(X3, y3, epochs=n_ep_tabm, seeds=(42, 43, 44), device=device)
        _, tabm4_sds = _fit_tabm_state_dicts(X4, y4, epochs=n_ep_tabm, seeds=(42, 43, 44), device=device)
        _, master_sds = _train_predict_master(
            aug_assets, aug_cols, sc4, "2099-12-31", "2025-01-01", "2026-12-31",
            build_split_indices(base_assets, "2025-01-01", "2026-12-31", stride=13, require_targets=True),
            p_idx, device, epochs=n_ep_mas, seeds=(42, 43, 44), return_models=True,
        )
        _, tcn_sds = _train_predict_tcn(
            aug_assets, sc4, tr_seq_idx, tr_seq_idx[:64], p_idx, device,
            seq_len=130, epochs=n_ep_tcn, seeds=(42, 43, 44), return_models=True,
        )
        _, mix_sds = _train_predict_timemixer(
            base_assets, sc3, tr_seq_idx, tr_seq_idx[:64], p_idx, device,
            seq_len=260, epochs=n_ep_mix, seeds=(42, 43, 44), return_models=True,
        )
        # Save torch bundle (weights_only=True safe!)
        bundle_path = os.path.join(config.MODELS_DIR, "specialists_bundle.pt")
        torch.save({
            "base_cols": base_cols,
            "aug_cols": aug_cols,
            "extra_cols": EXTRA_FEATURE_COLS,
            "scaler_v3": sc3.to_dict(),
            "scaler_v4": sc4.to_dict(),
            "ridge_v4": {"coef": ridge_m.coef_.tolist(), "intercept": float(ridge_m.intercept_)},
            "tabm_v3_state_dicts": tabm3_sds,
            "tabm_v4_state_dicts": tabm4_sds,
            "master_state_dicts": master_sds,
            "master_mkt_dim": 7,
            "tcn_state_dicts": tcn_sds,
            "tcn_seq_len": 130,
            "timemixer_state_dicts": mix_sds,
            "timemixer_seq_len": 260,
        }, bundle_path)
        print(f"Saved specialist neural+linear bundle -> {bundle_path}", flush=True)

        # Save tree specialists (HGB + optional CatBoost/LightGBM)
        tree_payload = {"base_cols": base_cols, "aug_cols": aug_cols, "models": {}}
        from sklearn.ensemble import HistGradientBoostingRegressor
        hgb3 = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=500, l2_regularization=50.0, random_state=42).fit(X3[::2], y3[::2])
        tree_payload["models"]["hgb_v3"] = {"feat_set": "v3", "model": hgb3}
        if "catboost" in opt_gbdt:
            from catboost import CatBoostRegressor
            cb3 = CatBoostRegressor(depth=4, iterations=400, learning_rate=0.03, l2_leaf_reg=30.0, random_seed=42, verbose=0).fit(X3[::2], y3[::2])
            cb4 = CatBoostRegressor(depth=4, iterations=400, learning_rate=0.03, l2_leaf_reg=30.0, random_seed=42, verbose=0).fit(X4[::2], y4[::2])
            tree_payload["models"]["catboost_v3"] = {"feat_set": "v3", "model": cb3}
            tree_payload["models"]["catboost_v4"] = {"feat_set": "v4", "model": cb4}
        if "lightgbm" in opt_gbdt:
            import lightgbm as lgb
            lg3 = lgb.LGBMRegressor(max_depth=3, num_leaves=8, n_estimators=250, learning_rate=0.03, min_child_samples=500, reg_lambda=50.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1).fit(X3[::2], y3[::2])
            lg4 = lgb.LGBMRegressor(max_depth=3, num_leaves=8, n_estimators=250, learning_rate=0.03, min_child_samples=500, reg_lambda=50.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1).fit(X4[::2], y4[::2])
            tree_payload["models"]["lightgbm_v3"] = {"feat_set": "v3", "model": lg3}
            tree_payload["models"]["lightgbm_v4"] = {"feat_set": "v4", "model": lg4}
        trees_path = os.path.join(config.MODELS_DIR, "specialists_trees.pkl")
        with open(trees_path, "wb") as f:
            pickle.dump(tree_payload, f)
        print(f"Saved tree specialists ({list(tree_payload['models'].keys())}) -> {trees_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Zero-Peek Specialist WFV")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-year smoke verification")
    parser.add_argument("--seq-stride", type=int, default=2, help="Train stride for TCN/TimeMixer (1=full, 2=2x faster)")
    parser.add_argument("--train-final", action="store_true", help="Also train & save final models/specialists_bundle.pt")
    args = parser.parse_args()
    run_phase3_wfv(args)


if __name__ == "__main__":
    main()
