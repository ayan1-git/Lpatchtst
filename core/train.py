"""Unified Kaggle-ready training pipeline for LPatchTST + tabular baselines.

Usage:
  Full Kaggle run (GPU auto-detected, AMP enabled, 3-seed LPatchTST + baselines):
      python core/train.py

  Fast local smoke test:
      python core/train.py --smoke

  Optional rolling walk-forward validation (2019-2026 baselines check):
      python core/train.py --wfv
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import pickle
import random
import sys
import time

# Allow running either as `python core/train.py` or with PYTHONPATH=core
_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

import config
from backtest_engine import backtest_panel_signals, cost_sensitivity_table, tune_policy_on_val
from data_loader import (
    FeatureScaler,
    PanelSequenceDataset,
    build_scaled_asset_tensors,
    build_split_indices,
    collect_tabular_slice,
    load_asset_panel,
)
from features import FeatureConfig, FeatureEngineer
from loss import MultiTaskForecastLoss
from model import LPatchTST


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device_and_amp(use_amp: bool = True) -> tuple[torch.device, bool, torch.dtype]:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if use_amp:
            if torch.cuda.is_bf16_supported():
                return device, True, torch.bfloat16
            return device, True, torch.float16
        return device, False, torch.float32
    return torch.device("cpu"), False, torch.float32


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def safe_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return 0.0
    res = spearmanr(a[m], b[m]).statistic
    return 0.0 if not np.isfinite(res) else float(res)


class ModelEMA:
    """Exponential moving average of model weights for smoother generalization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


def _build_cosine_lambda(total_steps: int, warmup_frac: float, min_lr_ratio: float):
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))

    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


def _split_decay_params(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name or "pos_embed" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _iter_batches(
    feat_tensors: list[torch.Tensor],
    tgt_tensors: list[torch.Tensor],
    indices: np.ndarray,
    seq_len: int,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    feature_noise_std: float,
    device: torch.device,
    rng: np.random.Generator | None = None,
):
    """Fast vectorized batch generator (avoids per-sample Python DataLoader overhead)."""
    n = len(indices)
    if n == 0:
        return
    if shuffle:
        order = (rng if rng is not None else np.random.default_rng()).permutation(n)
        idx_arr = indices[order]
    else:
        idx_arr = indices

    num_feat = feat_tensors[0].shape[1]
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)  # length seq_len

    limit = (n // batch_size) * batch_size if drop_last else n
    for start in range(0, limit, batch_size):
        chunk = idx_arr[start : start + batch_size]
        B = len(chunk)
        a_ids = chunk[:, 0]
        bars = chunk[:, 1]
        x_buf = np.zeros((B, seq_len, num_feat), dtype=np.float32)
        y_buf = np.zeros((B, tgt_tensors[0].shape[1]), dtype=np.float32)
        has_pad = bool((bars < seq_len - 1).any())
        m_buf = np.zeros((B, seq_len), dtype=bool) if has_pad else None

        # Group by asset inside the batch for contiguous NumPy slicing (super fast!)
        for a_idx in np.unique(a_ids):
            pos = np.flatnonzero(a_ids == a_idx)
            b_sub = bars[pos]
            feat_np = feat_tensors[int(a_idx)].numpy()
            tgt_np = tgt_tensors[int(a_idx)].numpy()
            y_buf[pos] = tgt_np[b_sub]

            full_m = b_sub >= (seq_len - 1)
            if full_m.any():
                b_full = b_sub[full_m]
                win_idx = b_full[:, None] + offsets[None, :]
                x_buf[pos[full_m]] = feat_np[win_idx]
            if (~full_m).any():
                for p_i, b_val in zip(pos[~full_m], b_sub[~full_m]):
                    end = int(b_val) + 1
                    pad_len = seq_len - end
                    x_buf[p_i, pad_len:] = feat_np[:end]
                    if m_buf is not None:
                        m_buf[p_i, :pad_len] = True

        x_t = torch.from_numpy(x_buf).to(device, non_blocking=True)
        y_t = torch.from_numpy(y_buf).to(device, non_blocking=True)
        m_t = torch.from_numpy(m_buf).to(device, non_blocking=True) if m_buf is not None else None

        if feature_noise_std > 0.0:
            noise = torch.randn_like(x_t) * feature_noise_std
            if m_t is not None:
                noise = noise.masked_fill(m_t.unsqueeze(-1), 0.0)
            x_t = x_t + noise

        yield x_t, y_t, m_t


@torch.no_grad()
def predict_lpatchtst(
    model: LPatchTST,
    feat_tensors: list[torch.Tensor],
    tgt_tensors: list[torch.Tensor],
    indices: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(mu, std, prob_up, targets)` arrays across `indices`."""
    model.eval()
    mus, stds, probs, tgts = [], [], [], []
    for x, y, pad_mask in _iter_batches(
        feat_tensors, tgt_tensors, indices, seq_len=seq_len, batch_size=batch_size,
        shuffle=False, drop_last=False, feature_noise_std=0.0, device=device,
    ):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(x, key_padding_mask=pad_mask)
        mus.append(out["mu"].float().cpu().numpy())
        stds.append(torch.exp(out["log_std"].float()).cpu().numpy())
        probs.append(torch.sigmoid(out["dir_logit"].float()).cpu().numpy())
        tgts.append(y.float().cpu().numpy())
    return (
        np.concatenate(mus, axis=0),
        np.concatenate(stds, axis=0),
        np.concatenate(probs, axis=0),
        np.concatenate(tgts, axis=0),
    )


def train_single_seed(
    seed: int,
    feat_tensors: list[torch.Tensor],
    tgt_tensors: list[torch.Tensor],
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    num_features: int,
    horizons: list[int],
    primary_idx: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
) -> tuple[dict[str, torch.Tensor], float, dict]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    drop_last = len(train_indices) > batch_size
    steps_per_ep = (len(train_indices) // batch_size) if drop_last else max(1, math.ceil(len(train_indices) / batch_size))

    model = LPatchTST(
        num_features=num_features,
        seq_len=config.LOOKBACK_WINDOW,
        patch_len=config.PATCH_LEN,
        stride=config.STRIDE,
        d_model=config.D_MODEL,
        n_heads=config.N_HEADS,
        n_layers=config.N_LAYERS,
        ffn_mult=config.FFN_MULT,
        dropout=config.DROPOUT,
        drop_path=config.DROP_PATH,
        horizons=horizons,
        use_last_bar_skip=config.USE_LAST_BAR_SKIP,
        use_linear_skip=config.USE_LINEAR_SKIP,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Seed {seed}] LPatchTST params={n_params:,} | patches={model.num_patches} | steps/ep={steps_per_ep}")

    criterion = MultiTaskForecastLoss(
        horizons=horizons,
        primary_horizon=horizons[primary_idx],
    ).to(device)
    optimizer = torch.optim.AdamW(_split_decay_params(model, weight_decay), lr=lr)
    total_steps = max(1, epochs * steps_per_ep)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _build_cosine_lambda(total_steps, config.WARMUP_FRAC, config.MIN_LR_RATIO)
    )
    use_scaler = amp_enabled and amp_dtype == torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    ema = ModelEMA(model, decay=config.EMA_DECAY)

    best_ic = -float("inf")
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        n_steps = 0
        for x, y, pad_mask in _iter_batches(
            feat_tensors, tgt_tensors, train_indices, seq_len=config.LOOKBACK_WINDOW,
            batch_size=batch_size, shuffle=True, drop_last=drop_last,
            feature_noise_std=config.FEATURE_NOISE_STD, device=device, rng=rng,
        ):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(x, key_padding_mask=pad_mask)
                loss, _ = criterion(out, y)

            if not torch.isfinite(loss):
                continue

            if use_scaler:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                s_before = grad_scaler.get_scale()
                grad_scaler.step(optimizer)
                grad_scaler.update()
                if grad_scaler.get_scale() >= s_before:
                    scheduler.step()
                    ema.update(model)
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                optimizer.step()
                scheduler.step()
                ema.update(model)

            loss_sum += float(loss.detach())
            n_steps += 1

        # Evaluate raw model and EMA weights; pick whichever has higher VAL primary IC
        raw_mu, _, _, y_va = predict_lpatchtst(
            model, feat_tensors, tgt_tensors, val_indices,
            seq_len=config.LOOKBACK_WINDOW, batch_size=eval_batch_size,
            device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        ic_raw = safe_corr(raw_mu[:, primary_idx], y_va[:, primary_idx])
        rank_raw = safe_rank_corr(raw_mu[:, primary_idx], y_va[:, primary_idx])

        # Load EMA into a temporary copy to evaluate cleanly
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(device) for k, v in ema.shadow.items()})
        ema_mu, _, _, _ = predict_lpatchtst(
            model, feat_tensors, tgt_tensors, val_indices,
            seq_len=config.LOOKBACK_WINDOW, batch_size=eval_batch_size,
            device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        ic_ema = safe_corr(ema_mu[:, primary_idx], y_va[:, primary_idx])
        rank_ema = safe_rank_corr(ema_mu[:, primary_idx], y_va[:, primary_idx])

        if ic_ema >= ic_raw:
            cand_ic, cand_rank, cand_tag = ic_ema, rank_ema, "ema"
            cand_state = ema.state_dict()
        else:
            cand_ic, cand_rank, cand_tag = ic_raw, rank_raw, "raw"
            cand_state = {k: v.detach().cpu().clone() for k, v in raw_backup.items()}
        model.load_state_dict(raw_backup)

        avg_loss = loss_sum / max(n_steps, 1)
        lr_now = scheduler.get_last_lr()[0]
        dt = time.time() - t0
        mark = ""
        if cand_ic > best_ic:
            best_ic = cand_ic
            best_state = cand_state
            best_epoch = epoch
            bad_epochs = 0
            mark = f" *BEST({cand_tag})"
        else:
            bad_epochs += 1

        print(
            f"  Ep {epoch:2d}/{epochs} | loss={avg_loss:.4f} | "
            f"val_IC(raw={ic_raw:+.4f}, ema={ic_ema:+.4f}) | rankIC={cand_rank:+.4f} | "
            f"lr={lr_now:.2e} | {dt:.1f}s{mark}",
            flush=True,
        )
        history.append(
            {"epoch": epoch, "loss": avg_loss, "val_ic_raw": ic_raw, "val_ic_ema": ic_ema, "val_rank_ic": cand_rank}
        )
        if bad_epochs >= patience:
            print(f"  Early stopping at epoch {epoch} (best ep={best_epoch}, IC={best_ic:+.4f})")
            break

    meta = {"seed": seed, "best_epoch": best_epoch, "best_val_ic": best_ic, "history": history}
    return best_state, best_ic, meta


def tune_ensemble_weights_on_val(preds_dict: dict[str, np.ndarray], y_val: np.ndarray) -> dict[str, float]:
    """Coarse simplex search on VAL IC only (keeps blend simple & low-overfit)."""
    names = list(preds_dict.keys())
    if len(names) == 1:
        return {names[0]: 1.0}
    # Normalize each model's predictions to unit std on VAL before blending
    z = {k: v / (np.std(v) + 1e-8) for k, v in preds_dict.items()}
    best_ic = -float("inf")
    best_w = {k: 1.0 / len(names) for k in names}
    steps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    if len(names) == 2:
        for w0 in steps:
            w1 = 1.0 - w0
            blend = w0 * z[names[0]] + w1 * z[names[1]]
            ic = safe_corr(blend, y_val)
            if ic > best_ic:
                best_ic = ic
                best_w = {names[0]: round(w0, 2), names[1]: round(w1, 2)}
    else:
        for w0 in steps:
            for w1 in steps:
                w2 = round(1.0 - w0 - w1, 2)
                if w2 < -1e-9:
                    continue
                w2 = max(0.0, w2)
                blend = w0 * z[names[0]] + w1 * z[names[1]] + w2 * z[names[2]]
                ic = safe_corr(blend, y_val)
                if ic > best_ic:
                    best_ic = ic
                    best_w = {names[0]: round(w0, 2), names[1]: round(w1, 2), names[2]: w2}
    return best_w


def run_walk_forward_baselines(assets, feat_cols, primary_idx: int) -> None:
    """Fast expanding walk-forward check (2019-2026) for Ridge & HGB."""
    print("\n" + "=" * 78)
    print("EXPANDING WALK-FORWARD CHECK (Ridge & HGB, net 4 bps, 11:15 rebalance)")
    print("=" * 78)
    all_r, all_h, all_bh = [], [], []
    for yr in config.WFV_TEST_YEARS:
        tr_idx = build_split_indices(assets, end_date=f"{yr-1}-12-15", stride=1, require_targets=True)
        te_idx = build_split_indices(assets, start_date=f"{yr}-01-01", end_date=f"{yr}-12-31", stride=1, require_targets=True)
        if len(tr_idx) < 5000 or len(te_idx) < 500:
            continue
        Xtr_raw, ytr_all, _, _, _ = collect_tabular_slice(assets, tr_idx)
        scaler = FeatureScaler(feat_cols).fit(Xtr_raw)
        Xtr = scaler.transform(Xtr_raw)
        ytr = ytr_all[:, primary_idx]
        Xte, yte_all, fwd_te, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
        yte = yte_all[:, primary_idx]
        fwd = fwd_te[:, primary_idx]

        ridge = Ridge(alpha=5e5).fit(Xtr, ytr)
        hgb = HistGradientBoostingRegressor(**config.HGB_PARAMS, random_state=config.SEED)
        hgb.fit(Xtr[:: config.HGB_TRAIN_STRIDE], ytr[:: config.HGB_TRAIN_STRIDE])
        pr = ridge.predict(Xte)
        ph = hgb.predict(Xte)

        br = backtest_panel_signals(d_te, a_te, pr, fwd, cost_rt=config.ROUND_TRIP_COST, mode="sign", return_series=True)
        bh = backtest_panel_signals(d_te, a_te, ph, fwd, cost_rt=config.ROUND_TRIP_COST, mode="sign", return_series=True)
        all_r.append(br["port_returns"])
        all_h.append(bh["port_returns"])
        all_bh.append(bh["bh_returns"])
        print(
            f"  {yr} | IC R={safe_corr(pr, yte):+.4f} HGB={safe_corr(ph, yte):+.4f} | "
            f"Sh R={br['metrics']['sharpe']:+.2f} HGB={bh['metrics']['sharpe']:+.2f} BH={bh['metrics']['bh_sharpe']:+.2f}"
        )

    from backtest_engine import compute_series_metrics
    for lbl, lst in [("Ridge", all_r), ("HGB", all_h), ("Buy&Hold", all_bh)]:
        if not lst:
            continue
        m = compute_series_metrics(pd.concat(lst))
        print(f"  TOTAL {lbl:8s}: AnnRet={m['ann_ret']:+.2%} AnnVol={m['ann_vol']:.2%} Sharpe={m['sharpe']:+.2f} MDD={m['max_dd']:.1%}")


def _print_model_row(name: str, y_val, p_val, val_m, y_te, p_te, te_m) -> None:
    print(
        f"  {name:16s} | VAL IC={safe_corr(p_val, y_val):+.4f} Sh={val_m['sharpe']:+.2f} | "
        f"TEST IC={safe_corr(p_te, y_te):+.4f} RankIC={safe_rank_corr(p_te, y_te):+.4f} "
        f"Sh={te_m['sharpe']:+.2f} Ret={te_m['ann_ret']:+.1%} MDD={te_m['max_dd']:.1%} (BH Sh={te_m['bh_sharpe']:+.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LPatchTST + Ridge/HGB baselines")
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--smoke", action="store_true", help="Fast CPU verification run")
    parser.add_argument("--wfv", action="store_true", help="Run 2019-2026 walk-forward baseline check")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--val-stride", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--skip-hgb", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    device, amp_enabled, amp_dtype = select_device_and_amp(use_amp=(config.USE_AMP and not args.no_amp))
    epochs = args.epochs if args.epochs is not None else (4 if args.smoke else config.EPOCHS)
    n_seeds = args.seeds if args.seeds is not None else (1 if args.smoke else config.N_SEEDS)
    batch_size = args.batch_size if args.batch_size is not None else config.BATCH_SIZE
    train_stride = args.train_stride if args.train_stride is not None else (13 if args.smoke else config.TRAIN_STRIDE)
    val_stride = args.val_stride if args.val_stride is not None else (6 if args.smoke else 1)
    lr = args.lr if args.lr is not None else config.LEARNING_RATE

    data_files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    fe = FeatureEngineer(FeatureConfig())
    horizons = list(config.HORIZONS)
    primary_idx = horizons.index(config.PRIMARY_HORIZON)

    print(f"Device={device} | AMP={amp_enabled} ({amp_dtype}) | Horizons={horizons} (primary={config.PRIMARY_HORIZON})")
    print(f"Loading panel from {args.data_dir} ({len(data_files)} files)…")
    assets, feat_cols = load_asset_panel(data_files, fe=fe, horizons=horizons, include_targets=True)
    print(f"Loaded {len(assets)} assets | {len(feat_cols)} stationary features | seq_len={config.LOOKBACK_WINDOW}")

    if args.wfv:
        run_walk_forward_baselines(assets, feat_cols, primary_idx)

    # Strict purged calendar splits
    tr_idx_full = build_split_indices(assets, end_date=config.TRAIN_END_DATE, stride=1, require_targets=True)
    tr_idx_nn = build_split_indices(assets, end_date=config.TRAIN_END_DATE, stride=train_stride, require_targets=True)
    va_idx = build_split_indices(assets, start_date=config.VAL_START_DATE, end_date=config.VAL_END_DATE, stride=1, require_targets=True)
    va_idx_es = build_split_indices(assets, start_date=config.VAL_START_DATE, end_date=config.VAL_END_DATE, stride=val_stride, require_targets=True)
    te_idx = build_split_indices(assets, start_date=config.TEST_START_DATE, stride=1, require_targets=True)

    print(
        f"Splits (purged) — Train(tab)={len(tr_idx_full):,} | Train(nn, stride={train_stride})={len(tr_idx_nn):,} "
        f"| Val={len(va_idx):,} (es_stride={val_stride}: {len(va_idx_es):,}) | Test={len(te_idx):,}"
    )

    # Fit scaler STRICTLY on TRAIN split
    X_tr_raw, y_tr_all, _, _, _ = collect_tabular_slice(assets, tr_idx_full)
    scaler = FeatureScaler(feat_cols, clip=config.SCALER_CLIP).fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    y_tr = y_tr_all[:, primary_idx]

    X_va, y_va_all, fwd_va_all, d_va, a_va = collect_tabular_slice(assets, va_idx, scaler=scaler)
    X_te, y_te_all, fwd_te_all, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
    y_va, fwd_va = y_va_all[:, primary_idx], fwd_va_all[:, primary_idx]
    y_te, fwd_te = y_te_all[:, primary_idx], fwd_te_all[:, primary_idx]

    # ── 1. Ridge baseline (select alpha strictly on VAL IC) ──────────────────
    best_alpha, best_ridge, best_r_ic = None, None, -float("inf")
    for alpha in config.RIDGE_ALPHAS:
        m = Ridge(alpha=alpha).fit(X_tr, y_tr)
        ic = safe_corr(m.predict(X_va), y_va)
        if ic > best_r_ic:
            best_r_ic, best_alpha, best_ridge = ic, float(alpha), m
    p_va_ridge = best_ridge.predict(X_va)
    p_te_ridge = best_ridge.predict(X_te)
    p_tr_ridge = best_ridge.predict(X_tr[:: max(1, len(X_tr) // 20000)])
    print(f"\n[Ridge] best_alpha={best_alpha:.0f} | VAL IC={best_r_ic:+.4f} | TEST IC={safe_corr(p_te_ridge, y_te):+.4f}")

    # ── 2. HistGradientBoosting baseline ─────────────────────────────────────
    hgb_model = None
    p_va_hgb = p_te_hgb = p_tr_hgb = None
    if not args.skip_hgb:
        hgb_model = HistGradientBoostingRegressor(**config.HGB_PARAMS, random_state=config.SEED)
        hgb_model.fit(X_tr[:: config.HGB_TRAIN_STRIDE], y_tr[:: config.HGB_TRAIN_STRIDE])
        p_va_hgb = hgb_model.predict(X_va)
        p_te_hgb = hgb_model.predict(X_te)
        p_tr_hgb = hgb_model.predict(X_tr[:: max(1, len(X_tr) // 20000)])
        print(f"[HGB]   VAL IC={safe_corr(p_va_hgb, y_va):+.4f} | TEST IC={safe_corr(p_te_hgb, y_te):+.4f}")
        with open(config.HGB_MODEL_PATH, "wb") as f:
            pickle.dump({"model": hgb_model, "feature_cols": feat_cols, "scaler": scaler.to_dict()}, f)

    # ── 3. LPatchTST multi-seed ensemble ─────────────────────────────────────
    feat_tensors, tgt_tensors = build_scaled_asset_tensors(assets, scaler)
    state_dicts, seed_metas = [], []
    model_cfg = None

    for s_i in range(n_seeds):
        seed = config.SEED + s_i
        sd, _, meta = train_single_seed(
            seed=seed,
            feat_tensors=feat_tensors,
            tgt_tensors=tgt_tensors,
            train_indices=tr_idx_nn,
            val_indices=va_idx_es,
            num_features=len(feat_cols),
            horizons=horizons,
            primary_idx=primary_idx,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            epochs=epochs,
            batch_size=batch_size,
            eval_batch_size=config.EVAL_BATCH_SIZE,
            lr=lr,
            weight_decay=config.WEIGHT_DECAY,
            patience=config.PATIENCE,
        )
        state_dicts.append(sd)
        seed_metas.append(meta)

    # Collect aligned VAL and TEST predictions from LPatchTST ensemble
    # Use the exact same chronological ordering as collect_tabular_slice!
    def _eval_ensemble_on_indices(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
        mu_acc, std_acc, p_acc = None, None, None
        nonlocal model_cfg
        for sd in state_dicts:
            m = LPatchTST(
                num_features=len(feat_cols),
                seq_len=config.LOOKBACK_WINDOW,
                patch_len=config.PATCH_LEN,
                stride=config.STRIDE,
                d_model=config.D_MODEL,
                n_heads=config.N_HEADS,
                n_layers=config.N_LAYERS,
                ffn_mult=config.FFN_MULT,
                dropout=config.DROPOUT,
                drop_path=config.DROP_PATH,
                horizons=horizons,
                use_last_bar_skip=config.USE_LAST_BAR_SKIP,
                use_linear_skip=config.USE_LINEAR_SKIP,
            ).to(device)
            m.load_state_dict(sd, strict=True)
            model_cfg = m.model_config_dict()
            mu, sd_pred, pr, _ = predict_lpatchtst(
                m, feat_tensors, tgt_tensors, indices,
                seq_len=config.LOOKBACK_WINDOW, batch_size=config.EVAL_BATCH_SIZE,
                device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            )
            mu_acc = mu if mu_acc is None else mu_acc + mu
            std_acc = sd_pred if std_acc is None else std_acc + sd_pred
            p_acc = pr if p_acc is None else p_acc + pr
        k = float(len(state_dicts))
        # Re-align with collect_tabular_slice (same grouping + stable date sort)
        a_ids = indices[:, 0]
        bars = indices[:, 1]
        uniq_a = np.unique(a_ids)
        pos_order = [np.flatnonzero(a_ids == a_idx) for a_idx in uniq_a]
        cat_pos = np.concatenate(pos_order)
        date_parts = [assets[int(a_idx)].dates[bars[a_ids == a_idx]] for a_idx in uniq_a]
        name_parts = [np.full(int((a_ids == a_idx).sum()), assets[int(a_idx)].name, dtype=object) for a_idx in uniq_a]
        dates_g = pd.DatetimeIndex(np.concatenate([d.values for d in date_parts]))
        names_g = np.concatenate(name_parts, axis=0)
        s_order = np.argsort(dates_g.values, kind="stable")
        idx_map = cat_pos[s_order]
        return (mu_acc / k)[idx_map], (std_acc / k)[idx_map], (p_acc / k)[idx_map], dates_g[s_order], names_g[s_order]

    va_mu_nn, va_std_nn, va_prob_nn, d_va_nn, a_va_nn = _eval_ensemble_on_indices(va_idx)
    te_mu_nn, te_std_nn, te_prob_nn, d_te_nn, a_te_nn = _eval_ensemble_on_indices(te_idx)
    assert np.array_equal(d_va_nn.values, d_va.values) and np.array_equal(a_va_nn, a_va), "VAL alignment mismatch!"
    assert np.array_equal(d_te_nn.values, d_te.values) and np.array_equal(a_te_nn, a_te), "TEST alignment mismatch!"
    p_va_nn = va_mu_nn[:, primary_idx]
    p_te_nn = te_mu_nn[:, primary_idx]

    # ── 4. Blend weights & policy tuned STRICTLY on VAL ──────────────────────
    val_preds_map = {"lpatchtst": p_va_nn, "ridge": p_va_ridge}
    test_preds_map = {"lpatchtst": p_te_nn, "ridge": p_te_ridge}
    val_ref_stds = {"lpatchtst": float(np.std(p_va_nn) + 1e-8), "ridge": float(np.std(p_va_ridge) + 1e-8)}
    if p_va_hgb is not None:
        val_preds_map["hgb"] = p_va_hgb
        test_preds_map["hgb"] = p_te_hgb
        val_ref_stds["hgb"] = float(np.std(p_va_hgb) + 1e-8)

    blend_w = tune_ensemble_weights_on_val(val_preds_map, y_va)
    p_va_blend = sum(w * (val_preds_map[k] / val_ref_stds[k]) for k, w in blend_w.items())
    p_te_blend = sum(w * (test_preds_map[k] / val_ref_stds[k]) for k, w in blend_w.items())

    # Choose policy strictly on VAL for LPatchTST standalone and for Blend
    policy_nn = tune_policy_on_val(
        d_va, a_va, p_va_nn, fwd_va,
        pred_mean_ref=float(np.mean(p_va_nn)),
        pred_std_ref=float(np.std(p_va_nn) + 1e-8),
        cost_rt=config.ROUND_TRIP_COST,
    )
    policy_blend = tune_policy_on_val(
        d_va, a_va, p_va_blend, fwd_va,
        pred_mean_ref=float(np.mean(p_va_blend)),
        pred_std_ref=float(np.std(p_va_blend) + 1e-8),
        cost_rt=config.ROUND_TRIP_COST,
    )
    policy_ridge = tune_policy_on_val(
        d_va, a_va, p_va_ridge, fwd_va,
        pred_mean_ref=float(np.mean(p_va_ridge)),
        pred_std_ref=float(np.std(p_va_ridge) + 1e-8),
        cost_rt=config.ROUND_TRIP_COST,
    )

    print("\n" + "=" * 92)
    print(f"HONEST OUT-OF-SAMPLE SUMMARY (Primary H={config.PRIMARY_HORIZON} bars, fill open[t+1]->open[t+1+H], cost={config.ROUND_TRIP_COST*1e4:.1f} bps)")
    print("=" * 92)
    for name, pv, pt, pol in [
        ("LPatchTST", p_va_nn, p_te_nn, policy_nn),
        ("Ridge", p_va_ridge, p_te_ridge, policy_ridge),
        (f"Blend", p_va_blend, p_te_blend, policy_blend),
    ]:
        mv = backtest_panel_signals(d_va, a_va, pv, fwd_va, cost_rt=config.ROUND_TRIP_COST,
                                    mode=pol["mode"], deadband=pol["deadband"], demean=pol["demean"],
                                    pred_mean=pol["pred_mean"], pred_std=pol["pred_std"])["metrics"]
        mt = backtest_panel_signals(d_te, a_te, pt, fwd_te, cost_rt=config.ROUND_TRIP_COST,
                                    mode=pol["mode"], deadband=pol["deadband"], demean=pol["demean"],
                                    pred_mean=pol["pred_mean"], pred_std=pol["pred_std"])["metrics"]
        _print_model_row(name, y_va, pv, mv, y_te, pt, mt)
    policy_hgb = None
    if p_va_hgb is not None:
        policy_hgb = tune_policy_on_val(
            d_va, a_va, p_va_hgb, fwd_va,
            pred_mean_ref=float(np.mean(p_va_hgb)),
            pred_std_ref=float(np.std(p_va_hgb) + 1e-8),
            cost_rt=config.ROUND_TRIP_COST,
        )
        mv = backtest_panel_signals(d_va, a_va, p_va_hgb, fwd_va, cost_rt=config.ROUND_TRIP_COST,
                                    mode=policy_hgb["mode"], deadband=policy_hgb["deadband"], demean=policy_hgb["demean"],
                                    pred_mean=policy_hgb["pred_mean"], pred_std=policy_hgb["pred_std"])["metrics"]
        mt = backtest_panel_signals(d_te, a_te, p_te_hgb, fwd_te, cost_rt=config.ROUND_TRIP_COST,
                                    mode=policy_hgb["mode"], deadband=policy_hgb["deadband"], demean=policy_hgb["demean"],
                                    pred_mean=policy_hgb["pred_mean"], pred_std=policy_hgb["pred_std"])["metrics"]
        _print_model_row("HGB", y_va, p_va_hgb, mv, y_te, p_te_hgb, mt)
    print(f"  Blend weights (tuned on VAL IC): {blend_w}")

    # Cost sensitivity for LPatchTST standalone
    cs = cost_sensitivity_table(d_te, a_te, p_te_nn, fwd_te, policy_nn)
    print("  LPatchTST TEST cost sensitivity:", " | ".join(f"{r['cost_bps']:.0f}bp: Sh={r['sharpe']:+.2f}" for r in cs))

    # ── 5. Save self-contained bundle (pure tensors/dicts -> weights_only safe)
    bundle = {
        "format_version": 2,
        "model_config": model_cfg,
        "state_dicts": state_dicts,
        "scaler": scaler.to_dict(),
        "feature_cols": feat_cols,
        "horizons": horizons,
        "primary_horizon": config.PRIMARY_HORIZON,
        "ridge": {
            "alpha": best_alpha,
            "coef": best_ridge.coef_.astype(np.float64).tolist(),
            "intercept": float(best_ridge.intercept_),
        },
        "blend_weights": blend_w,
        "blend_ref_stds": val_ref_stds,
        "seed_metas": seed_metas,
        "split_dates": {
            "train_end": config.TRAIN_END_DATE,
            "val_start": config.VAL_START_DATE,
            "val_end": config.VAL_END_DATE,
            "test_start": config.TEST_START_DATE,
        },
        "policy": policy_nn,
        "policy_blend": policy_blend,
        "policy_ridge": policy_ridge,
        "policy_hgb": policy_hgb,
    }
    torch.save(bundle, config.MODEL_BUNDLE_PATH)
    with open(config.POLICY_PATH, "w") as f:
        json.dump(
            {
                "primary_model": "lpatchtst",
                "lpatchtst_policy": policy_nn,
                "blend_weights": blend_w,
                "blend_ref_stds": val_ref_stds,
                "blend_policy": policy_blend,
                "ridge_policy": policy_ridge,
            },
            f,
            indent=2,
        )
    print(f"\nSaved self-contained bundle -> {config.MODEL_BUNDLE_PATH}")
    print(f"Saved policy metadata       -> {config.POLICY_PATH}")


if __name__ == "__main__":
    main()
