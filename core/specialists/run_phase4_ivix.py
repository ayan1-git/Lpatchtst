"""Phase 4 (`v5_ivix`): ALL 7 Orthogonal Families Upgraded w/ Completed 60m India VIX.

Run 12-14 proved that adding ONLY ONE strictly completed intraday options-IV feature
    `ivix_intra_vs_prevd = log(latest_completed_60m_IVIX / prior_day_close)`  (v_ts <= b_ts - 30m)
beat 9 engineered alternatives, passed extra 90m safety-lag checks (8/8 yrs positive!),
and lifted EW(3) from VT20 +1.74 -> +2.06 (-14.0%, 8/8 yrs >= +0.95) BEFORE even adding
LPatchTST, MASTER_lite, MomentumTCN, or TimeMixer_lite.

Trains ALL 7 orthogonal families on identical zero-peek 2019-2026 expanding folds
(and optionally fits the final 3-seed production bundle -> `models/phase4_ivix_*`):
  - v3_ivix (38f): HGB_v3_ivix, catboost_v3_ivix, TabM_v3_ivix, TimeMixer_lite_ivix, LPatchTST_ivix
  - v4_ivix (55f): Ridge_v4_ivix, catboost_v4_ivix, TabM_v4_ivix, MASTER_lite_ivix, MomentumTCN_ivix
  (Drops duplicate `lightgbm_v3/v4` from Run 06, corr=0.954/0.875.)

Saves isolated Phase 4 artifacts (never overwrites Phase 3 until validated on unseen 2026):
  - results/phase4_ivix_wfv.json
  - models/phase4_ivix_bundle.pt   (weights_only=True safe)
  - models/phase4_ivix_trees.pkl

Usage:
  # Full Kaggle GPU zero-peek WFV + final 3-seed bundle:
  python3 -u core/specialists/run_phase4_ivix.py --seq-stride 1 --train-final

  # Fast local CPU smoke test:
  python3 -u core/specialists/run_phase4_ivix.py --smoke
"""
from __future__ import annotations

import argparse
import copy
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from loss import MultiTaskForecastLoss  # noqa: E402
from model import LPatchTST  # noqa: E402
from specialists.exogenous_features import _asof_align, load_exog_daily_tables  # noqa: E402
from specialists.extra_features import EXTRA_FEATURE_COLS, augment_panel_with_extra_features  # noqa: E402
from specialists.india_native_features import (  # noqa: E402
    align_daily_by_cutoff,
    augment_panel_with_ivix_vs_prevd,
    load_ivix_60m_table,
    load_ivix_daily_table,
)
from specialists.run_phase3_wfv import (  # noqa: E402
    _apply_vol_target,
    _fit_tabm_state_dicts,
    _pack_seq_assets,
    _safe_ic,
    _set_seed,
    _sorted_te_indices,
    _train_predict_master,
    _train_predict_tcn,
    _train_predict_timemixer,
)
from specialists.tabular_models import (  # noqa: E402
    fit_predict_hgb,
    fit_predict_optional,
    fit_predict_ridge,
    fit_predict_tabm,
    has_optional_gbdt,
)

warnings.filterwarnings("ignore")


def _default_lpatch_config(num_features: int) -> dict:
    return {
        "num_features": int(num_features),
        "seq_len": int(config.LOOKBACK_WINDOW),
        "patch_len": int(config.PATCH_LEN),
        "stride": int(config.STRIDE),
        "stem_dim": int(config.STEM_DIM),
        "d_model": int(config.D_MODEL),
        "n_heads": int(config.N_HEADS),
        "n_layers": int(config.N_LAYERS),
        "ffn_mult": float(config.FFN_MULT),
        "dropout": float(config.DROPOUT),
        "drop_path": float(config.DROP_PATH),
        "feat_drop": float(config.FEAT_DROP),
        "patch_drop": float(config.PATCH_DROP),
        "horizons": list(config.HORIZONS),
        "use_last_bar_skip": bool(config.USE_LAST_BAR_SKIP),
        "use_linear_skip": bool(config.USE_LINEAR_SKIP),
    }


def _train_predict_lpatchtst(
    assets: list[AssetSeries],
    scaler: FeatureScaler,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    p_idx: int,
    device: torch.device,
    epochs: int = 9,
    batch_size: int = 512,
    lr: float = 4e-5,
    seeds: tuple[int, ...] = (42,),
    return_models: bool = False,
) -> tuple[np.ndarray, list[dict], dict]:
    """Train Run 04's exact LPatchTST recipe (GPU-resident gather, EMA, MultiTaskForecastLoss)."""
    seq_len = int(config.LOOKBACK_WINDOW)
    feats, masks, tgts, pad_len = _pack_seq_assets(assets, scaler, seq_len, device)
    offsets = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)

    cum, y_cum = [], []
    c1 = c2 = 0
    for f, t in zip(feats, tgts):
        cum.append(c1); c1 += f.shape[0]
        y_cum.append(c2); c2 += t.shape[0]
    big_x = torch.cat(feats, dim=0)
    big_m = torch.cat(masks, dim=0)
    big_y = torch.cat(tgts, dim=0)
    cum_t = np.asarray(cum, dtype=np.int64)
    y_cum_t = np.asarray(y_cum, dtype=np.int64)

    tr_gx = torch.from_numpy(cum_t[tr_idx[:, 0]] + pad_len + tr_idx[:, 1]).to(device)
    tr_gy = torch.from_numpy(y_cum_t[tr_idx[:, 0]] + tr_idx[:, 1]).to(device)
    te_gx = torch.from_numpy(cum_t[te_idx[:, 0]] + pad_len + te_idx[:, 1]).to(device)

    mcfg = _default_lpatch_config(big_x.shape[1])
    amp_ok = device.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_ok else torch.float32)
    criterion = MultiTaskForecastLoss().to(device)

    preds_sum = np.zeros(len(te_idx), dtype=np.float64)
    saved_sds: list[dict] = []
    n = tr_gx.shape[0]
    steps_per_ep = max(1, (n + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    warmup_steps = max(1, int(total_steps * config.WARMUP_FRAC))

    for sd in seeds:
        _set_seed(sd)
        model = LPatchTST.from_config_dict(mcfg).to(device)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
        step = 0
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n, device=device)
            for s in range(0, n, batch_size):
                sel = perm[s: s + batch_size]
                if sel.numel() < 16:
                    continue
                step += 1
                if step <= warmup_steps:
                    cur_lr = lr * float(step) / float(warmup_steps)
                else:
                    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                    cur_lr = lr * (config.MIN_LR_RATIO + 0.5 * (1.0 - config.MIN_LR_RATIO) * (1.0 + np.cos(np.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                win = tr_gx[sel].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win] + torch.randn_like(big_x[win]) * config.FEATURE_NOISE_STD
                mb = big_m[win]
                mb_arg = mb if bool(mb[:, 0].any().item()) else None
                yb = big_y[tr_gy[sel]]

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    outs = model(xb, key_padding_mask=mb_arg)
                    loss, _ = criterion(outs, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                opt.step()

                # EMA update
                with torch.no_grad():
                    d = config.EMA_DECAY
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(d).add_(pm, alpha=1.0 - d)

        ema_model.eval()
        out_parts = []
        with torch.no_grad():
            for s in range(0, len(te_idx), 1024):
                win = te_gx[s: s + 1024].unsqueeze(1) + offsets.unsqueeze(0)
                xb = big_x[win]
                mb = big_m[win]
                mb_arg = mb if bool(mb[:, 0].any().item()) else None
                with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=amp_ok):
                    mu = ema_model(xb, key_padding_mask=mb_arg)["mu"][:, p_idx]
                    out_parts.append(mu.float().cpu().numpy())
        preds_sum += np.concatenate(out_parts, axis=0)
        if return_models:
            saved_sds.append({k: v.detach().cpu() for k, v in ema_model.state_dict().items()})

    return preds_sum / float(len(seeds)), saved_sds, mcfg


def run_phase4(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase 4 (v5_ivix: ALL 7 families + completed 60m India VIX) | Device={device} | Smoke={args.smoke}", flush=True)

    iv60 = load_ivix_60m_table()
    print(f"Loaded 60m India VIX: {len(iv60)} regular bars ({iv60['dt'].min()} -> {iv60['dt'].max()})", flush=True)

    raw_v3_assets, raw_v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    raw_v4_assets, raw_v4_cols, _ = augment_panel_with_extra_features(raw_v3_assets, raw_v3_cols)

    # Append strictly causal `ivix_intra_vs_prevd` (+1 col) to BOTH v3 and v4!
    v3_assets, v3_cols = augment_panel_with_ivix_vs_prevd(raw_v3_assets, raw_v3_cols, iv60, lag_min=30)
    v4_assets, v4_cols = augment_panel_with_ivix_vs_prevd(raw_v4_assets, raw_v4_cols, iv60, lag_min=30)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    opt_gbdt = has_optional_gbdt()
    print(f"Panel: {len(v3_assets)} assets | v3_ivix={len(v3_cols)}f | v4_ivix={len(v4_cols)}f | GBDTs={opt_gbdt or 'none'}", flush=True)

    years = [2025, 2026] if args.smoke else list(config.WFV_TEST_YEARS)
    seq_stride = 13 if args.smoke else args.seq_stride
    tab_stride = 13 if args.smoke else 2
    n_ep_tcn = 2 if args.smoke else 6
    n_ep_mix = 2 if args.smoke else 6
    n_ep_mas = 3 if args.smoke else 12
    n_ep_tabm = 2 if args.smoke else 8
    n_ep_lp = 2 if args.smoke else args.lpatch_epochs
    seeds_wfv = (42,) if args.smoke else (42, 43)
    seeds_lp_wfv = (42,)

    model_names = ["Ridge_v4_ivix", "TabM_v3_ivix", "TabM_v4_ivix", "HGB_v3_ivix"]
    if "catboost" in opt_gbdt:
        model_names += ["catboost_v3_ivix", "catboost_v4_ivix"]
    model_names += ["MASTER_lite_ivix", "MomentumTCN_ivix", "TimeMixer_lite_ivix", "LPatchTST_ivix"]

    oof = {m: [] for m in model_names}
    d_all, a_all, y_all, fwd_all = [], [], [], []
    per_year: dict[int, dict] = {}
    t_total = time.time()

    for yr in years:
        t0 = time.time()
        tr_end = f"{yr - 1}-12-15"
        te_start, te_end = f"{yr}-01-01", f"{yr}-12-31"
        tr_idx_seq = build_split_indices(v3_assets, None, tr_end, stride=seq_stride, require_targets=True)
        tr_idx_tab = build_split_indices(v3_assets, None, tr_end, stride=1, require_targets=True)
        te_idx_raw = build_split_indices(v3_assets, te_start, te_end, stride=1, require_targets=True)
        if len(tr_idx_tab) < 2000 or len(te_idx_raw) < 500:
            continue
        te_idx, d_te, a_te, y_te, fwd_te = _sorted_te_indices(v3_assets, te_idx_raw)

        # Fit scalers strictly on TRAIN ONLY
        Xtr3_r, ytr3_a, _, _, _ = collect_tabular_slice(v3_assets, tr_idx_tab, scaler=None)
        sc3 = FeatureScaler(v3_cols).fit(Xtr3_r)
        Xtr3 = sc3.transform(Xtr3_r); ytr3 = ytr3_a[:, p_idx]
        Xte3, _, _, _, _ = collect_tabular_slice(v3_assets, te_idx, scaler=sc3)

        Xtr4_r, ytr4_a, _, _, _ = collect_tabular_slice(v4_assets, tr_idx_tab, scaler=None)
        sc4 = FeatureScaler(v4_cols).fit(Xtr4_r)
        Xtr4 = sc4.transform(Xtr4_r); ytr4 = ytr4_a[:, p_idx]
        Xte4, _, _, _, _ = collect_tabular_slice(v4_assets, te_idx, scaler=sc4)

        preds: dict[str, np.ndarray] = {}
        _, preds["Ridge_v4_ivix"] = fit_predict_ridge(Xtr4, ytr4, Xte4, alpha=2e6)
        _, preds["TabM_v3_ivix"] = fit_predict_tabm(Xtr3[::tab_stride], ytr3[::tab_stride], Xte3, epochs=n_ep_tabm, seed=42)
        _, preds["TabM_v4_ivix"] = fit_predict_tabm(Xtr4[::tab_stride], ytr4[::tab_stride], Xte4, epochs=n_ep_tabm, seed=42)
        _, preds["HGB_v3_ivix"] = fit_predict_hgb(Xtr3[::tab_stride], ytr3[::tab_stride], Xte3)
        if "catboost" in opt_gbdt:
            _, preds["catboost_v3_ivix"] = fit_predict_optional("catboost", Xtr3[::tab_stride], ytr3[::tab_stride], Xte3, seed=42)
            _, preds["catboost_v4_ivix"] = fit_predict_optional("catboost", Xtr4[::tab_stride], ytr4[::tab_stride], Xte4, seed=42)

        preds["MASTER_lite_ivix"], _ = _train_predict_master(
            v4_assets, v4_cols, sc4, tr_end, te_start, te_end, te_idx, p_idx, device,
            epochs=n_ep_mas, seeds=seeds_wfv,
        )
        preds["MomentumTCN_ivix"], _ = _train_predict_tcn(
            v4_assets, sc4, tr_idx_seq, te_idx, p_idx, device,
            seq_len=130, epochs=n_ep_tcn, seeds=seeds_wfv,
        )
        preds["TimeMixer_lite_ivix"], _ = _train_predict_timemixer(
            v3_assets, sc3, tr_idx_seq, te_idx, p_idx, device,
            seq_len=260, epochs=n_ep_mix, seeds=seeds_wfv,
        )
        preds["LPatchTST_ivix"], _, _ = _train_predict_lpatchtst(
            v3_assets, sc3, tr_idx_seq, te_idx, p_idx, device,
            epochs=n_ep_lp, batch_size=512, lr=4e-5, seeds=seeds_lp_wfv,
        )

        yr_res = {}
        line_parts = []
        for m in model_names:
            pm = np.asarray(preds[m], dtype=np.float64)
            ic = _safe_ic(pm, y_te)
            sh = backtest_panel_signals(d_te, a_te, pm, fwd_te, cost_rt=config.ROUND_TRIP_COST, mode="sign", demean=False)["metrics"]["sharpe"]
            yr_res[m] = {"ic": round(ic, 4), "sharpe": round(sh, 3)}
            line_parts.append(f"{m[:6]}={ic:+.3f}({sh:+.2f})")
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

    print(f"\n{'=' * 98}")
    print(f"PHASE 4 (v5_ivix) ZERO-PEEK OOF SUMMARY ({years[0]}-{years[-1]}, net 4.0 bps, 11:15) | {time.time() - t_total:.1f}s")
    print(f"{'=' * 98}")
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
            "max_dd": round(mt["max_dd"], 4), "vt20_sharpe": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4),
        }
        print(f"  {m:20s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT20={vt['sharpe']:+.2f} ({vt['max_dd']:.1%})")
    bh_m = compute_series_metrics(bh_r)
    print(f"  {'Buy&Hold':20s} | {'':10s} | Ret={bh_m['ann_ret']:+.2%} Sh={bh_m['sharpe']:+.2f} MDD={bh_m['max_dd']:.1%}")

    # Causal Equal-Weight Ensembles + avg(US, IN) VIX smooth overlay
    tod_mask = dates_idx.strftime("%H:%M") == config.REBALANCE_TOD
    sub = pd.DataFrame({"date": dates_idx[tod_mask], "asset": assets_flat[tod_mask], "y": y_flat[tod_mask], "fwd": fwd_flat[tod_mask]})
    udays = sorted(sub["date"].unique())
    pmats = {}
    for m in model_names:
        sub[m] = oof_flat[m][tod_mask]
        rm = sub.pivot_table(index="date", columns="asset", values=m, aggfunc="last").reindex(udays)
        sc = rm.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        pmats[m] = rm.div(sc, axis=0)
    y_mat = sub.pivot_table(index="date", columns="asset", values="y", aggfunc="last").reindex(udays)
    fwd_mat = sub.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").reindex(udays)

    # Precompute lagged avg(US, IN) VIX smooth damper
    vix_sm_sc = None
    try:
        ivd = load_ivix_daily_table()
        ust = load_exog_daily_tables()
        td = pd.DatetimeIndex(udays).normalize()
        ivz = align_daily_by_cutoff(td, ivd, "date", ["ivix_z252"], 1, 10)["ivix_z252"].fillna(0.0).to_numpy()
        usvz = _asof_align(td, ust["vix"], ["z252"], 2, 10)["z252"].fillna(0.0).to_numpy()
        vix_sm_sc = pd.Series(np.clip(1.0 - 0.15 * np.maximum(0.5 * (ivz + usvz), 0.0), 0.35, 1.0), index=udays)
    except Exception:
        pass

    def _eval_ew(members: list[str], label: str) -> dict:
        members = [m for m in members if m in pmats]
        bm = sum(pmats[m] for m in members) / float(len(members))
        pos = np.sign(bm).fillna(0.0)
        turn = pos.diff().abs().fillna(pos.abs()) * 0.5
        net_mat = pos * fwd_mat.fillna(0.0) - turn * config.ROUND_TRIP_COST
        active = fwd_mat.notna().sum(axis=1).clip(lower=1)
        pr = net_mat.sum(axis=1) / active
        mt = compute_series_metrics(pr)
        vt_pr = _apply_vol_target(pr, 0.12, 20)
        vt = compute_series_metrics(vt_pr)
        vs_txt = ""
        vs_out = {}
        if vix_sm_sc is not None:
            vsm = compute_series_metrics(vt_pr * vix_sm_sc)
            vs_txt = f" | +VIXsm={vsm['sharpe']:+.2f} ({vsm['max_dd']:.1%})"
            vs_out = {"vt20_vixsm_sh": round(vsm["sharpe"], 3), "vt20_vixsm_mdd": round(vsm["max_dd"], 4)}
        ic = _safe_ic(bm.to_numpy().ravel(), y_mat.to_numpy().ravel())
        print(f"  {label:28s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT20={vt['sharpe']:+.2f} ({vt['max_dd']:.1%}){vs_txt}")
        return {"members": members, "ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "vt20_sharpe": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4), **vs_out}

    print("\n--- Causal Equal-Weight Phase 4 Ensembles (11:15, net 4.0 bps) ---")
    tree_best = "catboost_v3_ivix" if "catboost_v3_ivix" in pmats else "HGB_v3_ivix"
    ensembles = {
        "ew_all": _eval_ew(model_names, f"EW ALL ({len(model_names)})"),
        "ew_7_families": _eval_ew(
            ["Ridge_v4_ivix", "TabM_v3_ivix", tree_best, "MASTER_lite_ivix", "MomentumTCN_ivix", "TimeMixer_lite_ivix", "LPatchTST_ivix"],
            "EW 7-Family Desk (v5_ivix)",
        ),
        "ew_lean_5": _eval_ew(
            ["Ridge_v4_ivix", "HGB_v3_ivix", tree_best, "TabM_v3_ivix", "LPatchTST_ivix"],
            "EW Core 5 (R+HGB+CB+TabM+LP)",
        ),
        "ew_neural_4": _eval_ew(
            ["TabM_v3_ivix", "MASTER_lite_ivix", "MomentumTCN_ivix", "TimeMixer_lite_ivix", "LPatchTST_ivix"],
            "EW Neural 5",
        ),
    }

    # Incremental OLS t-stats
    P = np.column_stack([oof_flat[m] for m in model_names])
    Pz = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-8)
    X_ols = np.column_stack([np.ones(len(Pz)), Pz])
    beta, _, _, _ = np.linalg.lstsq(X_ols, y_flat, rcond=None)
    resid = y_flat - X_ols @ beta
    s2 = float(np.sum(resid ** 2)) / max(1, len(y_flat) - X_ols.shape[1])
    se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X_ols.T @ X_ols)), 1e-18, None))
    tstats = beta / se
    ols_out = {}
    print("\n--- Incremental OLS on y_oof (standardized) ---")
    for i, m in enumerate(model_names):
        ols_out[m] = {"coef": round(float(beta[i + 1]), 5), "t_stat": round(float(tstats[i + 1]), 2)}
        print(f"  {m:20s}: coef={beta[i + 1]:+.5f}  t={tstats[i + 1]:+.2f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_json = os.path.join(config.RESULTS_DIR, "phase4_ivix_wfv.json")
    with open(out_json, "w") as f:
        json.dump({
            "years": years, "feature_tag": "v5_ivix_vs_prevd",
            "v3_ivix_cols": v3_cols, "v4_ivix_cols": v4_cols,
            "per_year": per_year, "summary": summary,
            "bh": {"ann_ret": round(bh_m["ann_ret"], 4), "sharpe": round(bh_m["sharpe"], 3), "max_dd": round(bh_m["max_dd"], 4)},
            "ensembles": ensembles, "incremental_ols": ols_out,
        }, f, indent=2)
    print(f"\nSaved Phase 4 WFV report -> {out_json}", flush=True)

    # Final 3-seed production bundle (ALL 7 families, isolated `phase4_ivix_*` files!)
    if args.train_final and not args.smoke:
        print("\nTraining final 3-seed Phase 4 (v5_ivix) bundle across ALL 7 families…", flush=True)
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        tr_all = build_split_indices(v3_assets, None, None, stride=1, require_targets=True)
        X3r, y3a, _, _, _ = collect_tabular_slice(v3_assets, tr_all, scaler=None)
        sc3 = FeatureScaler(v3_cols).fit(X3r)
        X3 = sc3.transform(X3r); y3 = y3a[:, p_idx]

        X4r, y4a, _, _, _ = collect_tabular_slice(v4_assets, tr_all, scaler=None)
        sc4 = FeatureScaler(v4_cols).fit(X4r)
        X4 = sc4.transform(X4r); y4 = y4a[:, p_idx]

        from sklearn.linear_model import Ridge as SkRidge
        ridge_m = SkRidge(alpha=2e6).fit(X4, y4)
        _, tabm3_sds = _fit_tabm_state_dicts(X3, y3, epochs=n_ep_tabm, seeds=(42, 43, 44), device=device)
        _, tabm4_sds = _fit_tabm_state_dicts(X4, y4, epochs=n_ep_tabm, seeds=(42, 43, 44), device=device)
        _, master_sds = _train_predict_master(
            v4_assets, v4_cols, sc4, "2099-12-31", "2025-01-01", "2026-12-31",
            build_split_indices(v3_assets, "2025-01-01", "2026-12-31", stride=13, require_targets=True),
            p_idx, device, epochs=n_ep_mas, seeds=(42, 43, 44), return_models=True,
        )
        _, tcn_sds = _train_predict_tcn(
            v4_assets, sc4, tr_all, tr_all[:64], p_idx, device,
            seq_len=130, epochs=n_ep_tcn, seeds=(42, 43, 44), return_models=True,
        )
        _, mix_sds = _train_predict_timemixer(
            v3_assets, sc3, tr_all, tr_all[:64], p_idx, device,
            seq_len=260, epochs=n_ep_mix, seeds=(42, 43, 44), return_models=True,
        )
        _, lp_sds, lp_cfg = _train_predict_lpatchtst(
            v3_assets, sc3, tr_all, tr_all[:64], p_idx, device,
            epochs=n_ep_lp, batch_size=512, lr=4e-5, seeds=(42, 43, 44), return_models=True,
        )

        bundle_path = os.path.join(config.MODELS_DIR, "phase4_ivix_bundle.pt")
        torch.save({
            "feature_tag": "v5_ivix_vs_prevd",
            "base_cols": v3_cols,
            "aug_cols": v4_cols,
            "extra_cols": EXTRA_FEATURE_COLS,
            "ivix_col": "ivix_intra_vs_prevd",
            "ivix_lag_min": 30,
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
            "lpatch_model_config": lp_cfg,
            "lpatch_state_dicts": lp_sds,
            "lpatch_horizons": list(config.HORIZONS),
            "lpatch_primary_horizon": int(config.PRIMARY_HORIZON),
        }, bundle_path)
        print(f"Saved Phase 4 neural+linear+LPatchTST bundle -> {bundle_path}", flush=True)

        # Save tree specialists (HGB + CatBoost v3/v4)
        tree_payload = {"base_cols": v3_cols, "aug_cols": v4_cols, "feature_tag": "v5_ivix_vs_prevd", "models": {}}
        from sklearn.ensemble import HistGradientBoostingRegressor
        hgb3 = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.03, min_samples_leaf=500, l2_regularization=50.0, random_state=42).fit(X3[::2], y3[::2])
        tree_payload["models"]["hgb_v3_ivix"] = {"feat_set": "v3", "model": hgb3}
        if "catboost" in opt_gbdt:
            from catboost import CatBoostRegressor
            cb3 = CatBoostRegressor(depth=4, iterations=400, learning_rate=0.03, l2_leaf_reg=30.0, random_seed=42, verbose=0).fit(X3[::2], y3[::2])
            cb4 = CatBoostRegressor(depth=4, iterations=400, learning_rate=0.03, l2_leaf_reg=30.0, random_seed=42, verbose=0).fit(X4[::2], y4[::2])
            tree_payload["models"]["catboost_v3_ivix"] = {"feat_set": "v3", "model": cb3}
            tree_payload["models"]["catboost_v4_ivix"] = {"feat_set": "v4", "model": cb4}
        trees_path = os.path.join(config.MODELS_DIR, "phase4_ivix_trees.pkl")
        with open(trees_path, "wb") as f:
            pickle.dump(tree_payload, f)
        print(f"Saved Phase 4 tree specialists ({list(tree_payload['models'].keys())}) -> {trees_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 (v5_ivix) All-7-Family Zero-Peek WFV")
    parser.add_argument("--smoke", action="store_true", help="Fast 2-year local smoke test")
    parser.add_argument("--seq-stride", type=int, default=1, help="Train stride for TCN/TimeMixer/LPatchTST")
    parser.add_argument("--lpatch-epochs", type=int, default=9, help="Fixed zero-peek epochs for LPatchTST")
    parser.add_argument("--train-final", action="store_true", help="Also train & save final 3-seed Phase 4 bundle")
    args = parser.parse_args()
    run_phase4(args)


if __name__ == "__main__":
    main()
