"""Zero-peek 8-year expanding walk-forward referee (Phase 1 + Phase 2).

Compares:
  - Feature sets: v3 baseline (37 cols) vs v3 + Phase 1 XS/CPD (+17 cols = 54)
  - Individual orthogonal specialists:
      Ridge, Huber, ElasticNet, HGB_d3, HGB_d5, TabM_lite (+ CatBoost/LightGBM if installed)
  - Leak-free meta-blenders (strictly past information only!):
      1. Equal-weight z-scored average
      2. Causal Rolling-IC weighting (trailing 90 trading days, lagged >= 2 days)
      3. Causal Statistical Jump Model regime-conditioned weighting (L2-shrunk toward EW)
  - Causal 20-day Volatility Targeting overlay (target ann vol = 12%)
  - Pairwise correlation matrix + incremental OLS t-stats

Usage:
  python3 core/specialists/benchmark_wfv.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.extra_features import augment_panel_with_extra_features  # noqa: E402
from specialists.jump_model import StatisticalJumpModel  # noqa: E402
from specialists.tabular_models import (  # noqa: E402
    fit_predict_elasticnet,
    fit_predict_hgb,
    fit_predict_huber,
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
    """Strictly causal vol-targeting: day d scale uses realized vol through day d-1."""
    r = port_r.copy()
    rv = r.rolling(lookback_days, min_periods=10).std().shift(1) * np.sqrt(252.0)
    scale = (target_ann_vol / (rv + 1e-8)).clip(lower=0.25, upper=1.50).fillna(1.0)
    return r * scale


def _run_wfv_suite(
    assets,
    feat_cols: list[str],
    label: str,
    model_names: list[str],
    p_idx: int,
    hgb_stride: int = 2,
    tabm_stride: int = 2,
    cost_rt: float = config.ROUND_TRIP_COST,
) -> dict:
    print(f"\n{'=' * 96}")
    print(f"WFV SUITE: {label} ({len(feat_cols)} features) | {len(model_names)} specialists | net {cost_rt*1e4:.1f} bps")
    print(f"{'=' * 96}")

    oof = {m: {"dates": [], "assets": [], "preds": [], "y": [], "fwd": [], "years": []} for m in model_names}
    per_year: dict[int, dict] = {}
    t_suite = time.time()

    for yr in config.WFV_TEST_YEARS:
        t0 = time.time()
        tr_end = f"{yr - 1}-12-15"
        te_start = f"{yr}-01-01"
        te_end = f"{yr}-12-31"
        tr_idx = build_split_indices(assets, None, tr_end, stride=1, require_targets=True)
        te_idx = build_split_indices(assets, te_start, te_end, stride=1, require_targets=True)
        if len(tr_idx) < 5000 or len(te_idx) < 500:
            continue

        X_tr_raw, y_tr_all, _, _, _ = collect_tabular_slice(assets, tr_idx, scaler=None)
        scaler = FeatureScaler(feat_cols).fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        y_tr = y_tr_all[:, p_idx]

        X_te, y_te_all, fwd_te_all, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
        y_te = y_te_all[:, p_idx]
        fwd_te = fwd_te_all[:, p_idx]

        yr_res = {}
        yr_parts = []
        for m in model_names:
            if m == "Ridge":
                _, p_te = fit_predict_ridge(X_tr, y_tr, X_te, alpha=2e6)
            elif m == "Huber":
                # Subsample lightly for Huber speed while preserving broad regime span
                _, p_te = fit_predict_huber(X_tr[::2], y_tr[::2], X_te, alpha=1e4, epsilon=1.35)
            elif m == "ElasticNet":
                _, p_te = fit_predict_elasticnet(X_tr[::2], y_tr[::2], X_te, alpha=0.015, l1_ratio=0.25)
            elif m == "HGB_d3":
                _, p_te = fit_predict_hgb(X_tr[::hgb_stride], y_tr[::hgb_stride], X_te, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
            elif m == "HGB_d5":
                _, p_te = fit_predict_hgb(X_tr[::hgb_stride], y_tr[::hgb_stride], X_te, max_depth=5, max_iter=160, lr=0.025, min_samples_leaf=800, l2_reg=150.0, max_bins=64)
            elif m == "TabM_lite":
                _, p_te = fit_predict_tabm(X_tr[::tabm_stride], y_tr[::tabm_stride], X_te, hidden=64, k=8, epochs=8, batch_size=2048, seed=42)
            else:
                _, p_te = fit_predict_optional(m, X_tr[::hgb_stride], y_tr[::hgb_stride], X_te, seed=42)

            p_te = np.asarray(p_te, dtype=np.float64)
            ic = _safe_ic(p_te, y_te)
            sh = backtest_panel_signals(d_te, a_te, p_te, fwd_te, cost_rt=cost_rt, mode="sign", demean=False)["metrics"]["sharpe"]
            yr_res[m] = {"ic": round(ic, 4), "sharpe": round(sh, 3)}
            yr_parts.append(f"{m[:6]}={ic:+.3f}({sh:+.2f})")

            oof[m]["dates"].append(d_te)
            oof[m]["assets"].append(a_te)
            oof[m]["preds"].append(p_te)
            oof[m]["y"].append(y_te)
            oof[m]["fwd"].append(fwd_te)
            oof[m]["years"].append(np.full(len(y_te), yr, dtype=np.int32))

        per_year[yr] = yr_res
        print(f"  {yr} ({time.time() - t0:4.1f}s) | " + " | ".join(yr_parts), flush=True)

    # Concatenate full 8-year OOF panel per model
    summary = {}
    daily_returns = {}
    oof_flat = {}
    dates_ref = np.concatenate([x.values for x in oof[model_names[0]]["dates"]])
    dates_idx = pd.DatetimeIndex(dates_ref)
    assets_ref = np.concatenate(oof[model_names[0]]["assets"])
    y_ref = np.concatenate(oof[model_names[0]]["y"])
    fwd_ref = np.concatenate(oof[model_names[0]]["fwd"])
    bh_ref = None

    print(f"\n--- 8-Year OOF Summary: {label} (done in {time.time() - t_suite:.1f}s) ---")
    for m in model_names:
        p = np.concatenate(oof[m]["preds"])
        oof_flat[m] = p
        ic = _safe_ic(p, y_ref)
        bt = backtest_panel_signals(dates_idx, assets_ref, p, fwd_ref, cost_rt=cost_rt, mode="sign", demean=False, return_series=True)
        mt = bt["metrics"]
        vt_m = compute_series_metrics(_apply_vol_target(bt["port_returns"], 0.12, 20))
        daily_returns[m] = bt["port_returns"]
        bh_ref = bt["bh_returns"]
        summary[m] = {
            "ic": round(ic, 4),
            "ann_ret": round(mt["ann_ret"], 4),
            "ann_vol": round(mt["ann_vol"], 4),
            "sharpe": round(mt["sharpe"], 3),
            "sortino": round(mt["sortino"], 3),
            "max_dd": round(mt["max_dd"], 4),
            "vt12_sharpe": round(vt_m["sharpe"], 3),
            "vt12_mdd": round(vt_m["max_dd"], 4),
        }
        print(
            f"  {m:11s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Vol={mt['ann_vol']:.2%} "
            f"Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT12 Sh={vt_m['sharpe']:+.2f} MDD={vt_m['max_dd']:.1%}"
        )

    bh_m = compute_series_metrics(bh_ref)
    print(f"  {'Buy&Hold':11s} | {'':10s} | Ret={bh_m['ann_ret']:+.2%} Vol={bh_m['ann_vol']:.2%} Sh={bh_m['sharpe']:+.2f} MDD={bh_m['max_dd']:.1%}")

    return {
        "label": label,
        "n_features": len(feat_cols),
        "per_year": per_year,
        "summary": summary,
        "bh": {"ann_ret": round(bh_m["ann_ret"], 4), "sharpe": round(bh_m["sharpe"], 3), "max_dd": round(bh_m["max_dd"], 4)},
        "dates": dates_idx,
        "assets": assets_ref,
        "y": y_ref,
        "fwd": fwd_ref,
        "oof_preds": oof_flat,
        "daily_returns": daily_returns,
        "bh_returns": bh_ref,
    }


def _evaluate_meta_blenders(res: dict, market_df: pd.DataFrame, cost_rt: float = config.ROUND_TRIP_COST) -> dict:
    """Strictly causal comparison of Equal-Weight, Rolling-IC, and Jump-Model regime blends."""
    model_names = list(res["oof_preds"].keys())
    dates = res["dates"]
    assets = res["assets"]
    y = res["y"]
    fwd = res["fwd"]

    # Standardize each specialist causally using trailing 252-day (11:15) scale (never peeks future!)
    tod_mask = dates.strftime("%H:%M") == config.REBALANCE_TOD
    sub_df = pd.DataFrame({"date": dates[tod_mask], "asset": assets[tod_mask], "y": y[tod_mask], "fwd": fwd[tod_mask]})
    for m in model_names:
        sub_df[m] = res["oof_preds"][m][tod_mask]

    # Build day-by-asset matrices and strictly causal daily IC per specialist
    unique_days = sorted(sub_df["date"].unique())
    pred_mats = {}
    for m in model_names:
        raw_m = sub_df.pivot_table(index="date", columns="asset", values=m, aggfunc="last").reindex(unique_days)
        # Expanding causal std (starts warm at 20 days -> prevents future scale leak)
        s_vec = raw_m.stack().groupby(level=0).mean()
        r_std = raw_m.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        pred_mats[m] = raw_m.div(r_std, axis=0)
        del s_vec
    y_mat = sub_df.pivot_table(index="date", columns="asset", values="y", aggfunc="last").reindex(unique_days)
    fwd_mat = sub_df.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").reindex(unique_days)

    # Daily realized cross-sectional/pooled IC lagged by 2 days so H=13 return has definitely closed!
    daily_ics = {}
    for m in model_names:
        ic_list = []
        pm, ym = pred_mats[m].to_numpy(), y_mat.to_numpy()
        for i in range(len(unique_days)):
            a, b = pm[i], ym[i]
            ok = np.isfinite(a) & np.isfinite(b)
            ic_list.append(float(np.corrcoef(a[ok], b[ok])[0, 1]) if (ok.sum() >= 8 and np.std(a[ok]) > 1e-12 and np.std(b[ok]) > 1e-12) else np.nan)
        daily_ics[m] = pd.Series(ic_list, index=unique_days)
    ic_df = pd.DataFrame(daily_ics).shift(2)  # strictly settled!

    def _eval_pred_mat(blend_mat: pd.DataFrame, name: str) -> dict:
        rmat_clean = fwd_mat.fillna(0.0)
        pos = np.sign(blend_mat).fillna(0.0)
        turn = pos.diff().abs().fillna(pos.abs()) * 0.5
        net_mat = pos * rmat_clean - turn * cost_rt
        active = fwd_mat.notna().sum(axis=1).clip(lower=1)
        pr = net_mat.sum(axis=1) / active
        mt = compute_series_metrics(pr)
        vt = compute_series_metrics(_apply_vol_target(pr, 0.12, 20))
        # Panel IC at 11:15
        p_all = blend_mat.to_numpy().ravel()
        y_all = y_mat.to_numpy().ravel()
        ic = _safe_ic(p_all, y_all)
        print(f"  {name:24s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT12 Sh={vt['sharpe']:+.2f} MDD={vt['max_dd']:.1%}")
        return {"ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "vt12_sharpe": round(vt["sharpe"], 3), "vt12_mdd": round(vt["max_dd"], 4)}

    print(f"\n--- Causal Meta-Blenders ({res['label']}, 11:15 rebal, net {cost_rt*1e4:.1f} bps) ---")
    out = {}

    # 1. Equal-weight average across all specialists
    ew_mat = sum(pred_mats[m] for m in model_names) / float(len(model_names))
    out["equal_weight_all"] = _eval_pred_mat(ew_mat, "Equal-Weight (All)")

    # 2. Orthogonal Core Equal-Weight (Best linear + Best tree + Neural TabM)
    core = [c for c in ("Ridge", "HGB_d3", "HGB_d5", "TabM_lite") if c in model_names]
    core_mat = sum(pred_mats[m] for m in core) / float(len(core))
    out["equal_weight_core"] = _eval_pred_mat(core_mat, f"EW Core ({len(core)} models)")

    # 3. Causal Rolling-IC Softmax Weighting (last 90 trading days, strictly lagged >=2d)
    for win in (60, 120):
        roll_ic = ic_df.rolling(win, min_periods=20).mean().clip(lower=0.0).fillna(1.0)
        # Shrink 50% toward equal weight so weights stay stable
        w_sum = roll_ic.sum(axis=1).replace(0.0, np.nan)
        w_ic = roll_ic.div(w_sum, axis=0).fillna(1.0 / len(model_names))
        w_df = 0.5 * w_ic + 0.5 * (1.0 / len(model_names))
        b_mat = sum(pred_mats[m].mul(w_df[m], axis=0) for m in model_names)
        out[f"rolling_ic_{win}d"] = _eval_pred_mat(b_mat, f"Rolling-IC ({win}d, 50%sh)")

    # 4. Causal Statistical Jump Model Regime-Conditioned Weighting (fit strictly on < yr)
    mkt_1115 = market_df.loc[market_df.index.strftime("%H:%M") == config.REBALANCE_TOD].copy()
    jm_cols = ["mkt_ret_13", "mkt_ret_65", "mkt_vol_z", "ew_dd_260"]
    jm_feats = mkt_1115[jm_cols].dropna()

    regime_mat = pd.DataFrame(0.0, index=ew_mat.index, columns=ew_mat.columns)
    regime_counts = {0: 0, 1: 0, 2: 0}
    for yr in config.WFV_TEST_YEARS:
        tr_m = jm_feats.loc[jm_feats.index < f"{yr - 1}-12-16"]
        te_idx_m = jm_feats.loc[(jm_feats.index >= f"{yr}-01-01") & (jm_feats.index <= f"{yr}-12-31")].index
        if len(tr_m) < 200 or len(te_idx_m) == 0:
            continue
        jm = StatisticalJumpModel(n_states=3, jump_penalty=18.0, n_init=6, max_iter=20, seed=42).fit(tr_m.to_numpy(), ret_col_idx=1)
        # Warm-start DP casually from train end
        _, dp_tr = jm.decode_causal(tr_m.to_numpy())
        te_states, _ = jm.decode_causal(jm_feats.loc[te_idx_m].to_numpy(), prev_dp=dp_tr)
        tr_states, _ = jm.decode_causal(tr_m.to_numpy())

        # Compute per-regime specialist weights using ONLY past years' OOF ICs (fallback EW if <2019-2020)
        past_ic = ic_df.loc[ic_df.index < f"{yr}-01-01"]
        past_st = pd.Series(tr_states, index=tr_m.index).reindex(past_ic.index)
        w_by_state = {}
        for k in range(3):
            mk = past_st == k
            if mk.sum() >= 30:
                avg_ic = past_ic.loc[mk].mean().clip(lower=0.0)
                if avg_ic.sum() > 1e-6:
                    w_raw = avg_ic / avg_ic.sum()
                    # Strong L2 shrinkage toward EW (anti-overfitting!)
                    w_by_state[k] = 0.4 * w_raw + 0.6 * (1.0 / len(model_names))
                    continue
            w_by_state[k] = pd.Series(1.0 / len(model_names), index=model_names)

        for d_ts, st_k in zip(te_idx_m, te_states):
            if d_ts not in regime_mat.index:
                continue
            regime_counts[int(st_k)] += 1
            wk = w_by_state[int(st_k)]
            regime_mat.loc[d_ts] = sum(wk[m] * pred_mats[m].loc[d_ts] for m in model_names)

    out["jump_model_3state"] = _eval_pred_mat(regime_mat, "JumpModel-3S (shrunk)")
    out["jump_model_state_days"] = regime_counts

    # Pairwise correlation matrix + incremental OLS t-stats
    print(f"\n--- Pairwise Prediction Correlation & Incremental OLS ({res['label']}) ---")
    P = np.column_stack([res["oof_preds"][m] for m in model_names])
    corr = np.corrcoef(P.T)
    corr_dict = {}
    hdr = "            " + " ".join(f"{m[:7]:>7s}" for m in model_names)
    print(hdr)
    for i, mi in enumerate(model_names):
        corr_dict[mi] = {mj: round(float(corr[i, j]), 3) for j, mj in enumerate(model_names)}
        print(f"  {mi:9s} " + " ".join(f"{corr[i, j]:+7.3f}" for j in range(len(model_names))))

    # Standardize columns for comparable OLS beta t-stats
    Pz = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-8)
    X_ols = np.column_stack([np.ones(len(Pz)), Pz])
    beta, _, _, _ = np.linalg.lstsq(X_ols, y, rcond=None)
    resid = y - X_ols @ beta
    s2 = float(np.sum(resid ** 2)) / max(1, len(y) - X_ols.shape[1])
    cov = s2 * np.linalg.pinv(X_ols.T @ X_ols)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    tstats = beta / se
    ols_out = {}
    print("  Incremental OLS on y_oof (standardized predictors):")
    for i, m in enumerate(model_names):
        ols_out[m] = {"coef": round(float(beta[i + 1]), 5), "t_stat": round(float(tstats[i + 1]), 2)}
        print(f"    {m:11s}: coef={beta[i + 1]:+.5f}  t={tstats[i + 1]:+.2f}")

    return {"blenders": out, "correlations": corr_dict, "incremental_ols": ols_out}


def main() -> None:
    print("Loading 19-asset panel (v3 base: 37 features)…", flush=True)
    base_assets, base_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)

    print("Building Phase 1 cross-sectional + changepoint features (+17 -> 54 features)…", flush=True)
    aug_assets, aug_cols, market_df = augment_panel_with_extra_features(base_assets, base_cols)

    opt_gbdt = has_optional_gbdt()
    model_names = ["Ridge", "Huber", "ElasticNet", "HGB_d3", "HGB_d5", "TabM_lite"] + opt_gbdt
    print(f"Panel: {len(base_assets)} assets | Optional GBDTs installed: {opt_gbdt or 'none'}")

    # A/B Feature ablation on EXACT same 8-year WFV folds
    res_v3 = _run_wfv_suite(base_assets, base_cols, "v3_base_37f", ["Ridge", "HGB_d3", "TabM_lite"], p_idx)
    res_p1 = _run_wfv_suite(aug_assets, aug_cols, "v4_xs_cpd_54f", model_names, p_idx)
    meta_p1 = _evaluate_meta_blenders(res_p1, market_df)

    # Save JSON report (strip giant raw arrays)
    out_path = os.path.join(config.RESULTS_DIR, "specialists_wfv.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    payload = {
        "v3_base_37f": {k: res_v3[k] for k in ("label", "n_features", "per_year", "summary", "bh")},
        "v4_xs_cpd_54f": {k: res_p1[k] for k in ("label", "n_features", "per_year", "summary", "bh")},
        "meta_analysis_v4": meta_p1,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full specialist WFV report -> {out_path}")


if __name__ == "__main__":
    main()
