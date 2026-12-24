"""Dedicated Daily-Sampled Macro-Native Specialists (Role A + Role B).

Why separate from the 30-min OHLC specialists?
  Run 10 showed that repeating daily FRED macro levels onto 300k 30-min rows
  gives trees/MLPs a 250x false sample-size illusion, causing catastrophic
  calendar-regime memorization (`HGB_d3` IC +0.0830 -> +0.0134).

Here, macro models train strictly at `1 row = 1 unique NSE trading day`
(~1,000-2,800 honest observations), keeping the 7 OHLC specialists untouched:
  - Role A (Directional market-beta tilt / 8th slot):
      * MacroRidge       : L2 linear predicting daily vol-norm EW market return
      * MacroFactorBeta  : causal 60d asset-to-market beta * MacroRidge
      * MacroDailyTree   : ultra-regularized depth=2 HGB on daily rows only
      * MacroResidual    : Ridge predicting residual `(y_mkt - y_ohlc_oof)`
      * MacroNdxBetaXS   : 0-param cross-sectional `beta_ndx_60d * ndx_ret_1d`
  - Role B (Multiplicative risk / volatility gate, generalizing vt20_vix_smooth):
      * MacroVolTarget   : Ridge predicting `log(fwd_5d_realized_vol)` -> `target_vol / pred_vol`
      * MacroTailGate    : L2 Logistic predicting `P(downside tail)` -> smooth damper * VT20

All FRED features obey strict real-world live release lags from
`exogenous_features.EXOG_SERIES_SPEC` (`1d/2d/3d/7d`).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for _p in (_CORE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402
from backtest_engine import compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, build_split_indices, collect_tabular_slice, load_asset_panel, FeatureScaler  # noqa: E402
from specialists.exogenous_features import (  # noqa: E402
    DEFAULT_EXOG_DIR,
    EXOG_SERIES_SPEC,
    _asof_align,
    load_exog_daily_tables,
)
from specialists.tabular_models import fit_predict_hgb, fit_predict_optional, fit_predict_ridge, fit_predict_tabm, has_optional_gbdt  # noqa: E402

warnings.filterwarnings("ignore")

_EPS = 1e-8

DAILY_MACRO_COLS = [
    "ndx_ret_1d",
    "ndx_ret_5d",
    "spx_ret_1d",
    "vix_z252",
    "vix_chg_1d",
    "vix_chg_5d",
    "mkt_vrp",
    "us10y_diff_5d",
    "us10y_diff_20d",
    "baa10y_z252",
    "baa10y_diff_5d",
    "t10y2y_z252",
    "brent_ret_5d",
    "usdinr_ret_5d",
    "dxy_ret_5d",
]

DAILY_IVIX_COLS = ["ivix_z252", "ivix_chg_1d", "mkt_vrp_in"]


def _safe_ic(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _apply_vt(pr: pd.Series, target_vol: float = 0.12, win: int = 20) -> tuple[pd.Series, pd.Series]:
    rv = pr.rolling(win, min_periods=10).std().shift(1) * np.sqrt(252.0)
    sc = (target_vol / (rv + _EPS)).clip(0.25, 1.50).fillna(1.0)
    return pr * sc, sc


def build_daily_market_panel(
    assets: list[AssetSeries],
    exog_dir: str = DEFAULT_EXOG_DIR,
    rebal_tod: str = config.REBALANCE_TOD,
    tables_override: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly causal `1 row = 1 trading day` macro DataFrame & asset matrices.

    Returns:
      daily_df    : index=rebalance timestamp (11:15), cols=macro features + lagged mkt vol + targets
      macro_cols  : list of pure macro feature column names
      asset_rmat  : DataFrame (days x assets) next-rebalance open[t+1]->open[t_next+1] log returns
      beta_mkt    : DataFrame (days x assets) causal rolling 60d beta to EW market (<= d-1)
      beta_ndx    : DataFrame (days x assets) causal rolling 60d beta to lagged Nasdaq (<= d-1)
    """
    tables = tables_override if tables_override is not None else load_exog_daily_tables(exog_dir)
    if not tables:
        raise FileNotFoundError(f"No exogenous CSVs in {exog_dir}")

    # 1. Build exact rebalance-day open-to-open return matrix & intraday RV per day
    rmat_cols, rv_cols, dclose_cols = {}, {}, {}
    rebal_ts_all: set[pd.Timestamp] = set()
    for a in assets:
        idx = a.dates
        o = a.open
        c = pd.Series(a.close, index=idx)
        r30 = np.log((c + _EPS) / (c.shift(1) + _EPS))
        rv_cols[a.name] = np.sqrt(((r30 ** 2).groupby(r30.index.normalize()).sum() * 252.0).clip(lower=1e-6))
        dclose_cols[a.name] = c.groupby(c.index.normalize()).last()

        sig_pos = [i for i, ts in enumerate(idx) if ts.strftime("%H:%M") == rebal_tod and i + 1 < len(idx)]
        rets = {}
        for k in range(len(sig_pos) - 1):
            i0, i1 = sig_pos[k], sig_pos[k + 1]
            ts0 = idx[i0]
            rets[ts0] = float(np.log((o[i1 + 1] + _EPS) / (o[i0 + 1] + _EPS)))
            rebal_ts_all.add(ts0)
        if sig_pos:
            rebal_ts_all.add(idx[sig_pos[-1]])  # Keep latest live bar for inference (NaN target)
        rmat_cols[a.name] = pd.Series(rets)

    rebal_index = pd.DatetimeIndex(sorted(rebal_ts_all))
    trade_days = rebal_index.normalize()
    asset_rmat = pd.DataFrame(rmat_cols).reindex(rebal_index)

    # Daily market stats strictly from completed days <= d-1!
    d_rv_ew = pd.DataFrame(rv_cols).sort_index().mean(axis=1)
    all_days = pd.DatetimeIndex(sorted(set(trade_days) | set(d_rv_ew.index)))
    d_rv_ew = d_rv_ew.reindex(all_days).ffill()

    d_closes = pd.DataFrame(dclose_cols).sort_index().reindex(all_days)
    d_asset_r = np.log((d_closes + _EPS) / (d_closes.shift(1) + _EPS))
    d_mkt_r = d_asset_r.mean(axis=1)

    rv5_prev = d_rv_ew.rolling(5, min_periods=3).mean().shift(1).reindex(trade_days)
    rv20_prev = d_rv_ew.rolling(20, min_periods=5).mean().shift(1).reindex(trade_days)
    rv60_prev = d_rv_ew.rolling(60, min_periods=15).mean().shift(1).reindex(trade_days)
    mkt_r5_prev = d_mkt_r.rolling(5, min_periods=3).sum().shift(1).reindex(trade_days)
    mkt_r20_prev = d_mkt_r.rolling(20, min_periods=5).sum().shift(1).reindex(trade_days)

    # 2. Align FRED macro series strictly on `trade_day - min_lag_days`
    aligned: dict[str, pd.DataFrame] = {}
    for key in ("spx", "ndx", "vix", "us10y", "baa10y", "t10y2y", "brent", "usdinr", "dxy", "india_vix"):
        if key not in tables:
            continue
        mlag, mage, kind = EXOG_SERIES_SPEC[key]
        cols = ["close", "ret_1d", "ret_5d", "z252"] if kind == "level" else ["close", "diff_5d", "diff_20d", "z252"]
        aligned[key] = _asof_align(trade_days, tables[key], cols, mlag, mage)

    def _c(key: str, col: str, clip: float) -> np.ndarray:
        if key not in aligned:
            return np.zeros(len(trade_days), dtype=np.float64)
        return aligned[key][col].fillna(0.0).clip(-clip, clip).to_numpy(dtype=np.float64)

    vix_lvl = aligned["vix"]["close"].ffill().to_numpy(dtype=np.float64) if "vix" in aligned else np.full(len(trade_days), np.nan)
    rv20_arr = rv20_prev.to_numpy(dtype=np.float64)
    mkt_vrp = np.log(np.clip(vix_lvl / 100.0, 0.03, 2.0)) - np.log(np.clip(rv20_arr, 0.03, 2.0))
    mkt_vrp = np.nan_to_num(np.clip(mkt_vrp, -2.5, 2.5), nan=0.0)

    df = pd.DataFrame(
        {
            "ndx_ret_1d": _c("ndx", "ret_1d", 0.15),
            "ndx_ret_5d": _c("ndx", "ret_5d", 0.35),
            "spx_ret_1d": _c("spx", "ret_1d", 0.15),
            "vix_z252": _c("vix", "z252", 5.0),
            "vix_chg_1d": _c("vix", "ret_1d", 0.80),
            "vix_chg_5d": _c("vix", "ret_5d", 1.20),
            "mkt_vrp": mkt_vrp,
            "us10y_diff_5d": _c("us10y", "diff_5d", 1.5),
            "us10y_diff_20d": _c("us10y", "diff_20d", 2.5),
            "baa10y_z252": _c("baa10y", "z252", 5.0),
            "baa10y_diff_5d": _c("baa10y", "diff_5d", 2.0),
            "t10y2y_z252": _c("t10y2y", "z252", 5.0),
            "brent_ret_5d": _c("brent", "ret_5d", 0.45),
            "usdinr_ret_5d": _c("usdinr", "ret_5d", 0.10),
            "dxy_ret_5d": _c("dxy", "ret_5d", 0.10),
        },
        index=rebal_index,
    )
    macro_cols = list(DAILY_MACRO_COLS)

    if "india_vix" in aligned:
        iv_lvl = aligned["india_vix"]["close"].ffill().to_numpy(dtype=np.float64)
        vrp_in = np.log(np.clip(iv_lvl / 100.0, 0.03, 2.0)) - np.log(np.clip(rv20_arr, 0.03, 2.0))
        df["ivix_z252"] = _c("india_vix", "z252", 5.0)
        df["ivix_chg_1d"] = _c("india_vix", "ret_1d", 0.80)
        df["mkt_vrp_in"] = np.nan_to_num(np.clip(vrp_in, -2.5, 2.5), nan=0.0)
        macro_cols.extend(DAILY_IVIX_COLS)

    # Own-market lagged vol/momentum state (strictly <= day d-1) for Role B vol forecasting
    df["rv5_prev"] = rv5_prev.to_numpy(dtype=np.float64)
    df["rv20_prev"] = rv20_arr
    df["rv60_prev"] = rv60_prev.to_numpy(dtype=np.float64)
    df["log_rv5_prev"] = np.log(np.clip(rv5_prev.fillna(0.14).to_numpy(dtype=np.float64), 0.03, 2.0))
    df["log_rv20_prev"] = np.log(np.clip(rv20_prev.fillna(0.14).to_numpy(dtype=np.float64), 0.03, 2.0))
    df["log_rv60_prev"] = np.log(np.clip(rv60_prev.fillna(0.14).to_numpy(dtype=np.float64), 0.03, 2.0))
    df["mkt_r5_prev"] = mkt_r5_prev.fillna(0.0).to_numpy(dtype=np.float64)
    df["mkt_r20_prev"] = mkt_r20_prev.fillna(0.0).to_numpy(dtype=np.float64)

    # Targets (strictly forward-looking — NEVER used as features!)
    mkt_fwd1 = asset_rmat.mean(axis=1)  # open[t+1] -> open[t_next+1]
    daily_sigma_prev = (rv20_prev / np.sqrt(252.0)).clip(lower=0.002).fillna(0.009).to_numpy(dtype=np.float64)
    df["y_mkt_raw"] = mkt_fwd1.to_numpy(dtype=np.float64)
    df["y_mkt_dir"] = np.clip(mkt_fwd1.to_numpy(dtype=np.float64) / daily_sigma_prev, -4.0, 4.0)
    # Forward 5-day realized annualized market vol (day d+1 .. d+5 -> uses only future days!)
    d_rv_fwd5 = d_rv_ew.shift(-1).rolling(5, min_periods=5).mean().shift(-4)
    df["y_fwd5_logrv"] = np.log(np.clip(d_rv_fwd5.reindex(trade_days).to_numpy(dtype=np.float64), 0.03, 2.0))
    # Tail loss indicator: next-day EW return worse than -1.0 * daily_sigma_prev
    tail_arr = np.where(np.isfinite(mkt_fwd1.to_numpy(dtype=np.float64)), (mkt_fwd1.to_numpy(dtype=np.float64) < -1.0 * daily_sigma_prev).astype(np.float64), np.nan)
    df["y_tail_down"] = tail_arr

    # 3. Causal 60d asset betas strictly through day d-1 (for Factor-Beta projection!)
    d_mkt_prev = d_mkt_r.shift(1)
    d_asset_prev = d_asset_r.shift(1)
    mkt_var = d_mkt_prev.rolling(60, min_periods=20).var().clip(lower=1e-6)
    bm_cols = {}
    for col in d_asset_prev.columns:
        cov = d_asset_prev[col].rolling(60, min_periods=20).cov(d_mkt_prev)
        bm_cols[col] = (cov / mkt_var).clip(0.2, 2.0).fillna(1.0)
    beta_mkt = pd.DataFrame(bm_cols).reindex(trade_days)
    beta_mkt.index = rebal_index

    # Causal 60d sensitivity of asset daily return (d-1) to lagged Nasdaq return (d-1)
    ndx_daily = _asof_align(all_days, tables.get("ndx"), ["ret_1d"], 1, 10)["ret_1d"].fillna(0.0).clip(-0.15, 0.15)
    ndx_prev = ndx_daily.shift(1)
    ndx_var = ndx_prev.rolling(60, min_periods=20).var().clip(lower=1e-6)
    bn_cols = {}
    for col in d_asset_prev.columns:
        cov = d_asset_prev[col].rolling(60, min_periods=20).cov(ndx_prev)
        bn_cols[col] = (cov / ndx_var).clip(-0.5, 1.5).fillna(0.0)
    beta_ndx = pd.DataFrame(bn_cols).reindex(trade_days)
    beta_ndx.index = rebal_index

    return df, macro_cols, asset_rmat, beta_mkt, beta_ndx


def verify_causality(exog_dir: str = DEFAULT_EXOG_DIR) -> None:
    """Bit-exact causality test on daily macro features & asset betas."""
    from dataclasses import replace

    base_assets, _ = load_asset_panel(config.DATA_FILES[:3], horizons=config.HORIZONS, include_targets=False)
    tables_clean = load_exog_daily_tables(exog_dir)
    test_day = pd.Timestamp("2025-06-16")

    # Poison all macro rows > test_day - min_lag_days
    tables_pois = {}
    for key, df_s in tables_clean.items():
        d_lag, _, kind = EXOG_SERIES_SPEC[key]
        dc = df_s.copy()
        m = dc["date"] > (test_day - pd.Timedelta(days=d_lag))
        dc.loc[m, "close"] = dc.loc[m, "close"] * 10.0 + 50.0
        c = dc["close"].astype(np.float64)
        if kind == "level":
            lc = np.log(c)
            dc["ret_1d"] = lc.diff(1).fillna(0.0)
            dc["ret_5d"] = lc.diff(5).fillna(0.0)
            mm = lc.rolling(252, min_periods=60).mean()
            ss = lc.rolling(252, min_periods=60).std().replace(0.0, np.nan)
            dc["z252"] = ((lc - mm) / (ss + _EPS)).clip(-5.0, 5.0).fillna(0.0)
        else:
            dc["diff_5d"] = c.diff(5).fillna(0.0)
            dc["diff_20d"] = c.diff(20).fillna(0.0)
            mm = c.rolling(252, min_periods=60).mean()
            ss = c.rolling(252, min_periods=60).std().replace(0.0, np.nan)
            dc["z252"] = ((c - mm) / (ss + _EPS)).clip(-5.0, 5.0).fillna(0.0)
        tables_pois[key] = dc

    # Poison asset prices >= test_day
    base_pois = []
    for a in base_assets:
        m = a.dates.normalize() >= test_day
        c_new = a.close.copy()
        o_new = a.open.copy()
        c_new[m] = c_new[m] * 3.0
        o_new[m] = o_new[m] * 3.0
        base_pois.append(replace(a, close=c_new, open=o_new))

    df_c, mcols, _, bm_c, bn_c = build_daily_market_panel(base_assets, exog_dir=exog_dir, tables_override=tables_clean)
    df_pm, _, _, _, _ = build_daily_market_panel(base_assets, exog_dir=exog_dir, tables_override=tables_pois)
    df_pa, _, _, bm_pa, bn_pa = build_daily_market_panel(base_pois, exog_dir=exog_dir, tables_override=tables_clean)

    feat_cols = mcols + ["rv5_prev", "rv20_prev", "rv60_prev", "log_rv5_prev", "log_rv20_prev", "log_rv60_prev", "mkt_r5_prev", "mkt_r20_prev"]
    mask = df_c.index.normalize() <= test_day

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN mask mismatch!"
        fin = np.isfinite(a)
        return float(np.abs(a[fin] - b[fin]).max()) if fin.any() else 0.0

    d_macro = _max_diff(df_c.loc[mask, feat_cols].to_numpy(), df_pm.loc[mask, feat_cols].to_numpy())
    d_asset = _max_diff(df_c.loc[mask, feat_cols].to_numpy(), df_pa.loc[mask, feat_cols].to_numpy())
    d_bm = _max_diff(bm_c.loc[mask].to_numpy(), bm_pa.loc[mask].to_numpy())
    d_bn = _max_diff(bn_c.loc[mask].to_numpy(), bn_pa.loc[mask].to_numpy())
    print(f"[CAUSALITY] macro={d_macro:.2e} | asset={d_asset:.2e} | beta_mkt={d_bm:.2e} | beta_ndx={d_bn:.2e}")
    assert max(d_macro, d_asset, d_bm, d_bn) == 0.0
    print(f"[CAUSALITY] PASS — bit-exact zero lookahead across {len(feat_cols)} daily macro features & asset betas!")


def _fit_scale(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X_tr, axis=0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (
        np.clip(np.nan_to_num((X_tr - mu) / sd), -5.0, 5.0),
        np.clip(np.nan_to_num((X_te - mu) / sd), -5.0, 5.0),
    )


def _eval_mat(pred_mat: pd.DataFrame, rmat: pd.DataFrame, cost_rt: float, mode: str = "sign", scale_override: pd.Series | None = None, label: str = "") -> tuple[dict, pd.Series]:
    if mode == "sign":
        pos = np.sign(pred_mat).fillna(0.0)
    elif mode == "cont":
        pos = pred_mat.clip(-1.0, 1.0).fillna(0.0)
    else:
        raise ValueError(mode)
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    act = rmat.notna().sum(axis=1).clip(lower=1)
    pr = (pos * rmat.fillna(0.0) - turn * cost_rt).sum(axis=1) / act
    mt = compute_series_metrics(pr)
    vt_pr, vt_sc = _apply_vt(pr, 0.12, 20)
    vt_m = compute_series_metrics(vt_pr)
    out = {
        "ann_ret": round(mt["ann_ret"], 4),
        "cum_ret": round(mt["cum_ret"], 4),
        "sharpe": round(mt["sharpe"], 3),
        "max_dd": round(mt["max_dd"], 4),
        "vt20_sharpe": round(vt_m["sharpe"], 3),
        "vt20_mdd": round(vt_m["max_dd"], 4),
    }
    if scale_override is not None:
        sc_m = compute_series_metrics(pr * scale_override.reindex(pr.index).fillna(1.0))
        out["custom_sharpe"] = round(sc_m["sharpe"], 3)
        out["custom_mdd"] = round(sc_m["max_dd"], 4)
        out["custom_ret"] = round(sc_m["ann_ret"], 4)
    if label:
        extra = f" | Custom={out['custom_sharpe']:+.2f} ({out['custom_mdd']:.1%})" if scale_override is not None else ""
        print(
            f"  {label:30s} | Ret={mt['ann_ret']:+.2%} Cum={mt['cum_ret']:+.1%} "
            f"Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT20={vt_m['sharpe']:+.2f} ({vt_m['max_dd']:.1%}){extra}"
        )
    return out, pr


def _build_ohlc_wfv_desk(v3_assets, v3_cols, p_idx: int, cost_rt: float) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Fast clean 3-family OHLC baseline (v3_37f: Ridge + HGB_d3 + catboost; skips TabM for ~2 min runtime)."""
    print("Building clean OHLC v3_37f baseline (Ridge + HGB_d3 + catboost, 8-yr WFV)…", flush=True)
    t0 = time.time()
    rows = {"Ridge": [], "HGB_d3": [], "catboost": []}
    for yr in config.WFV_TEST_YEARS:
        tr_idx = build_split_indices(v3_assets, None, f"{yr - 1}-12-15", stride=1, require_targets=True)
        te_idx = build_split_indices(v3_assets, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
        X_tr_raw, y_tr_all, _, _, _ = collect_tabular_slice(v3_assets, tr_idx, scaler=None)
        sc = FeatureScaler(v3_cols).fit(X_tr_raw)
        X_tr = sc.transform(X_tr_raw)
        y_tr = y_tr_all[:, p_idx]
        X_te, _, _, d_te, a_te = collect_tabular_slice(v3_assets, te_idx, scaler=sc)
        tod_m = d_te.strftime("%H:%M") == config.REBALANCE_TOD
        X_te_s, d_s, a_s = X_te[tod_m], d_te[tod_m], a_te[tod_m]

        _, p_r = fit_predict_ridge(X_tr, y_tr, X_te_s, alpha=2e6)
        _, p_h = fit_predict_hgb(X_tr[::2], y_tr[::2], X_te_s, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
        _, p_c = fit_predict_optional("catboost", X_tr[::2], y_tr[::2], X_te_s, seed=42)
        for nm, pv in (("Ridge", p_r), ("HGB_d3", p_h), ("catboost", p_c)):
            rows[nm].append(pd.DataFrame({"date": d_s.values, "asset": a_s, "pred": pv}))
        print(f"  OHLC {yr} ({time.time() - t0:4.1f}s)", flush=True)

    preds_z = {}
    for nm, parts in rows.items():
        df_m = pd.concat(parts, ignore_index=True)
        raw = df_m.pivot_table(index="date", columns="asset", values="pred", aggfunc="last").sort_index()
        rstd = raw.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        preds_z[nm] = raw.div(rstd, axis=0)
    ew = sum(preds_z.values()) / float(len(preds_z))
    return preds_z, ew


def _run_macro_wfv(daily_df: pd.DataFrame, macro_cols: list[str], asset_rmat: pd.DataFrame, beta_mkt: pd.DataFrame, beta_ndx: pd.DataFrame, ohlc_ew: pd.DataFrame, test_years: list[int], cost_rt: float) -> dict:
    """Run strictly zero-peek expanding WFV for ALL Role A & Role B macro specialists."""
    vol_cols = macro_cols + ["log_rv5_prev", "log_rv20_prev", "log_rv60_prev"]
    oof_dir = {k: pd.Series(np.nan, index=daily_df.index) for k in ("macro_ridge_a300", "macro_ridge_a1000", "macro_tree_d2", "macro_residual")}
    oof_vol_pred = pd.Series(np.nan, index=daily_df.index)
    oof_tail_prob = pd.Series(np.nan, index=daily_df.index)
    oof_vix_z = daily_df["vix_z252"].copy()

    ohlc_mkt = ohlc_ew.mean(axis=1).reindex(daily_df.index)
    per_year_ic = {}

    for yr in test_years:
        tr_mask = (daily_df.index <= f"{yr - 1}-12-15") & daily_df["y_mkt_dir"].notna()
        # Purge 10 calendar days for 5-day realized-vol target
        tr_vol_mask = (daily_df.index <= f"{yr - 1}-12-08") & daily_df["y_fwd5_logrv"].notna()
        te_mask = (daily_df.index >= f"{yr}-01-01") & (daily_df.index <= f"{yr}-12-31")
        if tr_mask.sum() < 250 or te_mask.sum() == 0:
            continue

        # 1. Role A directional daily specialists
        X_tr, X_te = _fit_scale(daily_df.loc[tr_mask, macro_cols].to_numpy(), daily_df.loc[te_mask, macro_cols].to_numpy())
        y_tr = daily_df.loc[tr_mask, "y_mkt_dir"].to_numpy()
        y_te = daily_df.loc[te_mask, "y_mkt_dir"].to_numpy()

        for alpha, key in ((300.0, "macro_ridge_a300"), (1000.0, "macro_ridge_a1000")):
            m = Ridge(alpha=alpha).fit(X_tr, y_tr)
            oof_dir[key].loc[te_mask] = m.predict(X_te)

        # Daily-sampled ultra-regularized shallow tree (1 row = 1 day!)
        m_tr = HistGradientBoostingRegressor(
            max_depth=2, max_iter=80, learning_rate=0.03,
            min_samples_leaf=80, l2_regularization=50.0, max_bins=32, random_state=42,
        ).fit(X_tr, y_tr)
        oof_dir["macro_tree_d2"].loc[te_mask] = m_tr.predict(X_te)

        # Macro residual model: trained ONLY on prior years where OHLC OOF exists!
        res_mask = tr_mask & ohlc_mkt.notna()
        if res_mask.sum() >= 180:
            om_tr = ohlc_mkt.loc[res_mask].to_numpy()
            ym_tr = daily_df.loc[res_mask, "y_mkt_dir"].to_numpy()
            # Causal OLS scalar fit of OHLC market prediction -> y_mkt_dir (no peek)
            c_fit = float(np.dot(om_tr, ym_tr) / (np.dot(om_tr, om_tr) + 1e-6))
            c_fit = max(0.0, min(0.5, c_fit))
            y_res = ym_tr - c_fit * om_tr
            Xr_tr, Xr_te = _fit_scale(daily_df.loc[res_mask, macro_cols].to_numpy(), daily_df.loc[te_mask, macro_cols].to_numpy())
            m_res = Ridge(alpha=500.0).fit(Xr_tr, y_res)
            oof_dir["macro_residual"].loc[te_mask] = m_res.predict(Xr_te)

        # 2. Role B1: Forward 5-day log realized volatility (for FiLM vol-target gate!)
        Xv_tr, Xv_te = _fit_scale(daily_df.loc[tr_vol_mask, vol_cols].to_numpy(), daily_df.loc[te_mask, vol_cols].to_numpy())
        yv_tr = daily_df.loc[tr_vol_mask, "y_fwd5_logrv"].to_numpy()
        mv = Ridge(alpha=100.0).fit(Xv_tr, yv_tr)
        oof_vol_pred.loc[te_mask] = mv.predict(Xv_te)

        # 3. Role B2: Tail-down probability logistic (for risk-off damper!)
        yt_tr = daily_df.loc[tr_mask, "y_tail_down"].to_numpy().astype(int)
        if yt_tr.sum() >= 20 and (len(yt_tr) - yt_tr.sum()) >= 20:
            ml = LogisticRegression(C=0.05, max_iter=300).fit(Xv_tr if Xv_tr.shape[0] == X_tr.shape[0] else X_tr, yt_tr)
            X_tail_te = Xv_te if Xv_tr.shape[0] == X_tr.shape[0] else X_te
            oof_tail_prob.loc[te_mask] = ml.predict_proba(X_tail_te)[:, 1]

        per_year_ic[str(yr)] = {
            k: round(_safe_ic(oof_dir[k].loc[te_mask].to_numpy(), y_te), 4)
            for k in oof_dir
        }

    # Align strictly to OOF test window
    valid_days = ohlc_ew.index.intersection(asset_rmat.index)
    rmat = asset_rmat.loc[valid_days]
    y_mkt = daily_df.loc[valid_days, "y_mkt_dir"].to_numpy()

    # Expand causal daily z-score for each macro series (lagged std, no lookahead!)
    def _to_asset_mat(s: pd.Series, scale_by_beta: pd.DataFrame | None = None) -> pd.DataFrame:
        s_v = s.reindex(valid_days)
        rstd = s_v.rolling(120, min_periods=20).std().shift(1).clip(lower=1e-4).ffill().fillna(s_v.std() + 1e-4)
        sz = (s_v / rstd).clip(-3.0, 3.0).fillna(0.0)
        if scale_by_beta is not None:
            return scale_by_beta.reindex(index=valid_days, columns=rmat.columns).fillna(1.0).mul(sz, axis=0)
        return pd.DataFrame(np.repeat(sz.to_numpy()[:, None], len(rmat.columns), axis=1), index=valid_days, columns=rmat.columns)

    # Pure 0-param cross-sectional overnight Nasdaq beta tilt
    ndx_xs_mat = beta_ndx.reindex(index=valid_days, columns=rmat.columns).fillna(0.0).mul(
        daily_df["ndx_ret_1d"].reindex(valid_days).fillna(0.0) * 100.0, axis=0
    )

    print(f"\n{'=' * 98}")
    print(f"ROLE A: STANDALONE DAILY-SAMPLED MACRO SPECIALISTS (1 row = 1 day, {cost_rt*1e4:.1f} bps RT)")
    print(f"{'=' * 98}")
    bh_pr = rmat.mean(axis=1)
    bh_m = compute_series_metrics(bh_pr)
    print(f"  {'Buy&Hold (EW 19)':30s} | Ret={bh_m['ann_ret']:+.2%} Cum={bh_m['cum_ret']:+.1%} Sh={bh_m['sharpe']:+.2f} MDD={bh_m['max_dd']:.1%}")

    role_a_res = {}
    role_a_mats = {}
    for k, s in oof_dir.items():
        if s.reindex(valid_days).notna().sum() < 50:
            continue
        ic = _safe_ic(s.reindex(valid_days).to_numpy(), y_mkt)
        mat = _to_asset_mat(s)
        role_a_mats[k] = mat
        m_out, _ = _eval_mat(mat, rmat, cost_rt, label=f"{k} (IC={ic:+.3f})")
        m_out["mkt_ic"] = round(ic, 4)
        role_a_res[k] = m_out

    # Factor-Beta version of MacroRidge(a1000)
    fb_mat = _to_asset_mat(oof_dir["macro_ridge_a1000"], scale_by_beta=beta_mkt)
    role_a_mats["macro_factor_beta"] = fb_mat
    role_a_res["macro_factor_beta"], _ = _eval_mat(fb_mat, rmat, cost_rt, mode="cont", label="MacroFactorBeta (cont)")
    role_a_res["macro_ndx_xs_0p"], _ = _eval_mat(ndx_xs_mat, rmat, cost_rt, label="NdxBeta*ret1d (0-param XS)")

    # OHLC Baseline + Role A Additive Tilts
    print(f"\n{'=' * 98}")
    print("INTEGRATION: OHLC v3_37f EW (Ridge+HGB+CatBoost) + Macro Tilt / Residual")
    print(f"{'=' * 98}")
    ohlc_v = ohlc_ew.reindex(index=valid_days, columns=rmat.columns)
    base_res, base_pr = _eval_mat(ohlc_v, rmat, cost_rt, label="OHLC v3 EW (base)")

    blend_res = {"base": base_res}
    for key in ("macro_ridge_a1000", "macro_tree_d2", "macro_residual"):
        if key not in role_a_mats:
            continue
        mm = role_a_mats[key]
        for lam in (0.15, 0.25, 0.35):
            lbl = f"+ {lam:.2f}*{key.replace('macro_', '')}"
            blend_res[f"{key}_{lam}"] , _ = _eval_mat(ohlc_v + lam * mm, rmat, cost_rt, label=lbl)
    # 0-param Nasdaq XS tilt
    blend_res["ndx_xs_0.15"], _ = _eval_mat(ohlc_v + 0.15 * ndx_xs_mat, rmat, cost_rt, label="+ 0.15*NdxBeta*ret1d")

    # Check incremental OLS on EW market return: y_mkt ~ ohlc_mkt + macro
    print("\n--- Incremental OLS on Daily EW Market Return (11:15) ---")
    om = ohlc_v.mean(axis=1).to_numpy()
    om_z = (om - om.mean()) / (om.std() + _EPS)
    ols_res = {}
    for k, s in oof_dir.items():
        mv = s.reindex(valid_days).to_numpy()
        ok = np.isfinite(mv) & np.isfinite(y_mkt)
        if ok.sum() < 100 or np.std(mv[ok]) < 1e-8:
            continue
        mz = (mv[ok] - mv[ok].mean()) / (mv[ok].std() + _EPS)
        corr = float(np.corrcoef(om_z[ok], mz)[0, 1])
        X = np.column_stack([np.ones(ok.sum()), om_z[ok], mz])
        beta, _, _, _ = np.linalg.lstsq(X, y_mkt[ok], rcond=None)
        resid = y_mkt[ok] - X @ beta
        s2 = float(np.sum(resid ** 2)) / max(1, ok.sum() - 3)
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X.T @ X)), 1e-18, None))
        ts = beta / se
        print(f"  {k:22s} | corr={corr:+.3f} | ohlc: t={ts[1]:+5.2f} | macro: b={beta[2]:+.4f} (t={ts[2]:+5.2f})")
        ols_res[k] = {"corr": round(corr, 3), "ohlc_t": round(float(ts[1]), 2), "macro_t": round(float(ts[2]), 2), "macro_b": round(float(beta[2]), 4)}

    # Role B: Learned Macro Vol-Target & Tail-Loss Risk Gate on top of OHLC EW
    print(f"\n{'=' * 98}")
    print("ROLE B: LEARNED MACRO VOLATILITY / TAIL-RISK GATES (vs VT20 & vt20_vix_smooth)")
    print(f"{'=' * 98}")
    _, sc_vt20 = _apply_vt(base_pr, 0.12, 20)
    pred_rv5 = np.exp(oof_vol_pred.reindex(valid_days)).clip(0.05, 1.0)
    # Match scale to strategy vol (ratio of realized market vol to strategy target)
    strat_rv_ratio = (base_pr.rolling(60, min_periods=20).std().shift(1) * np.sqrt(252.0)) / (
        daily_df["rv20_prev"].reindex(valid_days).clip(lower=0.05)
    )
    strat_rv_ratio = strat_rv_ratio.clip(0.3, 1.5).fillna(0.85)
    sc_macro_vt = (0.12 / (pred_rv5 * strat_rv_ratio + _EPS)).clip(0.25, 1.50).fillna(1.0)

    # Vol prediction accuracy (corr of pred_log_rv5 vs realized y_fwd5_logrv!)
    ok_v = oof_vol_pred.reindex(valid_days).notna() & daily_df["y_fwd5_logrv"].reindex(valid_days).notna()
    corr_vol_macro = _safe_ic(oof_vol_pred.reindex(valid_days)[ok_v].to_numpy(), daily_df["y_fwd5_logrv"].reindex(valid_days)[ok_v].to_numpy())
    corr_vol_rv20 = _safe_ic(daily_df["log_rv20_prev"].reindex(valid_days)[ok_v].to_numpy(), daily_df["y_fwd5_logrv"].reindex(valid_days)[ok_v].to_numpy())
    print(f"  [Vol Forecast R/Corr on fwd 5d log-RV]: rv20_prev={corr_vol_rv20:+.3f} vs MacroVolRidge={corr_vol_macro:+.3f}")

    vz = oof_vix_z.reindex(valid_days).fillna(0.0)
    tp = oof_tail_prob.reindex(valid_days).fillna(0.15)
    sc_vix_sm = sc_vt20 * np.clip(1.0 - 0.15 * vz.clip(lower=0.0), 0.35, 1.0)
    sc_tail = sc_vt20 * np.clip(1.0 - 2.0 * (tp - 0.16).clip(lower=0.0), 0.35, 1.0)
    sc_blend_vt = 0.5 * sc_vt20 + 0.5 * sc_macro_vt
    sc_mvt_vix = sc_macro_vt * np.clip(1.0 - 0.10 * vz.clip(lower=0.0), 0.45, 1.0)

    role_b_res = {
        "vol_corr_rv20": round(corr_vol_rv20, 4),
        "vol_corr_macro": round(corr_vol_macro, 4),
    }
    for nm, sc in (
        ("VT20 (baseline)", sc_vt20),
        ("VT20 * vix_smooth", sc_vix_sm),
        ("MacroVolTarget (learned)", sc_macro_vt),
        ("0.5*VT20 + 0.5*MacroVT", sc_blend_vt),
        ("MacroVT * mild_vix_smooth", sc_mvt_vix),
        ("VT20 * MacroTailGate", sc_tail),
    ):
        mt = compute_series_metrics(base_pr * sc)
        role_b_res[nm] = {"ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4)}
        print(f"  {nm:30s} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%}")

    return {
        "role_a_standalone": role_a_res,
        "role_a_blends": blend_res,
        "role_a_per_year_ic": per_year_ic,
        "incremental_ols": ols_res,
        "role_b_gates": role_b_res,
    }


def _run_unseen_2026(macro_cols: list[str], cutoff_date: str = "2026-04-08") -> dict:
    """Zero-peek test on the 5 unique unseen Aug-Dec 2026 TradingView indices (fit <= 2026-04-08!)."""
    import glob
    from specialists.desk_eval import COST_RT_REAL, build_family_slots, load_all_desk_artifacts, score_panel_all_models

    print(f"\n{'=' * 98}")
    print("UNSEEN AUG-DEC 2026 TEST (5 unique TV indices, macro fit strictly <= 2026-04-08, 5.7 bps RT)")
    print(f"{'=' * 98}", flush=True)

    # Fit macro specialists strictly on historical 19-asset panel <= cutoff_date
    hist_assets, _ = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=False)
    h_df, h_mcols, _, _, _ = build_daily_market_panel(hist_assets)
    vol_cols = h_mcols + ["log_rv5_prev", "log_rv20_prev", "log_rv60_prev"]

    tr_m = (h_df.index <= cutoff_date) & h_df["y_mkt_dir"].notna()
    tr_v = (h_df.index <= "2026-03-31") & h_df["y_fwd5_logrv"].notna()

    # Load unseen TV panel & score all 7 real trained families
    tv_paths = sorted(glob.glob(os.path.join(_REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_*_30m.csv")))
    tv_assets, tv_cols = load_asset_panel(tv_paths, horizons=config.HORIZONS, include_targets=False)
    t_df, _, t_rmat, t_bm, t_bn = build_daily_market_panel(tv_assets)
    desk = load_all_desk_artifacts()
    preds, _, _ = score_panel_all_models(tv_assets, tv_cols, desk)

    eval_mask = (t_rmat.index >= "2026-08-01") & (t_rmat.index <= "2026-12-31")
    rmat = t_rmat.loc[eval_mask]

    # Build z-scaled Desk-7 & EW-6
    preds_z = {}
    for m, adict in preds.items():
        dm = pd.DataFrame(adict).sort_index()
        d11 = dm.loc[dm.index.strftime("%H:%M") == config.REBALANCE_TOD]
        rstd = d11.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        preds_z[m] = d11.div(rstd, axis=0).reindex(index=rmat.index, columns=rmat.columns)
    slots = build_family_slots(preds_z)
    ew6_keys = ["Ridge_v4", "TabM_v3", "catboost_v3", "MASTER_lite", "MomentumTCN", "TimeMixer_lite"]
    desk7_mat = sum(slots.values()) / float(len(slots))
    ew6_mat = sum(preds_z[k] for k in ew6_keys) / float(len(ew6_keys))

    # Fit & predict macro specialists
    X_tr, X_te = _fit_scale(h_df.loc[tr_m, h_mcols].to_numpy(), t_df.loc[rmat.index, h_mcols].to_numpy())
    y_tr = h_df.loc[tr_m, "y_mkt_dir"].to_numpy()
    y_te = t_df.loc[rmat.index, "y_mkt_dir"].to_numpy()
    p_mr = pd.Series(Ridge(alpha=1000.0).fit(X_tr, y_tr).predict(X_te), index=rmat.index)
    p_mt = pd.Series(
        HistGradientBoostingRegressor(max_depth=2, max_iter=80, learning_rate=0.03, min_samples_leaf=80, l2_regularization=50.0, max_bins=32, random_state=42)
        .fit(X_tr, y_tr).predict(X_te), index=rmat.index
    )

    # Historical pred std for leak-free macro z-scaling
    p_mr_tr = Ridge(alpha=1000.0).fit(X_tr, y_tr).predict(X_tr)
    mr_z = (p_mr / (np.std(p_mr_tr) + _EPS)).clip(-3.0, 3.0)
    mr_mat = pd.DataFrame(np.repeat(mr_z.to_numpy()[:, None], len(rmat.columns), axis=1), index=rmat.index, columns=rmat.columns)

    p_mt_tr = HistGradientBoostingRegressor(max_depth=2, max_iter=80, learning_rate=0.03, min_samples_leaf=80, l2_regularization=50.0, max_bins=32, random_state=42).fit(X_tr, y_tr).predict(X_tr)
    mt_z = (p_mt / (np.std(p_mt_tr) + _EPS)).clip(-3.0, 3.0)
    mt_mat = pd.DataFrame(np.repeat(mt_z.to_numpy()[:, None], len(rmat.columns), axis=1), index=rmat.index, columns=rmat.columns)

    # Vol model
    Xv_tr, Xv_te = _fit_scale(h_df.loc[tr_v, vol_cols].to_numpy(), t_df.loc[rmat.index, vol_cols].to_numpy())
    mv = Ridge(alpha=100.0).fit(Xv_tr, h_df.loc[tr_v, "y_fwd5_logrv"].to_numpy())
    pred_rv5 = pd.Series(np.exp(mv.predict(Xv_te)), index=rmat.index).clip(0.05, 1.0)
    vz = t_df.loc[rmat.index, "vix_z252"].fillna(0.0)

    out = {"macro_ridge_ic": round(_safe_ic(p_mr.to_numpy(), y_te), 4), "macro_tree_ic": round(_safe_ic(p_mt.to_numpy(), y_te), 4)}
    print(f"  Standalone MacroRidge IC={out['macro_ridge_ic']:+.4f} | MacroTree_d2 IC={out['macro_tree_ic']:+.4f}")
    out["standalone_macro_ridge"], _ = _eval_mat(mr_mat, rmat, COST_RT_REAL, label="MacroRidge (standalone)")
    out["standalone_macro_tree"], _ = _eval_mat(mt_mat, rmat, COST_RT_REAL, label="MacroTree_d2 (standalone)")

    for d_name, d_mat in (("Desk-7", desk7_mat), ("EW-6", ew6_mat)):
        print(f"--- {d_name} (n={len(rmat)}d, 5.7 bps RT) ---")
        _, b_pr = _eval_mat(d_mat, rmat, COST_RT_REAL, label=f"{d_name} base")
        out[f"{d_name}_base"], _ = _eval_mat(d_mat, rmat, COST_RT_REAL)
        out[f"{d_name}_plus_0.25_mridge"], _ = _eval_mat(d_mat + 0.25 * mr_mat, rmat, COST_RT_REAL, label=f"{d_name} + 0.25*MacroRidge")
        out[f"{d_name}_plus_0.25_mtree"], _ = _eval_mat(d_mat + 0.25 * mt_mat, rmat, COST_RT_REAL, label=f"{d_name} + 0.25*MacroTree")

        _, sc_vt20 = _apply_vt(b_pr, 0.12, 20)
        sc_mvt = (0.12 / (pred_rv5 * 0.80 + _EPS)).clip(0.25, 1.50).fillna(1.0)
        sc_vs = sc_vt20 * np.clip(1.0 - 0.15 * vz.clip(lower=0.0), 0.35, 1.0)
        for gn, sc in (("VT20", sc_vt20), ("VT20*vix_smooth", sc_vs), ("MacroVT", sc_mvt), ("0.5*VT20+0.5*MVT", 0.5 * sc_vt20 + 0.5 * sc_mvt)):
            mt = compute_series_metrics(b_pr * sc)
            out[f"{d_name}_{gn}"] = {"cum_ret": round(mt["cum_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4)}
            print(f"    [{gn:18s}] Cum={mt['cum_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%}")
    return out


def main() -> None:
    if "--check-causality" in sys.argv:
        verify_causality()
        return

    print("Loading 19-asset historical panel & building daily macro table (1 row = 1 day)…", flush=True)
    v3_assets, v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    daily_df, macro_cols, asset_rmat, beta_mkt, beta_ndx = build_daily_market_panel(v3_assets)
    print(f"Daily macro panel: {len(daily_df)} unique trading days | {len(macro_cols)} macro cols | {asset_rmat.shape[1]} assets")

    _, ohlc_ew = _build_ohlc_wfv_desk(v3_assets, v3_cols, p_idx, config.ROUND_TRIP_COST)
    wfv_res = _run_macro_wfv(daily_df, macro_cols, asset_rmat, beta_mkt, beta_ndx, ohlc_ew, config.WFV_TEST_YEARS, config.ROUND_TRIP_COST)
    unseen_res = _run_unseen_2026(macro_cols)

    out_path = os.path.join(config.RESULTS_DIR, "macro_specialist_wfv.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"n_daily_rows": len(daily_df), "macro_cols": macro_cols, "wfv_2019_2026": wfv_res, "unseen_aug_dec_2026": unseen_res}, f, indent=2)
    print(f"\nSaved macro specialist report -> {out_path}")


if __name__ == "__main__":
    main()
