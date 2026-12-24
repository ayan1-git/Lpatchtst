"""Comprehensive zero-peek benchmark of ALL 4 India-native exogenous datasets:

  A. Zero-fit Risk/Sizing Overlays vs VT20 & Run 11's US-VIX smooth damper:
       - India VIX daily z252 smooth damper
       - India VIX 60m intraday spike damper (completed 10:15 bar @ 11:15!)
       - India VIX + US VIX combo damper
       - FPI 5d outflow stress damper
       - FII futures positioning crowding damper (2023-2026 + unseen 2026)

  B. Daily-Sampled (1 row = 1 day) India-Native Directional Models:
       - 2019-2026 (full): IVIX_daily+60m, FPI (T+2 NSDL final AND T+1 provisional), IVIX+FPI
       - 2023-2026 (fut pos era): FUT_POS (FII/Client/Pro/DII), IVIX+FPI+FUT_POS
       - Tested standalone, incremental OLS vs clean OHLC v3_37f EW, and +0.20 tilt!

  C. Bar-by-Bar Intraday 60m India VIX inside 30m OHLC Specialists (2019-2026):
       - v3_37f vs v3 + 3 fast intraday 60m IVIX deltas/range (NO slow level!)
       - Tests Ridge, HGB_d3, catboost (strictly matches Run 10/11 folds!)

  D. Forward 5-day Realized Volatility Forecasting (Does India VIX beat rv20_prev?):
       - rv20_prev vs India VIX implied vol vs Ridge(IVIX + rv5/20/60)
       - Direct Volatility-Targeting benchmark vs VT20!

  E. Unseen Aug-Dec 2026 Validation (5 unique TV indices, fit <= 2026-04-08, 5.7 bps RT):
       - Tests daily India VIX overlay, FPI/FUT_POS daily signals & overlays on Desk-7 & EW-6!
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for _p in (_CORE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.desk_eval import COST_RT_REAL, build_family_slots, load_all_desk_artifacts, score_panel_all_models  # noqa: E402
from specialists.exogenous_features import _asof_align, load_exog_daily_tables  # noqa: E402
from specialists.india_native_features import (  # noqa: E402
    DEFAULT_EXOG_DIR,
    FPI_DAILY_COLS,
    FUT_POS_COLS,
    IVIX_60M_INTRADAY_COLS,
    IVIX_DAILY_COLS,
    align_daily_by_cutoff,
    align_ivix_60m_to_bars,
    augment_panel_with_ivix_60m,
    load_fpi_daily_table,
    load_fut_pos_table,
    load_ivix_60m_table,
    load_ivix_daily_table,
)
from specialists.macro_specialist import _apply_vt, _build_ohlc_wfv_desk, _eval_mat, _fit_scale, _safe_ic, build_daily_market_panel  # noqa: E402
from specialists.tabular_models import fit_predict_hgb, fit_predict_optional, fit_predict_ridge  # noqa: E402

warnings.filterwarnings("ignore")
_EPS = 1e-8


def _assemble_india_daily(rebal_index: pd.DatetimeIndex, base_daily_df: pd.DataFrame, exog_dir: str = DEFAULT_EXOG_DIR) -> pd.DataFrame:
    """Align all India-native + US VIX features strictly causally onto `rebal_index` (11:15)."""
    tdays = rebal_index.normalize()
    ivd = load_ivix_daily_table(exog_dir)
    iv60 = load_ivix_60m_table(exog_dir)
    fpi = load_fpi_daily_table(exog_dir)
    fut = load_fut_pos_table(exog_dir)
    us_t = load_exog_daily_tables(exog_dir)

    out = base_daily_df[["rv5_prev", "rv20_prev", "rv60_prev", "log_rv5_prev", "log_rv20_prev", "log_rv60_prev", "y_mkt_raw", "y_mkt_dir", "y_fwd5_logrv", "vix_z252"]].copy()

    # Daily India VIX (strictly date <= trade_day - 1)
    ivd_al = align_daily_by_cutoff(tdays, ivd, "date", ["close", *IVIX_DAILY_COLS], min_lag_days=1, max_age_days=10)
    out["ivix_close"] = ivd_al["close"].to_numpy()
    for c in IVIX_DAILY_COLS:
        out[c] = ivd_al[c].fillna(0.0).to_numpy()

    rv20 = out["rv20_prev"].to_numpy(dtype=np.float64)
    out["ivix_vrp"] = np.nan_to_num(
        np.clip(np.log(np.clip(out["ivix_close"].ffill().to_numpy(dtype=np.float64) / 100.0, 0.03, 2.0)) - np.log(np.clip(rv20, 0.03, 2.0)), -2.5, 2.5),
        nan=0.0,
    )

    # US VIX daily close for India-vs-US VIX spread (strictly FRED lag >= 2d)
    usv = _asof_align(tdays, us_t["vix"], ["close", "z252"], 2, 10)
    us_lc = np.log(np.clip(usv["close"].ffill().to_numpy(dtype=np.float64), 5.0, 120.0))
    in_lc = np.log(np.clip(out["ivix_close"].ffill().to_numpy(dtype=np.float64), 5.0, 120.0))
    spread = pd.Series(in_lc - us_lc, index=rebal_index)
    out["ivix_minus_usvix_z"] = ((spread - spread.rolling(252, min_periods=60).mean()) / (spread.rolling(252, min_periods=60).std() + _EPS)).clip(-5.0, 5.0).fillna(0.0)

    # Intraday 60m India VIX completed by 11:15 (uses 10:15 bar; NaN after 2026-05-19 -> 0.0)
    iv60_al = align_ivix_60m_to_bars(rebal_index, iv60)
    out["ivix_60m_close"] = iv60_al["close"].to_numpy()
    for c in IVIX_60M_INTRADAY_COLS:
        out[c] = iv60_al[c].fillna(0.0).to_numpy()

    # FPI T+2 conservative NSDL reporting_date <= trade_day - 1
    fpi_t2 = align_daily_by_cutoff(tdays, fpi, "nsdl_reporting_date", FPI_DAILY_COLS, min_lag_days=1, max_age_days=14)
    for c in FPI_DAILY_COLS:
        out[f"{c}_t2"] = fpi_t2[c].fillna(0.0).to_numpy()

    # FPI T+1 provisional-equivalent timing (trading_date <= trade_day - 1)
    fpi_t1 = align_daily_by_cutoff(tdays, fpi, "trading_date", FPI_DAILY_COLS, min_lag_days=1, max_age_days=14)
    for c in FPI_DAILY_COLS:
        out[f"{c}_t1"] = fpi_t1[c].fillna(0.0).to_numpy()

    # NSE participant-wise index futures positioning (2022-01-03+, published evening -> lag >= 1d)
    fut_al = align_daily_by_cutoff(tdays, fut, "date", FUT_POS_COLS, min_lag_days=1, max_age_days=10)
    out["has_fut_pos"] = fut_al["fii_ls_pct"].notna().to_numpy()
    for c in FUT_POS_COLS:
        out[c] = fut_al[c].fillna(0.0).to_numpy()

    return out


def _eval_daily_models(df: pd.DataFrame, feat_sets: dict[str, list[str]], test_years: list[int], ohlc_ew: pd.DataFrame, rmat: pd.DataFrame, cost_rt: float, title: str) -> dict:
    print(f"\n{'=' * 98}")
    print(title)
    print(f"{'=' * 98}")
    valid_days = ohlc_ew.index.intersection(rmat.index).intersection(df.index)
    if test_years:
        ymask = valid_days.year.isin(test_years)
        valid_days = valid_days[ymask]
    rmat_v = rmat.loc[valid_days]
    ohlc_v = ohlc_ew.reindex(index=valid_days, columns=rmat_v.columns)
    ohlc_m = ohlc_v.mean(axis=1).to_numpy()
    om_z = (ohlc_m - ohlc_m.mean()) / (ohlc_m.std() + _EPS)
    y_mkt = df.loc[valid_days, "y_mkt_dir"].to_numpy()

    base_res, base_pr = _eval_mat(ohlc_v, rmat_v, cost_rt, label="OHLC v3 EW (base)")
    out = {"base": base_res, "models": {}}

    for fname, cols in feat_sets.items():
        p_ridge = pd.Series(np.nan, index=df.index)
        p_tree = pd.Series(np.nan, index=df.index)
        min_tr = 180 if "fut" in fname else 250
        extra_mask = df["has_fut_pos"] if "fut" in fname else pd.Series(True, index=df.index)
        for yr in test_years:
            tr_m = (df.index <= f"{yr - 1}-12-15") & df["y_mkt_dir"].notna() & extra_mask
            te_m = (df.index >= f"{yr}-01-01") & (df.index <= f"{yr}-12-31")
            if tr_m.sum() < min_tr or te_m.sum() == 0:
                continue
            X_tr, X_te = _fit_scale(df.loc[tr_m, cols].to_numpy(), df.loc[te_m, cols].to_numpy())
            y_tr = df.loc[tr_m, "y_mkt_dir"].to_numpy()
            p_ridge.loc[te_m] = Ridge(alpha=300.0).fit(X_tr, y_tr).predict(X_te)
            p_tree.loc[te_m] = HistGradientBoostingRegressor(
                max_depth=2, max_iter=80, learning_rate=0.03,
                min_samples_leaf=max(30, min(80, int(tr_m.sum() * 0.10))),
                l2_regularization=50.0, max_bins=32, random_state=42,
            ).fit(X_tr, y_tr).predict(X_te)

        for mk, ser in (("Ridge", p_ridge), ("Tree_d2", p_tree)):
            sv = ser.reindex(valid_days)
            ok = sv.notna() & np.isfinite(y_mkt)
            if ok.sum() < 50:
                continue
            ic = _safe_ic(sv[ok].to_numpy(), y_mkt[ok])
            rstd = sv.rolling(120, min_periods=20).std().shift(1).clip(lower=1e-4).ffill().fillna(sv.std() + 1e-4)
            sz = (sv / rstd).clip(-3.0, 3.0).fillna(0.0)
            smat = pd.DataFrame(np.repeat(sz.to_numpy()[:, None], len(rmat_v.columns), axis=1), index=valid_days, columns=rmat_v.columns)
            st_m, _ = _eval_mat(smat, rmat_v, cost_rt, label=f"{fname} {mk} (IC={ic:+.3f})")
            t_m, _ = _eval_mat(ohlc_v + 0.20 * smat, rmat_v, cost_rt, label=f"  + 0.20*{fname} {mk}")

            # Incremental OLS vs OHLC EW
            mv = sv[ok].to_numpy()
            mz = (mv - mv.mean()) / (mv.std() + _EPS)
            corr = float(np.corrcoef(om_z[ok.to_numpy()], mz)[0, 1])
            X = np.column_stack([np.ones(ok.sum()), om_z[ok.to_numpy()], mz])
            b, _, _, _ = np.linalg.lstsq(X, y_mkt[ok.to_numpy()], rcond=None)
            res = y_mkt[ok.to_numpy()] - X @ b
            s2 = float(np.sum(res ** 2)) / max(1, ok.sum() - 3)
            se = np.sqrt(np.clip(np.diag(s2 * np.linalg.pinv(X.T @ X)), 1e-18, None))
            tstat = float(b[2] / se[2])
            print(f"      OLS vs OHLC: corr={corr:+.3f} | macro b={b[2]:+.4f} (t={tstat:+.2f})")
            out["models"][f"{fname}_{mk}"] = {
                "mkt_ic": round(ic, 4), "standalone": st_m, "blend_0.20": t_m,
                "corr_ohlc": round(corr, 3), "ols_t": round(tstat, 2),
            }
    return out


def _eval_overlays_and_vol(df: pd.DataFrame, ohlc_ew: pd.DataFrame, rmat: pd.DataFrame, test_years: list[int], cost_rt: float) -> dict:
    print(f"\n{'=' * 98}")
    print("EXP A & D: INDIA VIX / FPI / FUT_POS RISK OVERLAYS & IMPLIED-VOL FORECASTING (2019-2026)")
    print(f"{'=' * 98}")
    valid_days = ohlc_ew.index.intersection(rmat.index).intersection(df.index)
    valid_days = valid_days[valid_days.year.isin(test_years)]
    _, base_pr = _eval_mat(ohlc_ew.reindex(index=valid_days, columns=rmat.columns), rmat.loc[valid_days], cost_rt)
    _, sc_vt20 = _apply_vt(base_pr, 0.12, 20)

    # Exp D: Does India VIX beat rv20_prev for predicting forward 5-day realized volatility?
    vol_cols = ["log_rv5_prev", "log_rv20_prev", "log_rv60_prev", "ivix_log_lvl", "ivix_z252", "ivix_chg_1d", "ivix_intra_vs_prevd", "ivix_intra_range"]
    pred_v_rvonly = pd.Series(np.nan, index=df.index)
    pred_v_ivix = pd.Series(np.nan, index=df.index)
    for yr in test_years:
        tr_m = (df.index <= f"{yr - 1}-12-08") & df["y_fwd5_logrv"].notna()
        te_m = (df.index >= f"{yr}-01-01") & (df.index <= f"{yr}-12-31")
        if tr_m.sum() < 200 or te_m.sum() == 0:
            continue
        yv = df.loc[tr_m, "y_fwd5_logrv"].to_numpy()
        Xr_tr, Xr_te = _fit_scale(df.loc[tr_m, ["log_rv5_prev", "log_rv20_prev", "log_rv60_prev"]].to_numpy(), df.loc[te_m, ["log_rv5_prev", "log_rv20_prev", "log_rv60_prev"]].to_numpy())
        pred_v_rvonly.loc[te_m] = Ridge(alpha=50.0).fit(Xr_tr, yv).predict(Xr_te)
        Xi_tr, Xi_te = _fit_scale(df.loc[tr_m, vol_cols].to_numpy(), df.loc[te_m, vol_cols].to_numpy())
        pred_v_ivix.loc[te_m] = Ridge(alpha=50.0).fit(Xi_tr, yv).predict(Xi_te)

    ok_v = pred_v_ivix.reindex(valid_days).notna() & df["y_fwd5_logrv"].reindex(valid_days).notna()
    yt = df["y_fwd5_logrv"].reindex(valid_days)[ok_v].to_numpy()
    c_rv20 = _safe_ic(df["log_rv20_prev"].reindex(valid_days)[ok_v].to_numpy(), yt)
    c_ivix_raw = _safe_ic(df["ivix_log_lvl"].reindex(valid_days)[ok_v].to_numpy(), yt)
    c_har_rv = _safe_ic(pred_v_rvonly.reindex(valid_days)[ok_v].to_numpy(), yt)
    c_har_iv = _safe_ic(pred_v_ivix.reindex(valid_days)[ok_v].to_numpy(), yt)
    print(f"  [Fwd 5d log-RV Corr]: rv20={c_rv20:+.3f} | ivix_raw={c_ivix_raw:+.3f} | Ridge(RV)={c_har_rv:+.3f} | Ridge(RV+IVIX)={c_har_iv:+.3f}")

    # Convert vol forecasts to VT scale matching strategy vol causally
    strat_ratio = ((base_pr.rolling(60, min_periods=20).std().shift(1) * np.sqrt(252.0)) / df["rv20_prev"].reindex(valid_days).clip(lower=0.05)).clip(0.3, 1.5).fillna(0.85)
    sc_ivix_raw_vt = (0.12 / ((df["ivix_close"].reindex(valid_days).ffill().clip(lower=5.0) / 100.0) * strat_ratio + _EPS)).clip(0.25, 1.50).fillna(1.0)
    sc_har_iv_vt = (0.12 / (np.exp(pred_v_ivix.reindex(valid_days)).clip(0.05, 1.0) * strat_ratio + _EPS)).clip(0.25, 1.50).fillna(1.0)

    ivz = df["ivix_z252"].reindex(valid_days).fillna(0.0)
    usvz = df["vix_z252"].reindex(valid_days).fillna(0.0)
    iv_spk = df["ivix_intra_vs_prevd"].reindex(valid_days).fillna(0.0)
    fpiz5 = df["fpi_exch_5d_z_t2"].reindex(valid_days).fillna(0.0)

    overlays = {
        "VT20 (baseline)": sc_vt20,
        "VT20 * us_vix_smooth": sc_vt20 * np.clip(1.0 - 0.15 * usvz.clip(lower=0.0), 0.35, 1.0),
        "VT20 * india_vix_smooth": sc_vt20 * np.clip(1.0 - 0.15 * ivz.clip(lower=0.0), 0.35, 1.0),
        "VT20 * ivix_60m_spike": sc_vt20 * np.clip(1.0 - 1.5 * iv_spk.clip(lower=0.0), 0.40, 1.0),
        "VT20 * avg(us,in)_vix_sm": sc_vt20 * np.clip(1.0 - 0.15 * (0.5 * (usvz + ivz)).clip(lower=0.0), 0.35, 1.0),
        "VT20 * fpi_outflow_sm": sc_vt20 * np.clip(1.0 - 0.12 * (-fpiz5).clip(lower=0.0), 0.45, 1.0),
        "IVIX_raw_VT (implied vol)": sc_ivix_raw_vt,
        "Ridge(RV+IVIX)_VT": sc_har_iv_vt,
        "0.5*VT20 + 0.5*IVIX_VT": 0.5 * sc_vt20 + 0.5 * sc_ivix_raw_vt,
    }
    ov_res = {
        "vol_corrs": {"rv20": round(c_rv20, 4), "ivix_raw": round(c_ivix_raw, 4), "ridge_rv": round(c_har_rv, 4), "ridge_rv_ivix": round(c_har_iv, 4)},
        "strategies": {},
    }
    for nm, sc in overlays.items():
        mt = compute_series_metrics(base_pr * sc)
        ov_res["strategies"][nm] = {"ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4)}
        print(f"  {nm:28s} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%}")
    return ov_res


def _eval_intraday_ivix_in_30m_models(v3_assets, v3_cols, iv60: pd.DataFrame, p_idx: int, cost_rt: float) -> dict:
    """Exp C: Does TRUE hourly 60m India VIX (deltas/range only, NO slow level!) help 30m OHLC models?"""
    print(f"\n{'=' * 98}")
    print("EXP C: BAR-BY-BAR 60M INDIA VIX (DELTAS/RANGE ONLY, NO LEVEL) IN 30M OHLC MODELS (2019-2026)")
    print(f"{'=' * 98}", flush=True)
    aug_assets, aug_cols = augment_panel_with_ivix_60m(v3_assets, v3_cols, iv60, include_level=False)
    models = ["Ridge", "HGB_d3", "catboost"]
    out = {}
    preds_all = {}
    y_ref = None
    for label, ast, cols in (("v3_37f", v3_assets, v3_cols), ("v3_ivix60m_40f", aug_assets, aug_cols)):
        t0 = time.time()
        oof = {m: [] for m in models}
        d_l, a_l, y_l, f_l = [], [], [], []
        for yr in config.WFV_TEST_YEARS:
            tr_idx = build_split_indices(ast, None, f"{yr - 1}-12-15", stride=1, require_targets=True)
            te_idx = build_split_indices(ast, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
            X_tr_r, y_tr_a, _, _, _ = collect_tabular_slice(ast, tr_idx, scaler=None)
            sc = FeatureScaler(cols).fit(X_tr_r)
            X_tr = sc.transform(X_tr_r)
            y_tr = y_tr_a[:, p_idx]
            X_te, y_te_a, fwd_te_a, d_te, a_te = collect_tabular_slice(ast, te_idx, scaler=sc)
            d_l.append(d_te.values); a_l.append(a_te); y_l.append(y_te_a[:, p_idx]); f_l.append(fwd_te_a[:, p_idx])
            _, p_r = fit_predict_ridge(X_tr, y_tr, X_te, alpha=2e6)
            _, p_h = fit_predict_hgb(X_tr[::2], y_tr[::2], X_te, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
            _, p_c = fit_predict_optional("catboost", X_tr[::2], y_tr[::2], X_te, seed=42)
            for m, p in (("Ridge", p_r), ("HGB_d3", p_h), ("catboost", p_c)):
                oof[m].append(np.asarray(p, dtype=np.float64))
        dates = pd.DatetimeIndex(np.concatenate(d_l))
        assets_a = np.concatenate(a_l)
        y_a = np.concatenate(y_l)
        f_a = np.concatenate(f_l)
        y_ref = y_a
        preds_all[label] = {m: np.concatenate(oof[m]) for m in models}
        print(f"--- {label} ({len(cols)} cols, {time.time() - t0:.1f}s) ---")
        res_s = {}
        mats = {}
        for m in models:
            p = preds_all[label][m]
            ic = _safe_ic(p, y_a)
            bt = backtest_panel_signals(dates, assets_a, p, f_a, cost_rt=cost_rt, mode="sign", demean=False, return_series=True)
            mt = bt["metrics"]
            vt = compute_series_metrics(_apply_vt(bt["port_returns"], 0.12, 20)[0])
            res_s[m] = {"ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "vt20_sh": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4)}
            print(f"  {m:10s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT20={vt['sharpe']:+.2f} ({vt['max_dd']:.1%})")
            tod = dates.strftime("%H:%M") == config.REBALANCE_TOD
            dfm = pd.DataFrame({"date": dates[tod], "asset": assets_a[tod], "p": p[tod], "f": f_a[tod]})
            raw = dfm.pivot_table(index="date", columns="asset", values="p", aggfunc="last").sort_index()
            rstd = raw.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
            mats[m] = raw.div(rstd, axis=0)
            fmat = dfm.pivot_table(index="date", columns="asset", values="f", aggfunc="last").sort_index()
        ew = sum(mats.values()) / len(mats)
        ew_m, _ = _eval_mat(ew, fmat, cost_rt, label=f"  {label} EW(3)")
        res_s["EW3"] = ew_m
        out[label] = res_s

    print("--- Incremental OLS: v3_ivix60m_40f vs v3_37f ---")
    ols = {}
    for m in models:
        pb = preds_all["v3_37f"][m]; pe = preds_all["v3_ivix60m_40f"][m]
        zb = (pb - pb.mean()) / (pb.std() + _EPS); ze = (pe - pe.mean()) / (pe.std() + _EPS)
        corr = float(np.corrcoef(zb, ze)[0, 1])
        X = np.column_stack([np.ones(len(y_ref)), zb, ze])
        b, _, _, _ = np.linalg.lstsq(X, y_ref, rcond=None)
        res = y_ref - X @ b
        se = np.sqrt(np.clip(np.diag(float(np.sum(res ** 2)) / max(1, len(y_ref) - 3) * np.linalg.pinv(X.T @ X)), 1e-18, None))
        ts = b / se
        print(f"  {m:10s} | corr={corr:+.3f} | base t={ts[1]:+6.2f} | ivix60m b={b[2]:+.5f} (t={ts[2]:+6.2f})")
        ols[m] = {"corr": round(corr, 4), "base_t": round(float(ts[1]), 2), "ivix_t": round(float(ts[2]), 2)}
    out["incremental_ols"] = ols
    return out


def _eval_unseen_2026(h_df: pd.DataFrame, cutoff: str = "2026-04-08") -> dict:
    """Exp E: True unseen Aug-Dec 2026 (5 unique TV indices, 5.7 bps RT, fit <= 2026-04-08)."""
    print(f"\n{'=' * 98}")
    print("EXP E: UNSEEN AUG-DEC 2026 (5 unique TV indices, fit <= 2026-04-08, 5.7 bps RT)")
    print(f"{'=' * 98}", flush=True)
    tv_paths = sorted(glob.glob(os.path.join(_REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_*_30m.csv")))
    tv_assets, tv_cols = load_asset_panel(tv_paths, horizons=config.HORIZONS, include_targets=False)
    t_base, _, t_rmat, _, _ = build_daily_market_panel(tv_assets)
    t_df = _assemble_india_daily(t_base.index, t_base)
    desk = load_all_desk_artifacts()
    preds, _, _ = score_panel_all_models(tv_assets, tv_cols, desk)

    rmat = t_rmat.loc[(t_rmat.index >= "2026-08-01") & (t_rmat.index <= "2026-12-31")]
    preds_z = {}
    for m, adict in preds.items():
        dm = pd.DataFrame(adict).sort_index()
        d11 = dm.loc[dm.index.strftime("%H:%M") == config.REBALANCE_TOD]
        rstd = d11.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        preds_z[m] = d11.div(rstd, axis=0).reindex(index=rmat.index, columns=rmat.columns)
    slots = build_family_slots(preds_z)
    ew6_keys = ["Ridge_v4", "TabM_v3", "catboost_v3", "MASTER_lite", "MomentumTCN", "TimeMixer_lite"]
    books = {
        "Desk-7": sum(slots.values()) / float(len(slots)),
        "EW-6": sum(preds_z[k] for k in ew6_keys) / float(len(ew6_keys)),
    }

    # Test daily overlays & zero-param/fitted India-native signals
    ivz = t_df.loc[rmat.index, "ivix_z252"].fillna(0.0)
    usvz = t_df.loc[rmat.index, "vix_z252"].fillna(0.0)
    fpiz5 = t_df.loc[rmat.index, "fpi_exch_5d_z_t2"].fillna(0.0)
    fii_z = t_df.loc[rmat.index, "fii_ls_z120"].fillna(0.0)
    iv_lvl = t_df.loc[rmat.index, "ivix_close"].ffill().clip(lower=5.0) / 100.0

    # Fit FUT_POS & FPI Ridge models strictly <= cutoff
    fut_cols_f = FUT_POS_COLS
    fpi_cols_t2 = [f"{c}_t2" for c in FPI_DAILY_COLS]
    tr_fpi = (h_df.index <= cutoff) & h_df["y_mkt_dir"].notna()
    tr_fut = (h_df.index <= cutoff) & h_df["y_mkt_dir"].notna() & h_df["has_fut_pos"]
    y_te = t_df.loc[rmat.index, "y_mkt_dir"].to_numpy()

    def _fit_pred(tr_mask, cols):
        Xtr, Xte = _fit_scale(h_df.loc[tr_mask, cols].to_numpy(), t_df.loc[rmat.index, cols].to_numpy())
        m = Ridge(alpha=300.0).fit(Xtr, h_df.loc[tr_mask, "y_mkt_dir"].to_numpy())
        pr = pd.Series(m.predict(Xte), index=rmat.index)
        sd = float(np.std(m.predict(Xtr))) + _EPS
        return pr, (pr / sd).clip(-3.0, 3.0)

    p_fpi, z_fpi = _fit_pred(tr_fpi, fpi_cols_t2)
    p_fut, z_fut = _fit_pred(tr_fut, fut_cols_f)
    p_ivd, z_ivd = _fit_pred(tr_fpi, IVIX_DAILY_COLS)
    print(f"  Standalone IC (Aug-Dec 2026): IVIX_d={_safe_ic(p_ivd.to_numpy(), y_te):+.4f} | FPI_t2={_safe_ic(p_fpi.to_numpy(), y_te):+.4f} | FUT_POS={_safe_ic(p_fut.to_numpy(), y_te):+.4f}")

    out = {
        "standalone_ics": {
            "ivix_daily": round(_safe_ic(p_ivd.to_numpy(), y_te), 4),
            "fpi_t2": round(_safe_ic(p_fpi.to_numpy(), y_te), 4),
            "fut_pos": round(_safe_ic(p_fut.to_numpy(), y_te), 4),
        },
        "books": {},
    }
    # Standalone sign stats
    for nm, z in (("IVIX_daily", z_ivd), ("FPI_t2", z_fpi), ("FUT_POS", z_fut)):
        zm = pd.DataFrame(np.repeat(z.to_numpy()[:, None], len(rmat.columns), axis=1), index=rmat.index, columns=rmat.columns)
        out[f"standalone_{nm}"], _ = _eval_mat(zm, rmat, COST_RT_REAL, label=f"{nm} (standalone)")

    for bn, dmat in books.items():
        print(f"--- {bn} (n={len(rmat)}d, 5.7 bps RT) ---")
        _, b_pr = _eval_mat(dmat, rmat, COST_RT_REAL, label=f"{bn} base")
        _, sc_vt20 = _apply_vt(b_pr, 0.12, 20)
        b_res = {}
        for nm, sc in (
            ("VT20", sc_vt20),
            ("VT20 * us_vix_smooth", sc_vt20 * np.clip(1.0 - 0.15 * usvz.clip(lower=0.0), 0.35, 1.0)),
            ("VT20 * india_vix_smooth", sc_vt20 * np.clip(1.0 - 0.15 * ivz.clip(lower=0.0), 0.35, 1.0)),
            ("VT20 * avg(us,in)_vix_sm", sc_vt20 * np.clip(1.0 - 0.15 * (0.5 * (usvz + ivz)).clip(lower=0.0), 0.35, 1.0)),
            ("VT20 * fpi_outflow_sm", sc_vt20 * np.clip(1.0 - 0.12 * (-fpiz5).clip(lower=0.0), 0.45, 1.0)),
            ("VT20 * fii_crowd_sm", sc_vt20 * np.clip(1.0 - 0.12 * (-fii_z).clip(lower=0.0), 0.45, 1.0)),
            ("IVIX_raw_VT (0.80x)", (0.12 / (iv_lvl * 0.80 + _EPS)).clip(0.25, 1.50)),
        ):
            mt = compute_series_metrics(b_pr * sc)
            b_res[nm] = {"cum_ret": round(mt["cum_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4)}
            print(f"    [{nm:25s}] Cum={mt['cum_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%}")
        for sn, sz in (("ivix_d", z_ivd), ("fpi_t2", z_fpi), ("fut_pos", z_fut)):
            zm = pd.DataFrame(np.repeat(sz.to_numpy()[:, None], len(rmat.columns), axis=1), index=rmat.index, columns=rmat.columns)
            b_res[f"+0.20*{sn}"], _ = _eval_mat(dmat + 0.20 * zm, rmat, COST_RT_REAL, label=f"  {bn} + 0.20*{sn}")
        out["books"][bn] = b_res
    return out


def main() -> None:
    print("Loading 19-asset panel + 4 India-native datasets…", flush=True)
    v3_assets, v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    iv60 = load_ivix_60m_table()
    base_daily, _, asset_rmat, _, _ = build_daily_market_panel(v3_assets)
    h_df = _assemble_india_daily(base_daily.index, base_daily)
    print(f"Daily table: {len(h_df)} days | fut_pos days={int(h_df['has_fut_pos'].sum())} | iv60 rows={len(iv60)}")

    # Build clean OHLC v3_37f EW baseline (Ridge + HGB_d3 + catboost)
    _, ohlc_ew = _build_ohlc_wfv_desk(v3_assets, v3_cols, p_idx, config.ROUND_TRIP_COST)

    # Exp A & D: Overlays + India VIX implied-vol forecasting
    ov_res = _eval_overlays_and_vol(h_df, ohlc_ew, asset_rmat, config.WFV_TEST_YEARS, config.ROUND_TRIP_COST)

    # Exp B1: Full 2019-2026 daily directional models
    ivix_all = [*IVIX_DAILY_COLS, "ivix_vrp", "ivix_minus_usvix_z", *IVIX_60M_INTRADAY_COLS]
    fpi_t2 = [f"{c}_t2" for c in FPI_DAILY_COLS]
    fpi_t1 = [f"{c}_t1" for c in FPI_DAILY_COLS]
    b1 = _eval_daily_models(
        h_df,
        {"ivix": ivix_all, "fpi_t2": fpi_t2, "fpi_t1": fpi_t1, "ivix_fpi_t2": ivix_all + fpi_t2},
        config.WFV_TEST_YEARS, ohlc_ew, asset_rmat, config.ROUND_TRIP_COST,
        "EXP B1: DAILY INDIA-NATIVE DIRECTIONAL MODELS (2019-2026, 4.0 bps RT)",
    )

    # Exp B2: 2023-2026 Participant Futures Positioning era
    b2 = _eval_daily_models(
        h_df,
        {"fut_pos": FUT_POS_COLS, "fut_ivix_fpi": FUT_POS_COLS + ivix_all + fpi_t2},
        [2023, 2024, 2025, 2026], ohlc_ew, asset_rmat, config.ROUND_TRIP_COST,
        "EXP B2: PARTICIPANT INDEX FUTURES POSITIONING ERA (2023-2026, 4.0 bps RT)",
    )

    # Exp C: Intraday 60m India VIX deltas/range inside 30m OHLC models
    c_res = _eval_intraday_ivix_in_30m_models(v3_assets, v3_cols, iv60, p_idx, config.ROUND_TRIP_COST)

    # Exp E: Unseen Aug-Dec 2026
    e_res = _eval_unseen_2026(h_df)

    out_path = os.path.join(config.RESULTS_DIR, "india_native_exog_wfv.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"exp_a_d_overlays_vol": ov_res, "exp_b1_2019_2026": b1, "exp_b2_fut_pos_2023_2026": b2, "exp_c_intraday_60m": c_res, "exp_e_unseen_2026": e_res}, f, indent=2)
    print(f"\nSaved India-native exogenous report -> {out_path}")


if __name__ == "__main__":
    main()
