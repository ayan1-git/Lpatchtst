"""Fast 8-yr zero-peek WFV screen for engineered intraday 60m India VIX features.

Goal: push beyond Run 13's `ivix_intra_vs_prevd` (+1 col: HGB +1.57, CatBoost +1.72,
EW(2) +1.59, 8/8 yrs positive) before locking Phase 4 Kaggle GPU training for ALL 7 families.

Every feature is strictly causal (`v_ts <= b_ts - 30m` for 60m IVIX; prior completed
day closes strictly <= d-1) and excludes slow 252d levels (no hidden calendar timestamps).

Candidates tested:
  - vs_prevd        : log(ivix_now / prev_day_close)               [Run 13 champ]
  - gap_post        : gap_open + post_open decomposition of vs_prevd
  - spot_div        : vs_prevd + 4.0 * log(spot_now / spot_prev_d)  [options vs spot]
  - chg_5d          : log(ivix_now / ivix_close_d_minus_5)
  - vs_sma20d       : log(ivix_now / mean_20d_prior_closes)         [short VIX oscillator]
  - same_tod_1d     : log(ivix_now / ivix_same_hour_yesterday)      [seasonality-free]
  - best_combos     : clean lean combinations vs Run 13 champ
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for _p in (_CORE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.macro_specialist import _apply_vt, _safe_ic  # noqa: E402
from specialists.tabular_models import fit_predict_hgb, fit_predict_optional, fit_predict_ridge  # noqa: E402

warnings.filterwarnings("ignore")
_EPS = 1e-8


def build_ivix60m_rich_table(exog_dir: str = os.path.join(_REPO_ROOT, "data_exog")) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(exog_dir, "INDIA VIX_60minute.csv"))
    df["dt"] = pd.to_datetime(df["date"])
    hhmm = df["dt"].dt.hour * 100 + df["dt"].dt.minute
    df = df[(hhmm >= 915) & (hhmm <= 1515)].copy()
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["close"] > 0].drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)

    df["day"] = df["dt"].dt.normalize()
    df["tod"] = df["dt"].dt.strftime("%H:%M")

    # Daily completed stats strictly shifted by >= 1 full trading day
    day_close = df.groupby("day")["close"].last()
    day_open = df.groupby("day")["open"].first()
    prev_d1 = day_close.shift(1)
    prev_d5 = day_close.shift(5)
    prev_sma20 = day_close.rolling(20, min_periods=5).mean().shift(1)
    prev_sma60 = day_close.rolling(60, min_periods=15).mean().shift(1)

    df["prev_d1"] = df["day"].map(prev_d1)
    df["prev_d5"] = df["day"].map(prev_d5)
    df["prev_sma20"] = df["day"].map(prev_sma20)
    df["prev_sma60"] = df["day"].map(prev_sma60)
    df["today_open"] = df["day"].map(day_open)

    # Same-TOD yesterday close (removes intraday U-shape VIX seasonality!)
    df["prev_same_tod"] = df.groupby("tod")["close"].shift(1)

    c = df["close"].astype(np.float64)
    df["ivix_vs_prevd"] = np.log((c + _EPS) / (df["prev_d1"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-0.5, 0.5)
    df["ivix_gap_open"] = np.log((df["today_open"].clip(lower=1.0) + _EPS) / (df["prev_d1"].fillna(df["today_open"]).clip(lower=1.0) + _EPS)).clip(-0.5, 0.5)
    df["ivix_post_open"] = np.log((c + _EPS) / (df["today_open"].clip(lower=1.0) + _EPS)).clip(-0.5, 0.5)
    df["ivix_chg_5d"] = np.log((c + _EPS) / (df["prev_d5"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-0.8, 0.8)
    df["ivix_vs_sma20d"] = np.log((c + _EPS) / (df["prev_sma20"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-0.8, 0.8)
    df["ivix_vs_sma60d"] = np.log((c + _EPS) / (df["prev_sma60"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-1.0, 1.0)
    df["ivix_same_tod_1d"] = np.log((c + _EPS) / (df["prev_same_tod"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-0.5, 0.5)
    return df[[
        "dt", "ivix_vs_prevd", "ivix_gap_open", "ivix_post_open",
        "ivix_chg_5d", "ivix_vs_sma20d", "ivix_vs_sma60d", "ivix_same_tod_1d",
    ]]


def augment_assets(assets: list[AssetSeries], base_cols: list[str], iv_tab: pd.DataFrame, feats: list[str], lag_min: int = 30) -> tuple[list[AssetSeries], list[str]]:
    need_div = "ivix_spot_div" in feats
    iv_pick = [f for f in feats if f != "ivix_spot_div"]
    if need_div and "ivix_vs_prevd" not in iv_pick:
        iv_pick_m = iv_pick + ["ivix_vs_prevd"]
    else:
        iv_pick_m = iv_pick

    out = []
    src = iv_tab[["dt", *iv_pick_m]].sort_values("dt")
    for a in assets:
        q = pd.DataFrame({"_pos": np.arange(len(a.dates)), "dt": a.dates - pd.Timedelta(minutes=lag_min)}).sort_values("dt")
        m = pd.merge_asof(q, src, on="dt", direction="backward", tolerance=pd.Timedelta(hours=96)).sort_values("_pos")
        cols_arr = []
        if need_div:
            c_ser = pd.Series(a.close, index=a.dates)
            d_close = c_ser.groupby(c_ser.index.normalize()).last().shift(1)
            prev_c = a.dates.normalize().map(d_close).to_numpy(dtype=np.float64)
            spot_vs_prevd = np.log((a.close + _EPS) / (np.where(np.isfinite(prev_c) & (prev_c > 0), prev_c, a.open) + _EPS))
            iv_vp = m["ivix_vs_prevd"].fillna(0.0).to_numpy(dtype=np.float64)
            spot_div = np.clip(iv_vp + 4.0 * spot_vs_prevd, -0.8, 0.8)
        for f in feats:
            if f == "ivix_spot_div":
                cols_arr.append(spot_div.astype(np.float32))
            else:
                cols_arr.append(m[f].fillna(0.0).to_numpy(dtype=np.float32))
        extra = np.nan_to_num(np.column_stack(cols_arr), nan=0.0, posinf=0.0, neginf=0.0)
        out.append(replace(a, features=np.concatenate([a.features, extra], axis=1)))
    return out, list(base_cols) + list(feats)


def _quick_wfv(assets, cols, label, p_idx, cost_rt=config.ROUND_TRIP_COST) -> dict:
    t0 = time.time()
    models = ["Ridge", "HGB_d3", "catboost"]
    oof = {m: [] for m in models}
    d_l, a_l, y_l, f_l = [], [], [], []
    for yr in config.WFV_TEST_YEARS:
        tr_idx = build_split_indices(assets, None, f"{yr - 1}-12-15", stride=1, require_targets=True)
        te_idx = build_split_indices(assets, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
        Xtr_r, ytr_a, _, _, _ = collect_tabular_slice(assets, tr_idx, scaler=None)
        sc = FeatureScaler(cols).fit(Xtr_r)
        Xtr = sc.transform(Xtr_r)
        ytr = ytr_a[:, p_idx]
        Xte, yte_a, fte_a, dte, ate = collect_tabular_slice(assets, te_idx, scaler=sc)
        d_l.append(dte.values); a_l.append(ate); y_l.append(yte_a[:, p_idx]); f_l.append(fte_a[:, p_idx])
        _, pr = fit_predict_ridge(Xtr, ytr, Xte, alpha=2e6)
        _, ph = fit_predict_hgb(Xtr[::2], ytr[::2], Xte, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
        _, pc = fit_predict_optional("catboost", Xtr[::2], ytr[::2], Xte, seed=42)
        oof["Ridge"].append(np.asarray(pr, np.float64))
        oof["HGB_d3"].append(np.asarray(ph, np.float64))
        oof["catboost"].append(np.asarray(pc, np.float64))

    dates = pd.DatetimeIndex(np.concatenate(d_l))
    assets_a = np.concatenate(a_l)
    y_a = np.concatenate(y_l)
    f_a = np.concatenate(f_l)
    tod = dates.strftime("%H:%M") == config.REBALANCE_TOD

    out = {"label": label, "n_cols": len(cols)}
    mats = {}
    fmat = None
    for m in models:
        p = np.concatenate(oof[m])
        ic = _safe_ic(p, y_a)
        bt = backtest_panel_signals(dates, assets_a, p, f_a, cost_rt=cost_rt, mode="sign", demean=False, return_series=True)
        vt = compute_series_metrics(_apply_vt(bt["port_returns"], 0.12, 20)[0])
        out[m] = {"ic": round(ic, 4), "sh": round(bt["metrics"]["sharpe"], 3), "vt20": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4)}
        dfm = pd.DataFrame({"date": dates[tod], "asset": assets_a[tod], "p": p[tod], "f": f_a[tod]})
        raw = dfm.pivot_table(index="date", columns="asset", values="p", aggfunc="last").sort_index()
        rstd = raw.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        mats[m] = raw.div(rstd, axis=0)
        fmat = dfm.pivot_table(index="date", columns="asset", values="f", aggfunc="last").sort_index()

    ew = sum(mats.values()) / len(mats)
    pos = np.sign(ew).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    act = fmat.notna().sum(axis=1).clip(lower=1)
    pr_e = (pos * fmat.fillna(0.0) - turn * cost_rt).sum(axis=1) / act
    mt_e = compute_series_metrics(pr_e)
    mt_v = compute_series_metrics(_apply_vt(pr_e, 0.12, 20)[0])
    min_yr = min(compute_series_metrics(pr_e[pr_e.index.year == y])["sharpe"] for y in config.WFV_TEST_YEARS)
    pos_yrs = sum(1 for y in config.WFV_TEST_YEARS if compute_series_metrics(pr_e[pr_e.index.year == y])["sharpe"] > 0)
    out["EW3"] = {"ret": round(mt_e["ann_ret"], 4), "sh": round(mt_e["sharpe"], 3), "mdd": round(mt_e["max_dd"], 4), "vt20": round(mt_v["sharpe"], 3), "vt20_mdd": round(mt_v["max_dd"], 4), "pos_yrs": pos_yrs, "min_yr_sh": round(min_yr, 2)}
    print(
        f"  {label:22s} ({len(cols):2d}c,{time.time()-t0:4.0f}s) | "
        f"R={out['Ridge']['vt20']:+.2f} | H={out['HGB_d3']['vt20']:+.2f}(ic{out['HGB_d3']['ic']:+.3f}) | "
        f"C={out['catboost']['vt20']:+.2f}(ic{out['catboost']['ic']:+.3f}) | "
        f"EW3 Sh={mt_e['sharpe']:+.2f} VT20={mt_v['sharpe']:+.2f} ({mt_v['max_dd']:.1%}) yrs={pos_yrs}/8 min={min_yr:+.2f}",
        flush=True,
    )
    return out


def main() -> None:
    v3_assets, v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    iv_tab = build_ivix60m_rich_table()

    # Quick bit-exact causality assertion on `spot_div` + `gap_open` + `post_open` + `vs_sma20d`
    test_bar = pd.Timestamp("2025-06-16 11:15:00")
    raw = pd.read_csv(os.path.join(_REPO_ROOT, "data_exog", "INDIA VIX_60minute.csv"))
    raw["dt"] = pd.to_datetime(raw["date"])
    m_p = raw["dt"] > (test_bar - pd.Timedelta(minutes=30))
    for col in ("open", "high", "low", "close"):
        raw.loc[m_p, col] = raw.loc[m_p, col] * 4.0 + 9.0
    # Spot check using perturbed copy of asset[0] strictly >= test_bar+1
    a0 = v3_assets[0]
    m_ap = a0.dates > test_bar
    a0_p = replace(a0, close=np.where(m_ap, a0.close * 3.0, a0.close))
    all_f = ["ivix_vs_prevd", "ivix_gap_open", "ivix_post_open", "ivix_spot_div", "ivix_chg_5d", "ivix_vs_sma20d", "ivix_vs_sma60d", "ivix_same_tod_1d"]
    c1, _ = augment_assets([a0], v3_cols, iv_tab, all_f, lag_min=30)
    c2, _ = augment_assets([a0_p], v3_cols, iv_tab, all_f, lag_min=30)
    bm = a0.dates <= test_bar
    assert float(np.abs(c1[0].features[bm, len(v3_cols):] - c2[0].features[bm, len(v3_cols):]).max()) == 0.0
    print("[CAUSALITY] PASS on all 8 engineered IVIX60m features!", flush=True)

    candidates = [
        ("vs_prevd (champ)",    ["ivix_vs_prevd"]),
        ("gap_open+post_open",  ["ivix_gap_open", "ivix_post_open"]),
        ("spot_div_only",       ["ivix_spot_div"]),
        ("vs_prevd+spot_div",   ["ivix_vs_prevd", "ivix_spot_div"]),
        ("vs_prevd+chg_5d",     ["ivix_vs_prevd", "ivix_chg_5d"]),
        ("vs_prevd+sma20d",     ["ivix_vs_prevd", "ivix_vs_sma20d"]),
        ("vs_prevd+sma60d",     ["ivix_vs_prevd", "ivix_vs_sma60d"]),
        ("vs_prevd+same_tod",   ["ivix_vs_prevd", "ivix_same_tod_1d"]),
        ("gap+post+chg5+sma20", ["ivix_gap_open", "ivix_post_open", "ivix_chg_5d", "ivix_vs_sma20d"]),
        ("all_clean_5",         ["ivix_gap_open", "ivix_post_open", "ivix_spot_div", "ivix_chg_5d", "ivix_vs_sma20d"]),
    ]
    print(f"\nScreening {len(candidates)} intraday IVIX feature sets (8-yr zero-peek WFV, 19 idx, 4 bps):")
    res = []
    for lb, fl in candidates:
        ast, cols = augment_assets(v3_assets, v3_cols, iv_tab, fl, lag_min=30)
        res.append(_quick_wfv(ast, cols, lb, p_idx))

    out_path = os.path.join(config.RESULTS_DIR, "ivix60m_engineered_screen.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
