"""Strict 8-year zero-peek WFV A/B ablation for Tier 1 FRED exogenous features.

Tests across 2019-2026 (19 NSE indices, purged expanding folds, 4 bps RT, VT20):
  1. Feature sets:
       - v3_37f            (baseline OHLC + calendar)
       - v3_fast_44f       (+ ndx/spx overnight, US VIX z/chg, asset VRP)
       - v4_54f            (current Specialist Desk XS + CPD)
       - v4_fast_61f       (v4 + fast US equity/VIX/VRP)
       - v4_all_69f        (v4 + fast + rates/credit/oil/FX/DXY w/ honest FRED lags)
       - v4_all_int_72f    (v4 + all + asset beta*ndx, vix*ret13, baa*ret13)
  2. Orthogonal families: Ridge, HGB_d3, TabM_lite, catboost
  3. Checks BOTH:
       - Standard 11:15 rebalance IC/Sharpe/VT20
       - Early 09:15 IC (tests if overnight US/VIX info is already priced in by 11:15!)
       - Incremental OLS t-stat vs non-exogenous baseline
       - Causal EW blend (base vs +exog) & VIX/credit regime damper on top of VT20

Usage:
  python3 core/specialists/eval_exogenous_ablation.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import backtest_panel_signals, compute_series_metrics  # noqa: E402
from data_loader import FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.exogenous_features import augment_panel_with_exog, load_exog_daily_tables  # noqa: E402
from specialists.extra_features import augment_panel_with_extra_features  # noqa: E402
from specialists.tabular_models import (  # noqa: E402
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


def _apply_vt(port_r: pd.Series, target_ann_vol: float = 0.12, win: int = 20) -> pd.Series:
    rv = port_r.rolling(win, min_periods=10).std().shift(1) * np.sqrt(252.0)
    sc = (target_ann_vol / (rv + 1e-8)).clip(lower=0.25, upper=1.50).fillna(1.0)
    return port_r * sc


def _causal_ew_blend(pred_map: dict[str, np.ndarray], dates: pd.DatetimeIndex, assets: np.ndarray, y: np.ndarray, fwd: np.ndarray, cost_rt: float) -> tuple[dict, pd.Series]:
    tod_mask = dates.strftime("%H:%M") == config.REBALANCE_TOD
    sub = pd.DataFrame({"date": dates[tod_mask], "asset": assets[tod_mask], "y": y[tod_mask], "fwd": fwd[tod_mask]})
    mnames = list(pred_map.keys())
    for m in mnames:
        sub[m] = pred_map[m][tod_mask]
    days = sorted(sub["date"].unique())
    pmats = {}
    for m in mnames:
        raw = sub.pivot_table(index="date", columns="asset", values=m, aggfunc="last").reindex(days)
        rstd = raw.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        pmats[m] = raw.div(rstd, axis=0)
    ymat = sub.pivot_table(index="date", columns="asset", values="y", aggfunc="last").reindex(days)
    fmat = sub.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").reindex(days)
    blend = sum(pmats[m] for m in mnames) / float(len(mnames))
    pos = np.sign(blend).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    active = fmat.notna().sum(axis=1).clip(lower=1)
    pr = (pos * fmat.fillna(0.0) - turn * cost_rt).sum(axis=1) / active
    mt = compute_series_metrics(pr)
    vt = compute_series_metrics(_apply_vt(pr, 0.12, 20))
    ic_1115 = _safe_ic(blend.to_numpy().ravel(), ymat.to_numpy().ravel())
    return {
        "ic_1115": round(ic_1115, 4),
        "ann_ret": round(mt["ann_ret"], 4),
        "sharpe": round(mt["sharpe"], 3),
        "max_dd": round(mt["max_dd"], 4),
        "vt20_sharpe": round(vt["sharpe"], 3),
        "vt20_mdd": round(vt["max_dd"], 4),
    }, pr


def _run_suite(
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
    print(f"SUITE: {label} ({len(feat_cols)} cols) | models={model_names}")
    print(f"{'=' * 96}", flush=True)
    t_s = time.time()
    oof = {m: [] for m in model_names}
    d_list, a_list, y_list, f_list, yr_list = [], [], [], [], []
    per_year = {}

    for yr in config.WFV_TEST_YEARS:
        t0 = time.time()
        tr_idx = build_split_indices(assets, None, f"{yr - 1}-12-15", stride=1, require_targets=True)
        te_idx = build_split_indices(assets, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
        if len(tr_idx) < 5000 or len(te_idx) < 500:
            continue
        X_tr_raw, y_tr_all, _, _, _ = collect_tabular_slice(assets, tr_idx, scaler=None)
        scaler = FeatureScaler(feat_cols).fit(X_tr_raw)
        X_tr = scaler.transform(X_tr_raw)
        y_tr = y_tr_all[:, p_idx]

        X_te, y_te_all, fwd_te_all, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
        y_te = y_te_all[:, p_idx]
        fwd_te = fwd_te_all[:, p_idx]

        d_list.append(d_te.values)
        a_list.append(a_te)
        y_list.append(y_te)
        f_list.append(fwd_te)
        yr_list.append(np.full(len(y_te), yr, dtype=np.int32))

        yr_out = {}
        parts = []
        for m in model_names:
            if m == "Ridge":
                _, p_te = fit_predict_ridge(X_tr, y_tr, X_te, alpha=2e6)
            elif m == "HGB_d3":
                _, p_te = fit_predict_hgb(X_tr[::hgb_stride], y_tr[::hgb_stride], X_te, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
            elif m == "TabM_lite":
                _, p_te = fit_predict_tabm(X_tr[::tabm_stride], y_tr[::tabm_stride], X_te, hidden=64, k=8, epochs=8, batch_size=2048, seed=42)
            elif m == "catboost":
                _, p_te = fit_predict_optional("catboost", X_tr[::hgb_stride], y_tr[::hgb_stride], X_te, seed=42)
            else:
                raise ValueError(m)
            p_te = np.asarray(p_te, dtype=np.float64)
            oof[m].append(p_te)
            ic = _safe_ic(p_te, y_te)
            sh = backtest_panel_signals(d_te, a_te, p_te, fwd_te, cost_rt=cost_rt, mode="sign", demean=False)["metrics"]["sharpe"]
            yr_out[m] = {"ic": round(ic, 4), "sh": round(sh, 2)}
            parts.append(f"{m[:5]}={ic:+.3f}({sh:+.2f})")
        per_year[str(yr)] = yr_out
        print(f"  {yr} ({time.time() - t0:4.1f}s) | " + " | ".join(parts), flush=True)

    dates = pd.DatetimeIndex(np.concatenate(d_list))
    assets_arr = np.concatenate(a_list)
    y_arr = np.concatenate(y_list)
    fwd_arr = np.concatenate(f_list)
    m_0915 = dates.strftime("%H:%M") == "09:15"
    m_1115 = dates.strftime("%H:%M") == config.REBALANCE_TOD

    pred_map = {m: np.concatenate(oof[m]) for m in model_names}
    summary = {}
    print(f"--- Summary {label} ({time.time() - t_s:.1f}s) ---")
    for m in model_names:
        p = pred_map[m]
        ic_all = _safe_ic(p, y_arr)
        ic_0915 = _safe_ic(p[m_0915], y_arr[m_0915])
        ic_1115 = _safe_ic(p[m_1115], y_arr[m_1115])
        bt = backtest_panel_signals(dates, assets_arr, p, fwd_arr, cost_rt=cost_rt, mode="sign", demean=False, return_series=True)
        mt = bt["metrics"]
        vt = compute_series_metrics(_apply_vt(bt["port_returns"], 0.12, 20))
        summary[m] = {
            "ic": round(ic_all, 4),
            "ic_0915": round(ic_0915, 4),
            "ic_1115": round(ic_1115, 4),
            "ann_ret": round(mt["ann_ret"], 4),
            "sharpe": round(mt["sharpe"], 3),
            "max_dd": round(mt["max_dd"], 4),
            "vt20_sharpe": round(vt["sharpe"], 3),
            "vt20_mdd": round(vt["max_dd"], 4),
        }
        print(
            f"  {m:10s} | IC={ic_all:+.4f} (09:15={ic_0915:+.4f} 11:15={ic_1115:+.4f}) | "
            f"Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | "
            f"VT20={vt['sharpe']:+.2f} ({vt['max_dd']:.1%})"
        )

    ew, ew_pr = _causal_ew_blend(pred_map, dates, assets_arr, y_arr, fwd_arr, cost_rt)
    print(
        f"  {'EW_BLEND':10s} | IC1115={ew['ic_1115']:+.4f} | Ret={ew['ann_ret']:+.2%} "
        f"Sh={ew['sharpe']:+.2f} MDD={ew['max_dd']:.1%} | VT20={ew['vt20_sharpe']:+.2f} ({ew['vt20_mdd']:.1%})"
    )
    return {
        "label": label,
        "n_features": len(feat_cols),
        "per_year": per_year,
        "summary": summary,
        "ew_blend": ew,
        "_preds": pred_map,
        "_dates": dates,
        "_assets": assets_arr,
        "_y": y_arr,
        "_fwd": fwd_arr,
        "_ew_pr": ew_pr,
    }


def _ols_pair(p_base: np.ndarray, p_exog: np.ndarray, y: np.ndarray, name: str) -> dict:
    zb = (p_base - p_base.mean()) / (p_base.std() + 1e-8)
    ze = (p_exog - p_exog.mean()) / (p_exog.std() + 1e-8)
    corr = float(np.corrcoef(zb, ze)[0, 1])
    X = np.column_stack([np.ones(len(y)), zb, ze])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(np.sum(resid ** 2)) / max(1, len(y) - X.shape[1])
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    t = beta / se
    print(f"  {name:26s} | corr={corr:+.3f} | base: b={beta[1]:+.5f} (t={t[1]:+6.2f}) | exog: b={beta[2]:+.5f} (t={t[2]:+6.2f})")
    return {"corr": round(corr, 4), "base_t": round(float(t[1]), 2), "exog_t": round(float(t[2]), 2), "exog_b": round(float(beta[2]), 5)}


def _test_vix_overlay(ew_pr: pd.Series, exog_dir: str) -> dict:
    """Test whether lagged US VIX / BAA10Y credit stress works as an exposure overlay on top of VT20."""
    tables = load_exog_daily_tables(exog_dir)
    days = ew_pr.index.normalize()
    q = pd.DataFrame({"_orig": ew_pr.index, "date": days - pd.Timedelta(days=2)}).sort_values("date")

    def _get(key: str, col: str) -> pd.Series:
        src = tables[key][["date", col]].sort_values("date")
        m = pd.merge_asof(q, src, on="date", direction="backward", tolerance=pd.Timedelta(days=10))
        return m.set_index("_orig")[col].reindex(ew_pr.index).fillna(0.0)

    vix_z = _get("vix", "z252")
    baa_z = _get("baa10y", "z252")
    vt = _apply_vt(ew_pr, 0.12, 20)

    print("\n--- Regime Overlay Check on v4_54f EW (strictly lagged >=2d) ---")
    out = {}
    candidates = {
        "vt20_only": vt,
        "vt20_vix_gt1.5_half": vt * np.where(vix_z > 1.5, 0.5, 1.0),
        "vt20_vix_gt1.0_half": vt * np.where(vix_z > 1.0, 0.5, 1.0),
        "vt20_vix_smooth": vt * np.clip(1.0 - 0.15 * vix_z.clip(lower=0.0), 0.35, 1.0),
        "vt20_baa_gt1.5_half": vt * np.where(baa_z > 1.5, 0.5, 1.0),
        "vt20_vix_gt1.5_flat": vt * np.where(vix_z > 1.5, 0.0, 1.0),
    }
    for k, s in candidates.items():
        m = compute_series_metrics(s)
        out[k] = {"ann_ret": round(m["ann_ret"], 4), "sharpe": round(m["sharpe"], 3), "max_dd": round(m["max_dd"], 4)}
        print(f"  {k:22s} | Ret={m['ann_ret']:+.2%} | Sh={m['sharpe']:+.2f} | MDD={m['max_dd']:.1%}")
    return out


def main() -> None:
    print("Loading 19-asset panel (v3: 37 cols)…", flush=True)
    v3_assets, v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)

    print("Building v4 (54 cols) & exogenous variants…", flush=True)
    v4_assets, v4_cols, _ = augment_panel_with_extra_features(v3_assets, v3_cols)
    v3_fast, v3_fast_cols = augment_panel_with_exog(v3_assets, v3_cols, include_fast=True, include_macro=False, include_interact=False)
    v4_fast, v4_fast_cols = augment_panel_with_exog(v4_assets, v4_cols, include_fast=True, include_macro=False, include_interact=False)
    v4_all, v4_all_cols = augment_panel_with_exog(v4_assets, v4_cols, include_fast=True, include_macro=True, include_interact=False)
    v4_int, v4_int_cols = augment_panel_with_exog(v4_assets, v4_cols, include_fast=True, include_macro=True, include_interact=True)

    opt = has_optional_gbdt()
    models = ["Ridge", "HGB_d3", "TabM_lite"] + (["catboost"] if "catboost" in opt else [])

    suites = [
        ("v3_37f", v3_assets, v3_cols),
        ("v3_fast_44f", v3_fast, v3_fast_cols),
        ("v4_54f", v4_assets, v4_cols),
        ("v4_fast_61f", v4_fast, v4_fast_cols),
        ("v4_all_69f", v4_all, v4_all_cols),
        ("v4_all_int_72f", v4_int, v4_int_cols),
    ]

    results = {}
    for label, ast, cols in suites:
        results[label] = _run_suite(ast, cols, label, models, p_idx)

    # Incremental OLS t-stats (exog vs non-exog baseline!)
    print(f"\n{'=' * 96}")
    print("INCREMENTAL OLS: Does Exogenous Data Add Orthogonal Signal vs Non-Exog Baseline?")
    print(f"{'=' * 96}")
    ols_out = {}
    y_ref = results["v4_54f"]["_y"]
    for m in models:
        ols_out[f"v3_vs_v3fast_{m}"] = _ols_pair(results["v3_37f"]["_preds"][m], results["v3_fast_44f"]["_preds"][m], y_ref, f"v3->v3+fast ({m})")
        ols_out[f"v4_vs_v4fast_{m}"] = _ols_pair(results["v4_54f"]["_preds"][m], results["v4_fast_61f"]["_preds"][m], y_ref, f"v4->v4+fast ({m})")
        ols_out[f"v4_vs_v4all_{m}"] = _ols_pair(results["v4_54f"]["_preds"][m], results["v4_all_69f"]["_preds"][m], y_ref, f"v4->v4+all ({m})")
        ols_out[f"v4_vs_v4int_{m}"] = _ols_pair(results["v4_54f"]["_preds"][m], results["v4_all_int_72f"]["_preds"][m], y_ref, f"v4->v4+int ({m})")

    # Check 09:15 incremental OLS too (where overnight US moves hit the open!)
    m0915 = results["v4_54f"]["_dates"].strftime("%H:%M") == "09:15"
    print("\n--- Incremental OLS at 09:15 OPEN BAR ONLY ---")
    for m in models:
        ols_out[f"0915_v4_vs_v4fast_{m}"] = _ols_pair(results["v4_54f"]["_preds"][m][m0915], results["v4_fast_61f"]["_preds"][m][m0915], y_ref[m0915], f"09:15 v4->fast ({m})")
        ols_out[f"0915_v4_vs_v4int_{m}"] = _ols_pair(results["v4_54f"]["_preds"][m][m0915], results["v4_all_int_72f"]["_preds"][m][m0915], y_ref[m0915], f"09:15 v4->int ({m})")

    # Check blending non-exog v4_54f + exog variants (true specialist diversity test!)
    print("\n--- Blend Check: Combining Non-Exog v4_54f + Exog Variants (causal EW, 11:15) ---")
    dates = results["v4_54f"]["_dates"]
    a_ref = results["v4_54f"]["_assets"]
    f_ref = results["v4_54f"]["_fwd"]
    blend_out = {}
    for pair_name, ex_key in (
        ("EW(v4 + v4_fast)", "v4_fast_61f"),
        ("EW(v4 + v4_all)", "v4_all_69f"),
        ("EW(v4 + v4_int)", "v4_all_int_72f"),
        ("EW(v3 + v3_fast)", "v3_fast_44f"),
    ):
        b_key = "v3_37f" if pair_name.startswith("EW(v3") else "v4_54f"
        combo = {
            **{f"b_{m}": results[b_key]["_preds"][m] for m in models},
            **{f"e_{m}": results[ex_key]["_preds"][m] for m in models},
        }
        bm, _ = _causal_ew_blend(combo, dates, a_ref, y_ref, f_ref, config.ROUND_TRIP_COST)
        blend_out[pair_name] = bm
        print(
            f"  {pair_name:22s} | IC1115={bm['ic_1115']:+.4f} | Ret={bm['ann_ret']:+.2%} "
            f"Sh={bm['sharpe']:+.2f} MDD={bm['max_dd']:.1%} | VT20={bm['vt20_sharpe']:+.2f} ({bm['vt20_mdd']:.1%})"
        )

    overlay = _test_vix_overlay(results["v4_54f"]["_ew_pr"], os.path.join(_REPO_ROOT, "data_exog"))

    out_path = os.path.join(config.RESULTS_DIR, "exogenous_ablation_wfv.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    payload = {
        "suites": {
            k: {fld: v[fld] for fld in ("label", "n_features", "per_year", "summary", "ew_blend")}
            for k, v in results.items()
        },
        "incremental_ols": ols_out,
        "diversity_blends": blend_out,
        "vix_overlay_on_v4_ew": overlay,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved exogenous ablation report -> {out_path}")


if __name__ == "__main__":
    main()
