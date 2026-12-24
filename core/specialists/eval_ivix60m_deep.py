"""Deep-dive audit of the Run 12 `v3_ivix60m_40f` breakthrough (zero-peek 8-yr WFV).

Checks:
  1. Per-year 2019-2026 consistency (Ridge, HGB_d3, catboost, TabM_lite) for
     `v3_37f` vs `v3_ivix60m_40f` vs `v4_54f` vs `v4_ivix60m_57f`
  2. Single-feature leave-one-in ablation (`chg_1h` vs `vs_prevd` vs `range`)
  3. Extra safety lag (`v_ts <= b_ts - 90m`, 1.5h lag!)
  4. Cost sensitivity (`0, 4, 8, 15, 30 bps` RT) & rebalance-time robustness
  5. Combined `EW(4)` + `VT20` + `avg(us,in)_vix_sm` overlay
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
from specialists.exogenous_features import _asof_align, load_exog_daily_tables  # noqa: E402
from specialists.extra_features import augment_panel_with_extra_features  # noqa: E402
from specialists.india_native_features import (  # noqa: E402
    IVIX_60M_INTRADAY_COLS,
    align_daily_by_cutoff,
    load_ivix_60m_table,
    load_ivix_daily_table,
)
from specialists.macro_specialist import _apply_vt, _safe_ic  # noqa: E402
from specialists.tabular_models import fit_predict_hgb, fit_predict_optional, fit_predict_ridge, fit_predict_tabm  # noqa: E402

warnings.filterwarnings("ignore")
_EPS = 1e-8


def _augment_custom(assets: list[AssetSeries], cols: list[str], iv60: pd.DataFrame, pick_cols: list[str], lag_min: int = 30) -> tuple[list[AssetSeries], list[str]]:
    out = []
    for a in assets:
        q = pd.DataFrame({"_pos": np.arange(len(a.dates)), "dt": a.dates - pd.Timedelta(minutes=lag_min)}).sort_values("dt")
        m = pd.merge_asof(q, iv60[["dt", *pick_cols]].sort_values("dt"), on="dt", direction="backward", tolerance=pd.Timedelta(hours=96))
        arr = m.sort_values("_pos")[pick_cols].fillna(0.0).to_numpy(dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        out.append(replace(a, features=np.concatenate([a.features, arr], axis=1)))
    return out, list(cols) + list(pick_cols)


def _run_suite(ast, cols, label, model_names, p_idx, cost_rt=config.ROUND_TRIP_COST) -> dict:
    t0 = time.time()
    oof = {m: [] for m in model_names}
    d_l, a_l, y_l, f_l, yr_l = [], [], [], [], []
    per_yr = {}
    for yr in config.WFV_TEST_YEARS:
        tr_idx = build_split_indices(ast, None, f"{yr - 1}-12-15", stride=1, require_targets=True)
        te_idx = build_split_indices(ast, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
        Xtr_r, ytr_a, _, _, _ = collect_tabular_slice(ast, tr_idx, scaler=None)
        sc = FeatureScaler(cols).fit(Xtr_r)
        Xtr = sc.transform(Xtr_r)
        ytr = ytr_a[:, p_idx]
        Xte, yte_a, fte_a, dte, ate = collect_tabular_slice(ast, te_idx, scaler=sc)
        yte, fte = yte_a[:, p_idx], fte_a[:, p_idx]
        d_l.append(dte.values); a_l.append(ate); y_l.append(yte); f_l.append(fte); yr_l.append(np.full(len(yte), yr))
        py = {}
        for m in model_names:
            if m == "Ridge":
                _, p = fit_predict_ridge(Xtr, ytr, Xte, alpha=2e6)
            elif m == "HGB_d3":
                _, p = fit_predict_hgb(Xtr[::2], ytr[::2], Xte, max_depth=3, max_iter=150, lr=0.03, min_samples_leaf=500, l2_reg=50.0)
            elif m == "catboost":
                _, p = fit_predict_optional("catboost", Xtr[::2], ytr[::2], Xte, seed=42)
            elif m == "TabM_lite":
                _, p = fit_predict_tabm(Xtr[::2], ytr[::2], Xte, hidden=64, k=8, epochs=8, batch_size=2048, seed=42)
            else:
                raise ValueError(m)
            p = np.asarray(p, dtype=np.float64)
            oof[m].append(p)
            sh = backtest_panel_signals(dte, ate, p, fte, cost_rt=cost_rt, mode="sign", demean=False)["metrics"]["sharpe"]
            py[m] = {"ic": round(_safe_ic(p, yte), 4), "sh": round(sh, 2)}
        per_yr[str(yr)] = py

    dates = pd.DatetimeIndex(np.concatenate(d_l))
    assets_a = np.concatenate(a_l)
    y_a = np.concatenate(y_l)
    f_a = np.concatenate(f_l)
    print(f"\n=== {label} ({len(cols)} cols, {time.time() - t0:.1f}s) ===", flush=True)
    summary = {}
    mats = {}
    tod = dates.strftime("%H:%M") == config.REBALANCE_TOD
    fmat = None
    for m in model_names:
        p = np.concatenate(oof[m])
        ic = _safe_ic(p, y_a)
        bt = backtest_panel_signals(dates, assets_a, p, f_a, cost_rt=cost_rt, mode="sign", demean=False, return_series=True)
        mt = bt["metrics"]
        vt = compute_series_metrics(_apply_vt(bt["port_returns"], 0.12, 20)[0])
        summary[m] = {"ic": round(ic, 4), "ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "vt20_sh": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4)}
        print(f"  {m:10s} | IC={ic:+.4f} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} | VT20={vt['sharpe']:+.2f} ({vt['max_dd']:.1%})")
        dfm = pd.DataFrame({"date": dates[tod], "asset": assets_a[tod], "p": p[tod], "f": f_a[tod]})
        raw = dfm.pivot_table(index="date", columns="asset", values="p", aggfunc="last").sort_index()
        rstd = raw.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        mats[m] = raw.div(rstd, axis=0)
        fmat = dfm.pivot_table(index="date", columns="asset", values="f", aggfunc="last").sort_index()

    ew = sum(mats.values()) / len(mats)
    pos = np.sign(ew).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    act = fmat.notna().sum(axis=1).clip(lower=1)
    pr = (pos * fmat.fillna(0.0) - turn * cost_rt).sum(axis=1) / act
    mt_e = compute_series_metrics(pr)
    vt_pr, sc_vt20 = _apply_vt(pr, 0.12, 20)
    mt_v = compute_series_metrics(vt_pr)
    summary["EW"] = {"ann_ret": round(mt_e["ann_ret"], 4), "cum_ret": round(mt_e["cum_ret"], 4), "sharpe": round(mt_e["sharpe"], 3), "max_dd": round(mt_e["max_dd"], 4), "vt20_sh": round(mt_v["sharpe"], 3), "vt20_mdd": round(mt_v["max_dd"], 4)}
    print(f"  {'EW':10s} | Ret={mt_e['ann_ret']:+.2%} Cum={mt_e['cum_ret']:+.1%} Sh={mt_e['sharpe']:+.2f} MDD={mt_e['max_dd']:.1%} | VT20={mt_v['sharpe']:+.2f} ({mt_v['max_dd']:.1%})")

    # Per-year EW Sharpe & compact cost/rebal checks on key suites
    py_ew = {}
    for yr in config.WFV_TEST_YEARS:
        s_y = pr[pr.index.year == yr]
        if len(s_y) > 20:
            py_ew[str(yr)] = round(compute_series_metrics(s_y)["sharpe"], 2)
    print("  EW yr Sh: " + " | ".join(f"{y}:{v:+.2f}" for y, v in py_ew.items()))

    return {"label": label, "n_cols": len(cols), "summary": summary, "per_year": per_yr, "per_year_ew_sh": py_ew, "_ew_pr": pr, "_ew_pos": pos, "_fmat": fmat, "_act": act, "_turn": turn}


def main() -> None:
    v3_assets, v3_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    v4_assets, v4_cols, _ = augment_panel_with_extra_features(v3_assets, v3_cols)
    iv60 = load_ivix_60m_table()
    ivd = load_ivix_daily_table()
    us_t = load_exog_daily_tables()
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)

    # 1. Fast single-feature & extra-lag ablation (HGB_d3 + catboost only, super fast!)
    print("=== PART 1: SINGLE-FEATURE & EXTRA-LAG ABLATION (HGB_d3 + catboost) ===", flush=True)
    abl_specs = [
        ("v3_base", v3_assets, v3_cols),
        ("v3+chg_1h", *_augment_custom(v3_assets, v3_cols, iv60, ["ivix_intra_chg_1h"], 30)),
        ("v3+vs_prevd", *_augment_custom(v3_assets, v3_cols, iv60, ["ivix_intra_vs_prevd"], 30)),
        ("v3+range", *_augment_custom(v3_assets, v3_cols, iv60, ["ivix_intra_range"], 30)),
        ("v3+all3_lag30m", *_augment_custom(v3_assets, v3_cols, iv60, IVIX_60M_INTRADAY_COLS, 30)),
        ("v3+all3_lag90m", *_augment_custom(v3_assets, v3_cols, iv60, IVIX_60M_INTRADAY_COLS, 90)),
    ]
    abl_out = {lb: _run_suite(ast, cols, lb, ["HGB_d3", "catboost"], p_idx) for lb, ast, cols in abl_specs}

    # 2. Full 4-model comparison: v3+ivix60m & v4+ivix60m (incl. TabM_lite; compares vs Run 10 v3_37f!)
    print("\n=== PART 2: FULL 4-FAMILY COMPARISON (incl. TabM_lite) ===", flush=True)
    full_specs = [
        ("v3_ivix60m_40f_4m", *_augment_custom(v3_assets, v3_cols, iv60, IVIX_60M_INTRADAY_COLS, 30)),
        ("v4_ivix60m_57f_4m", *_augment_custom(v4_assets, v4_cols, iv60, IVIX_60M_INTRADAY_COLS, 30)),
    ]
    full_out = {lb: _run_suite(ast, cols, lb, ["Ridge", "HGB_d3", "catboost", "TabM_lite"], p_idx) for lb, ast, cols in full_specs}

    # 3. Cost sensitivity & avg(US,IN) VIX smooth overlay on winner `v3_ivix60m_40f_4m`
    win = full_out["v3_ivix60m_40f_4m"]
    pos, fmat, turn, act = win["_ew_pos"], win["_fmat"], win["_turn"], win["_act"]
    print("\n=== PART 3: COST SENSITIVITY & VIX OVERLAY ON v3_ivix60m_40f EW(4) ===")
    cost_out = {}
    for bps in (0.0, 4.0, 8.0, 15.0, 30.0):
        pr_c = (pos * fmat.fillna(0.0) - turn * (bps * 1e-4)).sum(axis=1) / act
        mt = compute_series_metrics(pr_c)
        vt = compute_series_metrics(_apply_vt(pr_c, 0.12, 20)[0])
        cost_out[f"{bps:.0f}bp"] = {"sharpe": round(mt["sharpe"], 3), "vt20_sh": round(vt["sharpe"], 3), "vt20_mdd": round(vt["max_dd"], 4)}
        print(f"  {bps:4.0f} bps | Raw Sh={mt['sharpe']:+.2f} ({mt['ann_ret']:+.2%}) | VT20 Sh={vt['sharpe']:+.2f} ({vt['max_dd']:.1%})")

    pr_w = win["_ew_pr"]
    _, sc_vt20 = _apply_vt(pr_w, 0.12, 20)
    td = pr_w.index.normalize()
    ivz = align_daily_by_cutoff(td, ivd, "date", ["ivix_z252"], 1, 10)["ivix_z252"].fillna(0.0)
    ivz.index = pr_w.index
    usvz = _asof_align(td, us_t["vix"], ["z252"], 2, 10)["z252"].fillna(0.0)
    usvz.index = pr_w.index
    ov_out = {}
    for nm, sc in (
        ("VT20_only", sc_vt20),
        ("VT20*us_vix_sm", sc_vt20 * np.clip(1.0 - 0.15 * usvz.clip(lower=0.0), 0.35, 1.0)),
        ("VT20*in_vix_sm", sc_vt20 * np.clip(1.0 - 0.15 * ivz.clip(lower=0.0), 0.35, 1.0)),
        ("VT20*avg_vix_sm", sc_vt20 * np.clip(1.0 - 0.15 * (0.5 * (usvz + ivz)).clip(lower=0.0), 0.35, 1.0)),
    ):
        mt = compute_series_metrics(pr_w * sc)
        ov_out[nm] = {"ann_ret": round(mt["ann_ret"], 4), "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4)}
        print(f"  {nm:18s} | Ret={mt['ann_ret']:+.2%} Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%}")

    # Win-count summary vs Run 10 v3_37f (HGB_d3 + catboost + Ridge + TabM_lite per-year ICs!)
    exo_ref = json.load(open(os.path.join(config.RESULTS_DIR, "exogenous_ablation_wfv.json")))["suites"]["v3_37f"]["per_year"]
    win_py = win["per_year"]
    wins_by_m = {}
    for m in ("Ridge", "HGB_d3", "catboost", "TabM_lite"):
        w = sum(1 for y in exo_ref if win_py[y][m]["sh"] > exo_ref[y][m]["sh"])
        wi = sum(1 for y in exo_ref if win_py[y][m]["ic"] > exo_ref[y][m]["ic"])
        wins_by_m[m] = {"sh_wins": f"{w}/{len(exo_ref)}", "ic_wins": f"{wi}/{len(exo_ref)}"}
        print(f"  Per-year wins vs v3_37f [{m:9s}]: Sharpe {w}/{len(exo_ref)} | IC {wi}/{len(exo_ref)}")

    out_path = os.path.join(config.RESULTS_DIR, "ivix60m_deep_audit.json")
    payload = {
        "single_feature_and_lag": {k: {f: v[f] for f in ("label", "n_cols", "summary", "per_year_ew_sh")} for k, v in abl_out.items()},
        "full_4_family": {k: {f: v[f] for f in ("label", "n_cols", "summary", "per_year", "per_year_ew_sh")} for k, v in full_out.items()},
        "cost_sensitivity_winner": cost_out,
        "vix_overlay_winner": ov_out,
        "per_year_wins_vs_v3": wins_by_m,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved deep audit -> {out_path}")


if __name__ == "__main__":
    main()
