"""Test #1: Causal HAR-RV Volatility Sizing + Family-Disagreement & OOF Meta-Labeler.

Evaluates strictly zero-peek across BOTH:
  (A) 8-Year Expanding WFV (2019-2026, 19 assets, 4 bps RT, 11:15 rebalance):
      Ridge_v4 + TabM_v3 + HGB_v3 + catboost_v3 (4 orthogonal families, fast CPU run).
  (B) True 5-Index Unseen Aug-Dec 2026 TV Data (97 days, 5.7 bps RT, 11:15):
      ALL 7 real trained families (Desk-7 + WFV Winner EW-6).

Compares:
  - Vol sizing: Raw (none) vs VT12 (rv20) vs HAR-RV_fixed (0 params: 0.5/0.3/0.2) vs HAR-RV_fit (causal OLS)
  - Disagreement / meta-labeling gates:
      Full sign | Continuous z | Agree-count gate | Deadband (0.20, 0.35) |
      Disagreement shrinkage (|z| / (std + 0.5)) | Purged Logistic Meta-Labeler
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
from sklearn.linear_model import LogisticRegression

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, FeatureScaler, build_split_indices, collect_tabular_slice, load_asset_panel  # noqa: E402
from specialists.desk_eval import (  # noqa: E402
    COST_RT_REAL,
    _rebal_returns_matrix,
    build_family_slots,
    load_all_desk_artifacts,
    score_panel_all_models,
)
from specialists.extra_features import augment_panel_with_extra_features  # noqa: E402
from specialists.tabular_models import fit_predict_hgb, fit_predict_optional, fit_predict_ridge, fit_predict_tabm  # noqa: E402

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Causal Volatility Estimators: rv20 vs HAR-RV (Corsi 2009: 1d / 5d / 22d)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_intraday_rv_daily(assets: list[AssetSeries]) -> pd.Series:
    """Equal-weight daily realized volatility (annualized) from 30-min log returns."""
    per_asset = {}
    for a in assets:
        c = pd.Series(a.close, index=a.dates)
        r = np.log(c / c.shift(1))
        # Daily realized variance = sum of squared intraday 30m returns (handles 12 or 13 bar days cleanly)
        rv_d = (r ** 2).groupby(r.index.normalize()).sum() * 252.0
        per_asset[a.name] = np.sqrt(rv_d.clip(lower=1e-10))
    return pd.DataFrame(per_asset).sort_index().mean(axis=1)


def compute_vol_scales(
    port_r: pd.Series,
    intraday_rv_daily: pd.Series | None = None,
    target_vol: float = 0.12,
    clip_lo: float = 0.25,
    clip_hi: float = 1.50,
) -> dict[str, pd.Series]:
    """Return strictly causal day-d exposure multipliers using data strictly <= day d-1."""
    idx = port_r.index
    days = idx.normalize()

    # 1. Baseline VT12 (20-day rolling portfolio return std, shifted 1 day)
    rv20 = port_r.rolling(20, min_periods=10).std().shift(1) * np.sqrt(252.0)
    sc_vt20 = (target_vol / (rv20 + 1e-8)).clip(clip_lo, clip_hi).fillna(1.0)

    # Build daily RV components strictly lagged by 1 full day
    if intraday_rv_daily is not None:
        rv_base = intraday_rv_daily.reindex(days).shift(1).ffill()
        rv_base.index = idx
    else:
        rv_base = port_r.abs().shift(1) * np.sqrt(252.0)

    # Also build lagged portfolio-return HAR components (matches strategy volatility directly!)
    pr_abs = port_r.abs().shift(1) * np.sqrt(252.0) * np.sqrt(np.pi / 2.0)  # unbiased E|r|*sqrt(pi/2) = sigma
    pr_d = pr_abs.rolling(1, min_periods=1).mean()
    pr_w = pr_abs.rolling(5, min_periods=3).mean()
    pr_m = pr_abs.rolling(22, min_periods=10).mean()

    # 2. HAR-RV Fixed prior (Corsi 2009: 0 free params! 0.50 daily + 0.30 weekly + 0.20 monthly)
    har_fixed_pr = (0.50 * pr_d + 0.30 * pr_w + 0.20 * pr_m).clip(lower=0.03)
    sc_har_fix_pr = (target_vol / har_fixed_pr).clip(clip_lo, clip_hi).fillna(1.0)

    # 3. HAR-RV Fixed on intraday market RV (fast crash detection from 30m bars!)
    if intraday_rv_daily is not None:
        irv_d = rv_base.rolling(1, min_periods=1).mean()
        irv_w = rv_base.rolling(5, min_periods=3).mean()
        irv_m = rv_base.rolling(22, min_periods=10).mean()
        har_fixed_irv = (0.50 * irv_d + 0.30 * irv_w + 0.20 * irv_m).clip(lower=0.03)
        sc_har_fix_irv = (target_vol / har_fixed_irv).clip(clip_lo, clip_hi).fillna(1.0)
    else:
        sc_har_fix_irv = sc_har_fix_pr.copy()

    # 4. HAR-RV Causal Expanding OLS (fit strictly on past realized vol predicting next-day |r|*sqrt(pi/2))
    target_rv = (port_r.abs() * np.sqrt(252.0) * np.sqrt(np.pi / 2.0)).to_numpy()
    feats_h = np.column_stack([
        np.ones(len(idx)),
        pr_d.fillna(target_vol).to_numpy(),
        pr_w.fillna(target_vol).to_numpy(),
        pr_m.fillna(target_vol).to_numpy(),
    ])
    pred_rv = np.full(len(idx), np.nan)
    for t in range(80, len(idx)):
        # Train ONLY on rows whose target is <= t-1 (strictly settled!)
        X_h = feats_h[25:t]
        y_h = target_rv[25:t]
        ok = np.isfinite(X_h).all(axis=1) & np.isfinite(y_h)
        if ok.sum() < 40:
            continue
        if t % 5 == 0 or np.isnan(pred_rv[t - 1]):
            # Mild ridge regularization (lambda=1.0) prevents wild slopes
            A_m = X_h[ok].T @ X_h[ok] + np.diag([0.0, 1.0, 1.0, 1.0])
            b_m = X_h[ok].T @ y_h[ok]
            beta = np.linalg.solve(A_m, b_m)
        pred_rv[t] = max(0.03, float(feats_h[t] @ beta))
    sc_har_fit = pd.Series(target_vol / np.where(np.isfinite(pred_rv), pred_rv, np.nan), index=idx)
    sc_har_fit = sc_har_fit.clip(clip_lo, clip_hi).fillna(sc_har_fix_pr)

    # 5. Fast-blend max(rv_5d, rv_20d) defensive cushion
    rv5 = port_r.rolling(5, min_periods=3).std().shift(1) * np.sqrt(252.0)
    rv_def = pd.concat([rv5, rv20], axis=1).max(axis=1)
    sc_def = (target_vol / (rv_def + 1e-8)).clip(clip_lo, clip_hi).fillna(1.0)

    return {
        "raw": pd.Series(1.0, index=idx),
        "vt12_rv20": sc_vt20,
        "har_fixed_pr": sc_har_fix_pr,
        "har_fixed_irv": sc_har_fix_irv,
        "har_ols_causal": sc_har_fit,
        "vt12_max_5_20": sc_def,
    }


def _eval_position_matrix(
    pos: pd.DataFrame,
    rmat: pd.DataFrame,
    cost_rt: float,
    intraday_rv: pd.Series | None,
    label: str,
    run_all_vol: bool = False,
) -> dict:
    active = rmat.notna().sum(axis=1).clip(lower=1)
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    pr = (pos * rmat.fillna(0.0) - turn * cost_rt).sum(axis=1) / active
    exp = float(pos.abs().sum().sum() / max(int(rmat.notna().sum().sum()), 1))
    avg_turn = float(turn.sum(axis=1).div(active).mean())

    mt = compute_series_metrics(pr)
    vscales = compute_vol_scales(pr, intraday_rv_daily=intraday_rv, target_vol=0.12)
    m_vt20 = compute_series_metrics(pr * vscales["vt12_rv20"])
    m_harf = compute_series_metrics(pr * vscales["har_fixed_pr"])
    m_hari = compute_series_metrics(pr * vscales["har_fixed_irv"])
    m_haro = compute_series_metrics(pr * vscales["har_ols_causal"])
    m_def = compute_series_metrics(pr * vscales["vt12_max_5_20"])

    print(
        f"  {label:28s} | exp={exp:.0%} trn={avg_turn:.2f} | Raw={mt['sharpe']:+.2f} ({mt['max_dd']:.1%}) | "
        f"VT20={m_vt20['sharpe']:+.2f} ({m_vt20['max_dd']:.1%}) | HAR-pr={m_harf['sharpe']:+.2f} ({m_harf['max_dd']:.1%}) | "
        f"HAR-irv={m_hari['sharpe']:+.2f} ({m_hari['max_dd']:.1%}) | HAR-ols={m_haro['sharpe']:+.2f} | Max5/20={m_def['sharpe']:+.2f}"
    )
    out = {
        "exposure": round(exp, 3), "turnover": round(avg_turn, 3),
        "raw_sh": round(mt["sharpe"], 3), "raw_ret": round(mt["ann_ret"], 4), "raw_mdd": round(mt["max_dd"], 4),
        "vt20_sh": round(m_vt20["sharpe"], 3), "vt20_mdd": round(m_vt20["max_dd"], 4),
        "har_fixed_pr_sh": round(m_harf["sharpe"], 3), "har_fixed_pr_mdd": round(m_harf["max_dd"], 4),
        "har_fixed_irv_sh": round(m_hari["sharpe"], 3), "har_fixed_irv_mdd": round(m_hari["max_dd"], 4),
        "har_ols_sh": round(m_haro["sharpe"], 3), "har_ols_mdd": round(m_haro["max_dd"], 4),
        "max_5_20_sh": round(m_def["sharpe"], 3), "max_5_20_mdd": round(m_def["max_dd"], 4),
    }
    if run_all_vol:
        out["raw_cum"] = round(mt["cum_ret"], 4)
    return out


def _evaluate_gates_on_panel(
    slot_mats: dict[str, pd.DataFrame],
    rmat: pd.DataFrame,
    cost_rt: float,
    intraday_rv: pd.Series | None,
    title: str,
    enable_meta_labeler: bool = False,
) -> dict:
    names = list(slot_mats.keys())
    K = len(names)
    stack = np.stack([slot_mats[m].reindex(index=rmat.index, columns=rmat.columns).to_numpy(dtype=np.float64) for m in names], axis=0)
    score_arr = np.nanmean(stack, axis=0)
    std_arr = np.nanstd(stack, axis=0)
    # Agreement fraction with ensemble sign
    sgn_stack = np.sign(stack)
    sgn_ens = np.sign(score_arr)
    agree_arr = np.nanmean((sgn_stack == sgn_ens[None, :, :]).astype(np.float64), axis=0)

    score_df = pd.DataFrame(score_arr, index=rmat.index, columns=rmat.columns)
    std_df = pd.DataFrame(std_arr, index=rmat.index, columns=rmat.columns)
    agree_df = pd.DataFrame(agree_arr, index=rmat.index, columns=rmat.columns)
    base_pos = np.sign(score_df).fillna(0.0)

    print(f"\n{'=' * 118}")
    print(f"{title} ({K} families, {len(rmat)} days, {cost_rt*1e4:.1f} bps RT)")
    print(f"{'=' * 118}")
    results = {}
    # 1. Baseline full sign
    results["full_sign"] = _eval_position_matrix(base_pos, rmat, cost_rt, intraday_rv, "1. Full sign (±1.0)")
    # 2. Continuous score sizing
    results["continuous_z"] = _eval_position_matrix(score_df.clip(-1.0, 1.0).fillna(0.0), rmat, cost_rt, intraday_rv, "2. Continuous clip(z, -1, 1)")
    # 3. Agreement count gate (zero-param conviction scaler: 0 if tie, 0.5 if weak, 1.0 if >= 70% agree)
    ag_w = agree_df.where(agree_df >= 0.70, 0.5).where(agree_df > 0.501, 0.0)
    results["agree_step_gate"] = _eval_position_matrix(base_pos * ag_w, rmat, cost_rt, intraday_rv, "3. Agree gate (0/0.5/1.0)")
    # 4. Agreement hard filter (only trade when >= 65% families agree)
    results["agree_hard_65"] = _eval_position_matrix(base_pos.where(agree_df >= 0.65, 0.0), rmat, cost_rt, intraday_rv, "4. Agree hard >=65%")
    # 5. Epistemic disagreement shrinkage: sign(z) * clip(|z| / (std + 0.5), 0, 1)
    snr_w = (score_df.abs() / (std_df + 0.50)).clip(0.0, 1.0).fillna(0.0)
    results["disagree_snr"] = _eval_position_matrix(base_pos * snr_w, rmat, cost_rt, intraday_rv, "5. SNR |z|/(std+0.5)")
    # 6. Score deadbands
    for db in (0.20, 0.35):
        results[f"deadband_{db}"] = _eval_position_matrix(base_pos.where(score_df.abs() >= db, 0.0), rmat, cost_rt, intraday_rv, f"6. Deadband |z|>={db:.2f}")

    # 7. Strictly zero-peek expanding Logistic Meta-Labeler (only on 8-yr panel w/ enough history!)
    if enable_meta_labeler:
        # Target = 1 if base trade net return > 0 (clears transaction cost!)
        rv_lag = intraday_rv.reindex(rmat.index.normalize()).shift(1).ffill().to_numpy() if intraday_rv is not None else np.full(len(rmat), 0.15)
        days = rmat.index
        meta_pos = pd.DataFrame(np.nan, index=rmat.index, columns=rmat.columns)
        # Flatten panel features per (day, asset)
        abs_z = score_df.abs().to_numpy()
        ag_np = agree_df.to_numpy()
        sd_np = std_df.to_numpy()
        rv_mat = np.repeat(rv_lag[:, None], rmat.shape[1], axis=1)
        net_ret = base_pos.to_numpy() * rmat.to_numpy() - cost_rt
        y_meta = (net_ret > 0.0).astype(np.float64)

        for yr in sorted(set(days.year)):
            tr_m = (days.year < yr)
            te_m = (days.year == yr)
            if tr_m.sum() < 200:
                meta_pos.loc[te_m] = base_pos.loc[te_m]
                continue
            Xtr = np.column_stack([abs_z[tr_m].ravel(), ag_np[tr_m].ravel(), sd_np[tr_m].ravel(), rv_mat[tr_m].ravel()])
            ytr = y_meta[tr_m].ravel()
            ok = np.isfinite(Xtr).all(axis=1) & np.isfinite(rmat.to_numpy()[tr_m].ravel()) & (base_pos.to_numpy()[tr_m].ravel() != 0)
            if ok.sum() < 500 or len(np.unique(ytr[ok])) < 2:
                meta_pos.loc[te_m] = base_pos.loc[te_m]
                continue
            mu = Xtr[ok].mean(axis=0); sd = np.where(Xtr[ok].std(axis=0) < 1e-6, 1.0, Xtr[ok].std(axis=0))
            clf = LogisticRegression(C=0.1, max_iter=200)
            clf.fit((Xtr[ok] - mu) / sd, ytr[ok])

            Xte = np.column_stack([abs_z[te_m].ravel(), ag_np[te_m].ravel(), sd_np[te_m].ravel(), rv_mat[te_m].ravel()])
            Xte_c = (np.nan_to_num(Xte, nan=0.0) - mu) / sd
            prob = clf.predict_proba(Xte_c)[:, 1].reshape(te_m.sum(), rmat.shape[1])
            # Soft probability sizing: 0 at p<=0.50, 1 at p>=0.65 (classic Lopez de Prado bet sizing!)
            bet = np.clip((prob - 0.50) / 0.15, 0.0, 1.0)
            meta_pos.loc[te_m] = base_pos.loc[te_m].to_numpy() * bet

        results["meta_logistic_bet"] = _eval_position_matrix(meta_pos.fillna(0.0), rmat, cost_rt, intraday_rv, "7. Meta-Labeler (L2 Logit)")
        # Also hard filter p >= 0.50 (already covered softly above) + blend of continuous * har
        results["meta_hard_filter"] = _eval_position_matrix(
            base_pos.where(meta_pos.abs() > 0.01, 0.0), rmat, cost_rt, intraday_rv, "8. Meta-Labeler (p>0.50 gate)"
        )

    return results


def run_8yr_wfv_check() -> dict:
    print("\nLoading 19-asset panel for fast 8-year zero-peek HAR-RV & Disagreement WFV…", flush=True)
    base_assets, base_cols = load_asset_panel(config.DATA_FILES, horizons=config.HORIZONS, include_targets=True)
    aug_assets, aug_cols, _ = augment_panel_with_extra_features(base_assets, base_cols)
    irv = _compute_intraday_rv_daily(base_assets)
    p_idx = config.HORIZONS.index(config.PRIMARY_HORIZON)
    fams = ["Ridge_v4", "TabM_v3", "catboost_v3", "HGB_v3"]

    oof = {m: [] for m in fams}
    d_all, a_all, fwd_all = [], [], []
    t0 = time.time()
    for yr in config.WFV_TEST_YEARS:
        yt0 = time.time()
        tr_end = f"{yr - 1}-12-15"
        tr_idx = build_split_indices(base_assets, None, tr_end, stride=1, require_targets=True)
        te_idx = build_split_indices(base_assets, f"{yr}-01-01", f"{yr}-12-31", stride=1, require_targets=True)
        # Filter te_idx to 11:15 ONLY -> super fast scoring & exact match to daily rebalance!
        keep = [i for i, (ai, b) in enumerate(te_idx) if base_assets[int(ai)].dates[int(b)].strftime("%H:%M") == config.REBALANCE_TOD]
        te_idx = te_idx[keep]
        if len(tr_idx) < 5000 or len(te_idx) < 50:
            continue

        X3r, y3a, _, _, _ = collect_tabular_slice(base_assets, tr_idx, scaler=None)
        sc3 = FeatureScaler(base_cols).fit(X3r); X3 = sc3.transform(X3r); y3 = y3a[:, p_idx]
        X3e, _, fwd_e, d_e, a_e = collect_tabular_slice(base_assets, te_idx, scaler=sc3)

        X4r, y4a, _, _, _ = collect_tabular_slice(aug_assets, tr_idx, scaler=None)
        sc4 = FeatureScaler(aug_cols).fit(X4r); X4 = sc4.transform(X4r); y4 = y4a[:, p_idx]
        X4e, _, _, _, _ = collect_tabular_slice(aug_assets, te_idx, scaler=sc4)

        _, p_r = fit_predict_ridge(X4, y4, X4e, alpha=2e6)
        _, p_t = fit_predict_tabm(X3[::2], y3[::2], X3e, hidden=64, k=8, epochs=8, batch_size=2048, seed=42)
        _, p_cb = fit_predict_optional("catboost", X3[::2], y3[::2], X3e, seed=42)
        _, p_hg = fit_predict_hgb(X3[::2], y3[::2], X3e)

        oof["Ridge_v4"].append(p_r); oof["TabM_v3"].append(p_t)
        oof["catboost_v3"].append(p_cb); oof["HGB_v3"].append(p_hg)
        d_all.append(d_e); a_all.append(a_e); fwd_all.append(fwd_e[:, p_idx])
        print(f"  {yr} ({time.time()-yt0:4.1f}s) | n_1115={len(d_e)}", flush=True)

    print(f"8-year OOF 11:15 panel ready in {time.time()-t0:.1f}s")
    d_idx = pd.DatetimeIndex(np.concatenate([x.values for x in d_all]))
    a_flat = np.concatenate(a_all)
    fwd_flat = np.concatenate(fwd_all)
    sub = pd.DataFrame({"date": d_idx, "asset": a_flat, "fwd": fwd_flat})
    udays = sorted(sub["date"].unique())
    rmat = sub.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").reindex(udays)

    slot_mats = {}
    for m in fams:
        sub[m] = np.concatenate(oof[m])
        rm = sub.pivot_table(index="date", columns="asset", values=m, aggfunc="last").reindex(udays)
        sc = rm.rolling(60, min_periods=10).std().median(axis=1).shift(1).clip(lower=1e-4).ffill().fillna(0.1)
        slot_mats[m] = rm.div(sc, axis=0)
    # Collapse tree slot (catboost_v3 + HGB_v3) into 1 family vote so 3 true families vote equally!
    fam3 = {
        "Linear": slot_mats["Ridge_v4"],
        "TabM": slot_mats["TabM_v3"],
        "Tree": 0.5 * (slot_mats["catboost_v3"] + slot_mats["HGB_v3"]),
    }
    return _evaluate_gates_on_panel(
        fam3, rmat, config.ROUND_TRIP_COST, irv,
        "A) 8-YEAR ZERO-PEEK WFV (2019-2026, 19 indices)", enable_meta_labeler=True,
    )


def run_5idx_unseen_check() -> dict:
    files = sorted(glob.glob(os.path.join(_REPO_ROOT, "tv_eval", "fetched", "*.csv")))
    base_assets, base_cols = load_asset_panel(files, horizons=config.HORIZONS, include_targets=True)
    irv = _compute_intraday_rv_daily(base_assets)
    desk = load_all_desk_artifacts()
    preds_raw, _, _ = score_panel_all_models(base_assets, base_cols, desk)
    rmat = _rebal_returns_matrix(base_assets, "2026-08-01", "2026-12-31", "11:15")
    eval_days = rmat.index

    p_z = {}
    for m in preds_raw:
        fm = pd.DataFrame({a.name: preds_raw[m][a.name] for a in base_assets}).sort_index()
        w = fm.loc[fm.index < "2026-08-01"].to_numpy().ravel()
        w = w[np.isfinite(w)]
        sd = max(float(np.std(w)), 1e-4) if len(w) > 20 else 1.0
        p_z[m] = fm.reindex(eval_days) / sd

    slots7 = build_family_slots(p_z)
    res7 = _evaluate_gates_on_panel(
        slots7, rmat, COST_RT_REAL, irv,
        "B) UNSEEN 5-INDEX AUG-DEC 2026 — Desk-7 (raw-z)", enable_meta_labeler=False,
    )
    ew6 = {k: p_z[k] for k in ("Ridge_v4", "TabM_v3", "catboost_v3", "MASTER_lite", "MomentumTCN", "TimeMixer_lite") if k in p_z}
    res6 = _evaluate_gates_on_panel(
        ew6, rmat, COST_RT_REAL, irv,
        "C) UNSEEN 5-INDEX AUG-DEC 2026 — WFV Winner EW-6 (raw-z)", enable_meta_labeler=False,
    )
    return {"desk7": res7, "ew6": res6}


def main() -> None:
    r_wfv = run_8yr_wfv_check()
    r_5idx = run_5idx_unseen_check()
    out_path = os.path.join(config.RESULTS_DIR, "har_rv_and_disagreement.json")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"wfv_8yr": r_wfv, "unseen_5idx_aug_dec_2026": r_5idx}, f, indent=2)
    print(f"\nSaved HAR-RV & disagreement report -> {out_path}")


if __name__ == "__main__":
    main()
