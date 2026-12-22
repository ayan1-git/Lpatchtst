"""Comprehensive out-of-sample stress test for a saved LPatchTST bundle.

Tests run strictly on held-out TEST data (>= bundle['split_dates']['test_start']):
  1. Rebalance-time robustness (10:15 .. 14:15 + staggered multi-slot book)
  2. Year-by-year (2025 vs 2026) and quarterly return breakdown
  3. Alpha/beta regression vs Buy & Hold, demeaned check, and long/short leg split
  4. Liquid tradable futures subset (NIFTY 50, BANK, FIN SERVICE, IT) + cost grid
  5. Per-seed test IC and Sharpe (ensures no single lucky seed carries the ensemble)
  6. Signal orthogonality vs Ridge & HGB (correlation + OLS incremental t-stat)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import numpy as np
import pandas as pd
import torch
from scipy import stats

import config
from backtest_engine import backtest_panel_signals, compute_series_metrics, cost_sensitivity_table
from data_loader import (
    FeatureScaler,
    build_scaled_asset_tensors,
    build_split_indices,
    collect_tabular_slice,
    load_asset_panel,
)
from features import FeatureConfig, FeatureEngineer
from model import LPatchTST
from train import _pack_assets_on_device, predict_lpatchtst, safe_corr, safe_rank_corr


LIQUID_FUTURES = ["NIFTY 50", "NIFTY BANK", "NIFTY FIN SERVICE", "NIFTY IT"]
REBALANCE_SLOTS = ["10:15", "10:45", "11:15", "11:45", "12:15", "12:45", "13:15", "13:45", "14:15"]
STAGGER_SLOTS = ["10:15", "11:15", "12:15", "13:15", "14:15"]


def _align_index_map(assets, indices: np.ndarray, d_ref: pd.DatetimeIndex, a_ref: np.ndarray) -> np.ndarray:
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
    assert np.array_equal(dates_g[s_order].values, d_ref.values), "Date alignment mismatch!"
    assert np.array_equal(names_g[s_order], a_ref), "Asset alignment mismatch!"
    return cat_pos[s_order]


def _alpha_beta_stats(port_r: pd.Series, bh_r: pd.Series, ann_factor: float = 252.0) -> dict:
    df = pd.DataFrame({"p": port_r, "b": bh_r}).dropna()
    if len(df) < 10 or df["b"].std() < 1e-12:
        return {"alpha_ann": 0.0, "beta": 0.0, "t_stat": 0.0, "p_value": 1.0, "r2": 0.0, "ir": 0.0}
    res = stats.linregress(df["b"].to_numpy(), df["p"].to_numpy())
    resid = df["p"].to_numpy() - (res.intercept + res.slope * df["b"].to_numpy())
    n = len(df)
    se_int = resid.std(ddof=2) * np.sqrt(1.0 / n + (df["b"].mean() ** 2) / np.sum((df["b"] - df["b"].mean()) ** 2))
    t_stat = float(res.intercept / (se_int + 1e-12))
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=n - 2)))
    ir = float((res.intercept / (resid.std(ddof=1) + 1e-12)) * np.sqrt(ann_factor))
    return {
        "alpha_ann": float(res.intercept * ann_factor),
        "beta": float(res.slope),
        "t_stat": t_stat,
        "p_value": p_val,
        "r2": float(res.rvalue ** 2),
        "ir": ir,
    }


def _ols_incremental_tstats(y: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, dict]:
    """Check incremental predictive power of each model controlling for the others."""
    names = list(cols.keys())
    X = np.column_stack([(cols[k] - np.mean(cols[k])) / (np.std(cols[k]) + 1e-8) for k in names])
    X = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = float(np.sum(resid ** 2) / max(n - k, 1))
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 1e-16, None))
    out = {}
    for i, name in enumerate(names, start=1):
        t = float(beta[i] / se[i])
        out[name] = {"coef": float(beta[i]), "t_stat": t}
    return out


def run_stress_test(
    bundle_path: str = config.MODEL_BUNDLE_PATH,
    hgb_path: str = config.HGB_MODEL_PATH,
    data_dir: str = config.DATA_DIR,
    out_path: str = os.path.join(config.RESULTS_DIR, "stress_test.json"),
) -> dict:
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Bundle not found: {bundle_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    mcfg = bundle["model_config"]
    feat_cols = bundle["feature_cols"]
    horizons = bundle["horizons"]
    primary_h = int(bundle["primary_horizon"])
    primary_idx = horizons.index(primary_h)
    scaler = FeatureScaler.from_dict(bundle["scaler"])
    policy = bundle["policy"]
    split_dates = bundle["split_dates"]

    fe = FeatureEngineer(FeatureConfig())
    if fe.feature_columns != feat_cols:
        raise ValueError("FeatureEngineer columns do not match bundle['feature_cols'].")

    data_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    assets, _ = load_asset_panel(data_files, fe=fe, horizons=horizons, include_targets=True)
    te_idx = build_split_indices(assets, start_date=split_dates["test_start"], stride=1, require_targets=True)
    X_te, y_te_all, fwd_te_all, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
    y_te = y_te_all[:, primary_idx]
    fwd_te = fwd_te_all[:, primary_idx]
    idx_map = _align_index_map(assets, te_idx, d_te, a_te)

    feat_tensors, tgt_tensors = build_scaled_asset_tensors(assets, scaler)
    packed = _pack_assets_on_device(feat_tensors, tgt_tensors, seq_len=int(mcfg["seq_len"]), device=device)

    amp_enabled = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else (torch.float16 if amp_enabled else torch.float32)

    seed_preds = []
    seed_ids = [m["seed"] for m in bundle.get("seed_metas", [])]
    for i, sd in enumerate(bundle["state_dicts"]):
        model = LPatchTST.from_config_dict(mcfg).to(device)
        model.load_state_dict(sd, strict=True)
        mu_raw, _, _, _ = predict_lpatchtst(
            model, packed, te_idx,
            seq_len=int(mcfg["seq_len"]), batch_size=config.EVAL_BATCH_SIZE,
            device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        seed_preds.append(mu_raw[idx_map, primary_idx])
        if len(seed_ids) <= i:
            seed_ids.append(i)

    p_nn = np.mean(seed_preds, axis=0)
    p_ridge = X_te @ np.asarray(bundle["ridge"]["coef"], dtype=np.float64) + float(bundle["ridge"]["intercept"])
    p_hgb = None
    if os.path.exists(hgb_path):
        with open(hgb_path, "rb") as f:
            hp = pickle.load(f)
        if hp.get("feature_cols") == feat_cols:
            p_hgb = hp["model"].predict(X_te)

    report: dict = {"split": split_dates, "bundle_path": bundle_path, "n_test_rows": int(len(y_te))}
    pol_kwargs = dict(
        mode=policy["mode"],
        deadband=float(policy["deadband"]),
        demean=bool(policy["demean"]),
        pred_mean=float(policy["pred_mean"]),
        pred_std=float(policy["pred_std"]),
    )

    print("\n" + "=" * 84)
    print(f"STRESS TEST REPORT  |  Held-out TEST >= {split_dates['test_start']}  |  n={len(y_te):,}")
    print("=" * 84)

    # ── 1. Rebalance-time robustness ─────────────────────────────────────────
    print("\n[1] REBALANCE-TIME ROBUSTNESS (LPatchTST, net 4 bps, continuous hours)")
    slot_rows = []
    stagger_rets = []
    stagger_bhs = []
    for tod in REBALANCE_SLOTS:
        m_tod = d_te.strftime("%H:%M") == tod
        if m_tod.sum() == 0:
            continue
        ic_t = safe_corr(p_nn[m_tod], y_te[m_tod])
        res_t = backtest_panel_signals(
            d_te, a_te, p_nn, fwd_te, cost_rt=config.ROUND_TRIP_COST,
            rebalance_tod=tod, return_series=True, **pol_kwargs,
        )
        mt = res_t["metrics"]
        slot_rows.append({"tod": tod, "ic": ic_t, "sharpe": mt["sharpe"], "ann_ret": mt["ann_ret"], "max_dd": mt["max_dd"], "bh_sharpe": mt["bh_sharpe"]})
        print(f"  {tod} | IC={ic_t:+.4f} | Sharpe={mt['sharpe']:+.2f} | AnnRet={mt['ann_ret']:+.2%} | MDD={mt['max_dd']:.1%} | BH={mt['bh_sharpe']:+.2f}")
        if tod in STAGGER_SLOTS:
            sr = res_t["port_returns"].copy()
            sr.index = sr.index.normalize()
            br = res_t["bh_returns"].copy()
            br.index = br.index.normalize()
            stagger_rets.append(sr)
            stagger_bhs.append(br)

    stagger_m = None
    if stagger_rets:
        s_port = pd.concat(stagger_rets, axis=1).mean(axis=1)
        s_bh = pd.concat(stagger_bhs, axis=1).mean(axis=1)
        stagger_m = compute_series_metrics(s_port)
        s_bh_m = compute_series_metrics(s_bh)
        print(
            f"  STAGGERED (5 slots {STAGGER_SLOTS[0]}..{STAGGER_SLOTS[-1]}): "
            f"Sharpe={stagger_m['sharpe']:+.2f} | AnnRet={stagger_m['ann_ret']:+.2%} | MDD={stagger_m['max_dd']:.1%} | BH={s_bh_m['sharpe']:+.2f}"
        )
    report["rebalance_slots"] = slot_rows
    report["staggered_5slot"] = stagger_m

    # ── 2. Year-by-year & quarterly breakdown (rebal=11:15) ──────────────────
    base_res = backtest_panel_signals(
        d_te, a_te, p_nn, fwd_te, cost_rt=config.ROUND_TRIP_COST,
        rebalance_tod=policy.get("rebalance_tod", config.REBALANCE_TOD),
        return_series=True, **pol_kwargs,
    )
    pr = base_res["port_returns"]
    bhr = base_res["bh_returns"]
    pos_df = base_res["positions"]

    print("\n[2] YEARLY & QUARTERLY BREAKDOWN (LPatchTST, rebal=11:15, net 4 bps)")
    yearly = {}
    for yr in sorted(pr.index.year.unique()):
        m_y = pr.index.year == yr
        my = compute_series_metrics(pr.loc[m_y])
        mb = compute_series_metrics(bhr.loc[m_y])
        ic_y = safe_corr(p_nn[d_te.year == yr], y_te[d_te.year == yr])
        yearly[str(yr)] = {"ic": ic_y, "sharpe": my["sharpe"], "cum_ret": my["cum_ret"], "max_dd": my["max_dd"], "bh_cum_ret": mb["cum_ret"], "n_days": my["n_days"]}
        print(f"  {yr} ({my['n_days']:3d}d) | IC={ic_y:+.4f} | Sharpe={my['sharpe']:+.2f} | CumRet={my['cum_ret']:+.2%} | MDD={my['max_dd']:.1%} | BH={mb['cum_ret']:+.2%}")

    quarterly = {}
    q_labels = pr.index.to_period("Q")
    for q in sorted(q_labels.unique()):
        mq = q_labels == q
        sq = pr.loc[mq]
        sb = bhr.loc[mq]
        r_q = float(np.exp(sq.sum()) - 1.0)
        b_q = float(np.exp(sb.sum()) - 1.0)
        sh_q = compute_series_metrics(sq)["sharpe"] if len(sq) >= 10 else 0.0
        quarterly[str(q)] = {"cum_ret": r_q, "bh_cum_ret": b_q, "sharpe": sh_q, "n_days": int(len(sq))}
        print(f"    {str(q):6s} ({len(sq):2d}d) | Ret={r_q:+.2%} | BH={b_q:+.2%} | Sh={sh_q:+.2f}")
    report["yearly"] = yearly
    report["quarterly"] = quarterly

    # ── 3. Alpha/Beta, Demeaned check & Long/Short leg attribution ───────────
    ab = _alpha_beta_stats(pr, bhr)
    dm_res = backtest_panel_signals(
        d_te, a_te, p_nn, fwd_te, cost_rt=config.ROUND_TRIP_COST,
        mode=policy["mode"], deadband=float(policy["deadband"]),
        demean=True, pred_mean=float(policy["pred_mean"]), pred_std=float(policy["pred_std"]),
        rebalance_tod=policy.get("rebalance_tod", config.REBALANCE_TOD),
        return_series=True,
    )
    dm_ab = _alpha_beta_stats(dm_res["port_returns"], dm_res["bh_returns"])

    # Long vs Short leg attribution (gross)
    df11 = pd.DataFrame({"date": d_te, "asset": a_te, "fwd": fwd_te})
    df11 = df11.loc[df11["date"].dt.strftime("%H:%M") == policy.get("rebalance_tod", config.REBALANCE_TOD)]
    rmat_raw = df11.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").sort_index()
    rmat_raw = rmat_raw.reindex(index=pos_df.index, columns=pos_df.columns)
    active = rmat_raw.notna().sum(axis=1).clip(lower=1)
    rmat = rmat_raw.fillna(0.0)
    pos_l = pos_df.clip(lower=0.0)
    pos_s = pos_df.clip(upper=0.0)
    long_leg = (pos_l * rmat).sum(axis=1) / active
    short_leg = (pos_s * rmat).sum(axis=1) / active

    print("\n[3] ALPHA / BETA DECOMPOSITION & LONG/SHORT LEGS (net 4 bps)")
    print(f"  Raw policy  | AnnAlpha={ab['alpha_ann']:+.2%} | Beta={ab['beta']:+.3f} | t={ab['t_stat']:+.2f} (p={ab['p_value']:.4f}) | R²={ab['r2']:.3f} | IR={ab['ir']:+.2f}")
    print(
        f"  Demeaned    | Sharpe={dm_res['metrics']['sharpe']:+.2f} | AnnRet={dm_res['metrics']['ann_ret']:+.2%} | "
        f"MDD={dm_res['metrics']['max_dd']:.1%} | L={dm_res['metrics']['long_pct']:.0%} | "
        f"AnnAlpha={dm_ab['alpha_ann']:+.2%} | Beta={dm_ab['beta']:+.3f} | t={dm_ab['t_stat']:+.2f}"
    )
    print(f"  Gross legs  | Long contribution={long_leg.mean()*252:+.2%}/yr | Short contribution={short_leg.mean()*252:+.2%}/yr")
    report["alpha_beta_raw"] = ab
    report["alpha_beta_demeaned"] = dm_ab
    report["demeaned_metrics"] = dm_res["metrics"]
    report["long_leg_ann_gross"] = float(long_leg.mean() * 252)
    report["short_leg_ann_gross"] = float(short_leg.mean() * 252)

    # ── 4. Liquid tradable futures subset + cost sensitivity ─────────────────
    m_liq = np.isin(a_te, LIQUID_FUTURES)
    liq_assets = sorted(np.unique(a_te[m_liq]).tolist())
    print(f"\n[4] LIQUID FUTURES SUBSET ({liq_assets})")
    liq_res = backtest_panel_signals(
        d_te[m_liq], a_te[m_liq], p_nn[m_liq], fwd_te[m_liq],
        cost_rt=config.ROUND_TRIP_COST,
        rebalance_tod=policy.get("rebalance_tod", config.REBALANCE_TOD),
        **pol_kwargs,
    )["metrics"]
    liq_cs = cost_sensitivity_table(d_te[m_liq], a_te[m_liq], p_nn[m_liq], fwd_te[m_liq], policy)
    print(f"  4-asset EW (4 bps): IC={safe_corr(p_nn[m_liq], y_te[m_liq]):+.4f} | Sharpe={liq_res['sharpe']:+.2f} | AnnRet={liq_res['ann_ret']:+.2%} | MDD={liq_res['max_dd']:.1%} | BH={liq_res['bh_sharpe']:+.2f}")
    print("  Cost grid: " + " | ".join(f"{r['cost_bps']:.0f}bp: Sh={r['sharpe']:+.2f} ({r['ann_ret']:+.1%})" for r in liq_cs))
    report["liquid_subset"] = {"assets": liq_assets, "metrics": liq_res, "cost_sensitivity": liq_cs}

    # ── 5. Seed-by-seed held-out test check ──────────────────────────────────
    print("\n[5] PER-SEED TEST CONSISTENCY")
    seed_rows = []
    for sid, sp in zip(seed_ids, seed_preds):
        ic_s = safe_corr(sp, y_te)
        rk_s = safe_rank_corr(sp, y_te)
        ms = backtest_panel_signals(
            d_te, a_te, sp, fwd_te, cost_rt=config.ROUND_TRIP_COST,
            mode="sign", deadband=0.0, demean=False, pred_mean=0.0, pred_std=1.0,
            rebalance_tod=policy.get("rebalance_tod", config.REBALANCE_TOD),
        )["metrics"]
        seed_rows.append({"seed": sid, "ic": ic_s, "rank_ic": rk_s, "raw_sign_sharpe": ms["sharpe"], "ann_ret": ms["ann_ret"]})
        print(f"  seed={sid} | IC={ic_s:+.4f} | RankIC={rk_s:+.4f} | RawSign Sh={ms['sharpe']:+.2f} | AnnRet={ms['ann_ret']:+.2%}")
    report["per_seed"] = seed_rows

    # ── 6. Signal orthogonality vs Ridge & HGB ───────────────────────────────
    print("\n[6] SIGNAL ORTHOGONALITY & INCREMENTAL VALUE (OLS on y_test)")
    models_map = {"lpatchtst": p_nn, "ridge": p_ridge}
    if p_hgb is not None:
        models_map["hgb"] = p_hgb
    corrs = {}
    keys = list(models_map.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            c = safe_corr(models_map[keys[i]], models_map[keys[j]])
            corrs[f"{keys[i]}_vs_{keys[j]}"] = c
            print(f"  corr({keys[i]}, {keys[j]}) = {c:+.4f}")
    inc = _ols_incremental_tstats(y_te, models_map)
    for k, v in inc.items():
        print(f"  OLS incremental {k:10s}: coef={v['coef']:+.5f}  t_stat={v['t_stat']:+.2f}")
    report["model_correlations"] = corrs
    report["ols_incremental"] = inc

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved stress test report -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test saved LPatchTST bundle")
    parser.add_argument("--bundle", default=config.MODEL_BUNDLE_PATH)
    parser.add_argument("--hgb", default=config.HGB_MODEL_PATH)
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--out", default=os.path.join(config.RESULTS_DIR, "stress_test.json"))
    args = parser.parse_args()
    run_stress_test(bundle_path=args.bundle, hgb_path=args.hgb, data_dir=args.data_dir, out_path=args.out)


if __name__ == "__main__":
    main()
