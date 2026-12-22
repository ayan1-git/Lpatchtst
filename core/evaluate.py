"""Strictly held-out test evaluation using the self-contained model bundle.

Zero hardcoded feature counts, zero val==test leakage, exact same scaler and
feature order saved during training.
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
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

import config
from backtest_engine import backtest_panel_signals, compute_series_metrics, cost_sensitivity_table
from data_loader import (
    FeatureScaler,
    PanelSequenceDataset,
    build_scaled_asset_tensors,
    build_split_indices,
    collect_tabular_slice,
    load_asset_panel,
)
from features import FeatureConfig, FeatureEngineer
from model import LPatchTST


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or a[m].std() < 1e-12 or b[m].std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _safe_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return 0.0
    v = spearmanr(a[m], b[m]).statistic
    return 0.0 if not np.isfinite(v) else float(v)


def _predict_bundle(bundle: dict, feat_tensors, tgt_tensors, indices, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mcfg = bundle["model_config"]
    ds = PanelSequenceDataset(feat_tensors, tgt_tensors, indices, seq_len=mcfg["seq_len"], feature_noise_std=0.0)
    loader = DataLoader(ds, batch_size=config.EVAL_BATCH_SIZE, shuffle=False, num_workers=0)

    mu_sum = std_sum = prob_sum = None
    for sd in bundle["state_dicts"]:
        model = LPatchTST.from_config_dict(mcfg).to(device)
        model.load_state_dict(sd, strict=True)
        model.eval()
        mus, stds, probs = [], [], []
        with torch.no_grad():
            for x, _, pad_mask in loader:
                out = model(x.to(device), key_padding_mask=pad_mask.to(device))
                mus.append(out["mu"].float().cpu().numpy())
                stds.append(torch.exp(out["log_std"].float()).cpu().numpy())
                probs.append(torch.sigmoid(out["dir_logit"].float()).cpu().numpy())
        mu_a = np.concatenate(mus, axis=0)
        sd_a = np.concatenate(stds, axis=0)
        pr_a = np.concatenate(probs, axis=0)
        mu_sum = mu_a if mu_sum is None else mu_sum + mu_a
        std_sum = sd_a if std_sum is None else std_sum + sd_a
        prob_sum = pr_a if prob_sum is None else prob_sum + pr_a

    k = float(len(bundle["state_dicts"]))
    return mu_sum / k, std_sum / k, prob_sum / k


def evaluate(bundle_path: str = config.MODEL_BUNDLE_PATH, data_dir: str = config.DATA_DIR) -> dict:
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Run `python core/train.py` first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    feat_cols = bundle["feature_cols"]
    horizons = bundle["horizons"]
    primary_h = int(bundle["primary_horizon"])
    primary_idx = horizons.index(primary_h)
    scaler = FeatureScaler.from_dict(bundle["scaler"])
    split_dates = bundle["split_dates"]

    data_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    fe = FeatureEngineer(FeatureConfig())
    if fe.feature_columns != feat_cols:
        raise ValueError(
            f"Feature column mismatch between current FeatureEngineer ({len(feat_cols)} expected vs {len(fe.feature_columns)} built)."
        )

    assets, _ = load_asset_panel(data_files, fe=fe, horizons=horizons, include_targets=True)
    te_idx = build_split_indices(assets, start_date=split_dates["test_start"], stride=1, require_targets=True)
    if len(te_idx) == 0:
        raise RuntimeError(f"No held-out test rows on/after {split_dates['test_start']}.")

    X_te, y_te_all, fwd_te_all, d_te, a_te = collect_tabular_slice(assets, te_idx, scaler=scaler)
    y_te = y_te_all[:, primary_idx]
    fwd_te = fwd_te_all[:, primary_idx]

    feat_tensors, tgt_tensors = build_scaled_asset_tensors(assets, scaler)
    mu_raw, std_raw, prob_raw = _predict_bundle(bundle, feat_tensors, tgt_tensors, te_idx, device)

    # Align predictions identically to collect_tabular_slice
    a_ids = te_idx[:, 0]
    bars = te_idx[:, 1]
    pos_order = [np.flatnonzero(a_ids == a_idx) for a_idx in np.unique(a_ids)]
    cat_pos = np.concatenate(pos_order)
    date_parts = [assets[int(a_idx)].dates[bars[a_ids == a_idx]] for a_idx in np.unique(a_ids)]
    dates_g = pd.DatetimeIndex(np.concatenate([d.values for d in date_parts]))
    s_order = np.argsort(dates_g.values, kind="stable")
    idx_map = cat_pos[s_order]
    assert np.array_equal(dates_g[s_order].values, d_te.values), "Date alignment mismatch!"
    mu_te = mu_raw[idx_map]
    std_te = std_raw[idx_map]
    prob_te = prob_raw[idx_map]

    p_nn = mu_te[:, primary_idx]
    ridge_coef = np.asarray(bundle["ridge"]["coef"], dtype=np.float64)
    ridge_int = float(bundle["ridge"]["intercept"])
    p_ridge = X_te @ ridge_coef + ridge_int

    blend_w = bundle["blend_weights"]
    ref_stds = bundle["blend_ref_stds"]
    preds_map = {"lpatchtst": p_nn, "ridge": p_ridge}
    # Optional standalone HGB baseline report
    res_hgb = None
    p_hgb = None
    if os.path.exists(config.HGB_MODEL_PATH):
        with open(config.HGB_MODEL_PATH, "rb") as f:
            hgb_pack = pickle.load(f)
        if hgb_pack.get("feature_cols") == feat_cols:
            p_hgb = hgb_pack["model"].predict(X_te)
            preds_map["hgb"] = p_hgb
            pol_h = bundle.get("policy_hgb") or {"mode": "sign", "deadband": 0.0, "demean": False, "pred_mean": 0.0, "pred_std": 1.0, "rebalance_tod": config.REBALANCE_TOD}
            res_hgb = backtest_panel_signals(
                d_te, a_te, p_hgb, fwd_te,
                cost_rt=config.ROUND_TRIP_COST,
                mode=pol_h["mode"], deadband=pol_h["deadband"], demean=pol_h["demean"],
                pred_mean=pol_h["pred_mean"], pred_std=pol_h["pred_std"],
                rebalance_tod=pol_h.get("rebalance_tod", config.REBALANCE_TOD),
                return_series=True,
            )
        else:
            print("WARNING: hgb_baseline.pkl feature_cols mismatch — excluding HGB.")
    elif "hgb" in blend_w:
        print(f"WARNING: {config.HGB_MODEL_PATH} missing — renormalizing blend without HGB.")
    active_w = {k: float(w) for k, w in blend_w.items() if k in preds_map and w > 0}
    w_sum = sum(active_w.values()) or 1.0
    p_blend = sum((w / w_sum) * (preds_map[k] / ref_stds[k]) for k, w in active_w.items())

    policy_nn = bundle["policy"]
    policy_ridge = bundle["policy_ridge"]
    policy_blend = bundle["policy_blend"]

    print("\n" + "=" * 86)
    print(f"HELD-OUT TEST EVALUATION (test_start >= {split_dates['test_start']}, H={primary_h} bars, n={len(y_te):,})")
    print("=" * 86)

    # Multi-horizon IC diagnostics for LPatchTST
    print("\nLPatchTST Multi-Horizon Test IC:")
    h_ics = {}
    for j, h in enumerate(horizons):
        ic_j = _safe_corr(mu_te[:, j], y_te_all[:, j])
        rk_j = _safe_rank_corr(mu_te[:, j], y_te_all[:, j])
        dir_acc_j = float(((prob_te[:, j] > 0.5) == (y_te_all[:, j] > 0)).mean())
        h_ics[str(h)] = {"ic": ic_j, "rank_ic": rk_j, "dir_acc": dir_acc_j}
        print(f"  H={h:2d}: IC={ic_j:+.4f} | RankIC={rk_j:+.4f} | DirAcc={dir_acc_j*100:.1f}%")

    # Primary model backtest
    res_nn = backtest_panel_signals(
        d_te, a_te, p_nn, fwd_te,
        cost_rt=config.ROUND_TRIP_COST,
        mode=policy_nn["mode"], deadband=policy_nn["deadband"], demean=policy_nn["demean"],
        pred_mean=policy_nn["pred_mean"], pred_std=policy_nn["pred_std"],
        rebalance_tod=policy_nn.get("rebalance_tod", config.REBALANCE_TOD),
        return_series=True,
    )
    res_ridge = backtest_panel_signals(
        d_te, a_te, p_ridge, fwd_te,
        cost_rt=config.ROUND_TRIP_COST,
        mode=policy_ridge["mode"], deadband=policy_ridge["deadband"], demean=policy_ridge["demean"],
        pred_mean=policy_ridge["pred_mean"], pred_std=policy_ridge["pred_std"],
        rebalance_tod=policy_ridge.get("rebalance_tod", config.REBALANCE_TOD),
        return_series=True,
    )
    res_blend = backtest_panel_signals(
        d_te, a_te, p_blend, fwd_te,
        cost_rt=config.ROUND_TRIP_COST,
        mode=policy_blend["mode"], deadband=policy_blend["deadband"], demean=policy_blend["demean"],
        pred_mean=policy_blend["pred_mean"], pred_std=policy_blend["pred_std"],
        rebalance_tod=policy_blend.get("rebalance_tod", config.REBALANCE_TOD),
        return_series=True,
    )

    # Zero-tuned-policy raw sign check for LPatchTST (guards against policy overfitting)
    raw_nn_m = backtest_panel_signals(
        d_te, a_te, p_nn, fwd_te,
        cost_rt=config.ROUND_TRIP_COST, mode="sign", deadband=0.0, demean=False,
        pred_mean=0.0, pred_std=1.0, rebalance_tod=config.REBALANCE_TOD,
    )["metrics"]

    print(f"\nPortfolio Test Metrics (cost={config.ROUND_TRIP_COST*1e4:.1f} bps, rebal={config.REBALANCE_TOD}):")
    rows_to_print = [
        ("LPatchTST", p_nn, res_nn["metrics"]),
        ("LPatch(raw)", p_nn, raw_nn_m),
        ("Ridge", p_ridge, res_ridge["metrics"]),
    ]
    if res_hgb is not None and p_hgb is not None:
        rows_to_print.append(("HGB", p_hgb, res_hgb["metrics"]))
    rows_to_print.append(("Blend", p_blend, res_blend["metrics"]))
    for lbl, pred, m in rows_to_print:
        print(
            f"  {lbl:11s} | IC={_safe_corr(pred, y_te):+.4f} RankIC={_safe_rank_corr(pred, y_te):+.4f} | "
            f"Sharpe={m['sharpe']:+.2f} Sortino={m['sortino']:+.2f} AnnRet={m['ann_ret']:+.2%} "
            f"MDD={m['max_dd']:.1%} Turn={m['turnover']:.2f} L={m['long_pct']:.0%} | BH={m['bh_sharpe']:+.2f} ({m['bh_ann_ret']:+.2%})"
        )

    # Cost sensitivity
    cs_nn = cost_sensitivity_table(d_te, a_te, p_nn, fwd_te, policy_nn)
    cs_blend = cost_sensitivity_table(d_te, a_te, p_blend, fwd_te, policy_blend)
    print("\nCost Sensitivity (LPatchTST TEST):")
    for r in cs_nn:
        print(f"  {r['cost_bps']:4.1f} bps | Sharpe={r['sharpe']:+.2f} | AnnRet={r['ann_ret']:+.2%} | MDD={r['max_dd']:.1%}")

    # Per-asset NIFTY 50 & average check
    print("\nPer-Asset TEST IC (LPatchTST):")
    per_asset = {}
    for name in sorted(np.unique(a_te)):
        m_a = a_te == name
        ic_a = _safe_corr(p_nn[m_a], y_te[m_a])
        ba = backtest_panel_signals(
            d_te[m_a], a_te[m_a], p_nn[m_a], fwd_te[m_a],
            cost_rt=config.ROUND_TRIP_COST,
            mode=policy_nn["mode"], deadband=policy_nn["deadband"], demean=policy_nn["demean"],
            pred_mean=policy_nn["pred_mean"], pred_std=policy_nn["pred_std"],
            rebalance_tod=policy_nn.get("rebalance_tod", config.REBALANCE_TOD),
        )["metrics"]
        per_asset[str(name)] = {"ic": ic_a, "sharpe": ba["sharpe"], "bh_sharpe": ba["bh_sharpe"]}
        print(f"  {name:20s}: IC={ic_a:+.4f} | Sharpe={ba['sharpe']:+.2f} | BH={ba['bh_sharpe']:+.2f}")

    # Write results files
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    port_df = pd.DataFrame(
        {
            "date": res_nn["port_returns"].index,
            "lpatchtst_ret": res_nn["port_returns"].values,
            "ridge_ret": res_ridge["port_returns"].reindex(res_nn["port_returns"].index).fillna(0.0).values,
            "blend_ret": res_blend["port_returns"].reindex(res_nn["port_returns"].index).fillna(0.0).values,
            "buy_and_hold_ret": res_nn["bh_returns"].values,
        }
    )
    port_df.to_csv(config.BACKTEST_CSV_PATH, index=False)

    metrics_out = {
        "split": split_dates,
        "primary_horizon": primary_h,
        "test_ic": _safe_corr(p_nn, y_te),
        "test_rank_ic": _safe_rank_corr(p_nn, y_te),
        "horizon_ics": h_ics,
        "lpatchtst": res_nn["metrics"],
        "lpatchtst_raw_sign": raw_nn_m,
        "ridge": res_ridge["metrics"],
        "hgb": res_hgb["metrics"] if res_hgb is not None else None,
        "blend": res_blend["metrics"],
        "blend_weights": blend_w,
        "cost_sensitivity_lpatchtst": cs_nn,
        "cost_sensitivity_blend": cs_blend,
        "per_asset_lpatchtst": per_asset,
    }
    with open(config.TEST_METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)

    print(f"\nSaved metrics  -> {config.TEST_METRICS_PATH}")
    print(f"Saved backtest -> {config.BACKTEST_CSV_PATH}")
    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved LPatchTST bundle on held-out test split")
    parser.add_argument("--bundle", default=config.MODEL_BUNDLE_PATH)
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    args = parser.parse_args()
    evaluate(bundle_path=args.bundle, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
