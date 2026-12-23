"""Family-Slot Specialist Desk: strictly unseen Aug-Dec 2026 TV out-of-time evaluation.

Loads ALL trained artifacts:
  - models/specialists_bundle.pt  (Ridge_v4, 3s TabM_v3, 3s TabM_v4, 3s MASTER_lite, 3s MomentumTCN, 3s TimeMixer_lite)
  - models/specialists_trees.pkl  (HGB_v3, catboost_v3, catboost_v4, lightgbm_v3, lightgbm_v4)
  - models/lpatchtst_bundle.pt    (Run 04 3s LPatchTST)

Evaluates on tv_eval/fetched/*.csv (100% unseen! Training ended 2026-04-08).
Uses causal `open[t+1] -> next-rebalance open` returns at 5.7 bps RT NSE futures cost.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_DIR = os.path.dirname(_THIS_DIR)
_REPO_ROOT = os.path.dirname(_CORE_DIR)
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from backtest_engine import compute_series_metrics  # noqa: E402
from data_loader import AssetSeries, FeatureScaler, load_asset_panel  # noqa: E402
from model import LPatchTST  # noqa: E402
from specialists.extra_features import augment_panel_with_extra_features  # noqa: E402
from specialists.neural_models import MASTERLite, MomentumTCN, TimeMixerLite  # noqa: E402
from specialists.tabular_models import _TabMLite  # noqa: E402

warnings.filterwarnings("ignore")

COST_RT_REAL = 0.00057  # 5.7 bps realistic NSE futures round-trip cost


def _safe_ic(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _apply_vt(r: pd.Series, target_vol: float = 0.12, win: int = 20) -> pd.Series:
    rv = r.rolling(win, min_periods=10).std().shift(1) * np.sqrt(252.0)
    sc = (target_vol / (rv + 1e-8)).clip(lower=0.25, upper=1.50).fillna(1.0)
    return r * sc


def load_all_desk_artifacts(
    spec_bundle_path: str = os.path.join(_REPO_ROOT, "models", "specialists_bundle.pt"),
    trees_path: str = os.path.join(_REPO_ROOT, "models", "specialists_trees.pkl"),
    lpatch_path: str = os.path.join(_REPO_ROOT, "models", "lpatchtst_bundle.pt"),
    device: torch.device | None = None,
) -> dict:
    device = device or torch.device("cpu")
    sb = torch.load(spec_bundle_path, map_location="cpu", weights_only=True)
    sc3 = FeatureScaler.from_dict(sb["scaler_v3"])
    sc4 = FeatureScaler.from_dict(sb["scaler_v4"])

    f3, f4 = len(sb["base_cols"]), len(sb["aug_cols"])
    tabm_v3 = []
    for sd in sb["tabm_v3_state_dicts"]:
        m = _TabMLite(f3, hidden=64, k=8, dropout=0.35).to(device).eval()
        m.load_state_dict(sd, strict=True)
        tabm_v3.append(m)

    tabm_v4 = []
    for sd in sb["tabm_v4_state_dicts"]:
        m = _TabMLite(f4, hidden=64, k=8, dropout=0.35).to(device).eval()
        m.load_state_dict(sd, strict=True)
        tabm_v4.append(m)

    masters = []
    for sd in sb["master_state_dicts"]:
        m = MASTERLite(f4, int(sb["master_mkt_dim"]), d_model=32, n_heads=4, n_layers=2, dropout=0.35).to(device).eval()
        m.load_state_dict(sd, strict=True)
        masters.append(m)

    tcns = []
    for sd in sb["tcn_state_dicts"]:
        m = MomentumTCN(f4, channels=24, dilations=(1, 3, 9, 27), dropout=0.35).to(device).eval()
        m.load_state_dict(sd, strict=True)
        tcns.append(m)

    mixers = []
    for sd in sb["timemixer_state_dicts"]:
        m = TimeMixerLite(f3, scales=(4, 13, 65, 260), hidden=24, dropout=0.40).to(device).eval()
        m.load_state_dict(sd, strict=True)
        mixers.append(m)

    trees = {}
    if trees_path and os.path.isfile(trees_path):
        with open(trees_path, "rb") as f:
            trees = pickle.load(f).get("models", {})

    lpatch_models, lpatch_bundle, lpatch_sc = [], None, None
    if lpatch_path and os.path.isfile(lpatch_path):
        lpatch_bundle = torch.load(lpatch_path, map_location="cpu", weights_only=True)
        mcfg = lpatch_bundle["model_config"]
        lpatch_sc = FeatureScaler.from_dict(lpatch_bundle["scaler"])
        for sd in lpatch_bundle["state_dicts"]:
            m = LPatchTST.from_config_dict(mcfg).to(device).eval()
            m.load_state_dict(sd, strict=True)
            lpatch_models.append(m)

    return {
        "device": device,
        "sb": sb,
        "sc3": sc3,
        "sc4": sc4,
        "tabm_v3": tabm_v3,
        "tabm_v4": tabm_v4,
        "masters": masters,
        "tcns": tcns,
        "mixers": mixers,
        "trees": trees,
        "lpatch_models": lpatch_models,
        "lpatch_bundle": lpatch_bundle,
        "lpatch_sc": lpatch_sc,
    }


@torch.no_grad()
def score_panel_all_models(
    base_assets: list[AssetSeries],
    base_cols: list[str],
    desk: dict,
) -> tuple[dict[str, dict[str, pd.Series]], list[AssetSeries], list[str]]:
    """Return `preds[model_name][asset_name] = Series(index=dates)` strictly causally."""
    device = desk["device"]
    sb = desk["sb"]
    sc3, sc4 = desk["sc3"], desk["sc4"]
    aug_assets, aug_cols, _ = augment_panel_with_extra_features(base_assets, base_cols)
    assert base_cols == sb["base_cols"], "base_cols mismatch"
    assert aug_cols == sb["aug_cols"], "aug_cols mismatch"

    model_names = ["Ridge_v4", "TabM_v3", "TabM_v4", "MASTER_lite", "MomentumTCN", "TimeMixer_lite"]
    for tname in desk["trees"]:
        model_names.append(tname)
    if desk["lpatch_models"]:
        model_names.append("LPatchTST")
    preds: dict[str, dict[str, pd.Series]] = {m: {} for m in model_names}

    rc = np.asarray(sb["ridge_v4"]["coef"], dtype=np.float64)
    ri = float(sb["ridge_v4"]["intercept"])

    # 1. Per-asset models
    for a3, a4 in zip(base_assets, aug_assets):
        idx = a3.dates
        X3 = sc3.transform(a3.features)
        X4 = sc4.transform(a4.features)
        X3_t = torch.from_numpy(X3).to(device)
        X4_t = torch.from_numpy(X4).to(device)

        preds["Ridge_v4"][a3.name] = pd.Series(X4 @ rc + ri, index=idx)

        p_t3 = np.mean([m(X3_t).mean(dim=1).cpu().numpy() for m in desk["tabm_v3"]], axis=0)
        preds["TabM_v3"][a3.name] = pd.Series(p_t3, index=idx)
        p_t4 = np.mean([m(X4_t).mean(dim=1).cpu().numpy() for m in desk["tabm_v4"]], axis=0)
        preds["TabM_v4"][a3.name] = pd.Series(p_t4, index=idx)

        for tname, tinfo in desk["trees"].items():
            Xt = X3 if tinfo["feat_set"] == "v3" else X4
            preds[tname][a3.name] = pd.Series(tinfo["model"].predict(Xt), index=idx)

        # Left-padded sequence window gather helper
        def _seq_infer(X_np: np.ndarray, seq_len: int, fn):
            T, Fd = X_np.shape
            pl = seq_len - 1
            xp = np.zeros((pl + T, Fd), dtype=np.float32)
            xp[pl:] = X_np
            mp = np.zeros(pl + T, dtype=bool)
            mp[:pl] = True
            xt = torch.from_numpy(xp).to(device)
            mt = torch.from_numpy(mp).to(device)
            offs = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)
            out = []
            for s in range(0, T, 512):
                e = min(s + 512, T)
                bi = torch.arange(pl + s, pl + e, device=device, dtype=torch.long)
                win = bi.unsqueeze(1) + offs.unsqueeze(0)
                out.append(fn(xt[win], mt[win]))
            return np.concatenate(out, axis=0)

        p_tcn = _seq_infer(
            X4, int(sb["tcn_seq_len"]),
            lambda xb, mb: np.mean([m(xb).cpu().numpy() for m in desk["tcns"]], axis=0),
        )
        preds["MomentumTCN"][a3.name] = pd.Series(p_tcn, index=idx)

        p_mix = _seq_infer(
            X3, int(sb["timemixer_seq_len"]),
            lambda xb, mb: np.mean([m(xb)[0].cpu().numpy() for m in desk["mixers"]], axis=0),
        )
        preds["TimeMixer_lite"][a3.name] = pd.Series(p_mix, index=idx)

        if desk["lpatch_models"]:
            lb = desk["lpatch_bundle"]
            p_idx = lb["horizons"].index(int(lb["primary_horizon"]))
            Xl = desk["lpatch_sc"].transform(a3.features)
            seq_l = int(lb["model_config"]["seq_len"])

            def _lp_fn(xb, mb):
                mb_arg = mb if bool(mb[:, 0].any().item()) else None
                return np.mean([m(xb, key_padding_mask=mb_arg)["mu"][:, p_idx].cpu().numpy() for m in desk["lpatch_models"]], axis=0)

            preds["LPatchTST"][a3.name] = pd.Series(_seq_infer(Xl, seq_l, _lp_fn), index=idx)

    # 2. Cross-sectional MASTER_lite across all active indices at each timestamp t
    mkt_names = ["mkt_ret_1", "mkt_ret_4", "mkt_ret_13", "mkt_ret_65", "mkt_breadth_13", "mkt_vol_z", "xs_disp_13"]
    mkt_idxs = [aug_cols.index(c) for c in mkt_names]
    all_ts = sorted({ts for a in aug_assets for ts in a.dates})
    ts_row = {ts: i for i, ts in enumerate(all_ts)}
    T_u, A, Fd = len(all_ts), len(aug_assets), len(aug_cols)
    X = np.zeros((T_u, A, Fd), dtype=np.float32)
    V = np.zeros((T_u, A), dtype=bool)
    for ai, a in enumerate(aug_assets):
        rows = np.array([ts_row[t] for t in a.dates], dtype=np.int64)
        X[rows, ai] = sc4.transform(a.features)
        V[rows, ai] = True
    denom = np.maximum(V.sum(axis=1, keepdims=True), 1).astype(np.float32)
    M = (X[:, :, mkt_idxs] * V[:, :, None]).sum(axis=1) / denom

    Xt = torch.from_numpy(X).to(device)
    Mt = torch.from_numpy(M).to(device)
    Vt = torch.from_numpy(V).to(device)
    p_grid = np.mean([m(Xt, Mt, Vt).cpu().numpy() for m in desk["masters"]], axis=0)
    for ai, a in enumerate(aug_assets):
        rows = np.array([ts_row[t] for t in a.dates], dtype=np.int64)
        preds["MASTER_lite"][a.name] = pd.Series(p_grid[rows, ai], index=a.dates)

    return preds, aug_assets, aug_cols


def build_family_slots(preds_z: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Aggregate models into 7 balanced family slots (zero double-counting)."""
    slots = {}
    if "Ridge_v4" in preds_z:
        slots["Linear"] = preds_z["Ridge_v4"]
    tree_m = [k for k in ("catboost_v4", "hgb_v3") if k in preds_z]
    if tree_m:
        slots["Tree"] = sum(preds_z[k] for k in tree_m) / float(len(tree_m))
    tabm_m = [k for k in ("TabM_v3", "TabM_v4") if k in preds_z]
    if tabm_m:
        slots["TabM"] = sum(preds_z[k] for k in tabm_m) / float(len(tabm_m))
    if "MASTER_lite" in preds_z:
        slots["CrossSec"] = preds_z["MASTER_lite"]
    if "MomentumTCN" in preds_z:
        slots["TurningPt"] = preds_z["MomentumTCN"]
    if "TimeMixer_lite" in preds_z:
        slots["MultiScale"] = preds_z["TimeMixer_lite"]
    if "LPatchTST" in preds_z:
        slots["PatchSeq"] = preds_z["LPatchTST"]
    return slots


def _rebal_returns_matrix(assets: list[AssetSeries], start_date: str, end_date: str, tod: str = "11:15") -> pd.DataFrame:
    """Exact next-rebalance executable open-to-open log returns (`open[t+1] -> open[t_next+1]`)."""
    s_ts = pd.Timestamp(start_date)
    e_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    cols = {}
    for a in assets:
        # Map date -> next-bar open price
        o = a.open
        idx = a.dates
        sig_pos = [i for i, ts in enumerate(idx) if s_ts <= ts <= e_ts and ts.strftime("%H:%M") == tod and i + 1 < len(idx)]
        rets = {}
        for k in range(len(sig_pos) - 1):
            i0, i1 = sig_pos[k], sig_pos[k + 1]
            rets[idx[i0]] = float(np.log(o[i1 + 1] / o[i0 + 1]))
        cols[a.name] = pd.Series(rets)
    return pd.DataFrame(cols).sort_index()


def main() -> None:
    csv_files = sorted(glob.glob(os.path.join(_REPO_ROOT, "tv_eval", "fetched", "*.csv")))
    if not csv_files:
        raise FileNotFoundError("No fetched CSVs found in tv_eval/fetched/.")
    print(f"Loading {len(csv_files)} unseen TradingView CSVs…")
    base_assets, base_cols = load_asset_panel(csv_files, horizons=config.HORIZONS, include_targets=True)
    for a in base_assets:
        print(f"  {a.name:28s}: {len(a.dates):4d} valid bars ({a.dates[0]} -> {a.dates[-1]})")

    desk = load_all_desk_artifacts()
    preds_raw, _, _ = score_panel_all_models(base_assets, base_cols, desk)
    model_names = list(preds_raw.keys())

    start_date, end_date, tod = "2026-08-01", "2026-12-31", "11:15"
    rmat = _rebal_returns_matrix(base_assets, start_date, end_date, tod=tod)
    eval_days = rmat.index
    active = rmat.notna().sum(axis=1).clip(lower=1)
    bh_r = rmat.fillna(0.0).sum(axis=1) / active
    bh_m = compute_series_metrics(bh_r)

    # Pre-August strictly causal warmup standardization (NO peeking Aug-Dec 2026!)
    p_z, p_d = {}, {}
    p_raw_m = {}
    for m in model_names:
        full_mat = pd.DataFrame({a.name: preds_raw[m][a.name] for a in base_assets}).sort_index()
        warm = full_mat.loc[full_mat.index < pd.Timestamp(start_date)]
        warm_vals = warm.to_numpy().ravel()
        warm_vals = warm_vals[np.isfinite(warm_vals)]
        mu = float(np.mean(warm_vals)) if len(warm_vals) > 20 else 0.0
        sd = max(float(np.std(warm_vals)), 1e-4) if len(warm_vals) > 20 else 1.0
        eval_mat = full_mat.reindex(eval_days)
        p_raw_m[m] = eval_mat
        p_z[m] = eval_mat / sd
        p_d[m] = (eval_mat - mu) / sd  # strictly pre-Aug demeaned!

    def _eval_mat(mat: pd.DataFrame, label: str, extra_dict: dict | None = None) -> dict:
        pos = np.sign(mat).fillna(0.0)
        turn = pos.diff().abs().fillna(pos.abs()) * 0.5
        net_mat = pos * rmat.fillna(0.0) - turn * COST_RT_REAL
        pr = net_mat.sum(axis=1) / active
        mt = compute_series_metrics(pr)
        vt = compute_series_metrics(_apply_vt(pr, 0.12, 20))
        ic = _safe_ic(mat.to_numpy().ravel(), rmat.to_numpy().ravel())
        lp = float((pos > 0).sum().sum() / max(int(rmat.notna().sum().sum()), 1))
        print(
            f"  {label:28s} | IC={ic:+.4f} | Cum={mt['cum_ret']:+.2%} Ann={mt['ann_ret']:+.2%} "
            f"Sh={mt['sharpe']:+.2f} MDD={mt['max_dd']:.1%} L={lp:.0%} | VT12 Sh={vt['sharpe']:+.2f} MDD={vt['max_dd']:.1%}"
        )
        out = {
            "ic": round(ic, 4), "cum_ret": round(mt["cum_ret"], 4), "ann_ret": round(mt["ann_ret"], 4),
            "sharpe": round(mt["sharpe"], 3), "max_dd": round(mt["max_dd"], 4), "long_pct": round(lp, 3),
            "vt12_sharpe": round(vt["sharpe"], 3), "vt12_mdd": round(vt["max_dd"], 4),
        }
        if extra_dict:
            out.update(extra_dict)
        return out

    print(f"\n{'=' * 106}")
    print(f"UNSEEN AUG-DEC 2026 OUT-OF-TIME ({len(base_assets)} indices, {len(eval_days)} days, 11:15 exact next-day open, 5.7 bps RT)")
    print(f"{'=' * 106}")
    indiv = {}
    for m in model_names:
        indiv[m] = _eval_mat(p_raw_m[m], m)
    print(f"  {'Buy & Hold (EW 5)':28s} | {'':10s} | Cum={bh_m['cum_ret']:+.2%} Ann={bh_m['ann_ret']:+.2%} Sh={bh_m['sharpe']:+.2f} MDD={bh_m['max_dd']:.1%}")

    print("\n--- Pre-Aug Demeaned Check (strictly causal mu/std from May-Jul 2026) ---")
    indiv_dm = {}
    for m in ("MASTER_lite", "LPatchTST", "catboost_v4", "TabM_v4", "Ridge_v4", "TimeMixer_lite"):
        if m in p_d:
            indiv_dm[m] = _eval_mat(p_d[m], f"{m} (dm)")

    print("\n--- Family-Slot & Specialist Desk Ensembles ---")
    slots_z = build_family_slots(p_z)
    slots_d = build_family_slots(p_d)
    desk7_z = sum(slots_z.values()) / float(len(slots_z))
    desk7_d = sum(slots_d.values()) / float(len(slots_d))
    desk6_z = sum(v for k, v in slots_z.items() if k != "PatchSeq") / float(len(slots_z) - 1)
    ew_ortho6 = sum(p_z[k] for k in ("Ridge_v4", "TabM_v3", "catboost_v3", "MASTER_lite", "MomentumTCN", "TimeMixer_lite") if k in p_z) / 6.0

    ensembles = {
        "family_desk_7_rawz": _eval_mat(desk7_z, "Family-Slot Desk (7, raw-z)"),
        "family_desk_7_dm": _eval_mat(desk7_d, "Family-Slot Desk (7, dm)"),
        "family_desk_6_no_lp": _eval_mat(desk6_z, "Family Desk w/o LP (6)"),
        "ew_wfv_winner_6": _eval_mat(ew_ortho6, "WFV Winner EW (6, raw-z)"),
    }

    # Per-asset breakdown for Family-Slot Desk (7, raw-z) & LPatchTST
    print("\n--- Per-Asset Aug-Dec 2026 Breakdown (Family-Slot Desk 7 vs LPatchTST vs BH) ---")
    per_asset = {}
    for col in rmat.columns:
        rv = rmat[col].dropna()
        pv = desk7_z[col].reindex(rv.index).fillna(0.0)
        pos_d = np.sign(pv)
        turn_d = pos_d.diff().abs().fillna(pos_d.abs()) * 0.5
        ret_d = pos_d * rv - turn_d * COST_RT_REAL
        md = compute_series_metrics(ret_d)
        mb = compute_series_metrics(rv)
        pos_l = np.sign(p_z["LPatchTST"][col].reindex(rv.index).fillna(0.0)) if "LPatchTST" in p_z else pos_d
        ml = compute_series_metrics(pos_l * rv - pos_l.diff().abs().fillna(pos_l.abs()) * 0.5 * COST_RT_REAL)
        per_asset[col] = {
            "desk7_cum": round(md["cum_ret"], 4), "desk7_sh": round(md["sharpe"], 3),
            "desk7_ic": round(_safe_ic(pv.to_numpy(), rv.to_numpy()), 4),
            "lp_sh": round(ml["sharpe"], 3), "bh_cum": round(mb["cum_ret"], 4), "bh_sh": round(mb["sharpe"], 3),
        }
        print(f"  {col:26s} | Desk7={md['cum_ret']:+.2%} (Sh {md['sharpe']:+.2f}, IC {per_asset[col]['desk7_ic']:+.3f}) | LP Sh={ml['sharpe']:+.2f} | BH={mb['cum_ret']:+.2%} (Sh {mb['sharpe']:+.2f})")

    # Monthly breakdown for Family-Slot Desk (7)
    print("\n--- Monthly Breakdown (Family-Slot Desk 7 vs Buy & Hold) ---")
    pos_all = np.sign(desk7_z).fillna(0.0)
    pr_desk = (pos_all * rmat.fillna(0.0) - pos_all.diff().abs().fillna(pos_all.abs()) * 0.5 * COST_RT_REAL).sum(axis=1) / active
    monthly = {}
    for mon, g in pr_desk.groupby(pr_desk.index.to_period("M")):
        bg = bh_r.reindex(g.index)
        mr, br = float(np.exp(g.sum()) - 1.0), float(np.exp(bg.sum()) - 1.0)
        monthly[str(mon)] = {"desk7": round(mr, 4), "bh": round(br, 4)}
        print(f"  {str(mon):7s} ({len(g):2d}d) | Desk7={mr:+.2%} | BH={br:+.2%}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "aug_dec_2026_specialist_desk.json")
    with open(out_path, "w") as f:
        json.dump({
            "assets": [a.name for a in base_assets], "n_days": len(eval_days), "cost_rt_bps": COST_RT_REAL * 1e4,
            "bh": {"cum_ret": round(bh_m["cum_ret"], 4), "sharpe": round(bh_m["sharpe"], 3), "max_dd": round(bh_m["max_dd"], 4)},
            "individual": indiv, "individual_demeaned": indiv_dm,
            "ensembles": ensembles, "per_asset": per_asset, "monthly": monthly,
        }, f, indent=2)
    print(f"\nSaved unseen Aug-Dec 2026 report -> {out_path}")


if __name__ == "__main__":
    main()
