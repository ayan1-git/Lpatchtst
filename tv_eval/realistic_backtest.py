"""Strictly causal, realistic out-of-time evaluation engine for fetched OHLCV.

Key realism guarantees:
  1. Uses the EXACT trained `LPatchTST` ensemble, `FeatureScaler`, `feature_cols`,
     `Ridge`, optional `HGB`, and `policy` saved in `models/lpatchtst_bundle.pt`.
  2. Strict timestamp-aligned execution:
       - Observe features through close of bar `t` (e.g., `11:15` bar closes `11:45`).
       - Execute position change at `open[t + 1]` (`11:45` open) with adverse slippage.
       - Mark-to-market to the next scheduled rebalance fill open (`open[t_next + 1]`).
  3. Explicit Indian index-futures cost model:
       - Brokerage + exchange/SEBI/GST + stamp duty (buy) + STT (sell) + slippage.
       - Reports both fractional-notional institutional Sharpe AND optional
         whole-lot Rupee PnL simulation (`--capital`, `--lot-size`).
  4. Full diagnostics: multi-model table vs Buy & Hold, multi-slot robustness
     (`10:15..14:15` + 5-slot staggered book), monthly breakdown, alpha/beta,
     long/short leg attribution, cost sensitivity (`0..30 bps`), data-integrity
     audit, and trade-by-trade CSV ledger.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.stats import spearmanr

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CORE_DIR = os.path.join(_REPO_ROOT, "core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import config  # noqa: E402
from backtest_engine import compute_series_metrics  # noqa: E402
from data_loader import FeatureScaler  # noqa: E402
from features import FeatureConfig, FeatureEngineer  # noqa: E402
from model import LPatchTST  # noqa: E402


STAGGER_SLOTS = ["10:15", "11:15", "12:15", "13:15", "14:15"]
DEFAULT_COST_GRID_BPS = [0.0, 4.0, 5.7, 8.0, 10.0, 15.0, 20.0, 30.0]


@dataclass
class FuturesCostModel:
    """Explicit round-trip cost components for NSE index futures (in basis points)."""

    brokerage_rt_bps: float = 1.0      # e.g. flat ₹20/order on ~₹10L+ contract
    exchange_sebi_gst_rt_bps: float = 0.5
    stamp_buy_bps: float = 0.2         # buy leg only
    stt_sell_bps: float = 2.0          # 0.02% NSE futures STT on sell leg
    slippage_rt_bps: float = 2.0       # 1.0 bp/side adverse fill impact

    @property
    def total_rt_bps(self) -> float:
        return (
            self.brokerage_rt_bps
            + self.exchange_sebi_gst_rt_bps
            + self.stamp_buy_bps
            + self.stt_sell_bps
            + self.slippage_rt_bps
        )

    @property
    def total_rt_frac(self) -> float:
        return self.total_rt_bps * 1e-4

    @property
    def slippage_rt_frac(self) -> float:
        return self.slippage_rt_bps * 1e-4

    @property
    def slippage_per_side_frac(self) -> float:
        return 0.5 * self.slippage_rt_frac

    def to_dict(self) -> dict:
        return {
            "brokerage_rt_bps": self.brokerage_rt_bps,
            "exchange_sebi_gst_rt_bps": self.exchange_sebi_gst_rt_bps,
            "stamp_buy_bps": self.stamp_buy_bps,
            "stt_sell_bps": self.stt_sell_bps,
            "slippage_rt_bps": self.slippage_rt_bps,
            "total_rt_bps": self.total_rt_bps,
        }

    @classmethod
    def from_total_rt_bps(cls, total_bps: float) -> "FuturesCostModel":
        """Uniform custom cost override (splits half into fees, half into slippage)."""
        half = float(total_bps) * 0.5
        return cls(
            brokerage_rt_bps=half,
            exchange_sebi_gst_rt_bps=0.0,
            stamp_buy_bps=0.0,
            stt_sell_bps=0.0,
            slippage_rt_bps=half,
        )


def _extract_from_artifacts_zip(target_dir: str, required_names: tuple[str, ...] = ("lpatchtst_bundle.pt", "hgb_baseline.pkl", "best_policy.json")) -> None:
    """Auto-extract missing model artifacts from `lpatchtst_artifacts.zip` in `target_dir`."""
    zip_candidates = [os.path.join(target_dir, "lpatchtst_artifacts.zip")]
    if os.path.isdir(target_dir):
        for fn in sorted(os.listdir(target_dir)):
            if fn.endswith(".zip"):
                p = os.path.join(target_dir, fn)
                if p not in zip_candidates:
                    zip_candidates.append(p)
    for zp in zip_candidates:
        if not os.path.isfile(zp):
            continue
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
                if "lpatchtst_bundle.pt" not in names:
                    continue
                os.makedirs(target_dir, exist_ok=True)
                for req in required_names:
                    dst = os.path.join(target_dir, req)
                    if req in names and not os.path.exists(dst):
                        zf.extract(req, target_dir)
                        print(f"[unzip] Extracted {req} from {zp} -> {dst}")
                return
        except zipfile.BadZipFile:
            continue


def load_artifacts(
    bundle_path: str,
    hgb_path: str | None = None,
    device: torch.device | None = None,
) -> tuple[dict, list[LPatchTST], FeatureScaler, object | None, torch.device]:
    bundle_dir = os.path.dirname(os.path.abspath(bundle_path)) or "."
    if not os.path.exists(bundle_path) or (hgb_path and not os.path.exists(hgb_path)):
        _extract_from_artifacts_zip(bundle_dir)

    if not os.path.exists(bundle_path):
        raise FileNotFoundError(
            f"Bundle not found: {bundle_path}\n"
            "Drop your Kaggle `lpatchtst_artifacts.zip` (or `lpatchtst_bundle.pt` + `hgb_baseline.pkl`) into `models/` "
            "or pass `--bundle /path/to/lpatchtst_bundle.pt`."
        )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    mcfg = bundle["model_config"]
    if "stem_dim" not in mcfg or "feat_drop" not in mcfg:
        print(
            "[warn] Loaded bundle appears to be from an older LPatchTST architecture "
            "(missing stem_dim/feat_drop — likely the local CPU smoke bundle). "
            "For Run 04 results, replace `models/lpatchtst_bundle.pt` with the Kaggle artifact."
        )

    models = []
    for sd in bundle["state_dicts"]:
        m = LPatchTST.from_config_dict(mcfg).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models.append(m)

    scaler = FeatureScaler.from_dict(bundle["scaler"])
    hgb_model = None
    if hgb_path and os.path.exists(hgb_path):
        with open(hgb_path, "rb") as f:
            hp = pickle.load(f)
        if hp.get("feature_cols") == bundle["feature_cols"]:
            hgb_model = hp["model"]
        else:
            print("[warn] hgb_baseline.pkl feature_cols mismatch — skipping HGB.")
    return bundle, models, scaler, hgb_model, device


def audit_ohlcv(df: pd.DataFrame, start_date: str | None = None, end_date: str | None = None) -> dict:
    sub = df
    if start_date:
        sub = sub.loc[sub.index >= pd.Timestamp(start_date)]
    if end_date:
        sub = sub.loc[sub.index <= pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]

    days = pd.DatetimeIndex(sub.index).normalize().unique() if len(sub) else pd.DatetimeIndex([])
    bad_ohlc = int(((sub["high"] < sub["low"]) | (sub["open"] <= 0) | (sub["close"] <= 0)).sum()) if len(sub) else 0
    zero_vol = float((sub["volume"] == 0).mean()) if (len(sub) and "volume" in sub.columns) else 1.0
    n_nan = int(sub[["open", "high", "low", "close"]].isna().sum().sum()) if len(sub) else 0
    # Check unusual multi-day gaps (> 5 calendar days) inside eval window
    big_gaps = []
    if len(days) > 1:
        diffs = pd.Series(days).diff().dt.days
        for i, d in enumerate(diffs):
            if pd.notna(d) and d > 5:
                big_gaps.append({"from": str(days[i - 1].date()), "to": str(days[i].date()), "days": int(d)})
    return {
        "total_rows_loaded": int(len(df)),
        "eval_rows": int(len(sub)),
        "eval_trading_days": int(len(days)),
        "full_start": str(df.index[0]) if len(df) else None,
        "full_end": str(df.index[-1]) if len(df) else None,
        "eval_start": str(sub.index[0]) if len(sub) else None,
        "eval_end": str(sub.index[-1]) if len(sub) else None,
        "bars_per_day_median": float(sub.groupby(sub.index.normalize()).size().median()) if len(sub) else 0.0,
        "bad_ohlc_bars": bad_ohlc,
        "nan_ohlc_values": n_nan,
        "zero_volume_frac": zero_vol,
        "gaps_over_5_days": big_gaps,
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return 0.0
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _safe_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return 0.0
    v = spearmanr(a[m], b[m]).statistic
    return 0.0 if not np.isfinite(v) else float(v)


def _map_position(z: float, mode: str, deadband: float) -> float:
    if mode == "continuous":
        return 0.0 if (deadband > 0.0 and abs(z) < deadband) else float(np.clip(z, -1.0, 1.0))
    if mode == "long_flat":
        return 1.0 if z > deadband else 0.0
    return 1.0 if z > deadband else (-1.0 if z < -deadband else 0.0)


@torch.no_grad()
def infer_all_bars(
    df: pd.DataFrame,
    bundle: dict,
    models: list[LPatchTST],
    scaler: FeatureScaler,
    hgb_model: object | None,
    device: torch.device,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Compute strictly causal features and predictions for every valid bar in `df`."""
    fe = FeatureEngineer(FeatureConfig())
    feat_cols = bundle["feature_cols"]
    if fe.feature_columns != feat_cols:
        raise ValueError(
            f"FeatureEngineer mismatch: code builds {len(fe.feature_columns)} cols, "
            f"bundle expects {len(feat_cols)} cols."
        )

    feat_df = fe.build(df, dropna=False)
    vol_norm = fe.compute_vol_norm(df)
    valid_mask = feat_df.notna().all(axis=1) & vol_norm.notna()
    valid_mask &= np.isfinite(feat_df.to_numpy(dtype=np.float64)).all(axis=1)
    idx = df.index[valid_mask]
    if len(idx) == 0:
        raise ValueError("No valid feature rows after warmup. Need >= 520 bars before eval start.")

    X_np = scaler.transform(feat_df.loc[idx, feat_cols].to_numpy(dtype=np.float32))
    seq_len = int(bundle["model_config"]["seq_len"])
    T, F_dim = X_np.shape

    # Left-pad once on device for branchless causal window gathering
    pad_len = seq_len - 1
    x_pad = np.zeros((pad_len + T, F_dim), dtype=np.float32)
    x_pad[pad_len:] = X_np
    m_pad = np.zeros(pad_len + T, dtype=bool)
    m_pad[:pad_len] = True

    feat_t = torch.from_numpy(x_pad).to(device)
    mask_t = torch.from_numpy(m_pad).to(device)
    offsets = torch.arange(-seq_len + 1, 1, device=device, dtype=torch.long)

    horizons = bundle["horizons"]
    primary_h = int(bundle["primary_horizon"])
    p_idx = horizons.index(primary_h)

    amp_enabled = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else (torch.float16 if amp_enabled else torch.float32)
    )

    mu_all = np.zeros((T, len(horizons)), dtype=np.float64)
    std_all = np.zeros((T, len(horizons)), dtype=np.float64)
    prob_all = np.zeros((T, len(horizons)), dtype=np.float64)

    for start in range(0, T, batch_size):
        end = min(start + batch_size, T)
        b_idx = torch.arange(pad_len + start, pad_len + end, device=device, dtype=torch.long)
        win_idx = b_idx.unsqueeze(1) + offsets.unsqueeze(0)
        xb = feat_t[win_idx]
        mb = mask_t[win_idx]
        mb_arg = mb if bool(mb[:, 0].any().item()) else None

        mu_sum = std_sum = prob_sum = None
        for m in models:
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = m(xb, key_padding_mask=mb_arg)
            mu_b = out["mu"].float().cpu().numpy()
            sd_b = torch.exp(out["log_std"].float()).cpu().numpy()
            pr_b = torch.sigmoid(out["dir_logit"].float()).cpu().numpy()
            mu_sum = mu_b if mu_sum is None else mu_sum + mu_b
            std_sum = sd_b if std_sum is None else std_sum + sd_b
            prob_sum = pr_b if prob_sum is None else prob_sum + pr_b

        k = float(len(models))
        mu_all[start:end] = mu_sum / k
        std_all[start:end] = std_sum / k
        prob_all[start:end] = prob_sum / k

    p_nn = mu_all[:, p_idx]
    p_ridge = X_np @ np.asarray(bundle["ridge"]["coef"], dtype=np.float64) + float(bundle["ridge"]["intercept"])
    p_hgb = hgb_model.predict(X_np) if hgb_model is not None else None

    preds_map = {"lpatchtst": p_nn, "ridge": p_ridge}
    if p_hgb is not None:
        preds_map["hgb"] = p_hgb
    bw = bundle.get("blend_weights", {"lpatchtst": 1.0})
    rs = bundle.get("blend_ref_stds", {"lpatchtst": 1.0})
    active_w = {k: float(w) for k, w in bw.items() if k in preds_map and w > 0}
    w_sum = sum(active_w.values()) or 1.0
    p_blend = sum((w / w_sum) * (preds_map[k] / float(rs.get(k, 1.0))) for k, w in active_w.items())

    out_df = pd.DataFrame(
        {
            "open": df.loc[idx, "open"].to_numpy(dtype=np.float64),
            "high": df.loc[idx, "high"].to_numpy(dtype=np.float64),
            "low": df.loc[idx, "low"].to_numpy(dtype=np.float64),
            "close": df.loc[idx, "close"].to_numpy(dtype=np.float64),
            "vol_norm": vol_norm.loc[idx].to_numpy(dtype=np.float64),
            "pred_lpatchtst": p_nn,
            "pred_std": std_all[:, p_idx],
            "prob_up": prob_all[:, p_idx],
            "pred_ridge": p_ridge,
            "pred_blend": p_blend,
        },
        index=idx,
    )
    if p_hgb is not None:
        out_df["pred_hgb"] = p_hgb

    # Also compute actual next-bar-open -> +H-bar-open forward return for IC diagnostics
    # (Strictly evaluation-only, never read by inference.)
    full_open = df["open"].astype(np.float64)
    entry_open = full_open.shift(-1).reindex(idx)
    exit_open = full_open.shift(-(primary_h + 1)).reindex(idx)
    out_df["fwd_ret"] = np.log(exit_open / entry_open)
    out_df["y_norm"] = (out_df["fwd_ret"] / (out_df["vol_norm"] * np.sqrt(float(primary_h)) + 1e-10)).clip(
        -config.TARGET_CLIP, config.TARGET_CLIP
    )
    return out_df


def simulate_realistic_schedule(
    pred_df: pd.DataFrame,
    pred_col: str,
    policy: dict,
    cost_model: FuturesCostModel,
    start_date: str,
    end_date: str,
    rebalance_tod: str = "11:15",
    capital: float | None = None,
    lot_size: int | None = None,
    max_leverage: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Timestamp-aligned next-bar-open execution with explicit slippage & fees.

    Signal observed at close of bar `t` (`rebalance_tod`), order executes at
    the immediately following bar's `open` (`t_next_bar`), held until the next
    scheduled rebalance's fill `open`.
    """
    all_ts = pred_df.index
    ts_to_pos = {ts: i for i, ts in enumerate(all_ts)}

    s_ts = pd.Timestamp(start_date)
    e_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    # Candidate decision bars inside eval window
    sig_mask = (
        (all_ts >= s_ts)
        & (all_ts <= e_ts)
        & (all_ts.strftime("%H:%M") == rebalance_tod)
    )
    sig_ts = all_ts[sig_mask]
    if len(sig_ts) < 2:
        return pd.DataFrame(), {"metrics": compute_series_metrics(pd.Series(dtype=float)), "n_trades": 0, "turnover": 0.0}

    mode = str(policy["mode"])
    deadband = float(policy["deadband"])
    demean = bool(policy["demean"])
    p_mean = float(policy["pred_mean"]) if demean else 0.0
    p_std = max(float(policy["pred_std"]), 1e-8)
    slip_side = cost_model.slippage_per_side_frac
    fee_side_frac = 0.5 * (cost_model.total_rt_frac - cost_model.slippage_rt_frac)

    rows = []
    prev_w = 0.0
    prev_lots = 0
    equity_frac = 1.0
    equity_inr = float(capital) if capital else None
    bh_equity = 1.0

    for k in range(len(sig_ts) - 1):
        t_sig = sig_ts[k]
        t_next_sig = sig_ts[k + 1]
        i_sig = ts_to_pos[t_sig]
        i_next = ts_to_pos[t_next_sig]
        if i_sig + 1 >= len(all_ts) or i_next + 1 >= len(all_ts):
            continue

        fill_ts = all_ts[i_sig + 1]
        exit_ts = all_ts[i_next + 1]
        entry_px_mid = float(pred_df["open"].iloc[i_sig + 1])
        exit_px_mid = float(pred_df["open"].iloc[i_next + 1])

        raw_pred = float(pred_df[pred_col].iloc[i_sig])
        z = (raw_pred - p_mean) / p_std
        target_w = _map_position(z, mode=mode, deadband=deadband)

        # Gross log/simple return for fractional unit notional
        raw_ret = (exit_px_mid - entry_px_mid) / entry_px_mid
        gross_ret = target_w * raw_ret
        delta_w = target_w - prev_w
        # Adverse fill slippage & explicit fees per unit traded notional
        trade_notional_frac = abs(delta_w)
        slip_cost_frac = trade_notional_frac * slip_side
        fee_cost_frac = trade_notional_frac * fee_side_frac
        total_cost_frac = slip_cost_frac + fee_cost_frac
        net_ret = gross_ret - total_cost_frac
        log_net_ret = float(np.log(max(1.0 + net_ret, 1e-6)))
        log_bh_ret = float(np.log(max(1.0 + raw_ret, 1e-6)))
        equity_frac *= max(1.0 + net_ret, 1e-6)
        bh_equity *= max(1.0 + raw_ret, 1e-6)

        # Optional whole-lot Rupee PnL simulation
        lots = None
        pnl_inr = None
        if capital and lot_size:
            contract_val = entry_px_mid * float(lot_size)
            max_lots = max(0, int((equity_inr * max_leverage) // contract_val))
            lots = int(round(target_w * max_lots))
            d_lots = lots - prev_lots
            gross_inr = lots * float(lot_size) * (exit_px_mid - entry_px_mid)
            cost_inr = abs(d_lots) * float(lot_size) * entry_px_mid * (slip_side + fee_side_frac)
            pnl_inr = gross_inr - cost_inr
            equity_inr += pnl_inr
            prev_lots = lots

        rows.append(
            {
                "signal_time": t_sig,
                "fill_time": fill_ts,
                "exit_time": exit_ts,
                "entry_open_mid": entry_px_mid,
                "exit_open_mid": exit_px_mid,
                "effective_fill": entry_px_mid * (1.0 + np.sign(delta_w) * slip_side),
                "pred": raw_pred,
                "z_score": z,
                "prob_up": float(pred_df["prob_up"].iloc[i_sig]),
                "position": target_w,
                "turnover_rt": 0.5 * trade_notional_frac,
                "gross_bps": gross_ret * 1e4,
                "cost_bps": total_cost_frac * 1e4,
                "net_bps": net_ret * 1e4,
                "log_net_ret": log_net_ret,
                "log_bh_ret": log_bh_ret,
                "equity_frac": equity_frac,
                "bh_equity": bh_equity,
                "lots": lots,
                "pnl_inr": pnl_inr,
                "equity_inr": equity_inr,
            }
        )
        prev_w = target_w

    ledger = pd.DataFrame(rows)
    if ledger.empty:
        return ledger, {"metrics": compute_series_metrics(pd.Series(dtype=float)), "n_trades": 0, "turnover": 0.0}

    pr = pd.Series(ledger["log_net_ret"].values, index=pd.DatetimeIndex(ledger["fill_time"]))
    br = pd.Series(ledger["log_bh_ret"].values, index=pd.DatetimeIndex(ledger["fill_time"]))
    m = compute_series_metrics(pr)
    bm = compute_series_metrics(br)

    # Alpha / Beta regression
    ab = {"alpha_ann": 0.0, "beta": 0.0, "t_stat": 0.0, "p_value": 1.0}
    if len(pr) >= 10 and br.std() > 1e-12:
        reg = stats.linregress(br.to_numpy(), pr.to_numpy())
        resid = pr.to_numpy() - (reg.intercept + reg.slope * br.to_numpy())
        n = len(pr)
        se_int = resid.std(ddof=2) * np.sqrt(1.0 / n + (br.mean() ** 2) / np.sum((br - br.mean()) ** 2))
        t_st = float(reg.intercept / (se_int + 1e-12))
        ab = {
            "alpha_ann": float(reg.intercept * 252.0),
            "beta": float(reg.slope),
            "t_stat": t_st,
            "p_value": float(2.0 * (1.0 - stats.t.cdf(abs(t_st), df=n - 2))),
        }

    # Long vs Short leg gross attribution
    long_gross = float((ledger.loc[ledger["position"] > 0, "gross_bps"]).sum() / len(ledger) * 252.0 / 1e4)
    short_gross = float((ledger.loc[ledger["position"] < 0, "gross_bps"]).sum() / len(ledger) * 252.0 / 1e4)

    summary = {
        "metrics": m,
        "bh_metrics": bm,
        "alpha_beta": ab,
        "n_days": int(len(ledger)),
        "n_trades": int((ledger["turnover_rt"] > 1e-9).sum()),
        "avg_turnover_rt": float(ledger["turnover_rt"].mean()),
        "total_cost_bps_paid": float(ledger["cost_bps"].sum()),
        "long_pct": float((ledger["position"] > 0).mean()),
        "short_pct": float((ledger["position"] < 0).mean()),
        "flat_pct": float((ledger["position"] == 0).mean()),
        "long_leg_ann_gross": long_gross,
        "short_leg_ann_gross": short_gross,
        "final_equity_inr": float(equity_inr) if equity_inr is not None else None,
        "net_pnl_inr": float(equity_inr - capital) if (equity_inr is not None and capital) else None,
        "max_abs_lots": int(ledger["lots"].abs().max()) if (capital and lot_size and ledger["lots"].notna().any()) else None,
        "first_contract_val_inr": float(ledger["entry_open_mid"].iloc[0] * float(lot_size)) if (capital and lot_size) else None,
    }
    return ledger, summary


def evaluate_symbol_realistic(
    symbol_label: str,
    df: pd.DataFrame,
    bundle: dict,
    models: list[LPatchTST],
    scaler: FeatureScaler,
    hgb_model: object | None,
    device: torch.device,
    start_date: str,
    end_date: str,
    cost_model: FuturesCostModel,
    rebalance_tod: str = "11:15",
    capital: float | None = None,
    lot_size: int | None = None,
    max_leverage: float = 1.0,
    out_dir: str = os.path.join(_REPO_ROOT, "tv_eval", "results"),
) -> tuple[dict, pd.Series, pd.Series]:
    os.makedirs(out_dir, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in symbol_label)

    audit = audit_ohlcv(df, start_date=start_date, end_date=end_date)
    if audit["eval_rows"] < 20:
        raise RuntimeError(
            f"{symbol_label}: only {audit['eval_rows']} bars found inside [{start_date} .. {end_date}]. "
            f"Fetched range was [{audit['full_start']} .. {audit['full_end']}]."
        )

    pred_df = infer_all_bars(df, bundle, models, scaler, hgb_model, device)
    e_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    eval_slice = pred_df.loc[(pred_df.index >= pd.Timestamp(start_date)) & (pred_df.index <= e_ts)]

    print("\n" + "=" * 86)
    print(f"REALISTIC OUT-OF-TIME REPORT: {symbol_label}  [{start_date} .. {end_date}]")
    print("=" * 86)
    print(
        f"Data audit: {audit['eval_rows']:,} bars ({audit['eval_trading_days']} days, "
        f"{audit['eval_start']} -> {audit['eval_end']}) | bad_ohlc={audit['bad_ohlc_bars']} | "
        f"NaN={audit['nan_ohlc_values']} | vol==0: {audit['zero_volume_frac']:.0%}"
    )
    if audit["gaps_over_5_days"]:
        print(f"  [warn] Gaps > 5 days inside eval window: {audit['gaps_over_5_days']}")
    print(f"Cost model: {cost_model.total_rt_bps:.1f} bps round-trip {cost_model.to_dict()}")

    # Model-by-model comparison
    pol_nn = bundle["policy"]
    pol_raw = {"mode": "sign", "deadband": 0.0, "demean": False, "pred_mean": 0.0, "pred_std": 1.0}
    pol_r = bundle.get("policy_ridge", pol_raw)
    pol_b = bundle.get("policy_blend", pol_raw)
    pol_h = bundle.get("policy_hgb", pol_raw)

    model_specs = [
        ("LPatchTST", "pred_lpatchtst", pol_nn),
        ("LPatch(raw)", "pred_lpatchtst", pol_raw),
        ("Ridge", "pred_ridge", pol_r),
    ]
    if "pred_hgb" in pred_df.columns:
        model_specs.append(("HGB", "pred_hgb", pol_h))
    model_specs.append(("Blend", "pred_blend", pol_b))

    print(f"\nModel Comparison (rebal={rebalance_tod} -> next-bar open fill, {cost_model.total_rt_bps:.1f} bps RT):")
    models_summary = {}
    main_ledger = None
    main_pr = pd.Series(dtype=float)
    main_br = pd.Series(dtype=float)

    for lbl, col, pol in model_specs:
        ledger, summ = simulate_realistic_schedule(
            pred_df, col, pol, cost_model, start_date, end_date,
            rebalance_tod=rebalance_tod,
            capital=(capital if lbl == "LPatchTST" else None),
            lot_size=(lot_size if lbl == "LPatchTST" else None),
            max_leverage=max_leverage,
        )
        m = summ["metrics"]
        bm = summ["bh_metrics"]
        ic = _safe_corr(eval_slice[col].to_numpy(), eval_slice["y_norm"].to_numpy())
        rk = _safe_rank_corr(eval_slice[col].to_numpy(), eval_slice["y_norm"].to_numpy())
        models_summary[lbl] = {"ic": ic, "rank_ic": rk, **summ}
        print(
            f"  {lbl:11s} | IC={ic:+.4f} Rk={rk:+.4f} | CumRet={m['cum_ret']:+.2%} AnnRet={m['ann_ret']:+.2%} | "
            f"Sh={m['sharpe']:+.2f} MDD={m['max_dd']:.1%} Turn={summ['avg_turnover_rt']:.2f} L={summ['long_pct']:.0%} | "
            f"BH={bm['cum_ret']:+.2%} (Sh={bm['sharpe']:+.2f})"
        )
        if lbl == "LPatchTST":
            main_ledger = ledger
            if not ledger.empty:
                main_pr = pd.Series(ledger["log_net_ret"].values, index=pd.DatetimeIndex(ledger["fill_time"]).normalize())
                main_br = pd.Series(ledger["log_bh_ret"].values, index=pd.DatetimeIndex(ledger["fill_time"]).normalize())

    if main_ledger is not None and not main_ledger.empty:
        nn_s = models_summary["LPatchTST"]
        ab = nn_s["alpha_beta"]
        print(
            f"\nLPatchTST Alpha/Beta: AnnAlpha={ab['alpha_ann']:+.2%} | Beta={ab['beta']:+.3f} | "
            f"t={ab['t_stat']:+.2f} (p={ab['p_value']:.4f}) | Long={nn_s['long_leg_ann_gross']:+.2%}/yr | Short={nn_s['short_leg_ann_gross']:+.2%}/yr"
        )
        if nn_s["final_equity_inr"] is not None:
            print(
                f"Whole-Lot Simulation (capital=₹{capital:,.0f}, lot={lot_size}, max_lev={max_leverage:.1f}x, "
                f"max_lots={nn_s['max_abs_lots']}): "
                f"Final=₹{nn_s['final_equity_inr']:,.0f} | NetPnL=₹{nn_s['net_pnl_inr']:+,.0f}"
            )
            if nn_s["max_abs_lots"] == 0 and nn_s["first_contract_val_inr"] is not None:
                print(
                    f"  [warn] 0 lots traded: 1 contract notional (~₹{nn_s['first_contract_val_inr']:,.0f}) exceeds "
                    f"capital * max_leverage (₹{capital * max_leverage:,.0f}). "
                    "Increase --capital or pass --max-leverage (e.g. 2.0-5.0 for NSE futures margin)."
                )

        # Monthly breakdown
        print("\nMonthly Breakdown (LPatchTST vs Buy & Hold):")
        m_grp = main_ledger.assign(month=pd.DatetimeIndex(main_ledger["fill_time"]).to_period("M"))
        monthly = {}
        for mon, g in m_grp.groupby("month"):
            r_m = float(np.exp(g["log_net_ret"].sum()) - 1.0)
            b_m = float(np.exp(g["log_bh_ret"].sum()) - 1.0)
            sh_m = compute_series_metrics(g["log_net_ret"])["sharpe"] if len(g) >= 5 else 0.0
            monthly[str(mon)] = {"ret": r_m, "bh_ret": b_m, "sharpe": sh_m, "trades": int((g["turnover_rt"] > 0).sum()), "cost_bps": float(g["cost_bps"].sum())}
            print(f"  {str(mon):7s} ({len(g):2d}d) | LP={r_m:+.2%} | BH={b_m:+.2%} | Sh={sh_m:+.2f} | Cost={g['cost_bps'].sum():.0f} bp")

        # Multi-slot robustness (10:15..14:15)
        print("\nRebalance-Time Robustness (LPatchTST):")
        slots = {}
        slot_series = []
        for tod in STAGGER_SLOTS:
            l_s, s_s = simulate_realistic_schedule(pred_df, "pred_lpatchtst", pol_nn, cost_model, start_date, end_date, rebalance_tod=tod)
            if l_s.empty:
                continue
            sm = s_s["metrics"]
            slots[tod] = {"cum_ret": sm["cum_ret"], "sharpe": sm["sharpe"], "max_dd": sm["max_dd"]}
            print(f"  {tod} | CumRet={sm['cum_ret']:+.2%} | Sh={sm['sharpe']:+.2f} | MDD={sm['max_dd']:.1%}")
            slot_series.append(pd.Series(l_s["log_net_ret"].values, index=pd.DatetimeIndex(l_s["fill_time"]).normalize()))
        stagger_m = None
        if slot_series:
            stagger_m = compute_series_metrics(pd.concat(slot_series, axis=1).mean(axis=1))
            print(f"  5-SLOT STAGGERED: CumRet={stagger_m['cum_ret']:+.2%} | Sh={stagger_m['sharpe']:+.2f} | MDD={stagger_m['max_dd']:.1%}")

        # Cost sensitivity
        print("\nCost Sensitivity (LPatchTST):")
        cs_rows = []
        for bps in DEFAULT_COST_GRID_BPS:
            cm = FuturesCostModel.from_total_rt_bps(bps)
            _, cs_s = simulate_realistic_schedule(pred_df, "pred_lpatchtst", pol_nn, cm, start_date, end_date, rebalance_tod=rebalance_tod)
            cm_m = cs_s["metrics"]
            cs_rows.append({"cost_bps": bps, "cum_ret": cm_m["cum_ret"], "sharpe": cm_m["sharpe"], "max_dd": cm_m["max_dd"]})
            print(f"  {bps:4.1f} bps | CumRet={cm_m['cum_ret']:+.2%} | Sh={cm_m['sharpe']:+.2f} | MDD={cm_m['max_dd']:.1%}")

        # Latest bar live signal snapshot
        last = pred_df.iloc[-1]
        z_last = (float(last["pred_lpatchtst"]) - (float(pol_nn["pred_mean"]) if pol_nn["demean"] else 0.0)) / max(float(pol_nn["pred_std"]), 1e-8)
        pos_last = _map_position(z_last, pol_nn["mode"], float(pol_nn["deadband"]))
        latest_sig = {
            "bar_time": str(pred_df.index[-1]),
            "close": float(last["close"]),
            "pred_mu": float(last["pred_lpatchtst"]),
            "pred_std": float(last["pred_std"]),
            "prob_up": float(last["prob_up"]),
            "z_score": float(z_last),
            "position": float(pos_last),
            "signal": "LONG" if pos_last > 0 else ("SHORT" if pos_last < 0 else "FLAT"),
        }
        print(f"\nLatest bar signal: {latest_sig}")

        ledger_path = os.path.join(out_dir, f"{safe_name}_trades.csv")
        main_ledger.to_csv(ledger_path, index=False)
        report = {
            "symbol": symbol_label,
            "audit": audit,
            "cost_model": cost_model.to_dict(),
            "policy_lpatchtst": pol_nn,
            "models": models_summary,
            "monthly": monthly,
            "rebalance_slots": slots,
            "staggered_5slot": stagger_m,
            "cost_sensitivity": cs_rows,
            "latest_signal": latest_sig,
            "trade_ledger_csv": ledger_path,
        }
    else:
        report = {"symbol": symbol_label, "audit": audit, "cost_model": cost_model.to_dict(), "models": models_summary}

    json_path = os.path.join(out_dir, f"{safe_name}_summary.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Saved trade ledger -> {ledger_path if main_ledger is not None and not main_ledger.empty else 'N/A'}")
    print(f"Saved summary JSON -> {json_path}")
    return report, main_pr, main_br
