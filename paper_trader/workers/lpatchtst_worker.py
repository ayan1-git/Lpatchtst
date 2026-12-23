"""Standalone LPatchTST inference worker (exits immediately to release all RAM)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_WORKER_DIR))
_CORE_DIR = os.path.join(_REPO_ROOT, "core")
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import config  # noqa: E402
from data_loader import FeatureScaler  # noqa: E402
from features import FeatureConfig, FeatureEngineer  # noqa: E402
from inference import load_bundle  # noqa: E402


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = next((c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamps")), None)
    if tcol is None:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df[tcol] = pd.to_datetime(df[tcol])
        df = df.set_index(tcol)
    df.columns = [c.lower().strip() for c in df.columns]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    hhmm = df.index.hour * 100 + df.index.minute
    return df.loc[(hhmm >= 915) & (hhmm <= 1515)]


def run_worker(args: argparse.Namespace) -> dict:
    t0 = time.time()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    bundle, models, scaler = load_bundle(args.bundle, device=device)
    df = _load_csv(args.csv)

    fe = FeatureEngineer(FeatureConfig())
    feat_cols = bundle["feature_cols"]
    if fe.feature_columns != feat_cols:
        raise ValueError("FeatureEngineer columns do not match bundle feature_cols.")

    feat_df = fe.build(df, dropna=True)
    if feat_df.empty:
        raise ValueError(f"No valid feature rows after warmup (loaded {len(df)} bars, need >= 520).")

    X_all = scaler.transform(feat_df[feat_cols].to_numpy(dtype=np.float32))
    seq_len = int(bundle["model_config"]["seq_len"])
    if len(X_all) >= seq_len:
        x_np = X_all[-seq_len:]
        pad_mask = np.zeros(seq_len, dtype=bool)
    else:
        pad_len = seq_len - len(X_all)
        x_np = np.zeros((seq_len, X_all.shape[1]), dtype=np.float32)
        x_np[pad_len:] = X_all
        pad_mask = np.zeros(seq_len, dtype=bool)
        pad_mask[:pad_len] = True

    x_t = torch.from_numpy(x_np).unsqueeze(0).to(device)
    m_t = torch.from_numpy(pad_mask).unsqueeze(0).to(device)
    mb_arg = m_t if bool(pad_mask.any()) else None

    mus, stds, probs = [], [], []
    with torch.no_grad():
        for m in models:
            out = m(x_t, key_padding_mask=mb_arg)
            mus.append(out["mu"].float().cpu().numpy()[0])
            stds.append(torch.exp(out["log_std"].float()).cpu().numpy()[0])
            probs.append(torch.sigmoid(out["dir_logit"].float()).cpu().numpy()[0])

    mu = np.mean(mus, axis=0)
    std = np.mean(stds, axis=0)
    prob_up = np.mean(probs, axis=0)
    horizons = bundle["horizons"]
    primary_h = int(bundle["primary_horizon"])
    p_idx = horizons.index(primary_h)
    pred_mu_p = float(mu[p_idx])

    policy = bundle["policy"]
    p_mean = float(policy["pred_mean"]) if policy["demean"] else 0.0
    p_std = max(float(policy["pred_std"]), 1e-8)
    z_score = (pred_mu_p - p_mean) / p_std
    deadband = max(float(policy["deadband"]), float(args.deadband))

    if abs(z_score) <= deadband and deadband > 0.0:
        sig = "HOLD"
        pos = 0.0
    elif z_score > 0:
        sig = "LONG"
        pos = float(np.clip(z_score, -1.0, 1.0)) if policy["mode"] == "continuous" else 1.0
    elif z_score < 0:
        sig = "SHORT"
        pos = float(np.clip(z_score, -1.0, 1.0)) if policy["mode"] == "continuous" else -1.0
    else:
        sig = "HOLD"
        pos = 0.0

    # Confidence scaled cleanly from |z_score| and directional probability agreement
    conf_z = min(1.0, abs(z_score) / 1.5)
    conf_p = min(1.0, abs(float(prob_up[p_idx]) - 0.5) * 4.0)
    confidence = max(0.1, min(1.0, 0.7 * conf_z + 0.3 * conf_p)) if sig != "HOLD" else 0.1

    # Auxiliary Ridge & HGB readouts (informational only; LPatchTST drives this slot)
    x_last = X_all[-1:]
    ridge_pred = float((x_last @ np.asarray(bundle["ridge"]["coef"], dtype=np.float64) + float(bundle["ridge"]["intercept"]))[0])
    hgb_pred = None
    if args.hgb and os.path.exists(args.hgb):
        try:
            with open(args.hgb, "rb") as f:
                hp = pickle.load(f)
            if hp.get("feature_cols") == feat_cols:
                hgb_pred = float(hp["model"].predict(x_last)[0])
        except Exception:
            hgb_pred = None

    latest_ts = feat_df.index[-1]
    latest_close = float(df.loc[latest_ts, "close"])

    return {
        "status": "ok",
        "model": "lpatchtst",
        "signal": sig,
        "confidence": round(confidence, 3),
        "position_weight": round(pos, 4),
        "bar_time": str(latest_ts),
        "close": round(latest_close, 2),
        "primary_horizon": primary_h,
        "pred_mu": {str(h): round(float(mu[j]), 5) for j, h in enumerate(horizons)},
        "pred_std": {str(h): round(float(std[j]), 5) for j, h in enumerate(horizons)},
        "prob_up": {str(h): round(float(prob_up[j]), 4) for j, h in enumerate(horizons)},
        "z_score": round(float(z_score), 4),
        "deadband": round(deadband, 4),
        "n_seeds": len(models),
        "ridge_mu": round(ridge_pred, 5),
        "hgb_mu": round(hgb_pred, 5) if hgb_pred is not None else None,
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--bundle", default=config.MODEL_BUNDLE_PATH)
    parser.add_argument("--hgb", default=os.path.join(os.path.dirname(os.path.abspath(config.MODEL_BUNDLE_PATH)), "hgb_baseline.pkl"))
    parser.add_argument("--deadband", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        res = run_worker(args)
    except Exception as exc:
        res = {"status": "error", "model": "lpatchtst", "error": str(exc)}
    print("__JSON_RESULT__" + json.dumps(res))


if __name__ == "__main__":
    main()
