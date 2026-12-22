"""Live / offline inference engine loading the exact same bundle as evaluate.py."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime

_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import numpy as np
import pandas as pd
import torch

import config
from data_loader import FeatureScaler, load_raw_ohlc
from features import FeatureConfig, FeatureEngineer
from model import LPatchTST


def _maybe_extract_zip(bundle_path: str) -> None:
    target_dir = os.path.dirname(os.path.abspath(bundle_path)) or "."
    zip_path = os.path.join(target_dir, "lpatchtst_artifacts.zip")
    if not os.path.isfile(zip_path):
        return
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        if "lpatchtst_bundle.pt" not in names:
            return
        os.makedirs(target_dir, exist_ok=True)
        for req in ("lpatchtst_bundle.pt", "hgb_baseline.pkl", "best_policy.json"):
            dst = os.path.join(target_dir, req)
            if req in names and not os.path.exists(dst):
                zf.extract(req, target_dir)
                print(f"[unzip] Extracted {req} from {zip_path} -> {dst}")


def load_bundle(bundle_path: str = config.MODEL_BUNDLE_PATH, device: torch.device | None = None) -> tuple[dict, list[LPatchTST], FeatureScaler]:
    if not os.path.exists(bundle_path):
        _maybe_extract_zip(bundle_path)
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    mcfg = bundle["model_config"]
    models = []
    for sd in bundle["state_dicts"]:
        m = LPatchTST.from_config_dict(mcfg).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models.append(m)
    scaler = FeatureScaler.from_dict(bundle["scaler"])
    return bundle, models, scaler


def fetch_live_bars(mcp_cli_path: str = "tradingview-mcp/src/cli/index.js", count: int = 800) -> pd.DataFrame:
    cmd = ["node", mcp_cli_path, "ohlcv", "--count", str(count)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"TradingView MCP failed ({result.returncode}): {result.stderr.strip()}")
    data = json.loads(result.stdout)
    if not data.get("success") or not data.get("bars"):
        raise RuntimeError(f"TradingView MCP error: {data.get('error', 'empty bars')}")
    df = pd.DataFrame(data["bars"])
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df.index = pd.to_datetime(df["time"], unit="s")
    df = df.sort_index()
    return df


def predict_latest(
    df: pd.DataFrame,
    bundle: dict,
    models: list[LPatchTST],
    scaler: FeatureScaler,
    device: torch.device,
) -> dict:
    fe = FeatureEngineer(FeatureConfig())
    feat_cols = bundle["feature_cols"]
    if fe.feature_columns != feat_cols:
        raise ValueError("FeatureEngineer columns do not match bundle['feature_cols'].")

    feat_df = fe.build(df, dropna=True)
    if feat_df.empty:
        raise ValueError("No valid feature rows after warmup. Provide more historical bars.")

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

    mus, stds, probs = [], [], []
    with torch.no_grad():
        for m in models:
            out = m(x_t, key_padding_mask=m_t)
            mus.append(out["mu"].float().cpu().numpy()[0])
            stds.append(torch.exp(out["log_std"].float()).cpu().numpy()[0])
            probs.append(torch.sigmoid(out["dir_logit"].float()).cpu().numpy()[0])

    mu = np.mean(mus, axis=0)
    std = np.mean(stds, axis=0)
    prob_up = np.mean(probs, axis=0)

    horizons = bundle["horizons"]
    primary_h = int(bundle["primary_horizon"])
    p_idx = horizons.index(primary_h)
    pred_score = float(mu[p_idx])

    policy = bundle["policy"]
    z_score = (pred_score - (float(policy["pred_mean"]) if policy["demean"] else 0.0)) / max(
        float(policy["pred_std"]), 1e-8
    )
    mode = policy["mode"]
    db = float(policy["deadband"])
    if mode == "continuous":
        position = 0.0 if (db > 0 and abs(z_score) < db) else float(np.clip(z_score, -1.0, 1.0))
    elif mode == "long_flat":
        position = 1.0 if z_score > db else 0.0
    else:
        position = 1.0 if z_score > db else (-1.0 if z_score < -db else 0.0)

    label = "LONG" if position > 0 else ("SHORT" if position < 0 else "FLAT")
    latest_ts = feat_df.index[-1]
    latest_close = float(df.loc[latest_ts, "close"])

    return {
        "timestamp": datetime.now().isoformat(),
        "bar_time": latest_ts.isoformat(),
        "close": latest_close,
        "primary_horizon_bars": primary_h,
        "pred_mu": {str(h): float(mu[j]) for j, h in enumerate(horizons)},
        "pred_std": {str(h): float(std[j]) for j, h in enumerate(horizons)},
        "prob_up": {str(h): float(prob_up[j]) for j, h in enumerate(horizons)},
        "z_score": float(z_score),
        "position": float(position),
        "signal_label": label,
        "policy": {"mode": mode, "deadband": db, "demean": bool(policy["demean"])},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LPatchTST inference (offline CSV or TradingView MCP)")
    parser.add_argument("--bundle", default=config.MODEL_BUNDLE_PATH)
    parser.add_argument("--csv", default=None, help="Run inference on the latest bar of a local CSV file")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle, models, scaler = load_bundle(args.bundle, device=device)

    if args.csv:
        df = load_raw_ohlc(args.csv, filter_session=True)
    else:
        count = int(bundle["model_config"]["seq_len"]) + config.FE_WARMUP_BARS
        df = fetch_live_bars(count=count)

    out = predict_latest(df, bundle, models, scaler, device)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
