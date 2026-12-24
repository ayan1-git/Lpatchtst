"""Standalone 7-Family-Slot Specialist Desk worker for paper_trader.

Loads all verified orthogonal specialists (exits immediately to release RAM):
  1. Linear     : Ridge_v4       (54f)
  2. Tree       : 0.5*catboost_v4 + 0.5*hgb_v3
  3. TabM       : 0.5*TabM_v3 + 0.5*TabM_v4
  4. CrossSec   : MASTER_lite    (54f, joint across unique peer indices!)
  5. TurningPt  : MomentumTCN    (54f, Sharpe-loss causal dilated TCN)
  6. MultiScale : TimeMixer_lite (37f, 2h/1d/1w/1m trend/resid MLP)
  7. PatchSeq   : LPatchTST      (37f, Run 04 3-seed bundle)

Uses strictly causal prior-window standardization + demeaning (excluding the
current bar!) and outputs a 20-day causal `VT12` volatility-targeting factor.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

_WORKER_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_WORKER_DIR))
_CORE_DIR = os.path.join(_REPO_ROOT, "core")
for p in (_CORE_DIR, _REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import config  # noqa: E402
from data_loader import load_asset_panel  # noqa: E402
from specialists.desk_eval import (  # noqa: E402
    build_family_slots,
    load_all_desk_artifacts,
    score_panel_all_models,
)

warnings.filterwarnings("ignore")


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_peer_files(target_csv: str, fetch_dir: str) -> tuple[list[str], str]:
    """Use target_csv plus unique (non-duplicate MD5!) peer CSVs for cross-sectional features."""
    files = [os.path.abspath(target_csv)]
    seen_md5 = {_file_md5(files[0])}
    if os.path.isdir(fetch_dir):
        for p in sorted(glob.glob(os.path.join(fetch_dir, "*.csv"))):
            ap = os.path.abspath(p)
            if ap == files[0]:
                continue
            md = _file_md5(ap)
            if md in seen_md5:
                continue
            seen_md5.add(md)
            files.append(ap)
    target_name = os.path.basename(files[0]).replace("_30minute (1).csv", "").replace("_30minute.csv", "").replace(".csv", "")
    return files, target_name


def run_worker(args: argparse.Namespace) -> dict:
    t0 = time.time()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if (args.device in ("cuda", "auto") and torch.cuda.is_available()) else "cpu")

    files, target_name = _collect_peer_files(args.csv, args.peer_dir)
    base_assets, base_cols = load_asset_panel(files, horizons=config.HORIZONS, include_targets=False)
    target_asset = next((a for a in base_assets if a.name == target_name), base_assets[0])

    desk = load_all_desk_artifacts(
        spec_bundle_path=args.spec_bundle,
        trees_path=args.trees,
        lpatch_path=args.lpatch_bundle,
        device=device,
    )
    preds_raw, _, _ = score_panel_all_models(base_assets, base_cols, desk)

    # Strictly causal prior-bar standardization & demeaning (never includes latest bar itself!)
    eval_ts = target_asset.dates[-1]
    eval_close = float(target_asset.close[-1])
    p_z, p_d = {}, {}
    indiv_latest = {}
    for m, asset_map in preds_raw.items():
        ser = asset_map[target_asset.name].dropna()
        val_now = float(ser.iloc[-1])
        hist = ser.iloc[:-1].tail(13 * 60)  # up to ~60 trading days strictly past
        if len(hist) >= 30:
            mu = float(hist.mean())
            sd = max(float(hist.std()), 1e-4)
        else:
            mu, sd = 0.0, 1.0
        p_z[m] = pd.DataFrame({target_asset.name: [val_now / sd]}, index=[eval_ts])
        p_d[m] = pd.DataFrame({target_asset.name: [(val_now - mu) / sd]}, index=[eval_ts])
        indiv_latest[m] = {
            "raw": round(val_now, 5),
            "z": round((val_now - (mu if args.demean else 0.0)) / sd, 3),
            "dir": "LONG" if (val_now - (mu if args.demean else 0.0)) > 0 else "SHORT",
        }

    slots = build_family_slots(p_d if args.demean else p_z)
    slot_scores = {k: round(float(df.iloc[-1, 0]), 3) for k, df in slots.items()}
    vals = list(slot_scores.values())
    desk_score = float(np.mean(vals))
    family_std = float(np.std(vals))
    # Epistemic disagreement shrinkage (won Desk-7 Aug-Dec 2026: VT20 Sh +2.24, MDD -3.6%)
    snr_size = float(np.clip(abs(desk_score) / (family_std + 0.50), 0.0, 1.0))
    cont_size = float(np.clip(abs(desk_score), 0.0, 1.0))
    deadband = float(args.deadband)

    if abs(desk_score) <= deadband and deadband > 0.0:
        sig = "HOLD"
    elif desk_score > 0:
        sig = "LONG"
    else:
        sig = "SHORT"

    # Agreement ratio across the 7 orthogonal families boosts confidence naturally
    agree = sum(1 for v in slot_scores.values() if (v > 0) == (desk_score > 0)) / max(len(slot_scores), 1)
    conf_mag = min(1.0, abs(desk_score) / 1.2)
    confidence = max(0.1, min(1.0, 0.55 * conf_mag + 0.45 * agree)) if sig != "HOLD" else 0.1

    # Causal 20-day realized annualized vol (daily 11:15 or 13-bar returns) for VT12 scaling hint
    c_ser = pd.Series(target_asset.close, index=target_asset.dates)
    daily_c = c_ser.groupby(c_ser.index.normalize()).last()
    daily_r = np.log(daily_c / daily_c.shift(1)).dropna()
    rv20 = float(daily_r.tail(20).std() * np.sqrt(252.0)) if len(daily_r) >= 10 else 0.15
    vt12_scale = float(np.clip(0.12 / max(rv20, 0.04), 0.25, 1.50))

    # Auxiliary LPatchTST headline metrics for card compatibility
    lp_raw = indiv_latest.get("LPatchTST", {})
    return {
        "status": "ok",
        "model": "specialist_desk",
        "signal": sig,
        "confidence": round(confidence, 3),
        "desk_score": round(desk_score, 4),
        "family_std": round(family_std, 3),
        "snr_size": round(snr_size, 3),
        "cont_size": round(cont_size, 3),
        "agree_count": sum(1 for v in slot_scores.values() if (v > 0) == (desk_score > 0)),
        "total_slots": len(slot_scores),
        "demean": bool(args.demean),
        "family_slots": slot_scores,
        "individual_models": indiv_latest,
        "peer_count": len(base_assets),
        "peer_names": [a.name for a in base_assets],
        "bar_time": str(eval_ts),
        "close": round(eval_close, 2),
        "rv20_ann": round(rv20, 4),
        "vt12_scale": round(vt12_scale, 3),
        "z_score": round(desk_score, 4),
        "deadband": round(deadband, 4),
        "n_seeds": 3,
        "ridge_mu": indiv_latest.get("Ridge_v4", {}).get("raw"),
        "hgb_mu": indiv_latest.get("hgb_v3", {}).get("raw"),
        "lp_z": lp_raw.get("z"),
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--peer-dir", default=os.path.join(_REPO_ROOT, "tv_eval", "fetched"))
    parser.add_argument("--spec-bundle", default=os.path.join(_REPO_ROOT, "models", "specialists_bundle.pt"))
    parser.add_argument("--trees", default=os.path.join(_REPO_ROOT, "models", "specialists_trees.pkl"))
    parser.add_argument("--lpatch-bundle", default=os.path.join(_REPO_ROOT, "models", "lpatchtst_bundle.pt"))
    parser.add_argument("--deadband", type=float, default=0.0)
    parser.add_argument("--demean", type=int, default=1, help="1=causal pre-bar demeaned (recommended), 0=raw-z")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.demean = bool(args.demean)
    try:
        res = run_worker(args)
    except Exception as exc:
        res = {"status": "error", "model": "specialist_desk", "error": str(exc)}
    print("__JSON_RESULT__" + json.dumps(res))


if __name__ == "__main__":
    main()
