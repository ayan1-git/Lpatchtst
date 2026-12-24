"""Standalone Kronos inference worker (READ-ONLY access to ~/Desktop/Kronos_trading).

Converts Kronos multi-bar OHLC price predictions into LONG / SHORT / HOLD based
on percentage / bps difference vs the latest closed bar. Exits immediately after
printing JSON so all ~2GB model RAM is released before the next step.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def _next_market_timestamps(start_ts: pd.Timestamp, n: int, freq_minutes: int = 30) -> pd.Series:
    market_open = dt.time(9, 15)
    market_close = dt.time(15, 30)
    timestamps = []
    cur = start_ts.to_pydatetime() if hasattr(start_ts, "to_pydatetime") else start_ts
    while len(timestamps) < n:
        cur = cur + dt.timedelta(minutes=freq_minutes)
        if cur.weekday() >= 5:
            days_ahead = (7 - cur.weekday()) % 7
            cur = cur.replace(hour=9, minute=15, second=0, microsecond=0) + dt.timedelta(days=days_ahead)
            continue
        if cur.time() < market_open:
            cur = cur.replace(hour=9, minute=15, second=0, microsecond=0)
        if cur.time() >= market_close:
            cur = (cur + dt.timedelta(days=1)).replace(hour=9, minute=15, second=0, microsecond=0)
            while cur.weekday() >= 5:
                cur = cur + dt.timedelta(days=1)
            timestamps.append(cur)
            continue
        timestamps.append(cur)
    return pd.Series(pd.to_datetime(timestamps))


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = next((c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamps")), None)
    if tcol is None:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df = df.reset_index().rename(columns={df.index.name or "index": "timestamps"})
    else:
        df = df.rename(columns={tcol: "timestamps"})
    df.columns = [c.lower().strip() for c in df.columns]
    ts = pd.to_datetime(df["timestamps"])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df["timestamps"] = ts
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 0.0
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    df = df.dropna(subset=["open", "high", "low", "close", "volume", "amount"])
    df = df.sort_values("timestamps").drop_duplicates(subset=["timestamps"], keep="last")
    hhmm = df["timestamps"].dt.hour * 100 + df["timestamps"].dt.minute
    df = df.loc[(hhmm >= 915) & (hhmm <= 1515)].reset_index(drop=True)
    return df


def run_worker(args: argparse.Namespace) -> dict:
    t0 = time.time()
    kronos_repo = os.path.expanduser(args.kronos_repo)
    if not os.path.isdir(kronos_repo):
        raise FileNotFoundError(f"Kronos repo not found: {kronos_repo}")

    if kronos_repo not in sys.path:
        sys.path.insert(0, kronos_repo)

    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer
    from model.kronos import calc_time_stamps, sample_from_logits

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    tok_path = os.path.join(kronos_repo, "saved_models", "tokenizer")
    mdl_path = os.path.join(kronos_repo, "saved_models", "model")
    if not (os.path.isdir(tok_path) and os.path.isdir(mdl_path)):
        raise FileNotFoundError(
            f"Local Kronos weights not found in {tok_path} / {mdl_path}. "
            "Run Kronos once directly to populate saved_models/."
        )

    df = _load_csv(args.csv)
    lookback = min(int(args.lookback), len(df))
    if lookback < 30:
        raise ValueError(f"Too few bars ({len(df)}) for Kronos context.")

    ctx = df.tail(lookback).reset_index(drop=True)
    x_df = ctx[["open", "high", "low", "close", "volume", "amount"]].copy()
    x_ts = ctx["timestamps"].reset_index(drop=True)
    pred_len = int(args.pred_len)
    sample_count = int(args.sample_count)
    y_ts = _next_market_timestamps(x_ts.iloc[-1], pred_len, freq_minutes=int(args.freq_minutes))

    tokenizer = KronosTokenizer.from_pretrained(tok_path)
    model = Kronos.from_pretrained(mdl_path)
    predictor = KronosPredictor(model, tokenizer, max_context=512)

    # Run the EXACT same batched autoregressive sampling loop as KronosPredictor,
    # keeping all individual sample paths so we can compute free quantile/spread uncertainty!
    price_cols = ["open", "high", "low", "close", "volume", "amount"]
    x_np = x_df[price_cols].values.astype(np.float32)
    x_mean, x_std = np.mean(x_np, axis=0), np.std(x_np, axis=0)
    x_norm = np.clip((x_np - x_mean) / (x_std + 1e-5), -predictor.clip, predictor.clip)
    x_stamp_np = calc_time_stamps(x_ts).values.astype(np.float32)
    y_stamp_np = calc_time_stamps(y_ts).values.astype(np.float32)

    device = predictor.device
    with torch.no_grad():
        xt = torch.from_numpy(x_norm[None, :, :]).to(device).repeat(sample_count, 1, 1)
        xst = torch.from_numpy(x_stamp_np[None, :, :]).to(device).repeat(sample_count, 1, 1)
        yst = torch.from_numpy(y_stamp_np[None, :, :]).to(device).repeat(sample_count, 1, 1)
        x_tok = tokenizer.encode(xt, half=True)
        init_len = xt.size(1)
        total_len = init_len + pred_len
        full_stamp = torch.cat([xst, yst], dim=1)
        gen_pre = x_tok[0].new_empty(sample_count, pred_len)
        gen_post = x_tok[0].new_empty(sample_count, pred_len)
        pre_buf = x_tok[0].new_zeros(sample_count, predictor.max_context)
        post_buf = x_tok[0].new_zeros(sample_count, predictor.max_context)
        buf_len = min(init_len, predictor.max_context)
        start_idx = max(0, init_len - predictor.max_context)
        pre_buf[:, :buf_len] = x_tok[0][:, start_idx:start_idx + buf_len]
        post_buf[:, :buf_len] = x_tok[1][:, start_idx:start_idx + buf_len]

        for i in range(pred_len):
            cur_len = init_len + i
            win_len = min(cur_len, predictor.max_context)
            in_tok = [pre_buf[:, :win_len], post_buf[:, :win_len]] if cur_len <= predictor.max_context else [pre_buf, post_buf]
            cs = max(0, cur_len - predictor.max_context)
            c_stamp = full_stamp[:, cs:cur_len, :].contiguous()
            s1_logits, context = model.decode_s1(in_tok[0], in_tok[1], c_stamp)
            s_pre = sample_from_logits(s1_logits[:, -1, :], temperature=float(args.temperature), top_k=0, top_p=float(args.top_p), sample_logits=True)
            s2_logits = model.decode_s2(context, s_pre)
            s_post = sample_from_logits(s2_logits[:, -1, :], temperature=float(args.temperature), top_k=0, top_p=float(args.top_p), sample_logits=True)
            gen_pre[:, i] = s_pre.squeeze(-1)
            gen_post[:, i] = s_post.squeeze(-1)
            if cur_len < predictor.max_context:
                pre_buf[:, cur_len] = s_pre.squeeze(-1)
                post_buf[:, cur_len] = s_post.squeeze(-1)
            else:
                pre_buf.copy_(torch.roll(pre_buf, shifts=-1, dims=1))
                post_buf.copy_(torch.roll(post_buf, shifts=-1, dims=1))
                pre_buf[:, -1] = s_pre.squeeze(-1)
                post_buf[:, -1] = s_post.squeeze(-1)

        full_pre = torch.cat([x_tok[0], gen_pre], dim=1)
        full_post = torch.cat([x_tok[1], gen_post], dim=1)
        cs = max(0, total_len - predictor.max_context)
        z = tokenizer.decode([full_pre[:, cs:total_len].contiguous(), full_post[:, cs:total_len].contiguous()], half=True)
        # z: (sample_count, decoded_len, 6) -> take trailing pred_len and un-standardize
        all_paths = z[:, -pred_len:, :].float().cpu().numpy() * (x_std + 1e-5) + x_mean

    mean_path = np.mean(all_paths, axis=0)
    pred_df = pd.DataFrame(mean_path, columns=price_cols, index=y_ts)

    cur_close = float(x_df["close"].iloc[-1])
    sample_end_closes = all_paths[:, -1, 3].astype(np.float64)
    sample_mean_closes = all_paths[:, :, 3].mean(axis=1).astype(np.float64)
    q10_end, q50_end, q90_end = [float(v) for v in np.percentile(sample_end_closes, [10, 50, 90])]
    end_std_bps = float(np.std(sample_end_closes) / cur_close * 1e4) if sample_count > 1 else 0.0
    q_spread_bps = float((q90_end - q10_end) / cur_close * 1e4) if sample_count > 1 else 0.0

    pred_closes = pred_df["close"].astype(float).to_numpy()
    end_close = float(pred_closes[-1])
    mean_close = float(np.mean(pred_closes))
    max_high = float(pred_df["high"].astype(float).max())
    min_low = float(pred_df["low"].astype(float).min())

    diff_end_pts = end_close - cur_close
    diff_mean_pts = mean_close - cur_close
    bps_end = (diff_end_pts / cur_close) * 1e4
    bps_mean = (diff_mean_pts / cur_close) * 1e4

    if args.signal_mode == "endpoint":
        score_bps = bps_end
        s_scores = (sample_end_closes - cur_close) / cur_close * 1e4
    elif args.signal_mode == "mean_path":
        score_bps = bps_mean
        s_scores = (sample_mean_closes - cur_close) / cur_close * 1e4
    else:
        score_bps = 0.6 * bps_end + 0.4 * bps_mean
        s_scores = 0.6 * ((sample_end_closes - cur_close) / cur_close * 1e4) + 0.4 * ((sample_mean_closes - cur_close) / cur_close * 1e4)

    thresh = float(args.threshold_bps)
    if score_bps >= thresh:
        sig = "LONG"
    elif score_bps <= -thresh:
        sig = "SHORT"
    else:
        sig = "HOLD"

    if sample_count > 1 and sig != "HOLD":
        want_pos = sig == "LONG"
        sample_agree = float(np.mean((s_scores > 0) == want_pos))
        # Epistemic uncertainty penalty: wide q90-q10 spread relative to |signal| shrinks confidence
        snr_ratio = abs(score_bps) / max(end_std_bps, thresh * 0.5)
        uncert_level = "LOW" if (sample_agree >= 0.75 and q_spread_bps <= 180.0) else ("HIGH" if (sample_agree < 0.60 or q_spread_bps > 300.0) else "MOD")
        base_conf = min(1.0, max(0.1, abs(score_bps) / max(3.0 * thresh, 1.0)))
        uncert_mult = 0.5 + 0.5 * sample_agree
        confidence = min(1.0, max(0.1, 0.75 * base_conf * uncert_mult + 0.25 * min(1.0, snr_ratio / 2.0)))
    elif sample_count > 1:
        sample_agree = float(np.mean(np.abs(s_scores) < thresh))
        uncert_level = "MOD" if q_spread_bps <= 250.0 else "HIGH"
        confidence = 0.1
    else:
        sample_agree = 1.0
        uncert_level = "N/A(1s)"
        confidence = min(1.0, max(0.1, abs(score_bps) / max(3.0 * thresh, 1.0))) if sig != "HOLD" else 0.1

    candles = []
    for ts_val, row in pred_df.iterrows():
        candles.append({
            "time": str(ts_val),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
        })

    return {
        "status": "ok",
        "model": "kronos",
        "signal": sig,
        "confidence": round(confidence, 3),
        "signal_mode": args.signal_mode,
        "threshold_bps": thresh,
        "bar_time": str(x_ts.iloc[-1]),
        "current_close": round(cur_close, 2),
        "pred_end_close": round(end_close, 2),
        "pred_mean_close": round(mean_close, 2),
        "pred_max_high": round(max_high, 2),
        "pred_min_low": round(min_low, 2),
        "diff_end_pts": round(diff_end_pts, 2),
        "diff_mean_pts": round(diff_mean_pts, 2),
        "bps_end": round(bps_end, 2),
        "bps_mean": round(bps_mean, 2),
        "score_bps": round(score_bps, 2),
        "pct_end": round(bps_end / 100.0, 4),
        "pred_len": int(args.pred_len),
        "sample_count": int(args.sample_count),
        "lookback": lookback,
        "q10_end": round(q10_end, 2),
        "q50_end": round(q50_end, 2),
        "q90_end": round(q90_end, 2),
        "end_std_bps": round(end_std_bps, 2),
        "q_spread_bps": round(q_spread_bps, 2),
        "sample_agree_pct": round(sample_agree * 100.0, 1),
        "uncertainty_level": uncert_level,
        "device": str(predictor.device),
        "forecast_candles": candles,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--kronos-repo", default=os.path.expanduser("~/Desktop/Kronos_trading"))
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--pred-len", type=int, default=13)
    parser.add_argument("--freq-minutes", type=int, default=30)
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--signal-mode", default="blend", choices=("endpoint", "mean_path", "blend"))
    parser.add_argument("--threshold-bps", type=float, default=25.0)
    args = parser.parse_args()
    try:
        res = run_worker(args)
    except Exception as exc:
        res = {"status": "error", "model": "kronos", "error": str(exc)}
    print("__JSON_RESULT__" + json.dumps(res))


if __name__ == "__main__":
    main()
