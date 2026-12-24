"""Fetch live/recent 60-min NSE:INDIAVIX bars via local TradingView MCP bridge.

Saves to `data_exog/india_vix_60m_tv.csv` (automatically merged after
`data_exog/INDIA VIX_60minute.csv`, which ends 2026-05-19, by
`core/specialists/india_native_features.py`).

Prerequisite:
  bash tradingview-mcp/scripts/launch_tv_debug_linux.sh
"""
from __future__ import annotations

import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tv_eval.tv_bridge import fetch_tv_ohlcv  # noqa: E402

OUT_PATH = os.path.join(REPO_ROOT, "data_exog", "india_vix_60m_tv.csv")


def main() -> int:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df, meta = fetch_tv_ohlcv(symbol="NSE:INDIAVIX", timeframe="60", count=2500)
    if df is None or len(df) == 0:
        raise RuntimeError("TradingView returned 0 bars for NSE:INDIAVIX 60m")

    # Sanity check: VIX values must be plausible (never accidentally cached NIFTY ~25,000!)
    c_min, c_max = float(df["close"].min()), float(df["close"].max())
    if c_max > 150.0 or c_min < 5.0:
        raise RuntimeError(
            f"Sanity check failed for NSE:INDIAVIX close range [{c_min:.2f}, {c_max:.2f}] "
            "(likely stale chart cache from an equity index!). Retry once chart finishes loading."
        )

    out = df.copy()
    if "date" not in out.columns:
        out = out.reset_index().rename(columns={out.columns[0]: "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    keep_cols = [c for c in ("date", "open", "high", "low", "close", "volume") if c in out.columns]
    out = out[keep_cols].drop_duplicates(subset=["date"], keep="last").sort_values("date")

    # Merge with any previously saved TV stitch rows so history only grows!
    if os.path.isfile(OUT_PATH):
        prev = pd.read_csv(OUT_PATH)
        out = pd.concat([prev, out], ignore_index=True).drop_duplicates(subset=["date"], keep="last").sort_values("date")

    out.to_csv(OUT_PATH, index=False)
    print(f"[ok] Saved {len(out)} NSE:INDIAVIX 60m bars ({out['date'].iloc[0]} -> {out['date'].iloc[-1]}) | close=[{c_min:.2f}, {c_max:.2f}] -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
