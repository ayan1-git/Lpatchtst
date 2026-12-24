"""Fetch Tier 1 daily exogenous macro/volatility series from FRED into data_exog/.

Uses official St. Louis Fed FRED public CSV downloads (no auth, no API key,
no scraping/cookies). Freezes CSVs inside `data_exog/` so local 8-year WFV
ablations, Kaggle GPU training, and Aug-Dec 2026 TV evaluations all share the
exact same reproducible inputs.

Series fetched (with real-world live FRED publication lag notes):
  - spx.csv     : SP500        (S&P 500, 10-yr rolling on FRED; lag >= 1 cal day)
  - ndx.csv     : NASDAQCOM    (Nasdaq Composite, 2014+; lag >= 1 cal day)
  - vix.csv     : VIXCLS       (CBOE VIX close, 2014+; FRED lag >= 2 cal days)
  - us10y.csv   : DGS10        (US 10Y Treasury yield %, H.15; lag >= 2 cal days)
  - brent.csv   : DCOILBRENTEU (Brent crude $/bbl, EIA; lag >= 2-3 cal days)
  - baa10y.csv  : BAA10Y       (Moody's Baa credit spread %, 2014+; lag >= 2 cal days)
  - t10y2y.csv  : T10Y2Y       (US 10Y-2Y curve slope %, 2014+; lag >= 2 cal days)
  - usdinr.csv  : DEXINUS      (USD/INR H.10 weekly Mon release; lag >= 7 cal days)
  - dxy.csv     : DTWEXBGS     (Broad USD Index H.10 weekly Mon; lag >= 7 cal days)

Optional drop-in (if exported from TradingView Desktop `NSE:INDIAVIX` or Kaggle):
  - data_exog/india_vix.csv  (columns: date, close; auto-detected by exogenous_features.py!)
"""
from __future__ import annotations

import io
import os
import sys
import time

import pandas as pd
import requests

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "data_exog")

# key -> (fred_series_id, kind, default_min_lag_days, description)
FRED_SERIES: dict[str, tuple[str, str, int, str]] = {
    "spx":    ("SP500",        "level", 1, "S&P 500 index close"),
    "ndx":    ("NASDAQCOM",    "level", 1, "Nasdaq Composite close"),
    "vix":    ("VIXCLS",       "level", 2, "CBOE VIX close"),
    "us10y":  ("DGS10",        "rate",  2, "US 10Y Treasury yield (%)"),
    "brent":  ("DCOILBRENTEU", "level", 3, "Brent crude spot ($/bbl)"),
    "baa10y": ("BAA10Y",       "rate",  2, "Moody's Baa-10Y credit spread (%)"),
    "t10y2y": ("T10Y2Y",       "rate",  2, "US 10Y-2Y yield curve slope (%)"),
    "usdinr": ("DEXINUS",      "level", 7, "USD/INR (Fed H.10 weekly)"),
    "dxy":    ("DTWEXBGS",     "level", 7, "Broad USD index (Fed H.10 weekly)"),
}

START_DATE = "2014-01-01"


def fetch_fred_csv(series_id: str, start_date: str = START_DATE, kind: str = "level") -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if df.shape[1] < 2:
                raise RuntimeError(f"Unexpected CSV schema for {series_id}: cols={list(df.columns)}")
            df = df.iloc[:, :2].copy()
            df.columns = ["date", "close"]
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            df = df.dropna(subset=["date", "close"]).copy()
            if kind == "level":
                df = df[df["close"] > 0].copy()
            df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
            return df
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch FRED {series_id}: {last_err}")


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    failures = []
    print(f"Fetching {len(FRED_SERIES)} Tier 1 FRED exogenous series (from {START_DATE}) -> {OUT_DIR}")
    for key, (sid, kind, lag_d, desc) in FRED_SERIES.items():
        try:
            df = fetch_fred_csv(sid, START_DATE, kind=kind)
            out_path = os.path.join(OUT_DIR, f"{key}.csv")
            df.to_csv(out_path, index=False)
            if kind == "level":
                chg = df["close"].pct_change().dropna()
                stat = f"max|pct|={float(chg.abs().max()):.1%}"
            else:
                chg = df["close"].diff().dropna()
                stat = f"max|diff|={float(chg.abs().max()):.2f}"
            print(
                f"  [ok] {key:7s} ({sid:12s}, lag>={lag_d}d) | rows={len(df):4d} | "
                f"{df['date'].iloc[0]} -> {df['date'].iloc[-1]} | "
                f"range=[{df['close'].min():.2f}, {df['close'].max():.2f}] | {stat} | {desc}"
            )
        except Exception as exc:
            failures.append((key, sid, str(exc)))
            print(f"  [ERR] {key:7s} ({sid}): {exc}", file=sys.stderr)

    ivix_path = os.path.join(OUT_DIR, "india_vix.csv")
    if os.path.isfile(ivix_path):
        print(f"  [info] Found optional local India VIX: {ivix_path}")
    else:
        print(
            "  [info] Optional `data_exog/india_vix.csv` not present (NSE/Yahoo block headless fetches). "
            "Drop a daily CSV with `date,close` (e.g. from TradingView `NSE:INDIAVIX` export or Kaggle) "
            "to automatically enable India VIX + India VRP features."
        )

    if failures:
        print(f"\nCompleted with {len(failures)} failure(s).", file=sys.stderr)
        return 1
    print("\nAll FRED Tier 1 exogenous CSVs saved cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
