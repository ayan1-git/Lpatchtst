"""One-command runner: fetch Aug-Dec 2026 bars from TradingView MCP & evaluate realistically.

Examples:
  # Fetch currently open TradingView 30m chart and evaluate Aug-Dec 2026:
  python tv_eval/run_tv_eval.py --start 2026-08-01 --end 2026-12-31

  # Fetch multiple NSE symbols automatically via TradingView MCP:
  python tv_eval/run_tv_eval.py \\
      --symbols NSE:NIFTY,NSE:BANKNIFTY,NSE:CNXFINANCE,NSE:CNXIT \\
      --count 5000 --scroll-date 2026-04-01 \\
      --start 2026-08-01 --end 2026-12-31

  # Whole-lot Rupee simulation for NIFTY futures (e.g. ₹10L capital, lot size 75):
  python tv_eval/run_tv_eval.py --symbols NSE:NIFTY --capital 1000000 --lot-size 75

  # Offline CSV mode (test engine or re-run saved fetched CSVs without TradingView):
  python tv_eval/run_tv_eval.py --csv "data/NIFTY 50_30minute.csv" --start 2026-01-01 --end 2026-04-08
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
for p in (_THIS_DIR, os.path.join(_REPO_ROOT, "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pandas as pd  # noqa: E402

from backtest_engine import compute_series_metrics  # noqa: E402
from realistic_backtest import FuturesCostModel, evaluate_symbol_realistic, load_artifacts  # noqa: E402
from tv_bridge import fetch_tv_ohlcv, sanitize_symbol, stitch_with_history_csv  # noqa: E402


def _default_bundle_path() -> str:
    candidates = [
        os.path.join(_REPO_ROOT, "models", "lpatchtst_bundle.pt"),
        os.path.join(_THIS_DIR, "models", "lpatchtst_bundle.pt"),
    ]
    return next((c for c in candidates if os.path.exists(c)), candidates[0])


def _default_hgb_path(bundle_path: str) -> str:
    cand = os.path.join(os.path.dirname(bundle_path), "hgb_baseline.pkl")
    if os.path.exists(cand):
        return cand
    return os.path.join(_REPO_ROOT, "models", "hgb_baseline.pkl")


def main() -> None:
    parser = argparse.ArgumentParser(description="TradingView MCP Aug-Dec 2026 realistic LPatchTST evaluator")
    parser.add_argument("--symbols", default=None, help="Comma-separated TradingView symbols (omit to use active chart)")
    parser.add_argument("--csv", default=None, help="Offline CSV path(s), comma-separated (skips TradingView MCP)")
    parser.add_argument("--stitch-history", default=None, help="Optional local CSV to prepend for warmup (single symbol)")
    parser.add_argument("--count", type=int, default=5000, help="Bars to request from TradingView (max 5000)")
    parser.add_argument("--scroll-date", default="2026-04-01", help="Date to scroll back to for warmup (empty to disable)")
    parser.add_argument("--start", default="2026-08-01", help="Eval window start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-12-31", help="Eval window end date (YYYY-MM-DD)")
    parser.add_argument("--rebal-tod", default="11:15", help="Daily rebalance decision bar (IST HH:MM)")
    parser.add_argument("--cost-bps", type=float, default=None, help="Override total round-trip cost in bps (default: 5.7 bps NSE futures model)")
    parser.add_argument("--capital", type=float, default=None, help="Optional starting capital (INR) for whole-lot futures sim")
    parser.add_argument("--lot-size", type=int, default=None, help="Optional contract lot size (e.g. 75 for NIFTY)")
    parser.add_argument("--max-leverage", type=float, default=1.0, help="Max notional leverage for whole-lot futures sim (e.g. 2.0-5.0 for NSE margin; default 1.0)")
    parser.add_argument("--bundle", default=None, help="Path to Kaggle lpatchtst_bundle.pt")
    parser.add_argument("--hgb", default=None, help="Path to Kaggle hgb_baseline.pkl")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch and save CSVs into tv_eval/fetched/")
    parser.add_argument("--keep-live-bar", action="store_true", help="Do not drop currently forming bar")
    parser.add_argument("--cli-path", default=None, help="Explicit path to tradingview-mcp/src/cli/index.js")
    parser.add_argument("--out-dir", default=os.path.join(_THIS_DIR, "results"))
    parser.add_argument("--fetch-dir", default=os.path.join(_THIS_DIR, "fetched"))
    args = parser.parse_args()

    os.makedirs(args.fetch_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    datasets: list[tuple[str, pd.DataFrame]] = []

    if args.csv:
        for path in [x.strip() for x in args.csv.split(",") if x.strip()]:
            df = pd.read_csv(path)
            tcol = next((c for c in df.columns if c.lower() in ("date", "datetime", "time")), None)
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
            df = df.loc[(hhmm >= 915) & (hhmm <= 1515)]
            label = os.path.splitext(os.path.basename(path))[0]
            datasets.append((label, df))
    else:
        sym_list = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else [None]
        scroll = args.scroll_date.strip() if args.scroll_date else None
        for sym in sym_list:
            df, meta = fetch_tv_ohlcv(
                count=args.count,
                symbol=sym,
                timeframe="30",
                scroll_date=scroll,
                drop_incomplete_live_bar=not args.keep_live_bar,
                cli_path=args.cli_path,
            )
            label = meta["symbol"]
            if args.stitch_history and len(sym_list) == 1:
                df = stitch_with_history_csv(df, args.stitch_history)
            save_path = os.path.join(args.fetch_dir, f"{sanitize_symbol(label)}_30m.csv")
            df.to_csv(save_path)
            print(f"[fetched] {label}: {len(df):,} bars ({meta['start']} -> {meta['end']}) -> {save_path}")

            # Warmup check before start date
            n_pre = int((df.index < pd.Timestamp(args.start)).sum())
            if n_pre < 780:
                print(
                    f"  [warn] Only {n_pre} bars before {args.start} (recommended >= 780 for vol_z + 260 lookback). "
                    "Scroll the chart further left or pass --stitch-history <local.csv>."
                )
            datasets.append((label, df))

    if args.fetch_only:
        print("Fetch-only complete.")
        return

    bundle_path = args.bundle or _default_bundle_path()
    hgb_path = args.hgb or _default_hgb_path(bundle_path)
    bundle, models, scaler, hgb_model, device = load_artifacts(bundle_path, hgb_path=hgb_path)
    cost_model = FuturesCostModel.from_total_rt_bps(args.cost_bps) if args.cost_bps is not None else FuturesCostModel()

    print(
        f"Loaded bundle: {bundle_path} ({len(models)} seed(s), device={device}, hgb={'yes' if hgb_model is not None else 'no'})"
    )

    all_reports = []
    port_series, bh_series = [], []
    for label, df in datasets:
        rep, pr, br = evaluate_symbol_realistic(
            symbol_label=label,
            df=df,
            bundle=bundle,
            models=models,
            scaler=scaler,
            hgb_model=hgb_model,
            device=device,
            start_date=args.start,
            end_date=args.end,
            cost_model=cost_model,
            rebalance_tod=args.rebal_tod,
            capital=args.capital if len(datasets) == 1 else None,
            lot_size=args.lot_size if len(datasets) == 1 else None,
            max_leverage=args.max_leverage,
            out_dir=args.out_dir,
        )
        all_reports.append(rep)
        if not pr.empty:
            port_series.append(pr.rename(label))
            bh_series.append(br.rename(label))

    if len(port_series) >= 2:
        eq_p = pd.concat(port_series, axis=1).mean(axis=1)
        eq_b = pd.concat(bh_series, axis=1).mean(axis=1)
        mp = compute_series_metrics(eq_p)
        mb = compute_series_metrics(eq_b)
        print("\n" + "=" * 86)
        print(f"EQUAL-WEIGHT PORTFOLIO ({len(port_series)} symbols) [{args.start} .. {args.end}] ({cost_model.total_rt_bps:.1f} bps RT)")
        print("=" * 86)
        print(
            f"  LPatchTST EW | CumRet={mp['cum_ret']:+.2%} | AnnRet={mp['ann_ret']:+.2%} | "
            f"Sharpe={mp['sharpe']:+.2f} | MDD={mp['max_dd']:.1%}"
        )
        print(
            f"  Buy&Hold EW  | CumRet={mb['cum_ret']:+.2%} | AnnRet={mb['ann_ret']:+.2%} | "
            f"Sharpe={mb['sharpe']:+.2f} | MDD={mb['max_dd']:.1%}"
        )
        port_out = os.path.join(args.out_dir, "portfolio_summary.json")
        with open(port_out, "w") as f:
            json.dump({"symbols": [r["symbol"] for r in all_reports], "lpatchtst_ew": mp, "bh_ew": mb, "cost_model": cost_model.to_dict()}, f, indent=2)
        print(f"Saved portfolio summary -> {port_out}")


if __name__ == "__main__":
    main()
