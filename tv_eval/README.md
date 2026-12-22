# `tv_eval` — TradingView MCP Inference & Realistic Out-of-Time Backtest

Fetches fresh **Aug–Dec 2026 30-min OHLCV bars** from TradingView Desktop via `tradingview-mcp/` (copied from `~/Desktop/Kronos_trading/tradingview-mcp`) and evaluates the trained `LPatchTST` bundle with realistic execution and Indian index-futures costs.

## 1. Place Your Kaggle Run 04 Model Artifacts
Unzip `lpatchtst_artifacts.zip` downloaded from Kaggle and copy these into `models/`:
- `models/lpatchtst_bundle.pt`
- `models/hgb_baseline.pkl` *(optional; needed for `HGB` and `Blend`)*

## 2. Launch TradingView Desktop in Debug Mode
```bash
bash tradingview-mcp/scripts/launch_tv_debug_linux.sh
```
Open a 30-minute chart (e.g. `NSE:NIFTY`) and make sure it has loaded history back before May 2026 (needed for `520`-bar `vol_z` + `260`-bar `LOOKBACK_WINDOW` warmup).

## 3. Run Realistic Aug–Dec 2026 Evaluation
Single active chart:
```bash
python tv_eval/run_tv_eval.py --start 2026-08-01 --end 2026-12-31
```

Multiple liquid NSE indices automatically:
```bash
python tv_eval/run_tv_eval.py \
  --symbols NSE:NIFTY,NSE:BANKNIFTY,NSE:CNXFINANCE,NSE:CNXIT \
  --count 5000 --scroll-date 2026-04-01 \
  --start 2026-08-01 --end 2026-12-31
```

With whole-lot NIFTY futures Rupee simulation:
```bash
python tv_eval/run_tv_eval.py \
  --symbols NSE:NIFTY --capital 1000000 --lot-size 75 \
  --start 2026-08-01 --end 2026-12-31
```

If TradingView doesn't scroll back far enough for warmup, stitch your local historical CSV:
```bash
python tv_eval/run_tv_eval.py \
  --symbols NSE:NIFTY --stitch-history "data/NIFTY 50_30minute.csv" \
  --start 2026-08-01 --end 2026-12-31
```

Fetch only (saves CSVs to `tv_eval/fetched/` for repeated offline runs):
```bash
python tv_eval/run_tv_eval.py --symbols NSE:NIFTY,NSE:BANKNIFTY --fetch-only
```

Offline CSV check (no TradingView required):
```bash
python tv_eval/run_tv_eval.py --csv "data/NIFTY 50_30minute.csv" --start 2026-01-01 --end 2026-04-08
```

## Realism Safeguards
- **IST tz-naive alignment** (`09:15..15:15`) matching `data/*.csv`.
- **Drops currently-forming live bar** (`--keep-live-bar` to override).
- **Zero lookahead:** decision at close of bar `t` (`11:15`), fill at `open[t+1]` (`11:45`) with adverse slippage, exit at next rebalance's fill `open`.
- **NSE Index Futures cost model (default `5.7 bps` RT):** brokerage `1.0` + exchange/SEBI/GST `0.5` + stamp `0.2` + STT sell `2.0` + slippage `2.0` bps (override with `--cost-bps`), plus a `0..30 bps` sensitivity table.
- Outputs trade-by-trade ledger CSV (`tv_eval/results/<symbol>_trades.csv`) and summary JSON (`tv_eval/results/<symbol>_summary.json`).
