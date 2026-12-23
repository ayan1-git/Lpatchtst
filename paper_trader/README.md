# MIDCPNIFTY Paper Trading Platform

Zero-lag, local HTML paper trading platform for **NIFTY Midcap Select (`NSE:NIFTY_MID_SELECT`, lot size `120`)** that runs three independent decision engines **sequentially** (releasing memory between models):

1. **TradingView MCP** → fetches 30-min OHLCV bars and marks open positions to market.
2. **LPatchTST** (local Kaggle Run 04 bundle, 3-seed ensemble) → exits subprocess to free RAM.
3. **Kronos** (`~/Desktop/Kronos_trading`, read-only in its `.venv`) → converts predicted price delta (bps) into `LONG` / `SHORT` / `HOLD`, then exits subprocess to free RAM.
4. **Gemini CLI** (strictly blind — runs in an empty temp folder with zero model outputs or open-position context) → researches today's technicals, fundamentals, macro/flows & risks via web search and emits strict JSON (`LONG` | `SHORT` | `HOLD`).
5. **Combiner + Paper Ledger** → combines signals (`weighted_score`, `majority_vote`, or `unanimous`), applies realistic NSE index-futures fees/slippage (`5.7 bps` RT default), and tracks cash, margin, realized/unrealized PnL, equity curve, and trade blotter in `paper_trader/runtime/state.json`.

## Launch

```bash
cd /home/ayanmarvin124/Lpatchtst

# Optional (only needed for live TradingView fetch):
bash tradingview-mcp/scripts/launch_tv_debug_linux.sh

# Start the local server and open http://127.0.0.1:8787
python3 paper_trader/server.py
```

You can also open `paper_trader/index.html` directly to view an exported `state.json` snapshot offline (running models / TradingView requires `server.py`).

## Gemini CLI Auth Setup (one-time)

If the Gemini step returns exit code `41` (`Please set an Auth method`):
- Run `gemini` once interactively in a terminal and pick **Login with Google** (writes `~/.gemini/settings.json`), **or**
- Set `Gemini Auth Mode` in Settings to `GOOGLE_GENAI_USE_GCA=true` (if applicable to your account) or export `GEMINI_API_KEY` in the shell before launching `server.py`, **or**
- Paste a JSON decision manually directly inside the **Gemini Research** card to re-combine immediately.
