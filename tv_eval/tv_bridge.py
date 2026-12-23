"""TradingView Desktop MCP CLI bridge (adapted cleanly from Kronos_trading).

Features:
  - Auto-discovers `tradingview-mcp/src/cli/index.js` inside this repo
    (falls back to `~/Desktop/Kronos_trading/tradingview-mcp`).
  - Uses subprocess stdout redirection to a temp file (bypasses 64KB pipe limit,
    no `os.system` shell interpolation).
  - Optionally switches chart symbol / 30-min timeframe and scrolls back so
    TradingView loads enough history for feature warmup before Aug 2026.
  - Converts Unix epoch seconds -> Asia/Kolkata tz-naive timestamps matching
    `data/*.csv` (`09:15`..`15:15`).
  - Drops an incomplete live bar if still forming, deduplicates, sorts, and
    optionally stitches with historical CSVs when TradingView history is short.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_IST = timezone(timedelta(hours=5, minutes=30))

_MCP_CANDIDATES = [
    os.path.join(_REPO_ROOT, "tradingview-mcp", "src", "cli", "index.js"),
    os.path.join(_REPO_ROOT, "tv_eval", "tradingview-mcp", "src", "cli", "index.js"),
    os.path.expanduser("~/Desktop/Kronos_trading/tradingview-mcp/src/cli/index.js"),
]


def find_mcp_cli(explicit_path: str | None = None) -> str:
    if explicit_path:
        p = os.path.expanduser(explicit_path)
        if os.path.isfile(p):
            return p
        raise FileNotFoundError(f"tradingview-mcp CLI not found at: {explicit_path}")
    for cand in _MCP_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        "Could not locate tradingview-mcp/src/cli/index.js in: "
        + ", ".join(_MCP_CANDIDATES)
    )


def _run_tv_cli(args: list[str], cli_path: str, timeout: int = 60) -> dict:
    """Invoke `node <cli_path> <args...>` redirecting stdout to a temp file."""
    with tempfile.NamedTemporaryFile(mode="w+b", suffix=".json", delete=False) as tf_out:
        out_path = tf_out.name
    with tempfile.NamedTemporaryFile(mode="w+b", suffix=".log", delete=False) as tf_err:
        err_path = tf_err.name

    try:
        with open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
            proc = subprocess.run(
                ["node", cli_path, *args],
                stdout=fout,
                stderr=ferr,
                timeout=timeout,
            )
        with open(out_path, "r", encoding="utf-8", errors="replace") as f:
            raw_out = f.read().strip()
        with open(err_path, "r", encoding="utf-8", errors="replace") as f:
            raw_err = f.read().strip()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Node.js (`node`) was not found on PATH. Ensure Node v18+ is installed/activated."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"TradingView MCP command timed out after {timeout}s: {' '.join(args)}") from exc
    finally:
        for fp in (out_path, err_path):
            if os.path.exists(fp):
                os.unlink(fp)

    if proc.returncode != 0:
        msg = raw_err or raw_out or f"exit code {proc.returncode}"
        raise RuntimeError(
            f"TradingView MCP failed ({' '.join(args)}): {msg[:600]}\n"
            "Make sure TradingView Desktop is running with --remote-debugging-port=9222:\n"
            f"  bash {os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(cli_path))), 'scripts', 'launch_tv_debug_linux.sh')}"
        )

    if not raw_out:
        raise RuntimeError(f"TradingView MCP returned empty output for: {' '.join(args)} (stderr={raw_err[:300]})")

    try:
        data = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from TradingView MCP ({exc.msg} at pos {exc.pos}): {raw_out[:300]}"
        ) from exc

    if not data.get("success", False):
        raise RuntimeError(f"TradingView MCP error: {data.get('error', data)}")
    return data


def get_chart_state(cli_path: str | None = None) -> dict:
    cli = find_mcp_cli(cli_path)
    return _run_tv_cli(["state"], cli)


def _sym_core(sym: str | None) -> str:
    return str(sym or "").upper().replace("NSE_DLY:", "").replace("NSE:", "").strip()


def set_symbol_and_timeframe(
    symbol: str | None = None,
    timeframe: str = "30",
    cli_path: str | None = None,
    wait_sec: float = 2.0,
) -> dict:
    cli = find_mcp_cli(cli_path)
    if symbol:
        want = _sym_core(symbol)
        _run_tv_cli(["symbol", symbol], cli, timeout=45)
        time.sleep(wait_sec)
        # Poll until TradingView actually finishes switching the chart symbol
        state = _run_tv_cli(["state"], cli, timeout=30)
        for _ in range(8):
            if _sym_core(state.get("symbol")) == want:
                break
            time.sleep(1.0)
            state = _run_tv_cli(["state"], cli, timeout=30)
        if _sym_core(state.get("symbol")) != want:
            raise RuntimeError(
                f"TradingView chart did not switch to {symbol} (still on {state.get('symbol')}). "
                "Aborting to avoid saving duplicate bars."
            )
    else:
        state = _run_tv_cli(["state"], cli, timeout=30)
    if str(state.get("resolution", "")).strip() != str(timeframe).strip():
        _run_tv_cli(["timeframe", str(timeframe)], cli, timeout=45)
        time.sleep(wait_sec)
        state = _run_tv_cli(["state"], cli, timeout=30)
    return state


def scroll_to_load_history(
    target_date: str,
    cli_path: str | None = None,
    wait_sec: float = 2.5,
) -> None:
    """Scroll TradingView chart back to `target_date` (YYYY-MM-DD) to trigger lazy loading."""
    cli = find_mcp_cli(cli_path)
    try:
        _run_tv_cli(["scroll", target_date], cli, timeout=45)
        time.sleep(wait_sec)
    except RuntimeError as exc:
        print(f"  [warn] scroll {target_date} failed (continuing with loaded bars): {exc}")


def _peek_last_bar(cli: str) -> tuple[float, int] | None:
    try:
        d = _run_tv_cli(["ohlcv", "-n", "3"], cli, timeout=30)
        bars = d.get("bars") or []
        if bars:
            b = bars[-1]
            return (round(float(b["close"]), 2), int(b["time"]))
    except Exception:
        pass
    return None


def fetch_tv_ohlcv(
    count: int = 5000,
    symbol: str | None = None,
    timeframe: str = "30",
    scroll_date: str | None = None,
    drop_incomplete_live_bar: bool = True,
    filter_regular_session: bool = True,
    cli_path: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Fetch up to 5000 bars from TradingView Desktop and normalize to IST tz-naive."""
    cli = find_mcp_cli(cli_path)
    prev_state = None
    prev_bar = None
    if symbol:
        try:
            prev_state = _run_tv_cli(["state"], cli, timeout=20)
        except Exception:
            prev_state = None
        if prev_state and _sym_core(prev_state.get("symbol")) != _sym_core(symbol):
            prev_bar = _peek_last_bar(cli)

    state = set_symbol_and_timeframe(symbol=symbol, timeframe=timeframe, cli_path=cli)
    res_now = str(state.get("resolution", "")).strip()
    sym_now = str(state.get("symbol", symbol or "UNKNOWN"))
    if res_now != str(timeframe):
        raise RuntimeError(
            f"Chart resolution is '{res_now}' (expected '{timeframe}' = 30m). "
            "Switch the chart timeframe to 30m and retry."
        )

    # Wait until TradingView replaces the previous symbol's cached bars over WebSocket
    if prev_bar is not None:
        switched_bars = False
        for _ in range(15):
            cur_bar = _peek_last_bar(cli)
            if cur_bar is not None and cur_bar[0] != prev_bar[0]:
                switched_bars = True
                break
            time.sleep(1.0)
        if not switched_bars:
            raise RuntimeError(
                f"TradingView reported symbol={sym_now}, but bar close stayed {prev_bar[0]} "
                "(stale bar cache from previous symbol). Retry once chart finishes loading."
            )

    if scroll_date:
        scroll_to_load_history(scroll_date, cli_path=cli)
        # Re-read state briefly after scroll triggers history load
        prev_n = 0
        for _ in range(4):
            try:
                tmp = _run_tv_cli(["ohlcv", "-n", str(min(int(count), 5000)), "--summary"], cli, timeout=45)
                cur_n = int(tmp.get("bar_count", 0))
                if cur_n > prev_n:
                    prev_n = cur_n
                    time.sleep(1.5)
                else:
                    break
            except Exception:
                break

    data = _run_tv_cli(["ohlcv", "-n", str(min(int(count), 5000))], cli, timeout=90)
    bars = data.get("bars", [])
    if not bars:
        raise RuntimeError(f"No bars returned from TradingView for {sym_now}.")

    df = pd.DataFrame(bars)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype(float) if "volume" in df.columns else 0.0

    # Match `data/*.csv` convention: Unix epoch -> Asia/Kolkata wall-clock, tz-naive
    dt_ist = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    df.index = pd.DatetimeIndex(dt_ist, name="date")
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Drop an unfinished currently-forming candle so we never act on partial OHLC
    if drop_incomplete_live_bar and len(df) > 0:
        now_ist = datetime.now(_IST).replace(tzinfo=None)
        last_ts = df.index[-1]
        bar_mins = 15 if (last_ts.hour == 15 and last_ts.minute == 15) else 30
        if now_ist < last_ts + timedelta(minutes=bar_mins):
            df = df.iloc[:-1]

    if filter_regular_session and len(df) > 0:
        hhmm = df.index.hour * 100 + df.index.minute
        df = df.loc[(hhmm >= 915) & (hhmm <= 1515)]

    meta = {
        "symbol": sym_now,
        "resolution": res_now,
        "total_available_on_chart": int(data.get("total_available", len(df))),
        "fetched_rows": int(len(df)),
        "start": str(df.index[0]) if len(df) else None,
        "end": str(df.index[-1]) if len(df) else None,
    }
    return df, meta


def stitch_with_history_csv(tv_df: pd.DataFrame, hist_csv_path: str) -> pd.DataFrame:
    """Prepend local historical CSV bars strictly older than `tv_df` for warmup."""
    hist = pd.read_csv(hist_csv_path)
    tcol = next((c for c in hist.columns if c.lower() in ("date", "datetime", "time")), None)
    if tcol is None:
        hist = pd.read_csv(hist_csv_path, index_col=0, parse_dates=True)
    else:
        hist[tcol] = pd.to_datetime(hist[tcol])
        hist = hist.set_index(tcol)
    hist.columns = [c.lower().strip() for c in hist.columns]
    if getattr(hist.index, "tz", None) is not None:
        hist.index = hist.index.tz_convert("Asia/Kolkata").tz_localize(None)
    hist = hist[["open", "high", "low", "close", "volume"]].sort_index()
    hist = hist[~hist.index.duplicated(keep="last")]
    hhmm = hist.index.hour * 100 + hist.index.minute
    hist = hist.loc[(hhmm >= 915) & (hhmm <= 1515)]

    if len(tv_df) > 0:
        first_tv = tv_df.index[0]
        last_hist = hist.index[-1]
        gap_days = (first_tv - last_hist).days
        if gap_days > 5:
            print(
                f"  [warn] Gap of {gap_days} days between local CSV end ({last_hist.date()}) "
                f"and TradingView start ({first_tv.date()}). Warmup features will cross that gap."
            )
    combined = pd.concat([hist, tv_df], axis=0).sort_index()
    # Prefer TradingView values on overlapping timestamps
    combined = combined[~combined.index.duplicated(keep="last")]
    combined.index.name = "date"
    return combined


def sanitize_symbol(symbol: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in symbol.strip())
