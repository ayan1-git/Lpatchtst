"""Default settings and path helpers for the MIDCPNIFTY paper trading platform."""
from __future__ import annotations

import os
from copy import deepcopy

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.dirname(os.path.abspath(__file__))
RUNTIME_DIR = os.path.join(PAPER_DIR, "runtime")
STATE_PATH = os.path.join(RUNTIME_DIR, "state.json")
LATEST_CSV_PATH = os.path.join(RUNTIME_DIR, "latest_ohlcv.csv")
CHART_CACHE_PATH = os.path.join(RUNTIME_DIR, "latest_chart.json")

KRONOS_REPO = os.path.expanduser("~/Desktop/Kronos_trading")
DEFAULT_LPATCH_BUNDLE = os.path.join(REPO_ROOT, "models", "lpatchtst_bundle.pt")
DEFAULT_HGB_PATH = os.path.join(REPO_ROOT, "models", "hgb_baseline.pkl")
DEFAULT_CACHED_CSV = os.path.join(REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_NIFTY_MID_SELECT_30m.csv")
DEFAULT_MCP_CLI = os.path.join(REPO_ROOT, "tradingview-mcp", "src", "cli", "index.js")
LEDGER_DB_PATH = os.path.join(RUNTIME_DIR, "ledger.db")
TRADES_ARCHIVE_CSV_PATH = os.path.join(RUNTIME_DIR, "trades_archive.csv")
BACKUPS_DIR = os.path.join(RUNTIME_DIR, "backups")
CHARTS_DIR = os.path.join(RUNTIME_DIR, "charts")

# Verified 2026 NSE F&O index presets
ASSET_PRESETS: dict[str, dict] = {
    "MIDCPNIFTY": {
        "key": "MIDCPNIFTY",
        "symbol": "NSE:NIFTY_MID_SELECT",
        "display_name": "NIFTY Midcap Select (MIDCPNIFTY)",
        "short_name": "MIDCPNIFTY",
        "lot_size": 120,
        "csv_path": os.path.join(REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_NIFTY_MID_SELECT_30m.csv"),
    },
    "NIFTY": {
        "key": "NIFTY",
        "symbol": "NSE:NIFTY",
        "display_name": "Nifty 50 (NIFTY)",
        "short_name": "NIFTY 50",
        "lot_size": 65,
        "csv_path": os.path.join(REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_NIFTY_30m.csv"),
    },
    "BANKNIFTY": {
        "key": "BANKNIFTY",
        "symbol": "NSE:BANKNIFTY",
        "display_name": "Nifty Bank (BANKNIFTY)",
        "short_name": "BANKNIFTY",
        "lot_size": 30,
        "csv_path": os.path.join(REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_BANKNIFTY_30m.csv"),
    },
    "FINNIFTY": {
        "key": "FINNIFTY",
        "symbol": "NSE:CNXFINANCE",
        "display_name": "Nifty Financial Services (FINNIFTY)",
        "short_name": "FINNIFTY",
        "lot_size": 60,
        "csv_path": os.path.join(REPO_ROOT, "tv_eval", "fetched", "NSE_DLY_CNXFINANCE_30m.csv"),
    },
}


def canonical_asset_key(symbol_or_key: str | None) -> str:
    """Normalize TradingView/NSE variants (e.g. NSE_DLY:NIFTY -> NIFTY)."""
    raw = str(symbol_or_key or "MIDCPNIFTY").strip().upper()
    norm = raw.replace("NSE_DLY:", "").replace("NSE:", "").strip()
    aliases = {
        "MIDCPNIFTY": "MIDCPNIFTY",
        "NIFTY_MID_SELECT": "MIDCPNIFTY",
        "NIFTY MIDCAP SELECT": "MIDCPNIFTY",
        "MIDCAP": "MIDCPNIFTY",
        "NIFTY": "NIFTY",
        "NIFTY 50": "NIFTY",
        "NIFTY50": "NIFTY",
        "BANKNIFTY": "BANKNIFTY",
        "NIFTY BANK": "BANKNIFTY",
        "CNXBANK": "BANKNIFTY",
        "FINNIFTY": "FINNIFTY",
        "CNXFINANCE": "FINNIFTY",
        "NIFTY FIN SERVICE": "FINNIFTY",
        "NIFTY FINANCE": "FINNIFTY",
        "NIFTY FINANCIAL SERVICES": "FINNIFTY",
    }
    if norm in aliases:
        return aliases[norm]
    if raw in ASSET_PRESETS:
        return raw
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in norm) or "MIDCPNIFTY"


def get_asset_preset(symbol_or_key: str | None) -> dict | None:
    return ASSET_PRESETS.get(canonical_asset_key(symbol_or_key))

DEFAULT_SETTINGS: dict = {
    # Instrument & Data
    "asset_key": "MIDCPNIFTY",
    "symbol": "NSE:NIFTY_MID_SELECT",
    "display_name": "NIFTY Midcap Select (MIDCPNIFTY)",
    "timeframe": "30",
    "data_source": "tv",  # "tv" or "csv"
    "csv_path": DEFAULT_CACHED_CSV,
    "fetch_count": 2500,
    "scroll_date": "",
    "keep_live_bar": False,

    # Virtual Account & Sizing
    "starting_capital": 1_000_000.0,
    "sizing_mode": "lots",          # "lots" or "fractional"
    "lot_size": 120,                # Revised NSE MIDCPNIFTY lot size
    "max_leverage": 3.0,            # 1 lot @ 14,250 ≈ ₹17.1L notional inside ₹30L buying power
    "position_fraction": 1.0,       # Used in fractional mode (or fraction of max lots)

    # Explicit NSE Index Futures Cost Model (bps)
    "brokerage_rt_bps": 1.0,
    "exchange_sebi_gst_rt_bps": 0.5,
    "stamp_buy_bps": 0.2,
    "stt_sell_bps": 2.0,
    "slippage_rt_bps": 2.0,

    # Model Toggles (sequential execution order)
    "enable_lpatchtst": True,
    "quant_engine": "specialist_desk",  # "specialist_desk" (7-family desk!) | "lpatchtst" (single model)
    "specialist_demean": False,         # raw-z won BOTH 8-yr WFV (+1.66 VT12) & 5-idx Aug-Dec 2026 (+1.88 VT12)
    "enable_kronos": True,
    "enable_gemini": True,

    # LPatchTST Settings
    "lpatch_deadband": 0.0,         # Extra z-score deadband to emit HOLD
    "lpatch_device": "cpu",         # "cpu" or "cuda" or "auto"

    # Kronos Settings
    "kronos_repo": KRONOS_REPO,
    "kronos_lookback": 400,
    "kronos_pred_len": 13,          # 13 × 30m ≈ 1 trading day (aligned w/ LPatchTST H=13)
    "kronos_sample_count": 3,       # Increase to 5-10 on faster hardware
    "kronos_temperature": 0.6,
    "kronos_top_p": 0.9,
    "kronos_signal_mode": "blend",  # "endpoint" | "mean_path" | "blend" (60% end + 40% mean)
    "kronos_threshold_bps": 25.0,   # ±0.25% (~4.4x 5.7bps cost) to trigger LONG/SHORT vs HOLD
    "kronos_timeout_sec": 300,

    # Research Agent Settings — blind to LPatchTST & Kronos!
    # Default uses Antigravity CLI (`agy`) so your Antigravity subscription works directly
    # (Google retired individual consumer sign-in on standalone `gemini-cli`).
    "research_provider": "agy",     # "agy" | "gemini_cli"
    "agy_cli": "~/.gemini/bin/agy",
    "agy_effort": "high",           # "" | "low" | "medium" | "high" | "xhigh" (Helium default: high)
    "gemini_cli": "gemini",
    "gemini_model": "gemini-helium",  # Antigravity CLI Gemini Helium model ID
    "research_system_prompt_path": os.path.join(PAPER_DIR, "research_system_prompt.md"),
    "gemini_auth_mode": "default",  # "default" | "gca" | "env_api_key"
    "gemini_approval_mode": "default",  # "default" | "yolo"
    "gemini_allowed_tools": "google_web_search,web_fetch",
    "gemini_include_price_context": True,  # Factual spot price/day range only; zero model outputs
    "gemini_timeout_sec": 180,

    # Signal Combiner
    "combine_mode": "weighted_score",  # "weighted_score" | "majority_vote" | "unanimous"
    "weight_lpatchtst": 0.40,
    "weight_kronos": 0.30,
    "weight_gemini": 0.30,
    "score_threshold": 0.25,           # Combined score cut for weighted_score mode
    "min_active_models": 1,            # Require at least N valid model outputs to act
    "hold_behavior": "keep",           # "keep" (avoid churn) | "flatten" (go flat on HOLD)
    "auto_execute": True,              # Automatically apply combined signal to paper account
}


def get_default_settings() -> dict:
    return deepcopy(DEFAULT_SETTINGS)


def sanitize_settings(raw: dict | None, base: dict | None = None) -> dict:
    out = deepcopy(base if base is not None else DEFAULT_SETTINGS)
    if not isinstance(raw, dict):
        return out

    float_bounds = {
        "starting_capital": (10_000.0, 1_000_000_000.0),
        "max_leverage": (0.1, 20.0),
        "position_fraction": (0.05, 1.0),
        "brokerage_rt_bps": (0.0, 50.0),
        "exchange_sebi_gst_rt_bps": (0.0, 50.0),
        "stamp_buy_bps": (0.0, 50.0),
        "stt_sell_bps": (0.0, 50.0),
        "slippage_rt_bps": (0.0, 100.0),
        "lpatch_deadband": (0.0, 5.0),
        "kronos_temperature": (0.05, 2.0),
        "kronos_top_p": (0.1, 1.0),
        "kronos_threshold_bps": (1.0, 500.0),
        "weight_lpatchtst": (0.0, 10.0),
        "weight_kronos": (0.0, 10.0),
        "weight_gemini": (0.0, 10.0),
        "score_threshold": (0.0, 1.0),
    }
    int_bounds = {
        "fetch_count": (600, 5000),
        "lot_size": (1, 10_000),
        "kronos_lookback": (100, 512),
        "kronos_pred_len": (1, 52),
        "kronos_sample_count": (1, 20),
        "kronos_timeout_sec": (30, 900),
        "gemini_timeout_sec": (20, 600),
        "min_active_models": (1, 3),
    }
    bool_keys = {
        "keep_live_bar",
        "enable_lpatchtst",
        "specialist_demean",
        "enable_kronos",
        "enable_gemini",
        "gemini_include_price_context",
        "auto_execute",
    }
    enum_keys = {
        "data_source": ("tv", "csv"),
        "sizing_mode": ("lots", "fractional"),
        "lpatch_device": ("cpu", "cuda", "auto"),
        "kronos_signal_mode": ("endpoint", "mean_path", "blend"),
        "gemini_auth_mode": ("default", "gca", "env_api_key"),
        "gemini_approval_mode": ("default", "yolo"),
        "research_provider": ("agy", "gemini_cli"),
        "agy_effort": ("", "low", "medium", "high", "xhigh"),
        "combine_mode": ("weighted_score", "majority_vote", "unanimous"),
        "quant_engine": ("specialist_desk", "lpatchtst"),
        "hold_behavior": ("keep", "flatten"),
    }
    str_keys = {
        "asset_key", "symbol", "display_name", "timeframe", "csv_path", "scroll_date",
        "kronos_repo", "agy_cli", "gemini_cli", "gemini_model", "gemini_allowed_tools", "research_system_prompt_path",
    }

    for k, v in raw.items():
        if k not in out:
            continue
        if k in bool_keys:
            out[k] = bool(v)
        elif k in float_bounds:
            lo, hi = float_bounds[k]
            try:
                out[k] = max(lo, min(hi, float(v)))
            except (TypeError, ValueError):
                pass
        elif k in int_bounds:
            lo, hi = int_bounds[k]
            try:
                out[k] = max(lo, min(hi, int(round(float(v)))))
            except (TypeError, ValueError):
                pass
        elif k in enum_keys:
            if str(v) in enum_keys[k]:
                out[k] = str(v)
        elif k in str_keys and v is not None:
            out[k] = str(v).strip()

    return out


def side_cost_fracs(settings: dict) -> tuple[float, float, float]:
    """Return `(buy_cost_frac, sell_cost_frac, total_rt_bps)` for NSE futures."""
    sym_half = 0.5 * (
        float(settings["brokerage_rt_bps"])
        + float(settings["exchange_sebi_gst_rt_bps"])
        + float(settings["slippage_rt_bps"])
    )
    buy_bps = sym_half + float(settings["stamp_buy_bps"])
    sell_bps = sym_half + float(settings["stt_sell_bps"])
    return buy_bps * 1e-4, sell_bps * 1e-4, buy_bps + sell_bps
