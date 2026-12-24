"""Strictly causal India-native exogenous feature loader & audit tests.

Supports the 4 historical India-native datasets in `data_exog/`:
  1. `INDIA VIX_60minute.csv` (2015-01-09 -> 2026-05-19, 60-min bars)
       * Strictly filters to regular session `09:15..15:15`.
       * OHLC completion rule: 60m bar stamped `v_ts` completes at `v_ts + 60m`.
         30m bar stamped `b_ts` completes at `b_ts + 30m`.
         So causal alignment requires `v_ts <= b_ts - 30m` (e.g. `11:15` 30m bar
         uses the completed `10:15` 60m VIX bar, NEVER the forming `11:15` bar!).
  2. `india_vix_daily.csv` (2010-07-19 -> 2026-12-18, daily close)
       * Strictly `source_date < indian_trade_date` (`>= 1` calendar day).
  3. `india_fpi_daily.csv` (2004-12-31 -> 2026-12-22, NSDL FPI cash+debt+FX)
       * Scale-invariant normalization (`net / (buy + sell)` + causal 252d z-scores).
       * Default ultra-conservative `nsdl_reporting_date <= trade_date - 1d`
         (or optional `lag_mode="t_plus_1"` using `trading_date <= trade_date - 1d`,
         matching NSE evening provisional release timing).
  4. `india_index_futures_positions.csv` (2022-01-03 -> 2026-12-23, FII/DII/Pro/Client)
       * Lot-size-invariant `long / (long + short)` ratios (immune to SEBI lot changes).
       * Strictly `source_date < indian_trade_date` (published ~18:00-19:00 IST on day d).

Note: `india_dii_daily.csv` starts 2026-05-29 (140 rows only) — too short for
2019-2026 WFV training; kept in `data_exog/` for future live logging.
"""
from __future__ import annotations

import os
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from data_loader import AssetSeries

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_EXOG_DIR = os.path.join(_REPO_ROOT, "data_exog")
_EPS = 1e-8

IVIX_60M_INTRADAY_COLS = [
    "ivix_intra_chg_1h",     # log(close / open) of latest completed 60m VIX bar
    "ivix_intra_vs_prevd",   # log(latest completed 60m VIX close / prior day close)
    "ivix_intra_range",      # (high - low) / close of latest completed 60m VIX bar
]

IVIX_DAILY_COLS = [
    "ivix_z252",
    "ivix_chg_1d",
    "ivix_chg_5d",
    "ivix_log_lvl",
]

FPI_DAILY_COLS = [
    "fpi_exch_net_norm",     # equity_exchange_net / (buy + sell), scale-invariant
    "fpi_exch_z252",
    "fpi_exch_5d_z",
    "fpi_exch_20d_z",
    "fpi_debt_z252",
    "fpi_primary_ratio",     # equity_primary_net / (buy + sell)
    "fpi_fx_ret_1d",         # real daily NSDL USD/INR 1d log return
    "fpi_fx_ret_5d",         # real daily NSDL USD/INR 5d log return
]

FUT_POS_COLS = [
    "fii_ls_pct",
    "fii_ls_chg_1d",
    "fii_ls_chg_5d",
    "fii_ls_z120",
    "client_ls_pct",
    "client_ls_chg_5d",
    "pro_ls_pct",
    "pro_ls_chg_5d",
    "dii_ls_pct",
    "fii_minus_client_ls",
    "fii_net_ratio_chg1d",
]


def _rolling_z(s: pd.Series, win: int = 252, min_p: int = 60, clip: float = 5.0) -> pd.Series:
    m = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std().replace(0.0, np.nan)
    return ((s - m) / (sd + _EPS)).clip(-clip, clip).fillna(0.0)


def load_ivix_60m_table(exog_dir: str = DEFAULT_EXOG_DIR) -> pd.DataFrame:
    """Load regular-session (`09:15..15:15`) 60-min India VIX bars with causal intraday stats.

    Automatically merges optional live TradingView stitch file
    `data_exog/india_vix_60m_tv.csv` (covering 2026-05-20+) when present,
    deduplicating on timestamp (keeping latest).
    """
    frames = []
    for fname in ("INDIA VIX_60minute.csv", "india_vix_60m_tv.csv"):
        p = os.path.join(exog_dir, fname)
        if os.path.isfile(p):
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError(f"No 60-min India VIX CSV found in {exog_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["dt"] = pd.to_datetime(df["date"])
    hhmm = df["dt"].dt.hour * 100 + df["dt"].dt.minute
    df = df[(hhmm >= 915) & (hhmm <= 1515)].copy()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[df["close"] > 0].drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)

    # Prior trading day close (100% completed previous day!)
    df["day"] = df["dt"].dt.normalize()
    day_close = df.groupby("day")["close"].last()
    prev_day_close = day_close.shift(1)
    df["prev_day_close"] = df["day"].map(prev_day_close)

    df["ivix_intra_chg_1h"] = np.log((df["close"] + _EPS) / (df["open"].clip(lower=1.0) + _EPS)).clip(-0.35, 0.35)
    df["ivix_intra_vs_prevd"] = np.log((df["close"] + _EPS) / (df["prev_day_close"].fillna(df["open"]).clip(lower=1.0) + _EPS)).clip(-0.50, 0.50)
    df["ivix_intra_range"] = ((df["high"] - df["low"]).clip(lower=0.0) / (df["close"] + _EPS)).clip(0.0, 0.50)
    return df[["dt", "close", *IVIX_60M_INTRADAY_COLS]]


def augment_panel_with_ivix_vs_prevd(
    assets: list[AssetSeries],
    feat_cols: list[str],
    iv60: pd.DataFrame,
    lag_min: int = 30,
) -> tuple[list[AssetSeries], list[str]]:
    """Append the single Run 13/14 champion column `ivix_intra_vs_prevd` strictly causally."""
    src = iv60[["dt", "ivix_intra_vs_prevd"]].sort_values("dt")
    out_assets = []
    for a in assets:
        q = pd.DataFrame({
            "_pos": np.arange(len(a.dates)),
            "dt": a.dates - pd.Timedelta(minutes=int(lag_min)),
        }).sort_values("dt")
        m = pd.merge_asof(q, src, on="dt", direction="backward", tolerance=pd.Timedelta(hours=96))
        col = m.sort_values("_pos")["ivix_intra_vs_prevd"].fillna(0.0).to_numpy(dtype=np.float32)
        col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, 1)
        out_assets.append(replace(a, features=np.concatenate([a.features, col], axis=1)))
    return out_assets, list(feat_cols) + ["ivix_intra_vs_prevd"]


def load_ivix_daily_table(exog_dir: str = DEFAULT_EXOG_DIR) -> pd.DataFrame:
    path = os.path.join(exog_dir, "india_vix_daily.csv")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["close"] = pd.to_numeric(df["vix"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0].drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    lc = np.log(df["close"].astype(np.float64))
    df["ivix_log_lvl"] = lc
    df["ivix_z252"] = _rolling_z(lc, win=252, min_p=60)
    df["ivix_chg_1d"] = lc.diff(1).clip(-0.80, 0.80).fillna(0.0)
    df["ivix_chg_5d"] = lc.diff(5).clip(-1.20, 1.20).fillna(0.0)
    return df[["date", "close", *IVIX_DAILY_COLS]]


def load_fpi_daily_table(exog_dir: str = DEFAULT_EXOG_DIR) -> pd.DataFrame:
    path = os.path.join(exog_dir, "india_fpi_daily.csv")
    df = pd.read_csv(path)
    df["trading_date"] = pd.to_datetime(df["trading_date"]).dt.normalize()
    df["nsdl_reporting_date"] = pd.to_datetime(df["nsdl_reporting_date"]).dt.normalize()
    df = df.drop_duplicates(subset=["trading_date"], keep="last").sort_values("trading_date").reset_index(drop=True)

    # Use exchange net if available (100% populated 2015+), else total equity net
    eq_exch = pd.to_numeric(df["equity_exchange_net_inr_crore"], errors="coerce")
    eq_tot = pd.to_numeric(df["equity_net_inr_crore"], errors="coerce")
    eq_net = eq_exch.fillna(eq_tot).fillna(0.0)
    eq_buy = pd.to_numeric(df["equity_buy_inr_crore"], errors="coerce").fillna(0.0)
    eq_sell = pd.to_numeric(df["equity_sell_inr_crore"], errors="coerce").fillna(0.0)
    gross = (eq_buy + eq_sell).clip(lower=100.0)
    eq_prim = pd.to_numeric(df["equity_primary_net_inr_crore"], errors="coerce").fillna(0.0)
    debt_net = pd.to_numeric(df["debt_net_inr_crore"], errors="coerce").fillna(0.0)
    fx = pd.to_numeric(df["nsdl_usdinr_rate"], errors="coerce").replace(0.0, np.nan).ffill()

    df["fpi_exch_net_norm"] = (eq_net / gross).clip(-1.0, 1.0)
    df["fpi_exch_z252"] = _rolling_z(eq_net, win=252, min_p=60)
    df["fpi_exch_5d_z"] = _rolling_z(eq_net.rolling(5, min_periods=1).sum(), win=252, min_p=60)
    df["fpi_exch_20d_z"] = _rolling_z(eq_net.rolling(20, min_periods=5).sum(), win=252, min_p=60)
    df["fpi_debt_z252"] = _rolling_z(debt_net, win=252, min_p=60)
    df["fpi_primary_ratio"] = (eq_prim / gross).clip(-1.0, 1.0)
    lfx = np.log(fx.clip(lower=1.0))
    df["fpi_fx_ret_1d"] = lfx.diff(1).clip(-0.10, 0.10).fillna(0.0)
    df["fpi_fx_ret_5d"] = lfx.diff(5).clip(-0.15, 0.15).fillna(0.0)
    return df[["trading_date", "nsdl_reporting_date", *FPI_DAILY_COLS]]


def load_fut_pos_table(exog_dir: str = DEFAULT_EXOG_DIR) -> pd.DataFrame:
    path = os.path.join(exog_dir, "india_index_futures_positions.csv")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("long_contracts", "short_contracts", "net_contracts"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["tot"] = (df["long_contracts"] + df["short_contracts"]).clip(lower=1.0)
    df["ls_pct"] = (df["long_contracts"] / df["tot"]).clip(0.0, 1.0)
    df["net_ratio"] = (df["net_contracts"] / df["tot"]).clip(-1.0, 1.0)

    piv_ls = df.pivot_table(index="date", columns="participant", values="ls_pct", aggfunc="last").sort_index()
    piv_nr = df.pivot_table(index="date", columns="participant", values="net_ratio", aggfunc="last").sort_index()

    out = pd.DataFrame({"date": piv_ls.index}).set_index("date")
    for p, pref in (("FII", "fii"), ("Client", "client"), ("Pro", "pro"), ("DII", "dii")):
        s = piv_ls[p].ffill().fillna(0.5)
        out[f"{pref}_ls_pct"] = s
        if p in ("FII", "Client", "Pro"):
            out[f"{pref}_ls_chg_5d"] = s.diff(5).fillna(0.0)
    out["fii_ls_chg_1d"] = out["fii_ls_pct"].diff(1).fillna(0.0)
    out["fii_ls_z120"] = _rolling_z(out["fii_ls_pct"], win=120, min_p=30)
    out["fii_minus_client_ls"] = out["fii_ls_pct"] - out["client_ls_pct"]
    out["fii_net_ratio_chg1d"] = piv_nr["FII"].ffill().diff(1).fillna(0.0)
    return out.reset_index()[["date", *FUT_POS_COLS]]


def align_ivix_60m_to_bars(bar_dates: pd.DatetimeIndex, iv60: pd.DataFrame, max_age_hours: int = 96) -> pd.DataFrame:
    """Strictly causal 60m -> 30m alignment: `v_ts <= b_ts - 30min` (completed bar only!)."""
    q = pd.DataFrame({
        "_pos": np.arange(len(bar_dates)),
        "dt": bar_dates - pd.Timedelta(minutes=30),
    }).sort_values("dt")
    src = iv60.sort_values("dt")
    m = pd.merge_asof(
        q, src, on="dt", direction="backward", tolerance=pd.Timedelta(hours=max_age_hours),
    )
    res = m.sort_values("_pos").drop(columns=["_pos", "dt"])
    res.index = bar_dates
    return res


def align_daily_by_cutoff(
    trade_days: pd.DatetimeIndex,
    df: pd.DataFrame,
    date_col: str,
    value_cols: list[str],
    min_lag_days: int = 1,
    max_age_days: int = 14,
) -> pd.DataFrame:
    q = pd.DataFrame({
        "_orig": trade_days,
        "_key": trade_days - pd.Timedelta(days=int(min_lag_days)),
    }).sort_values("_key")
    src = df[[date_col, *value_cols]].rename(columns={date_col: "_key"}).sort_values("_key")
    m = pd.merge_asof(q, src, on="_key", direction="backward", tolerance=pd.Timedelta(days=int(max_age_days)))
    return m.set_index("_orig")[value_cols].reindex(trade_days)


def augment_panel_with_ivix_60m(
    assets: list[AssetSeries],
    feat_cols: list[str],
    iv60: pd.DataFrame,
    include_level: bool = False,
) -> tuple[list[AssetSeries], list[str]]:
    """Append strictly completed intraday 60m India VIX features onto 30m `AssetSeries`."""
    use_cols = list(IVIX_60M_INTRADAY_COLS) + (["close"] if include_level else [])
    out_assets = []
    for a in assets:
        al = align_ivix_60m_to_bars(a.dates, iv60)
        arr = al[use_cols].fillna(0.0).to_numpy(dtype=np.float32)
        if include_level:
            arr[:, -1] = np.log(np.clip(arr[:, -1], 5.0, 120.0))
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        out_assets.append(replace(a, features=np.concatenate([a.features, arr], axis=1)))
    added = list(IVIX_60M_INTRADAY_COLS) + (["ivix_60m_log_lvl"] if include_level else [])
    return out_assets, list(feat_cols) + added


def verify_causality(exog_dir: str = DEFAULT_EXOG_DIR) -> None:
    """Bit-exact causality test for ALL 4 India-native sources."""
    import sys

    _core = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _core not in sys.path:
        sys.path.insert(0, _core)
    import config
    from data_loader import load_asset_panel

    assets, _ = load_asset_panel(config.DATA_FILES[:1], horizons=config.HORIZONS, include_targets=False)
    bar_dates = assets[0].dates
    test_bar = pd.Timestamp("2025-06-16 11:15:00")
    test_day = test_bar.normalize()

    # 1. IVIX 60m: poison every bar with v_ts > test_bar - 30min (i.e. >= 11:15 SAME DAY!)
    iv60_c = load_ivix_60m_table(exog_dir)
    iv60_raw = pd.read_csv(os.path.join(exog_dir, "INDIA VIX_60minute.csv"))
    iv60_raw["dt"] = pd.to_datetime(iv60_raw["date"])
    poison_m = iv60_raw["dt"] > (test_bar - pd.Timedelta(minutes=30))
    # Verify test_bar 11:15 itself IS poisoned in raw input!
    assert (iv60_raw["dt"] == test_bar).any()
    for c in ("open", "high", "low", "close"):
        iv60_raw.loc[poison_m, c] = iv60_raw.loc[poison_m, c] * 5.0 + 10.0
    # Recompute table inline cleanly
    hhmm = iv60_raw["dt"].dt.hour * 100 + iv60_raw["dt"].dt.minute
    ivp = iv60_raw[(hhmm >= 915) & (hhmm <= 1515)].sort_values("dt").copy()
    ivp["day"] = ivp["dt"].dt.normalize()
    ivp["prev_day_close"] = ivp["day"].map(ivp.groupby("day")["close"].last().shift(1))
    ivp["ivix_intra_chg_1h"] = np.log((ivp["close"] + _EPS) / (ivp["open"].clip(lower=1.0) + _EPS)).clip(-0.35, 0.35)
    ivp["ivix_intra_vs_prevd"] = np.log((ivp["close"] + _EPS) / (ivp["prev_day_close"].fillna(ivp["open"]).clip(lower=1.0) + _EPS)).clip(-0.50, 0.50)
    ivp["ivix_intra_range"] = ((ivp["high"] - ivp["low"]).clip(lower=0.0) / (ivp["close"] + _EPS)).clip(0.0, 0.50)
    ivp = ivp[["dt", "close", *IVIX_60M_INTRADAY_COLS]]

    al_c = align_ivix_60m_to_bars(bar_dates, iv60_c)
    al_p = align_ivix_60m_to_bars(bar_dates, ivp)
    bm = bar_dates <= test_bar
    d_iv60 = float(np.nanmax(np.abs(al_c.loc[bm].to_numpy() - al_p.loc[bm].to_numpy())))
    # Also confirm poison DID hit bars strictly AFTER test_bar
    bm_aft = (bar_dates == pd.Timestamp("2025-06-16 11:45:00"))
    d_iv60_after = float(np.nanmax(np.abs(al_c.loc[bm_aft].to_numpy() - al_p.loc[bm_aft].to_numpy())))
    assert d_iv60 == 0.0 and d_iv60_after > 0.0, f"iv60 leak={d_iv60}, after={d_iv60_after}"

    # 2. IVIX daily: poison date >= test_day
    tdays = pd.DatetimeIndex(sorted(bar_dates.normalize().unique()))
    ivd_c = load_ivix_daily_table(exog_dir)
    ivd_p = ivd_c.copy()
    ivd_p.loc[ivd_p["date"] >= test_day, IVIX_DAILY_COLS] = 999.0
    dm = tdays <= test_day
    d_ivd = float(np.nanmax(np.abs(
        align_daily_by_cutoff(tdays, ivd_c, "date", IVIX_DAILY_COLS, 1).loc[dm].to_numpy()
        - align_daily_by_cutoff(tdays, ivd_p, "date", IVIX_DAILY_COLS, 1).loc[dm].to_numpy()
    )))

    # 3. FPI daily: poison nsdl_reporting_date >= test_day
    fpi_c = load_fpi_daily_table(exog_dir)
    fpi_p = fpi_c.copy()
    fpi_p.loc[fpi_p["nsdl_reporting_date"] >= test_day, FPI_DAILY_COLS] = 999.0
    d_fpi = float(np.nanmax(np.abs(
        align_daily_by_cutoff(tdays, fpi_c, "nsdl_reporting_date", FPI_DAILY_COLS, 1).loc[dm].to_numpy()
        - align_daily_by_cutoff(tdays, fpi_p, "nsdl_reporting_date", FPI_DAILY_COLS, 1).loc[dm].to_numpy()
    )))

    # 4. Futures participant positioning: poison date >= test_day
    fut_c = load_fut_pos_table(exog_dir)
    fut_p = fut_c.copy()
    fut_p.loc[fut_p["date"] >= test_day, FUT_POS_COLS] = 999.0
    d_fut = float(np.nanmax(np.abs(
        align_daily_by_cutoff(tdays, fut_c, "date", FUT_POS_COLS, 1).loc[dm].to_numpy()
        - align_daily_by_cutoff(tdays, fut_p, "date", FUT_POS_COLS, 1).loc[dm].to_numpy()
    )))

    print(f"[CAUSALITY] ivix_60m={d_iv60:.2e} (next_bar_diff={d_iv60_after:.3f}) | ivix_d={d_ivd:.2e} | fpi={d_fpi:.2e} | fut_pos={d_fut:.2e}")
    assert max(d_iv60, d_ivd, d_fpi, d_fut) == 0.0
    print("[CAUSALITY] PASS — bit-exact zero lookahead across ALL 4 India-native sources!")


if __name__ == "__main__":
    verify_causality()
