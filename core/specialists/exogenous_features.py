"""Strictly causal Tier 1 exogenous macro & volatility features.

Aligns frozen daily CSVs from `data_exog/` onto 30-min NSE `AssetSeries` bars
using STRICT publication-lag cutoffs:
    source_date <= indian_trade_date - min_lag_days

Default `min_lag_days` reflect REAL-WORLD live FRED availability at 09:15 IST:
  - spx (SP500)        : >= 1 cal day (US close ~01:30-02:30 IST before NSE open)
  - ndx (NASDAQCOM)    : >= 1 cal day
  - vix (VIXCLS)       : >= 2 cal days (FRED T+1 release lag)
  - us10y (DGS10)      : >= 2 cal days (Fed H.15 release lag)
  - baa10y (BAA10Y)      : >= 2 cal days (Moody's Baa credit spread release lag)
  - t10y2y (T10Y2Y)      : >= 2 cal days (Fed H.15 curve slope lag)
  - brent (Brent)      : >= 3 cal days (EIA spot release lag)
  - usdinr (DEXINUS)   : >= 7 cal days (Fed H.10 weekly Monday release)
  - dxy (DTWEXBGS)     : >= 7 cal days (Fed H.10 weekly Monday release)
  - india_vix (opt.)   : >= 1 cal day  (NSE 15:30 IST close on day d-1)

All features are stationary (log returns, rate differences, rolling 252d z-scores,
or variance risk premium `log(VIX_lag/100) - log(rv20_prev)`), and every series
is strictly causal: corrupting any row `>= trade_date - min_lag_days + 1` leaves
`trade_date` features bit-identical.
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

# key -> (min_lag_days, max_age_days, kind)
EXOG_SERIES_SPEC: dict[str, tuple[int, int, str]] = {
    "spx":       (1, 10, "level"),
    "ndx":       (1, 10, "level"),
    "vix":       (2, 10, "level"),
    "us10y":     (2, 10, "rate"),
    "baa10y":    (2, 10, "rate"),
    "t10y2y":    (2, 10, "rate"),
    "brent":     (3, 14, "level"),
    "usdinr":    (7, 21, "level"),
    "dxy":       (7, 21, "level"),
    "india_vix": (1, 10, "level"),
}

EXOG_FAST_COLS = [
    "ndx_ret_1d",
    "ndx_ret_5d",
    "spx_ret_1d",
    "vix_z252",
    "vix_chg_1d",
    "vix_chg_5d",
    "vrp_usvix_rv20",
]

EXOG_MACRO_COLS = [
    "us10y_diff_5d",
    "us10y_diff_20d",
    "baa10y_z252",
    "baa10y_diff_5d",
    "t10y2y_z252",
    "brent_ret_5d",
    "usdinr_ret_5d",
    "dxy_ret_5d",
]

EXOG_INTERACT_COLS = [
    "ndx_beta60_imp",
    "vix_x_ret13",
    "baa_x_ret13",
]

EXOG_INDIA_VIX_COLS = [
    "ivix_z252",
    "ivix_chg_1d",
    "vrp_ivix_rv20",
]


def _rolling_z(s: pd.Series, win: int = 252, min_p: int = 60, clip: float = 5.0) -> pd.Series:
    m = s.rolling(win, min_periods=min_p).mean()
    sd = s.rolling(win, min_periods=min_p).std().replace(0.0, np.nan)
    return ((s - m) / (sd + _EPS)).clip(-clip, clip).fillna(0.0)


def load_exog_daily_tables(exog_dir: str = DEFAULT_EXOG_DIR) -> dict[str, pd.DataFrame]:
    """Load each daily exogenous CSV and precompute strictly causal daily features."""
    tables: dict[str, pd.DataFrame] = {}
    for key, (_, _, kind) in EXOG_SERIES_SPEC.items():
        path = os.path.join(exog_dir, f"{key}.csv")
        if not os.path.isfile(path):
            continue
        df = pd.read_csv(path)
        if "date" not in df.columns or "close" not in df.columns:
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        df = df.dropna(subset=["date", "close"])
        if kind == "level":
            df = df[df["close"] > 0]
        df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
        c = df["close"].astype(np.float64)

        out = pd.DataFrame({"date": df["date"], "close": c})
        if kind == "level":
            lc = np.log(c)
            out["log_close"] = lc
            out["ret_1d"] = lc.diff(1).fillna(0.0)
            out["ret_5d"] = lc.diff(5).fillna(0.0)
            out["z252"] = _rolling_z(lc, win=252, min_p=60)
        else:
            out["diff_5d"] = c.diff(5).fillna(0.0)
            out["diff_20d"] = c.diff(20).fillna(0.0)
            out["z252"] = _rolling_z(c, win=252, min_p=60)
        tables[key] = out
    return tables


def _asof_align(
    trade_days: pd.DatetimeIndex,
    daily_df: pd.DataFrame | None,
    value_cols: list[str],
    min_lag_days: int,
    max_age_days: int,
) -> pd.DataFrame:
    """Backward-join daily features strictly onto `trade_day - min_lag_days`."""
    if daily_df is None or len(daily_df) == 0:
        return pd.DataFrame(0.0, index=trade_days, columns=value_cols, dtype=np.float64)

    q = pd.DataFrame({
        "_orig_day": trade_days,
        "date": trade_days - pd.Timedelta(days=int(min_lag_days)),
    }).sort_values("date")

    src = daily_df[["date", *value_cols]].sort_values("date")
    merged = pd.merge_asof(
        q,
        src,
        on="date",
        direction="backward",
        tolerance=pd.Timedelta(days=int(max_age_days)),
    )
    res = merged.set_index("_orig_day")[value_cols].reindex(trade_days)
    return res


def _daily_asset_rv20_prev(a: AssetSeries) -> pd.Series:
    """Strictly causal annualized 20-day realized volatility through day d-1."""
    c = pd.Series(a.close, index=a.dates)
    r = np.log((c + _EPS) / (c.shift(1) + _EPS))
    daily_var = (r ** 2).groupby(r.index.normalize()).sum()
    daily_rv = np.sqrt((daily_var * 252.0).clip(lower=1e-6))
    rv20_prev = daily_rv.rolling(20, min_periods=5).mean().shift(1)
    return rv20_prev


def augment_panel_with_exog(
    assets: list[AssetSeries],
    feat_cols: list[str],
    exog_dir: str = DEFAULT_EXOG_DIR,
    include_fast: bool = True,
    include_macro: bool = True,
    include_interact: bool = False,
    include_india_vix: bool = True,
    lag_overrides: dict[str, int] | None = None,
    tables_override: dict[str, pd.DataFrame] | None = None,
) -> tuple[list[AssetSeries], list[str]]:
    """Append selected causal exogenous columns onto each `AssetSeries`."""
    tables = tables_override if tables_override is not None else load_exog_daily_tables(exog_dir)
    if not tables:
        raise FileNotFoundError(f"No exogenous CSVs loaded from {exog_dir}")

    lag_ov = lag_overrides or {}

    def _lag(key: str) -> tuple[int, int]:
        d_lag, d_age, _ = EXOG_SERIES_SPEC[key]
        return int(lag_ov.get(key, d_lag)), d_age

    has_ivix = include_india_vix and ("india_vix" in tables)

    added_cols: list[str] = []
    if include_fast:
        added_cols.extend(EXOG_FAST_COLS)
    if include_macro:
        added_cols.extend(EXOG_MACRO_COLS)
    if include_interact:
        added_cols.extend(EXOG_INTERACT_COLS)
    if has_ivix:
        added_cols.extend(EXOG_INDIA_VIX_COLS)
    if not added_cols:
        return list(assets), list(feat_cols)

    # Collect union of all NSE trading days across panel -> align each macro series ONCE
    all_days = pd.DatetimeIndex(sorted({d for a in assets for d in a.dates.normalize().unique()}))

    aligned: dict[str, pd.DataFrame] = {}
    for key in ("spx", "ndx", "vix", "us10y", "baa10y", "t10y2y", "brent", "usdinr", "dxy", "india_vix"):
        if key not in tables:
            continue
        mlag, mage = _lag(key)
        cols = ["close", "ret_1d", "ret_5d", "z252"] if EXOG_SERIES_SPEC[key][2] == "level" else ["close", "diff_5d", "diff_20d", "z252"]
        aligned[key] = _asof_align(all_days, tables[key], cols, mlag, mage)

    # Safe fallback frames if any optional table missing (e.g. spx pre-2016-12-27 stays NaN -> 0.0)
    def _col(key: str, col: str, clip: float | None = None) -> pd.Series:
        if key not in aligned:
            return pd.Series(0.0, index=all_days, dtype=np.float64)
        s = aligned[key][col].fillna(0.0).astype(np.float64)
        if clip is not None:
            s = s.clip(-clip, clip)
        return s

    # Precompute daily shared columns
    ndx_r1 = _col("ndx", "ret_1d", clip=0.15)
    ndx_r5 = _col("ndx", "ret_5d", clip=0.35)
    spx_r1 = _col("spx", "ret_1d", clip=0.15)
    vix_z = _col("vix", "z252", clip=5.0)
    vix_c1 = _col("vix", "ret_1d", clip=0.80)
    vix_c5 = _col("vix", "ret_5d", clip=1.20)
    vix_lvl = aligned["vix"]["close"].ffill() if "vix" in aligned else pd.Series(np.nan, index=all_days)

    us10y_d5 = _col("us10y", "diff_5d", clip=1.5)
    us10y_d20 = _col("us10y", "diff_20d", clip=2.5)
    baa_z = _col("baa10y", "z252", clip=5.0)
    baa_d5 = _col("baa10y", "diff_5d", clip=2.0)
    t10y2y_z = _col("t10y2y", "z252", clip=5.0)
    brent_r5 = _col("brent", "ret_5d", clip=0.45)
    usdinr_r5 = _col("usdinr", "ret_5d", clip=0.10)
    dxy_r5 = _col("dxy", "ret_5d", clip=0.10)

    if has_ivix:
        ivix_z = _col("india_vix", "z252", clip=5.0)
        ivix_c1 = _col("india_vix", "ret_1d", clip=0.80)
        ivix_lvl = aligned["india_vix"]["close"].ffill()

    idx_ret13 = feat_cols.index("ret_norm_13") if "ret_norm_13" in feat_cols else -1

    out_assets: list[AssetSeries] = []
    for a in assets:
        bar_days = a.dates.normalize()
        rv20_prev = _daily_asset_rv20_prev(a).reindex(all_days)

        # Asset daily close-to-close return strictly through day d-1 (for causal beta to ndx_r1)
        if include_interact:
            c_ser = pd.Series(a.close, index=a.dates)
            d_close = c_ser.groupby(c_ser.index.normalize()).last().reindex(all_days).ffill()
            a_r1_prev = np.log((d_close + _EPS) / (d_close.shift(1) + _EPS)).shift(1)
            ndx_r1_prev = ndx_r1.shift(1)
            cov = a_r1_prev.rolling(60, min_periods=20).cov(ndx_r1_prev)
            var = ndx_r1_prev.rolling(60, min_periods=20).var().clip(lower=1e-6)
            beta_prev = (cov / var).clip(-1.5, 2.5).fillna(0.0)
            imp_day = (beta_prev * ndx_r1).clip(-0.20, 0.20)

        parts: list[np.ndarray] = []
        if include_fast:
            vrp_us = (np.log((vix_lvl / 100.0).clip(lower=0.03)) - np.log(rv20_prev.clip(lower=0.03)))
            vrp_us = vrp_us.replace([np.inf, -np.inf], np.nan).clip(-2.5, 2.5).fillna(0.0)
            for s in (ndx_r1, ndx_r5, spx_r1, vix_z, vix_c1, vix_c5, vrp_us):
                parts.append(s.reindex(bar_days).to_numpy(dtype=np.float32))

        if include_macro:
            for s in (us10y_d5, us10y_d20, baa_z, baa_d5, t10y2y_z, brent_r5, usdinr_r5, dxy_r5):
                parts.append(s.reindex(bar_days).to_numpy(dtype=np.float32))

        if include_interact:
            r13_bar = (
                a.features[:, idx_ret13].astype(np.float32)
                if idx_ret13 >= 0
                else np.zeros(len(a.dates), dtype=np.float32)
            )
            vz_bar = vix_z.reindex(bar_days).to_numpy(dtype=np.float32)
            bz_bar = baa_z.reindex(bar_days).to_numpy(dtype=np.float32)
            parts.append(imp_day.reindex(bar_days).to_numpy(dtype=np.float32))
            parts.append(np.clip(vz_bar * r13_bar, -10.0, 10.0))
            parts.append(np.clip(bz_bar * r13_bar, -10.0, 10.0))

        if has_ivix:
            vrp_in = (np.log((ivix_lvl / 100.0).clip(lower=0.03)) - np.log(rv20_prev.clip(lower=0.03)))
            vrp_in = vrp_in.replace([np.inf, -np.inf], np.nan).clip(-2.5, 2.5).fillna(0.0)
            for s in (ivix_z, ivix_c1, vrp_in):
                parts.append(s.reindex(bar_days).to_numpy(dtype=np.float32))

        extra = np.column_stack(parts).astype(np.float32)
        extra = np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0)
        out_assets.append(replace(a, features=np.concatenate([a.features, extra], axis=1)))

    return out_assets, list(feat_cols) + added_cols


def verify_causality(exog_dir: str = DEFAULT_EXOG_DIR) -> None:
    """Bit-exact causality test: corrupting recent/future macro rows leaves cutoff date untouched."""
    import sys

    _core = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _core not in sys.path:
        sys.path.insert(0, _core)
    import config
    from data_loader import load_asset_panel

    base_assets, base_cols = load_asset_panel(config.DATA_FILES[:2], horizons=config.HORIZONS, include_targets=False)
    tables_clean = load_exog_daily_tables(exog_dir)
    if not tables_clean:
        raise FileNotFoundError(f"Missing CSVs in {exog_dir}")

    test_day = pd.Timestamp("2025-06-16")  # Monday
    # Build corrupted tables where every row with source_date > test_day - min_lag_days is poisoned by 999x
    tables_poison = {}
    for key, df in tables_clean.items():
        d_lag, _, kind = EXOG_SERIES_SPEC[key]
        dfc = df.copy()
        cutoff = test_day - pd.Timedelta(days=d_lag)
        poison_mask = dfc["date"] > cutoff
        dfc.loc[poison_mask, "close"] = dfc.loc[poison_mask, "close"] * 10.0 + 50.0
        # Recompute rolling cols identically
        c = dfc["close"].astype(np.float64)
        if kind == "level":
            lc = np.log(c)
            dfc["log_close"] = lc
            dfc["ret_1d"] = lc.diff(1).fillna(0.0)
            dfc["ret_5d"] = lc.diff(5).fillna(0.0)
            dfc["z252"] = _rolling_z(lc, win=252, min_p=60)
        else:
            dfc["diff_5d"] = c.diff(5).fillna(0.0)
            dfc["diff_20d"] = c.diff(20).fillna(0.0)
            dfc["z252"] = _rolling_z(c, win=252, min_p=60)
        tables_poison[key] = dfc

    a_clean, cols_c = augment_panel_with_exog(
        base_assets, base_cols, exog_dir=exog_dir,
        include_fast=True, include_macro=True, include_interact=True, tables_override=tables_clean,
    )
    a_pois, cols_p = augment_panel_with_exog(
        base_assets, base_cols, exog_dir=exog_dir,
        include_fast=True, include_macro=True, include_interact=True, tables_override=tables_poison,
    )
    assert cols_c == cols_p

    # Also test asset future corruption: poisoning asset closes on test_day leaves VRP & beta untouched on test_day!
    max_diff = 0.0
    worst_col = ""
    for ac, ap in zip(a_clean, a_pois):
        mask = ac.dates.normalize() <= test_day
        diff = np.abs(ac.features[mask] - ap.features[mask])
        dmax = float(diff.max()) if diff.size else 0.0
        if dmax > max_diff:
            max_diff = dmax
            _, j = np.unravel_index(np.argmax(diff), diff.shape)
            worst_col = cols_c[j]

    # Verify asset-side day-d close does NOT leak into vrp_usvix_rv20 or ndx_beta60_imp on day d
    base_pois_asset = []
    for a in base_assets:
        m = a.dates.normalize() >= test_day
        c_new = a.close.copy()
        c_new[m] = c_new[m] * 3.0
        base_pois_asset.append(replace(a, close=c_new))
    a_pois2, _ = augment_panel_with_exog(
        base_pois_asset, base_cols, exog_dir=exog_dir,
        include_fast=True, include_macro=True, include_interact=True, tables_override=tables_clean,
    )
    exog_start = len(base_cols)
    max_diff_asset = 0.0
    worst_col_asset = ""
    for ac, ap in zip(a_clean, a_pois2):
        mask = ac.dates.normalize() <= test_day
        diff = np.abs(ac.features[mask, exog_start:] - ap.features[mask, exog_start:])
        dmax = float(diff.max()) if diff.size else 0.0
        if dmax > max_diff_asset:
            max_diff_asset = dmax
            _, j = np.unravel_index(np.argmax(diff), diff.shape)
            worst_col_asset = cols_c[exog_start + j]

    print(
        f"[CAUSALITY] macro poison max_diff (<= {test_day.date()}) = {max_diff:.2e} ({worst_col or 'none'}) | "
        f"asset poison max_diff = {max_diff_asset:.2e} ({worst_col_asset or 'none'})"
    )
    assert max_diff == 0.0, f"Macro leak detected in {worst_col}: max_diff={max_diff}"
    assert max_diff_asset == 0.0, f"Asset leak detected in {worst_col_asset}: max_diff={max_diff_asset}"
    print(f"[CAUSALITY] PASS — bit-exact zero lookahead across {len(cols_c) - len(base_cols)} exogenous features!")


if __name__ == "__main__":
    verify_causality()
