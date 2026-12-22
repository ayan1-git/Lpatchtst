"""Stationary OHLC + calendar feature engineering (v3) and causal targets.

Design invariants:
  1. Single source of truth: `FeatureEngineer.feature_columns` drives train,
     evaluate, and live inference identically.
  2. Strictly causal: bar t uses only data at indices <= t.
  3. Zero raw price levels (100% scale-invariant across indices/eras) and
     zero volume columns (NIFTY index CSVs have 100% zero volume).
  4. Forward targets execute at `open[t + 1]` and exit at `open[t + 1 + h]`
     so there is zero same-close fill lookahead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

import config

_EPS = 1e-10


@dataclass
class FeatureConfig:
    ret_norm_horizons: list[int] = field(
        default_factory=lambda: list(config.RET_NORM_HORIZONS)
    )
    vol_fast_span: int = config.VOL_FAST_SPAN
    vol_norm_span: int = config.VOL_NORM_SPAN
    vol_slow_span: int = config.VOL_SLOW_SPAN
    vol_z_window: int = config.VOL_Z_WINDOW
    vol_z_min_periods: int = config.VOL_Z_MIN_PERIODS
    range_ma_fast: int = config.RANGE_MA_FAST
    range_ma_slow: int = config.RANGE_MA_SLOW
    mom_stat_window: int = config.MOM_STAT_WINDOW
    price_pos_windows: list[int] = field(
        default_factory=lambda: list(config.PRICE_POS_WINDOWS)
    )
    efficiency_windows: list[int] = field(
        default_factory=lambda: list(config.EFFICIENCY_WINDOWS)
    )
    rsi_period: int = config.RSI_PERIOD

    @property
    def feature_columns(self) -> list[str]:
        cols = [f"ret_norm_{h}" for h in self.ret_norm_horizons]
        cols += [
            f"vol_ratio_{self.vol_fast_span}_{self.vol_norm_span}",
            f"vol_ratio_{self.vol_norm_span}_{self.vol_slow_span}",
            "log_vol_z",
            "bar_range_norm",
            "body_ratio",
            "upper_wick",
            "lower_wick",
            "close_pos",
            "overnight_gap_norm",
            f"range_ratio_{self.range_ma_fast}_{self.range_ma_slow}",
            f"skew_{self.mom_stat_window}",
            f"ac1_{self.mom_stat_window}",
        ]
        for win in self.price_pos_windows:
            cols.append(f"zprice_{win}")
            cols.append(f"donchian_{win}")
        for win in self.efficiency_windows:
            cols.append(f"eff_{win}")
        cols += [
            f"rsi{self.rsi_period}_c",
            "tod_sin",
            "tod_cos",
            "dow_sin",
            "dow_cos",
        ]
        return cols


def filter_regular_session(
    df: pd.DataFrame,
    start_hhmm: int = config.SESSION_START_HHMM,
    end_hhmm: int = config.SESSION_END_HHMM,
) -> pd.DataFrame:
    """Keep regular NSE intraday bars (drops rare evening Muhurat sessions)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("filter_regular_session expects a DatetimeIndex.")
    hhmm = df.index.hour * 100 + df.index.minute
    return df.loc[(hhmm >= start_hhmm) & (hhmm <= end_hhmm)]


class FeatureEngineer:
    """Vectorized, strictly causal OHLC + calendar feature builder."""

    def __init__(self, fe_config: FeatureConfig | None = None) -> None:
        self.config = fe_config or FeatureConfig()

    @property
    def feature_columns(self) -> list[str]:
        return self.config.feature_columns

    def build(self, df: pd.DataFrame, dropna: bool = False) -> pd.DataFrame:
        """Compute all v3 features plus `vol_norm` helper excluded from model inputs.

        Expects columns `open`, `high`, `low`, `close` (case-insensitive) and a
        sorted DatetimeIndex.
        """
        cfg = self.config
        col_map = {c.lower(): c for c in df.columns}
        for req in ("open", "high", "low", "close"):
            if req not in col_map:
                raise ValueError(f"Missing required OHLC column: '{req}'")

        o = df[col_map["open"]].astype(np.float64)
        h = df[col_map["high"]].astype(np.float64)
        l = df[col_map["low"]].astype(np.float64)
        c = df[col_map["close"]].astype(np.float64)

        r1 = np.log((c + _EPS) / (c.shift(1) + _EPS))
        vol_fast = r1.ewm(span=cfg.vol_fast_span, min_periods=cfg.vol_fast_span).std()
        vol_norm = r1.ewm(span=cfg.vol_norm_span, min_periods=cfg.vol_norm_span).std()
        vol_slow = r1.ewm(
            span=cfg.vol_slow_span, min_periods=max(cfg.vol_norm_span, cfg.vol_slow_span // 2)
        ).std()

        out: dict[str, pd.Series | np.ndarray] = {}

        # 1. Multi-horizon volatility-normalized returns
        for k in cfg.ret_norm_horizons:
            out[f"ret_norm_{k}"] = r1.rolling(k, min_periods=k).sum() / (
                vol_norm * np.sqrt(float(k)) + _EPS
            )

        # 2. Volatility regime (all centered / stationary)
        out[f"vol_ratio_{cfg.vol_fast_span}_{cfg.vol_norm_span}"] = np.log(
            (vol_fast + _EPS) / (vol_norm + _EPS)
        )
        out[f"vol_ratio_{cfg.vol_norm_span}_{cfg.vol_slow_span}"] = np.log(
            (vol_norm + _EPS) / (vol_slow + _EPS)
        )
        log_vol = np.log(vol_norm + _EPS)
        lv_mean = log_vol.rolling(cfg.vol_z_window, min_periods=cfg.vol_z_min_periods).mean()
        lv_std = log_vol.rolling(cfg.vol_z_window, min_periods=cfg.vol_z_min_periods).std()
        out["log_vol_z"] = (log_vol - lv_mean) / (lv_std + _EPS)

        # 3. Stationary OHLC candle microstructure
        rng = (h - l).where((h - l) > _EPS, np.nan)
        out["bar_range_norm"] = (h - l) / (c * vol_norm + _EPS)
        out["body_ratio"] = ((c - o) / (rng + _EPS)).fillna(0.0)
        out["upper_wick"] = ((h - np.maximum(o, c)) / (rng + _EPS)).fillna(0.0)
        out["lower_wick"] = ((np.minimum(o, c) - l) / (rng + _EPS)).fillna(0.0)
        out["close_pos"] = ((c - l) / (rng + _EPS) - 0.5).fillna(0.0)

        idx = df.index
        if isinstance(idx, pd.DatetimeIndex):
            is_open = (idx.hour == 9) & (idx.minute == 15)
            mins = (idx.hour * 60 + idx.minute - (9 * 60 + 15)).astype(np.float64)
            dow = idx.dayofweek.astype(np.float64)
        else:
            is_open = np.zeros(len(df), dtype=bool)
            mins = np.zeros(len(df), dtype=np.float64)
            dow = np.zeros(len(df), dtype=np.float64)

        gap_norm = np.log((o + _EPS) / (c.shift(1) + _EPS)) / (vol_norm + _EPS)
        out["overnight_gap_norm"] = np.where(is_open, gap_norm, 0.0)

        hl_pct = (h - l) / (c + _EPS)
        out[f"range_ratio_{cfg.range_ma_fast}_{cfg.range_ma_slow}"] = np.log(
            (hl_pct.rolling(cfg.range_ma_fast, min_periods=cfg.range_ma_fast).mean() + _EPS)
            / (hl_pct.rolling(cfg.range_ma_slow, min_periods=cfg.range_ma_slow).mean() + _EPS)
        )

        # 4. Higher moments / serial dependence
        mw = cfg.mom_stat_window
        out[f"skew_{mw}"] = r1.rolling(mw, min_periods=mw).skew().fillna(0.0)
        out[f"ac1_{mw}"] = r1.rolling(mw, min_periods=mw).corr(r1.shift(1)).fillna(0.0)

        # 5. Breakout / mean-reversion price positions
        for win in cfg.price_pos_windows:
            rm = c.rolling(win, min_periods=win).mean()
            rs = c.rolling(win, min_periods=win).std()
            out[f"zprice_{win}"] = (c - rm) / (rs + _EPS)
            ll = l.rolling(win, min_periods=win).min()
            hh = h.rolling(win, min_periods=win).max()
            out[f"donchian_{win}"] = (c - ll) / (hh - ll + _EPS) - 0.5

        # 6. Trend efficiency ratios & centered RSI
        c_abs_diff = c.diff().abs()
        for win in cfg.efficiency_windows:
            net_chg = (c - c.shift(win)).abs()
            tot_chg = c_abs_diff.rolling(win, min_periods=win).sum()
            out[f"eff_{win}"] = (net_chg / (tot_chg + _EPS)).fillna(0.0)

        delta = c.diff()
        alpha = 1.0 / float(cfg.rsi_period)
        gain = delta.clip(lower=0.0).ewm(alpha=alpha, min_periods=cfg.rsi_period).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=alpha, min_periods=cfg.rsi_period).mean()
        out[f"rsi{cfg.rsi_period}_c"] = (100.0 - 100.0 / (1.0 + gain / (loss + _EPS))) / 50.0 - 1.0

        # 7. Cyclical intraday & weekly encodings
        out["tod_sin"] = np.sin(2.0 * np.pi * mins / 375.0)
        out["tod_cos"] = np.cos(2.0 * np.pi * mins / 375.0)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

        feat_df = pd.DataFrame(out, index=idx)
        feat_df = feat_df.loc[:, cfg.feature_columns]
        feat_df = feat_df.replace([np.inf, -np.inf], np.nan)
        feat_df = feat_df.astype(np.float32)

        # Store normalization volatility as a separate column only when requested via helper.
        if dropna:
            feat_df = feat_df.dropna()
        return feat_df

    def compute_vol_norm(self, df: pd.DataFrame) -> pd.Series:
        col_map = {c.lower(): c for c in df.columns}
        c = df[col_map["close"]].astype(np.float64)
        r1 = np.log((c + _EPS) / (c.shift(1) + _EPS))
        return r1.ewm(
            span=self.config.vol_norm_span,
            min_periods=self.config.vol_norm_span,
        ).std()


def build_forward_targets(
    df: pd.DataFrame,
    vol_norm: pd.Series,
    horizons: Sequence[int] = config.HORIZONS,
    target_clip: float = config.TARGET_CLIP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute realistic open[t+1] -> open[t+1+h] forward returns and vol-norm targets.

    Returns
    -------
    y_norm : DataFrame with columns `y_{h}` (clipped vol-normalized log returns)
    fwd_raw : DataFrame with columns `fwd_{h}` (unnormalized executable log returns)
    """
    col_map = {c.lower(): c for c in df.columns}
    o = df[col_map["open"]].astype(np.float64)
    entry_open = o.shift(-1)

    y_dict: dict[str, pd.Series] = {}
    fwd_dict: dict[str, pd.Series] = {}
    for h in horizons:
        exit_open = o.shift(-(int(h) + 1))
        fwd = np.log((exit_open + _EPS) / (entry_open + _EPS))
        y = (fwd / (vol_norm * np.sqrt(float(h)) + _EPS)).clip(-target_clip, target_clip)
        fwd_dict[f"fwd_{h}"] = fwd.astype(np.float32)
        y_dict[f"y_{h}"] = y.astype(np.float32)

    return pd.DataFrame(y_dict, index=df.index), pd.DataFrame(fwd_dict, index=df.index)


def compute_atr(df: pd.DataFrame, period: int = config.ATR_PERIOD) -> pd.Series:
    """Standard smoothed ATR (used only for optional bracket-overlay backtests)."""
    col_map = {c.lower(): c for c in df.columns}
    h = df[col_map["high"]].astype(np.float64)
    l = df[col_map["low"]].astype(np.float64)
    c = df[col_map["close"]].astype(np.float64)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()
