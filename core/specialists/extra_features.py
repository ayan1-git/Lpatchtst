"""Phase 1: Strictly causal cross-sectional, breadth, and changepoint features.

Appends orthogonal market-structure features onto existing `AssetSeries`
without modifying `core/features.py` or `core/data_loader.py`:
  - Cross-sectional / market-breadth (10 features, timestamp-aligned across panel)
  - Online CUSUM changepoint & drawdown turning-point features (6 features)
Total: +16 features (37 -> 53) for clean A/B ablation on 8-year zero-peek WFV.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from data_loader import AssetSeries

_EPS = 1e-8

EXTRA_FEATURE_COLS = [
    # Cross-sectional / market-guided (at exact timestamp t across active assets)
    "mkt_ret_1",           # EW market 1-bar log return (normalized by market vol)
    "mkt_ret_4",           # EW market 4-bar return
    "mkt_ret_13",          # EW market 1-day return
    "mkt_ret_65",          # EW market 1-week return
    "rel_ret_13",          # Asset 1d return minus EW market 1d return (rotation alpha)
    "rel_ret_65",          # Asset 1w return minus EW market 1w return
    "xs_z_ret_13",         # Cross-sectional z-score of 1d return at timestamp t
    "xs_disp_13",          # Cross-sectional dispersion of 1d returns at timestamp t
    "mkt_breadth_13",      # Fraction of active indices with positive 1d return, centered [-1, 1]
    "mkt_breadth_65",      # Fraction of active indices with positive 1w return, centered [-1, 1]
    "mkt_vol_z",           # Cross-sectional average vol_z (systemic stress level)
    # Online causal changepoint / turning-point features (per asset)
    "cpd_cusum_pos",       # Positive CUSUM severity (upside shift detector)
    "cpd_cusum_neg",       # Negative CUSUM severity (downside crash detector)
    "cpd_signed_shift",    # cusum_pos - cusum_neg (net turning-point impulse)
    "cpd_bars_since_norm", # log1p(bars since last CUSUM reset) / 5.0
    "drawdown_65_norm",    # Current drawdown from 1-week peak / (vol * sqrt(65))
    "drawdown_260_norm",   # Current drawdown from 1-month peak / (vol * sqrt(260))
]


def _online_cusum(r_norm: np.ndarray, k: float = 0.5, h: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal symmetric CUSUM changepoint detector on normalized returns."""
    n = len(r_norm)
    cp = np.zeros(n, dtype=np.float32)
    cn = np.zeros(n, dtype=np.float32)
    since = np.zeros(n, dtype=np.float32)
    s_pos = 0.0
    s_neg = 0.0
    bars_since = 0
    for i in range(n):
        x = float(r_norm[i])
        if not np.isfinite(x):
            x = 0.0
        # Clip single-bar extreme outliers so one print doesn't dominate state
        x = max(-6.0, min(6.0, x))
        s_pos = max(0.0, s_pos + x - k)
        s_neg = max(0.0, s_neg - x - k)
        cp[i] = min(s_pos, h * 2.0) / h
        cn[i] = min(s_neg, h * 2.0) / h
        if s_pos >= h or s_neg >= h:
            s_pos = 0.0
            s_neg = 0.0
            bars_since = 0
        else:
            bars_since += 1
        since[i] = np.log1p(bars_since) / 5.0
    return cp, cn, since


def augment_panel_with_extra_features(
    assets: list[AssetSeries],
    base_feat_cols: list[str],
) -> tuple[list[AssetSeries], list[str], pd.DataFrame]:
    """Return new `AssetSeries` list with +17 causal XS+CPD features and market regime frame.

    Also returns `market_df` (indexed by bar timestamp, strictly causal market state)
    for use by the Statistical Jump Model regime detector.
    """
    idx_ret1 = base_feat_cols.index("ret_norm_1")
    idx_ret4 = base_feat_cols.index("ret_norm_4")
    idx_ret13 = base_feat_cols.index("ret_norm_13")
    idx_ret52 = base_feat_cols.index("ret_norm_52")
    idx_volz = base_feat_cols.index("log_vol_z")

    # Build aligned cross-sectional panels (only uses exact same timestamp t!)
    s_r1, s_r4, s_r13, s_r65, s_vz = {}, {}, {}, {}, {}
    for a in assets:
        c = pd.Series(a.close, index=a.dates)
        vn = pd.Series(a.vol_norm.astype(np.float64), index=a.dates)
        r65 = np.log((c + _EPS) / (c.shift(65) + _EPS)) / (vn * np.sqrt(65.0) + _EPS)
        s_r1[a.name] = pd.Series(a.features[:, idx_ret1].astype(np.float64), index=a.dates)
        s_r4[a.name] = pd.Series(a.features[:, idx_ret4].astype(np.float64), index=a.dates)
        s_r13[a.name] = pd.Series(a.features[:, idx_ret13].astype(np.float64), index=a.dates)
        s_r65[a.name] = r65.fillna(pd.Series(a.features[:, idx_ret52].astype(np.float64), index=a.dates))
        s_vz[a.name] = pd.Series(a.features[:, idx_volz].astype(np.float64), index=a.dates)

    df_r1 = pd.DataFrame(s_r1).sort_index()
    df_r4 = pd.DataFrame(s_r4).sort_index()
    df_r13 = pd.DataFrame(s_r13).sort_index()
    df_r65 = pd.DataFrame(s_r65).sort_index()
    df_vz = pd.DataFrame(s_vz).sort_index()

    mkt_r1 = df_r1.mean(axis=1)
    mkt_r4 = df_r4.mean(axis=1)
    mkt_r13 = df_r13.mean(axis=1)
    mkt_r65 = df_r65.mean(axis=1)
    xs_disp_13 = df_r13.std(axis=1).fillna(0.0)
    mkt_b13 = (df_r13.gt(0.0).sum(axis=1) / df_r13.notna().sum(axis=1).clip(lower=1)) * 2.0 - 1.0
    mkt_b65 = (df_r65.gt(0.0).sum(axis=1) / df_r65.notna().sum(axis=1).clip(lower=1)) * 2.0 - 1.0
    mkt_vz = df_vz.mean(axis=1).fillna(0.0)

    # Market regime state table (daily-sampled at 11:15 in Jump Model)
    mkt_close = (1.0 + mkt_r1.fillna(0.0) * 0.005).cumprod()  # Proxy only for feature shape; better use raw EW r1!
    market_df = pd.DataFrame(
        {
            "mkt_ret_1": mkt_r1.fillna(0.0),
            "mkt_ret_13": mkt_r13.fillna(0.0),
            "mkt_ret_65": mkt_r65.fillna(0.0),
            "mkt_breadth_13": mkt_b13.fillna(0.0),
            "mkt_breadth_65": mkt_b65.fillna(0.0),
            "mkt_vol_z": mkt_vz,
            "xs_disp_13": xs_disp_13,
        },
        index=df_r13.index,
    )
    del mkt_close

    # Also build exact EW raw market daily return index for clean JM drawdown/vol features
    s_raw_r1 = {}
    for a in assets:
        c = pd.Series(a.close, index=a.dates)
        s_raw_r1[a.name] = np.log((c + _EPS) / (c.shift(1) + _EPS))
    ew_raw_r1 = pd.DataFrame(s_raw_r1).sort_index().mean(axis=1).fillna(0.0)
    ew_log_px = ew_raw_r1.cumsum()
    market_df["ew_r1_raw"] = ew_raw_r1.reindex(market_df.index).fillna(0.0)
    market_df["ew_dd_65"] = (ew_log_px - ew_log_px.rolling(65, min_periods=13).max()).reindex(market_df.index).fillna(0.0)
    market_df["ew_dd_260"] = (ew_log_px - ew_log_px.rolling(260, min_periods=26).max()).reindex(market_df.index).fillna(0.0)

    out_assets: list[AssetSeries] = []
    for a in assets:
        idx = a.dates
        r13_a = s_r13[a.name].to_numpy(dtype=np.float64)
        r65_a = s_r65[a.name].to_numpy(dtype=np.float64)

        mr1 = mkt_r1.reindex(idx).to_numpy(dtype=np.float64)
        mr4 = mkt_r4.reindex(idx).to_numpy(dtype=np.float64)
        mr13 = mkt_r13.reindex(idx).to_numpy(dtype=np.float64)
        mr65 = mkt_r65.reindex(idx).to_numpy(dtype=np.float64)
        disp13 = xs_disp_13.reindex(idx).to_numpy(dtype=np.float64)
        mb13 = mkt_b13.reindex(idx).to_numpy(dtype=np.float64)
        mb65 = mkt_b65.reindex(idx).to_numpy(dtype=np.float64)
        mvz = mkt_vz.reindex(idx).to_numpy(dtype=np.float64)

        rel13 = r13_a - mr13
        rel65 = r65_a - mr65
        xsz13 = np.clip(rel13 / (disp13 + 0.05), -5.0, 5.0)

        # Online causal CUSUM on bar normalized returns
        cp, cn, since = _online_cusum(a.features[:, idx_ret1])

        # Asset-level normalized drawdowns
        c_ser = pd.Series(a.close, index=idx)
        vn_arr = a.vol_norm.astype(np.float64)
        dd65 = np.log((c_ser + _EPS) / (c_ser.rolling(65, min_periods=13).max() + _EPS)).to_numpy() / (vn_arr * np.sqrt(65.0) + _EPS)
        dd260 = np.log((c_ser + _EPS) / (c_ser.rolling(260, min_periods=26).max() + _EPS)).to_numpy() / (vn_arr * np.sqrt(260.0) + _EPS)

        extra = np.column_stack([
            mr1, mr4, mr13, mr65,
            rel13, rel65, xsz13, disp13,
            mb13, mb65, mvz,
            cp, cn, cp - cn, since,
            np.clip(dd65, -6.0, 0.0),
            np.clip(dd260, -6.0, 0.0),
        ]).astype(np.float32)
        extra = np.nan_to_num(extra, nan=0.0, posinf=5.0, neginf=-5.0)
        out_assets.append(replace(a, features=np.concatenate([a.features, extra], axis=1)))

    return out_assets, list(base_feat_cols) + list(EXTRA_FEATURE_COLS), market_df
