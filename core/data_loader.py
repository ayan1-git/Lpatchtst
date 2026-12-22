"""Serializable scaling, multi-asset panel loading, and zero-copy sequence dataset."""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
from features import (
    FeatureConfig,
    FeatureEngineer,
    build_forward_targets,
    compute_atr,
    filter_regular_session,
)


# ─────────────────────────────────────────────────────────────────────────────
# Serializable Feature Scaler (fit on TRAIN ONLY)
# ─────────────────────────────────────────────────────────────────────────────

class FeatureScaler:
    """Mean/std scaler with symmetric clipping, cleanly serializable to plain dicts."""

    def __init__(self, feature_cols: Sequence[str], clip: float = config.SCALER_CLIP) -> None:
        self.feature_cols = list(feature_cols)
        self.clip = float(clip)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_cols):
            raise ValueError(
                f"FeatureScaler.fit expected shape (N, {len(self.feature_cols)}), got {X.shape}"
            )
        if not np.isfinite(X).all():
            raise ValueError("FeatureScaler.fit received NaN/Inf values.")
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler must be fitted before transform().")
        X = np.asarray(X, dtype=np.float32)
        mean = self.mean_.astype(np.float32)
        std = self.std_.astype(np.float32)
        out = (X - mean) / std
        out = np.clip(out, -self.clip, self.clip)
        return np.nan_to_num(out, nan=0.0, posinf=self.clip, neginf=-self.clip).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> dict:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot serialize an unfitted FeatureScaler.")
        return {
            "feature_cols": list(self.feature_cols),
            "clip": float(self.clip),
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "FeatureScaler":
        sc = cls(payload["feature_cols"], clip=float(payload.get("clip", config.SCALER_CLIP)))
        sc.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        sc.std_ = np.asarray(payload["std"], dtype=np.float64)
        return sc


# ─────────────────────────────────────────────────────────────────────────────
# Asset Loading & Panel Representation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AssetSeries:
    """Clean, contiguous, aligned arrays for one asset (features valid on all rows)."""

    name: str
    dates: pd.DatetimeIndex
    features: np.ndarray         # (T, F) float32 (unscaled until scaler.transform)
    y_norm: np.ndarray           # (T, H) float32 (may be NaN on last max_h rows)
    fwd_raw: np.ndarray          # (T, H) float32 (may be NaN on last max_h rows)
    open: np.ndarray             # (T,) float64
    high: np.ndarray             # (T,) float64
    low: np.ndarray              # (T,) float64
    close: np.ndarray            # (T,) float64
    atr: np.ndarray              # (T,) float64
    vol_norm: np.ndarray         # (T,) float32


def asset_name_from_path(path: str) -> str:
    base = os.path.basename(path)
    return base.replace("_30minute (1).csv", "").replace("_30minute.csv", "").replace(".csv", "")


def load_raw_ohlc(path: str, filter_session: bool = True) -> pd.DataFrame:
    """Load an OHLC CSV with a sorted, deduplicated, tz-naive DatetimeIndex."""
    df = pd.read_csv(path)
    time_col = next((c for c in df.columns if c.lower() in ("date", "datetime", "time")), None)
    if time_col is None:
        # Handle headerless index column case
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)

    df.columns = [c.lower().strip() for c in df.columns]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if filter_session:
        df = filter_regular_session(df)
    return df


def load_asset_panel(
    data_files: Sequence[str] | str | None = None,
    fe: FeatureEngineer | None = None,
    horizons: Sequence[int] = config.HORIZONS,
    include_targets: bool = True,
) -> tuple[list[AssetSeries], list[str]]:
    """Load all asset CSVs into aligned `AssetSeries` objects."""
    if data_files is None:
        data_files = sorted(glob.glob(os.path.join(config.DATA_DIR, "*.csv")))
    elif isinstance(data_files, (str, os.PathLike)):
        data_files = [str(data_files)]

    if not data_files:
        raise FileNotFoundError(f"No CSV files found (DATA_DIR={config.DATA_DIR}).")

    fe = fe or FeatureEngineer(FeatureConfig())
    feat_cols = fe.feature_columns

    assets: list[AssetSeries] = []
    for path in data_files:
        df = load_raw_ohlc(path, filter_session=True)
        if df.empty:
            continue
        feat_df = fe.build(df, dropna=False)
        vol_norm = fe.compute_vol_norm(df)
        atr = compute_atr(df, period=config.ATR_PERIOD)

        valid_feat_mask = feat_df.notna().all(axis=1) & vol_norm.notna() & atr.notna()
        valid_feat_mask &= np.isfinite(feat_df.to_numpy(dtype=np.float64)).all(axis=1)

        if include_targets:
            y_df, fwd_df = build_forward_targets(df, vol_norm, horizons=horizons)
        else:
            y_df = pd.DataFrame(
                np.nan, index=df.index, columns=[f"y_{h}" for h in horizons], dtype=np.float32
            )
            fwd_df = pd.DataFrame(
                np.nan, index=df.index, columns=[f"fwd_{h}" for h in horizons], dtype=np.float32
            )

        idx = df.index[valid_feat_mask]
        if len(idx) == 0:
            continue

        # Ensure contiguous rows for valid feature slice (dropna only trims leading warmup).
        assets.append(
            AssetSeries(
                name=asset_name_from_path(path),
                dates=pd.DatetimeIndex(idx),
                features=feat_df.loc[idx, feat_cols].to_numpy(dtype=np.float32, copy=True),
                y_norm=y_df.loc[idx].to_numpy(dtype=np.float32, copy=True),
                fwd_raw=fwd_df.loc[idx].to_numpy(dtype=np.float32, copy=True),
                open=df.loc[idx, "open"].to_numpy(dtype=np.float64, copy=True),
                high=df.loc[idx, "high"].to_numpy(dtype=np.float64, copy=True),
                low=df.loc[idx, "low"].to_numpy(dtype=np.float64, copy=True),
                close=df.loc[idx, "close"].to_numpy(dtype=np.float64, copy=True),
                atr=atr.loc[idx].to_numpy(dtype=np.float64, copy=True),
                vol_norm=vol_norm.loc[idx].to_numpy(dtype=np.float32, copy=True),
            )
        )

    if not assets:
        raise RuntimeError("No assets remained after feature warmup filtering.")
    return assets, feat_cols


# ─────────────────────────────────────────────────────────────────────────────
# Zero-Copy Indexed Sequence Dataset (RAM-safe for CPU & Kaggle)
# ─────────────────────────────────────────────────────────────────────────────

class PanelSequenceDataset(Dataset):
    """Serves right-aligned lookback windows `(X[s:e], y[e-1], pad_mask)` across assets.

    When an early bar `bar_idx < seq_len - 1` is requested (e.g. near the start
    of a newly listed asset), the sequence is LEFT-padded with zeros and
    `pad_mask` marks padded positions as `True`.
    """

    def __init__(
        self,
        scaled_features: list[torch.Tensor],
        targets: list[torch.Tensor],
        sample_index: np.ndarray,   # int64 shape (N, 2): [asset_idx, bar_idx]
        seq_len: int,
        feature_noise_std: float = 0.0,
    ) -> None:
        self.features = scaled_features
        self.targets = targets
        self.index = sample_index
        self.seq_len = int(seq_len)
        self.feature_noise_std = float(feature_noise_std)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        a_idx = int(self.index[i, 0])
        bar = int(self.index[i, 1])
        feat = self.features[a_idx]
        end = bar + 1
        start = end - self.seq_len

        if start >= 0:
            x = feat[start:end]
            pad_mask = torch.zeros(self.seq_len, dtype=torch.bool)
        else:
            pad_len = -start
            valid = feat[0:end]
            x = torch.zeros((self.seq_len, feat.shape[1]), dtype=feat.dtype)
            x[pad_len:] = valid
            pad_mask = torch.zeros(self.seq_len, dtype=torch.bool)
            pad_mask[:pad_len] = True

        if self.feature_noise_std > 0.0:
            x = x.clone()
            noise = torch.randn_like(x) * self.feature_noise_std
            if start < 0:
                noise[: -start] = 0.0
            x = x + noise

        y = self.targets[a_idx][bar]
        return x, y, pad_mask


def build_split_indices(
    assets: list[AssetSeries],
    start_date: str | None = None,
    end_date: str | None = None,
    stride: int = 1,
    require_targets: bool = True,
) -> np.ndarray:
    """Return `(N, 2)` int64 array of `[asset_idx, bar_idx]` strictly within dates."""
    s_ts = pd.Timestamp(start_date) if start_date else None
    e_ts = pd.Timestamp(end_date) if end_date else None
    pairs = []

    for a_idx, asset in enumerate(assets):
        mask = np.ones(len(asset.dates), dtype=bool)
        if s_ts is not None:
            mask &= asset.dates >= s_ts
        if e_ts is not None:
            mask &= asset.dates <= e_ts
        if require_targets:
            mask &= np.isfinite(asset.y_norm).all(axis=1)
        bars = np.flatnonzero(mask)
        if stride > 1 and len(bars) > 0:
            bars = bars[::stride]
        if len(bars) > 0:
            col_a = np.full(len(bars), a_idx, dtype=np.int64)
            pairs.append(np.stack([col_a, bars.astype(np.int64)], axis=1))

    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.concatenate(pairs, axis=0)


def collect_tabular_slice(
    assets: list[AssetSeries],
    indices: np.ndarray,
    scaler: FeatureScaler | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Flatten `(asset_idx, bar_idx)` pairs into arrays for Ridge / HGB / backtest."""
    if len(indices) == 0:
        raise ValueError("collect_tabular_slice received empty indices.")

    a_ids = indices[:, 0]
    bars = indices[:, 1]
    X_parts, y_parts, fwd_parts, date_parts, name_parts = [], [], [], [], []
    for a_idx in np.unique(a_ids):
        m = a_ids == a_idx
        b = bars[m]
        asset = assets[int(a_idx)]
        X_a = asset.features[b]
        if scaler is not None:
            X_a = scaler.transform(X_a)
        X_parts.append(X_a)
        y_parts.append(asset.y_norm[b])
        fwd_parts.append(asset.fwd_raw[b])
        date_parts.append(asset.dates[b])
        name_parts.append(np.full(len(b), asset.name, dtype=object))

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    fwd = np.concatenate(fwd_parts, axis=0)
    dates = pd.DatetimeIndex(np.concatenate([d.values for d in date_parts]))
    names = np.concatenate(name_parts, axis=0)
    # Sort chronologically for clean backtest/IC reporting
    order = np.argsort(dates.values, kind="stable")
    return X[order], y[order], fwd[order], dates[order], names[order]


def build_scaled_asset_tensors(
    assets: list[AssetSeries],
    scaler: FeatureScaler,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pre-scale each asset once into contiguous float32 CPU tensors."""
    feat_tensors = [
        torch.from_numpy(scaler.transform(a.features)) for a in assets
    ]
    tgt_tensors = [
        torch.from_numpy(np.nan_to_num(a.y_norm, nan=0.0).astype(np.float32)) for a in assets
    ]
    return feat_tensors, tgt_tensors
