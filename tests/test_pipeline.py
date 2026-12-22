"""Comprehensive unit & integration tests for the rebuilt LPatchTST pipeline."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))

import config  # noqa: E402
from backtest_engine import backtest_one_position, backtest_panel_signals  # noqa: E402
from data_loader import FeatureScaler  # noqa: E402
from features import FeatureConfig, FeatureEngineer, build_forward_targets  # noqa: E402
from loss import MultiTaskForecastLoss  # noqa: E402
from model import LPatchTST  # noqa: E402


def _make_synthetic_ohlc(n: int = 800, scale: float = 1.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03 09:15:00", periods=n, freq="30min")
    rets = rng.normal(0.0001, 0.004, size=n)
    close = 10000.0 * scale * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1.0 + rng.normal(0.0, 0.0005, size=n))
    spread = np.abs(rng.normal(0.002, 0.001, size=n)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 0}, index=idx)


def test_features_strictly_causal():
    df1 = _make_synthetic_ohlc(600, seed=1)
    df2 = df1.copy()
    # Perturb everything strictly after bar 450
    df2.iloc[451:, df2.columns.get_loc("close")] *= 3.0
    df2.iloc[451:, df2.columns.get_loc("open")] *= 3.0
    df2.iloc[451:, df2.columns.get_loc("high")] *= 3.5
    df2.iloc[451:, df2.columns.get_loc("low")] *= 2.5

    fe = FeatureEngineer(FeatureConfig())
    f1 = fe.build(df1, dropna=False).iloc[:451]
    f2 = fe.build(df2, dropna=False).iloc[:451]
    pd.testing.assert_frame_equal(f1, f2, check_exact=False, atol=1e-6)


def test_features_scale_invariant():
    df1 = _make_synthetic_ohlc(600, scale=1.0, seed=2)
    df2 = _make_synthetic_ohlc(600, scale=10.0, seed=2)
    fe = FeatureEngineer(FeatureConfig())
    f1 = fe.build(df1, dropna=True)
    f2 = fe.build(df2, dropna=True)
    pd.testing.assert_frame_equal(f1, f2, check_exact=False, atol=1e-4)


def test_targets_use_next_bar_open():
    df = _make_synthetic_ohlc(400, seed=3)
    fe = FeatureEngineer(FeatureConfig())
    vol = fe.compute_vol_norm(df)
    _, fwd = build_forward_targets(df, vol, horizons=[4, 13])
    t = 200
    expected_4 = np.log(df["open"].iloc[t + 5] / df["open"].iloc[t + 1])
    expected_13 = np.log(df["open"].iloc[t + 14] / df["open"].iloc[t + 1])
    assert np.isclose(fwd["fwd_4"].iloc[t], expected_4, atol=1e-6)
    assert np.isclose(fwd["fwd_13"].iloc[t], expected_13, atol=1e-6)


def test_scaler_round_trip():
    rng = np.random.default_rng(4)
    X = rng.normal(5.0, 2.0, size=(200, 6)).astype(np.float32)
    cols = [f"f{i}" for i in range(6)]
    sc = FeatureScaler(cols, clip=4.0).fit(X)
    sc2 = FeatureScaler.from_dict(sc.to_dict())
    np.testing.assert_allclose(sc.transform(X), sc2.transform(X), atol=1e-6)


def test_lpatchtst_padding_mask_invariance_and_no_dead_params():
    torch.manual_seed(0)
    m = LPatchTST(
        num_features=12,
        seq_len=65,
        patch_len=13,
        stride=6,
        d_model=32,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
        drop_path=0.0,
        horizons=[4, 13, 26],
    )
    m.eval()
    x1 = torch.randn(2, 65, 12)
    x2 = x1.clone()
    mask = torch.zeros(2, 65, dtype=torch.bool)
    mask[0, :30] = True
    x2[0, :30, :] = 9999.0  # Extreme garbage at masked positions

    with torch.no_grad():
        o1 = m(x1, key_padding_mask=mask)
        o2 = m(x2, key_padding_mask=mask)
    for k in ("mu", "log_std", "dir_logit"):
        diff = (o1[k] - o2[k]).abs().max().item()
        assert diff < 1e-5, f"{k} leaked masked padding values: diff={diff}"

    # Every trainable parameter must receive a gradient
    m.train()
    crit = MultiTaskForecastLoss(horizons=[4, 13, 26], primary_horizon=13)
    y = torch.randn(4, 3)
    xb = torch.randn(4, 65, 12)
    out = m(xb)
    loss, parts = crit(out, y)
    assert torch.isfinite(loss)
    assert all(np.isfinite(v) for v in parts.values())
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert dead == [], f"Dead or non-finite gradients in params: {dead}"

    # Config round-trip
    m2 = LPatchTST.from_config_dict(m.model_config_dict())
    m2.load_state_dict(m.state_dict(), strict=True)


def test_loss_detaches_mu_from_nll():
    mu = torch.randn(16, 2, requires_grad=True)
    log_std = torch.zeros(16, 2, requires_grad=True)
    dir_logit = torch.zeros(16, 2, requires_grad=True)
    y = torch.randn(16, 2)
    crit = MultiTaskForecastLoss(
        horizons=[4, 13],
        primary_horizon=13,
        huber_weight=0.0,
        ic_weight=0.0,
        dir_weight=0.0,
        nll_weight=1.0,
    )
    loss, _ = crit({"mu": mu, "log_std": log_std, "dir_logit": dir_logit}, y)
    loss.backward()
    assert mu.grad is None or mu.grad.abs().max().item() == 0.0
    assert log_std.grad is not None and log_std.grad.abs().max().item() > 0.0


def test_backtest_cost_and_guards():
    # Turnover check: 2 dates, 1 asset flipping +1 -> -1 charges 1.0 round-trip cost on day 2
    dates = pd.DatetimeIndex(["2025-01-02 11:15", "2025-01-03 11:15"])
    assets = np.array(["NIFTY 50", "NIFTY 50"], dtype=object)
    preds = np.array([1.0, -1.0])
    fwd = np.array([0.0, 0.0])
    res = backtest_panel_signals(
        dates, assets, preds, fwd, cost_rt=0.0010, mode="sign", rebalance_tod="11:15", return_series=True
    )
    # Day 1: 0 -> +1 (0.5 round-trip = 0.0005), Day 2: +1 -> -1 (1.0 round-trip = 0.0010)
    np.testing.assert_allclose(res["port_returns"].values, [-0.0005, -0.0010], atol=1e-9)

    # Bracket guards: zero ATR and cost_r > 1.0 must skip trades
    n = 40
    op = np.full(n, 100.0)
    hi = np.full(n, 100.05)
    lo = np.full(n, 99.95)
    cl = np.full(n, 100.0)
    atr_zero = np.zeros(n)
    sig = np.ones(10, dtype=np.int8)
    _, ex0, _, _ = backtest_one_position(sig, op, hi, lo, cl, atr_zero, 5, 10, 0.001, 0.0005, sl_atr_mult=2.0)
    assert ex0.sum() == 0
    atr_tiny = np.full(n, 0.05)  # risk_pct = 0.1% < total_cost 0.3%
    _, ex1, _, _ = backtest_one_position(sig, op, hi, lo, cl, atr_tiny, 5, 10, 0.001, 0.0005, sl_atr_mult=2.0)
    assert ex1.sum() == 0
