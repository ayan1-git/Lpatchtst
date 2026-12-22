"""Backtest engines (portfolio rebalance + fixed bracket overlay) and metrics."""
from __future__ import annotations

import itertools
from typing import Sequence

import numba
import numpy as np
import pandas as pd

import config


# ─────────────────────────────────────────────────────────────────────────────
# 1. Fixed numba one-position bracket backtest (optional risk overlay)
# ─────────────────────────────────────────────────────────────────────────────

@numba.jit(nopython=True, cache=True)
def backtest_one_position(
    signals,
    open_arr,
    high_arr,
    low_arr,
    close_arr,
    atr_arr,
    first_signal_bar_idx,
    max_hold,
    fee,
    slippage,
    sl_atr_mult=2.0,
    tp_atr_mult=3.5,
    enable_trailing=False,
    trail_atr_mult=2.5,
    cooldown_bars=1,
):
    """Bracket-exit backtest aligned to close[bar_idx] signal -> open[bar_idx+1] fill.

    Guards included (fixing legacy gaps vs oracle.py):
      - Skips trades when `entry_price <= 0`, `atr <= 0`, or `cost_r > 1.0`.
      - Enters at `open_arr[bar_idx + 1]` (no same-close lookahead).
      - Applies conservative SL-before-TP tie breaking on intrabar touches.
    """
    n_signals = len(signals)
    pnl_arr = np.zeros(n_signals, dtype=np.float64)
    executed_mask = np.zeros(n_signals, dtype=np.bool_)

    total_cost = (fee + slippage) * 2.0

    in_position = False
    exit_i = -1
    skipped_count = 0
    stopped_early_count = 0

    last_valid_bar_idx = len(close_arr) - max_hold - 2

    for i in range(n_signals):
        if in_position:
            if i < exit_i:
                if signals[i] != 0:
                    skipped_count += 1
                continue
            in_position = False

        s = signals[i]
        if s == 0:
            continue

        bar_idx = first_signal_bar_idx + i
        if bar_idx > last_valid_bar_idx or bar_idx + 1 >= len(open_arr):
            stopped_early_count += 1
            continue

        entry_price = open_arr[bar_idx + 1]
        atr_val = atr_arr[bar_idx]
        if entry_price <= 0.0 or atr_val <= 0.0 or np.isnan(atr_val):
            continue

        sl_dist = atr_val * sl_atr_mult
        tp_dist = atr_val * tp_atr_mult
        trail_dist = atr_val * trail_atr_mult
        risk_pct = sl_dist / entry_price
        if risk_pct <= 0.0 or (total_cost / risk_pct) > 1.0:
            continue

        trade_pnl = 0.0
        actual_hold = 1
        entry_idx = bar_idx + 1

        if s == 1:  # LONG
            stop_level = entry_price - sl_dist
            tp_level = entry_price + tp_dist
            peak_price = entry_price

            for k in range(1, max_hold + 1):
                j = entry_idx + k - 1
                c_open = open_arr[j]
                c_high = high_arr[j]
                c_low = low_arr[j]
                c_close = close_arr[j]

                if k > 1:
                    if c_open <= stop_level:
                        trade_pnl = (c_open - entry_price) / entry_price
                        actual_hold = k
                        break
                    if c_open >= tp_level:
                        trade_pnl = (c_open - entry_price) / entry_price
                        actual_hold = k
                        break

                hit_sl = c_low <= stop_level
                hit_tp = c_high >= tp_level
                if hit_sl and hit_tp:
                    trade_pnl = (stop_level - entry_price) / entry_price
                    actual_hold = k
                    break
                elif hit_sl:
                    trade_pnl = (stop_level - entry_price) / entry_price
                    actual_hold = k
                    break
                elif hit_tp:
                    trade_pnl = (tp_level - entry_price) / entry_price
                    actual_hold = k
                    break

                if enable_trailing and c_high > peak_price:
                    peak_price = c_high
                    new_stop = peak_price - trail_dist
                    if new_stop > stop_level:
                        stop_level = new_stop

                if k == max_hold:
                    trade_pnl = (c_close - entry_price) / entry_price
                    actual_hold = k
                    break
        else:  # SHORT
            stop_level = entry_price + sl_dist
            tp_level = entry_price - tp_dist
            trough_price = entry_price

            for k in range(1, max_hold + 1):
                j = entry_idx + k - 1
                c_open = open_arr[j]
                c_high = high_arr[j]
                c_low = low_arr[j]
                c_close = close_arr[j]

                if k > 1:
                    if c_open >= stop_level:
                        trade_pnl = (entry_price - c_open) / entry_price
                        actual_hold = k
                        break
                    if c_open <= tp_level:
                        trade_pnl = (entry_price - c_open) / entry_price
                        actual_hold = k
                        break

                hit_sl = c_high >= stop_level
                hit_tp = c_low <= tp_level
                if hit_sl and hit_tp:
                    trade_pnl = (entry_price - stop_level) / entry_price
                    actual_hold = k
                    break
                elif hit_sl:
                    trade_pnl = (entry_price - stop_level) / entry_price
                    actual_hold = k
                    break
                elif hit_tp:
                    trade_pnl = (entry_price - tp_level) / entry_price
                    actual_hold = k
                    break

                if enable_trailing and c_low < trough_price:
                    trough_price = c_low
                    new_stop = trough_price + trail_dist
                    if new_stop < stop_level:
                        stop_level = new_stop

                if k == max_hold:
                    trade_pnl = (entry_price - c_close) / entry_price
                    actual_hold = k
                    break

        pnl_arr[i] = trade_pnl - total_cost
        executed_mask[i] = True
        in_position = True
        exit_i = i + actual_hold + cooldown_bars

    return pnl_arr, executed_mask, skipped_count, stopped_early_count


# ─────────────────────────────────────────────────────────────────────────────
# 2. Portfolio rebalance backtest (matches open[t+1] -> open[t+1+H] target)
# ─────────────────────────────────────────────────────────────────────────────

def compute_positions(
    pmat: pd.DataFrame,
    mode: str = "sign",
    deadband: float = 0.0,
) -> pd.DataFrame:
    """Map z-scored prediction matrix `(date x asset)` to target positions in `[-1, 1]`."""
    mode = mode.lower().strip()
    if mode not in ("sign", "continuous", "long_flat"):
        raise ValueError(f"Unknown policy mode: {mode!r}")

    if mode == "continuous":
        pos = pmat.clip(-1.0, 1.0).fillna(0.0)
        if deadband > 0.0:
            pos = pos.where(pos.abs() >= deadband, 0.0)
        return pos

    if mode == "long_flat":
        if deadband <= 0.0:
            return (pmat > 0.0).astype(float).where(pmat.notna(), 0.0)
        # Hysteresis long/flat
        out = pd.DataFrame(0.0, index=pmat.index, columns=pmat.columns)
        for col in pmat.columns:
            vals = pmat[col].to_numpy(dtype=np.float64)
            w = np.zeros(len(vals), dtype=np.float64)
            cur = 0.0
            for i, v in enumerate(vals):
                if np.isnan(v):
                    cur = 0.0
                elif v > deadband:
                    cur = 1.0
                elif v < -deadband * 0.25:
                    cur = 0.0
                w[i] = cur
            out[col] = w
        return out

    # mode == "sign"
    if deadband <= 0.0:
        return np.sign(pmat).fillna(0.0)

    out = pd.DataFrame(0.0, index=pmat.index, columns=pmat.columns)
    for col in pmat.columns:
        vals = pmat[col].to_numpy(dtype=np.float64)
        w = np.zeros(len(vals), dtype=np.float64)
        cur = 0.0
        for i, v in enumerate(vals):
            if np.isnan(v):
                cur = 0.0
            elif v > deadband:
                cur = 1.0
            elif v < -deadband:
                cur = -1.0
            elif cur > 0.0 and v < -deadband * 0.25:
                cur = 0.0
            elif cur < 0.0 and v > deadband * 0.25:
                cur = 0.0
            w[i] = cur
        out[col] = w
    return out


def compute_series_metrics(returns: pd.Series, ann_factor: float = 252.0) -> dict[str, float]:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return {
            "sharpe": 0.0, "sortino": 0.0, "ann_ret": 0.0, "ann_vol": 0.0,
            "max_dd": 0.0, "calmar": 0.0, "cum_ret": 0.0, "hit_rate": 0.0, "n_days": 0,
        }
    mean = float(r.mean())
    std = float(r.std(ddof=0))
    ann_ret = mean * ann_factor
    ann_vol = std * np.sqrt(ann_factor)
    sharpe = (mean / (std + 1e-12)) * np.sqrt(ann_factor) if std > 1e-12 else 0.0

    downside = r[r < 0.0]
    d_std = float(np.sqrt(np.mean(downside ** 2))) if downside.size > 0 else 0.0
    sortino = (mean / (d_std + 1e-12)) * np.sqrt(ann_factor) if d_std > 1e-12 else 0.0

    eq = np.exp(np.cumsum(r))
    peaks = np.maximum.accumulate(eq)
    dd = eq / peaks - 1.0
    max_dd = float(dd.min())
    cum_ret = float(eq[-1] - 1.0)
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0
    active = r[r != 0.0]
    hit_rate = float((active > 0.0).mean()) if active.size > 0 else 0.0

    return {
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "ann_ret": float(ann_ret),
        "ann_vol": float(ann_vol),
        "max_dd": float(max_dd),
        "calmar": float(calmar),
        "cum_ret": float(cum_ret),
        "hit_rate": float(hit_rate),
        "n_days": int(r.size),
    }


def backtest_panel_signals(
    dates: pd.DatetimeIndex,
    assets: np.ndarray,
    preds: np.ndarray,
    fwd_returns: np.ndarray,
    cost_rt: float = config.ROUND_TRIP_COST,
    mode: str = "sign",
    deadband: float = 0.0,
    demean: bool = False,
    pred_mean: float = 0.0,
    pred_std: float = 1.0,
    rebalance_tod: str | None = config.REBALANCE_TOD,
    ann_factor: float = 252.0,
    return_series: bool = False,
) -> dict:
    """Equal-weight multi-asset rebalance backtest using executable forward returns."""
    df = pd.DataFrame(
        {
            "date": dates,
            "asset": assets,
            "pred": np.asarray(preds, dtype=np.float64),
            "fwd": np.asarray(fwd_returns, dtype=np.float64),
        }
    )
    if rebalance_tod is not None:
        mask = df["date"].dt.strftime("%H:%M") == rebalance_tod
        df = df.loc[mask]

    if df.empty:
        empty_metrics = compute_series_metrics(pd.Series(dtype=float), ann_factor=ann_factor)
        empty_metrics.update({"turnover": 0.0, "n_trades": 0, "long_pct": 0.0, "exposure": 0.0,
                              "bh_sharpe": 0.0, "bh_ann_ret": 0.0, "bh_max_dd": 0.0, "bh_cum_ret": 0.0})
        return {"metrics": empty_metrics, "port_returns": pd.Series(dtype=float), "bh_returns": pd.Series(dtype=float)}

    scale = max(float(pred_std), 1e-8)
    shift = float(pred_mean) if demean else 0.0
    df["zpred"] = (df["pred"] - shift) / scale

    pmat = df.pivot_table(index="date", columns="asset", values="zpred", aggfunc="last").sort_index()
    rmat = df.pivot_table(index="date", columns="asset", values="fwd", aggfunc="last").sort_index()

    pos = compute_positions(pmat, mode=mode, deadband=deadband)
    rmat_clean = rmat.fillna(0.0)
    # 0.5 * |w_t - w_{t-1}| equals round-trips (e.g. -1 -> +1 = 1.0 round-trip = 2 sides).
    turn = pos.diff().abs().fillna(pos.abs()) * 0.5
    net_mat = pos * rmat_clean - turn * float(cost_rt)

    # Equal-weight across assets active on each date (avoid diluting earlier years with NaN cols)
    active_counts = rmat.notna().sum(axis=1).clip(lower=1)
    port_r = net_mat.sum(axis=1) / active_counts
    bh_r = rmat_clean.sum(axis=1) / active_counts

    m = compute_series_metrics(port_r, ann_factor=ann_factor)
    bh_m = compute_series_metrics(bh_r, ann_factor=ann_factor)
    n_trades = int((turn > 1e-9).sum().sum())
    avg_turn = float(turn.sum(axis=1).div(active_counts).mean())
    long_pct = float((pos > 0.0).sum().sum() / max(int(rmat.notna().sum().sum()), 1))
    exposure = float(pos.abs().sum().sum() / max(int(rmat.notna().sum().sum()), 1))

    m.update(
        {
            "turnover": avg_turn,
            "n_trades": n_trades,
            "long_pct": long_pct,
            "exposure": exposure,
            "bh_sharpe": bh_m["sharpe"],
            "bh_ann_ret": bh_m["ann_ret"],
            "bh_max_dd": bh_m["max_dd"],
            "bh_cum_ret": bh_m["cum_ret"],
        }
    )

    if return_series:
        return {"metrics": m, "port_returns": port_r, "bh_returns": bh_r, "positions": pos}
    return {"metrics": m}


def tune_policy_on_val(
    dates: pd.DatetimeIndex,
    assets: np.ndarray,
    preds_val: np.ndarray,
    fwd_val: np.ndarray,
    pred_mean_ref: float,
    pred_std_ref: float,
    cost_rt: float = config.ROUND_TRIP_COST,
    modes: Sequence[str] = config.POLICY_MODES,
    deadbands: Sequence[float] = config.POLICY_DEADBANDS,
    demean_options: Sequence[bool] = config.POLICY_DEMEAN_OPTIONS,
    rebalance_tod: str | None = config.REBALANCE_TOD,
    min_trades: int = config.POLICY_MIN_TRADES_VAL,
) -> dict:
    """Grid-search a small, low-overfit execution policy strictly on VAL."""
    best = None
    for mode, db, demean in itertools.product(modes, deadbands, demean_options):
        if mode == "continuous" and db > 0.25:
            continue
        res = backtest_panel_signals(
            dates=dates,
            assets=assets,
            preds=preds_val,
            fwd_returns=fwd_val,
            cost_rt=cost_rt,
            mode=mode,
            deadband=float(db),
            demean=bool(demean),
            pred_mean=pred_mean_ref,
            pred_std=pred_std_ref,
            rebalance_tod=rebalance_tod,
        )
        m = res["metrics"]
        if m["n_trades"] < min_trades:
            continue
        score = m["sharpe"]
        if best is None or score > best["val_metrics"]["sharpe"]:
            best = {
                "mode": mode,
                "deadband": float(db),
                "demean": bool(demean),
                "pred_mean": float(pred_mean_ref),
                "pred_std": float(pred_std_ref),
                "rebalance_tod": rebalance_tod,
                "cost_rt": float(cost_rt),
                "val_metrics": m,
            }

    if best is None:
        return {
            "mode": "sign",
            "deadband": 0.0,
            "demean": False,
            "pred_mean": float(pred_mean_ref),
            "pred_std": float(pred_std_ref),
            "rebalance_tod": rebalance_tod,
            "cost_rt": float(cost_rt),
            "val_metrics": {"note": "Fallback default policy (no grid candidate met min_trades)"},
        }
    return best


def cost_sensitivity_table(
    dates: pd.DatetimeIndex,
    assets: np.ndarray,
    preds: np.ndarray,
    fwd_returns: np.ndarray,
    policy: dict,
    costs_rt: Sequence[float] = config.COST_GRID_RT,
) -> list[dict]:
    rows = []
    for c in costs_rt:
        m = backtest_panel_signals(
            dates=dates,
            assets=assets,
            preds=preds,
            fwd_returns=fwd_returns,
            cost_rt=float(c),
            mode=policy["mode"],
            deadband=float(policy["deadband"]),
            demean=bool(policy["demean"]),
            pred_mean=float(policy["pred_mean"]),
            pred_std=float(policy["pred_std"]),
            rebalance_tod=policy.get("rebalance_tod", config.REBALANCE_TOD),
        )["metrics"]
        rows.append(
            {
                "cost_bps": round(float(c) * 1e4, 1),
                "sharpe": m["sharpe"],
                "ann_ret": m["ann_ret"],
                "max_dd": m["max_dd"],
                "turnover": m["turnover"],
            }
        )
    return rows
