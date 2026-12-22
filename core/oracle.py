"""Optional bracket-exit Oracle labeler (kept fixed for overlay experiments).

Note: The primary pipeline now uses dense vol-normalized forward returns
(`features.build_forward_targets`) to avoid the 62%+ zero-atom median collapse
that broke the legacy quantile-median decision rule.
"""
from __future__ import annotations

import numba
import numpy as np

import config


@numba.jit(nopython=True, cache=True)
def _generate_targets_jit(
    open_arr,
    high_arr,
    low_arr,
    close_arr,
    atr_arr,
    max_hold,
    fee_per_side=0.00015,
    slippage=0.00005,
    sl_atr_mult=2.0,
    tp_atr_mult=3.5,
    enable_trailing=False,
    trail_atr_mult=2.5,
    saturation_factor=2.5,
    mae_penalty=0.20,
):
    n = len(close_arr)
    targets = np.zeros(n, dtype=np.float32)
    total_cost_pct = (fee_per_side + slippage) * 2.0

    for i in range(n - max_hold - 1):
        entry_price = open_arr[i + 1]
        atr_val = atr_arr[i]
        if entry_price <= 0.0 or atr_val <= 0.0 or np.isnan(atr_val):
            continue

        sl_dist = atr_val * sl_atr_mult
        tp_dist = atr_val * tp_atr_mult
        trail_dist = atr_val * trail_atr_mult
        risk_pct = sl_dist / entry_price
        if risk_pct <= 0.0:
            continue
        cost_r = total_cost_pct / risk_pct
        if cost_r > 1.0:
            continue

        entry_idx = i + 1

        # LONG
        long_stop = entry_price - sl_dist
        long_tp = entry_price + tp_dist
        peak_price = entry_price
        max_rc_long = 0.0
        long_pnl_pct = 0.0
        for k in range(1, max_hold + 1):
            j = entry_idx + k - 1
            c_open, c_high, c_low, c_close = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
            if k > 1:
                if c_open <= long_stop:
                    long_pnl_pct = (c_open - entry_price) / entry_price
                    max_rc_long = 1.0
                    break
                if c_open >= long_tp:
                    long_pnl_pct = (c_open - entry_price) / entry_price
                    break
            hit_sl = c_low <= long_stop
            hit_tp = c_high >= long_tp
            if hit_sl:
                long_pnl_pct = (long_stop - entry_price) / entry_price
                max_rc_long = 1.0
                break
            if hit_tp:
                long_pnl_pct = (long_tp - entry_price) / entry_price
                break
            if enable_trailing and c_high > peak_price:
                peak_price = c_high
                ns = peak_price - trail_dist
                if ns > long_stop:
                    long_stop = ns
            rc = (entry_price - c_low) / sl_dist
            if rc > max_rc_long:
                max_rc_long = min(1.0, max(0.0, rc))
            if k == max_hold:
                long_pnl_pct = (c_close - entry_price) / entry_price

        # SHORT
        short_stop = entry_price + sl_dist
        short_tp = entry_price - tp_dist
        trough_price = entry_price
        max_rc_short = 0.0
        short_pnl_pct = 0.0
        for k in range(1, max_hold + 1):
            j = entry_idx + k - 1
            c_open, c_high, c_low, c_close = open_arr[j], high_arr[j], low_arr[j], close_arr[j]
            if k > 1:
                if c_open >= short_stop:
                    short_pnl_pct = (entry_price - c_open) / entry_price
                    max_rc_short = 1.0
                    break
                if c_open <= short_tp:
                    short_pnl_pct = (entry_price - c_open) / entry_price
                    break
            hit_sl = c_high >= short_stop
            hit_tp = c_low <= short_tp
            if hit_sl:
                short_pnl_pct = (entry_price - short_stop) / entry_price
                max_rc_short = 1.0
                break
            if hit_tp:
                short_pnl_pct = (entry_price - short_tp) / entry_price
                break
            if enable_trailing and c_low < trough_price:
                trough_price = c_low
                ns = trough_price + trail_dist
                if ns < short_stop:
                    short_stop = ns
            rc = (c_high - entry_price) / sl_dist
            if rc > max_rc_short:
                max_rc_short = min(1.0, max(0.0, rc))
            if k == max_hold:
                short_pnl_pct = (entry_price - c_close) / entry_price

        long_r = long_pnl_pct / risk_pct
        short_r = short_pnl_pct / risk_pct
        if long_r > 0.0:
            long_r *= (1.0 - mae_penalty * max_rc_long)
        if short_r > 0.0:
            short_r *= (1.0 - mae_penalty * max_rc_short)
        long_net = long_r - cost_r
        short_net = short_r - cost_r
        if long_net > 0.0 and long_net > short_net:
            targets[i] = np.tanh(long_net / saturation_factor)
        elif short_net > 0.0 and short_net > long_net:
            targets[i] = -np.tanh(short_net / saturation_factor)

    return targets


def generate_targets(
    open_arr,
    high_arr,
    low_arr,
    close_arr,
    atr_arr,
    max_hold: int | None = None,
    fee_per_side: float | None = None,
    slippage: float | None = None,
    sl_atr_mult: float | None = None,
    tp_atr_mult: float | None = None,
    enable_trailing: bool | None = None,
    trail_atr_mult: float | None = None,
    saturation_factor: float = 2.5,
    mae_penalty: float = 0.20,
    verbose: bool = True,
):
    targets = _generate_targets_jit(
        open_arr=open_arr,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        atr_arr=atr_arr,
        max_hold=config.ORACLE_MAX_HOLD if max_hold is None else max_hold,
        fee_per_side=config.FEE_PER_SIDE if fee_per_side is None else fee_per_side,
        slippage=config.SLIPPAGE if slippage is None else slippage,
        sl_atr_mult=config.ORACLE_SL_ATR_MULT if sl_atr_mult is None else sl_atr_mult,
        tp_atr_mult=config.ORACLE_TP_ATR_MULT if tp_atr_mult is None else tp_atr_mult,
        enable_trailing=config.ORACLE_ENABLE_TRAILING if enable_trailing is None else enable_trailing,
        trail_atr_mult=config.ORACLE_TRAIL_ATR_MULT if trail_atr_mult is None else trail_atr_mult,
        saturation_factor=saturation_factor,
        mae_penalty=mae_penalty,
    )
    if verbose:
        print(
            f"Oracle target dist — Long: {(targets > 0).mean():.3f} | "
            f"Short: {(targets < 0).mean():.3f} | Zero: {(targets == 0).mean():.3f}"
        )
    return targets
