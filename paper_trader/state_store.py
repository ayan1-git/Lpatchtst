"""Durable SQLite multi-asset paper trading ledger + CSV archive + daily backups.

Guarantees:
  - SQLite WAL mode with `synchronous=FULL` so every trade, fill, run, and PnL
    snapshot survives app shutdowns, crashes, and restarts indefinitely.
  - Zero retention cap on closed trades, fills, runs, and equity history.
  - Account resets start a new `account_session` instead of deleting history.
  - Automatic one-time migration from legacy `paper_trader/runtime/state.json`.
  - Automatic append/sync of Excel-friendly `paper_trader/runtime/trades_archive.csv`
    and daily SQLite online backup in `paper_trader/runtime/backups/`.
  - Independent open position per asset (`MIDCPNIFTY`, `NIFTY`, `BANKNIFTY`, `FINNIFTY`).
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone

from .config import (
    ASSET_PRESETS,
    BACKUPS_DIR,
    CHART_CACHE_PATH,
    CHARTS_DIR,
    LEDGER_DB_PATH,
    RUNTIME_DIR,
    STATE_PATH,
    TRADES_ARCHIVE_CSV_PATH,
    canonical_asset_key,
    get_asset_preset,
    get_default_settings,
    sanitize_settings,
    side_cost_fracs,
)

_IST = timezone(timedelta(hours=5, minutes=30))

_TRADE_CSV_COLS = [
    "id", "account_session", "asset_key", "symbol", "asset_name",
    "side", "lots", "qty", "lot_size",
    "entry_date", "entry_time", "entry_bar_time", "entry_price", "entry_cost_inr",
    "exit_date", "exit_time", "exit_bar_time", "exit_price", "exit_cost_inr",
    "gross_pnl", "fees_inr", "net_pnl", "return_pct", "return_bps",
    "lpatch_signal", "kronos_signal", "gemini_decision", "combined_score",
    "entry_reason", "exit_reason", "run_id", "exit_run_id",
]


def now_ist_str() -> str:
    return datetime.now(_IST).strftime("%Y-%m-%d %H:%M:%S IST")


def _extract_date_str(ts: str | None) -> str:
    if not ts:
        return datetime.now(_IST).strftime("%Y-%m-%d")
    s = str(ts).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return datetime.now(_IST).strftime("%Y-%m-%d")


def _atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, path)


def _summarize_trades(trades: list[dict]) -> dict:
    n = len(trades)
    gross = sum(float(t.get("gross_pnl") or 0.0) for t in trades)
    fees = sum(float(t.get("fees_inr") or 0.0) for t in trades)
    net = sum(float(t.get("net_pnl") or 0.0) for t in trades)
    wins = [float(t.get("net_pnl") or 0.0) for t in trades if float(t.get("net_pnl") or 0.0) > 0]
    losses = [float(t.get("net_pnl") or 0.0) for t in trades if float(t.get("net_pnl") or 0.0) < 0]
    gw = sum(wins)
    gl = abs(sum(losses))
    pf = (gw / gl) if gl > 1e-9 else (999.0 if gw > 0 else None)
    return {
        "count": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / n * 100.0) if n else 0.0, 2),
        "gross_pnl": round(gross, 2),
        "fees_inr": round(fees, 2),
        "net_pnl": round(net, 2),
        "avg_pnl": round((net / n) if n else 0.0, 2),
        "profit_factor": round(pf, 2) if pf is not None else None,
        "best_trade": round(max((float(t.get("net_pnl") or 0.0) for t in trades), default=0.0), 2),
        "worst_trade": round(min((float(t.get("net_pnl") or 0.0) for t in trades), default=0.0), 2),
    }


def _group_summary(trades: list[dict], key_fn) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for t in trades:
        k = str(key_fn(t))
        buckets.setdefault(k, []).append(t)
    rows = []
    for k in sorted(buckets.keys(), reverse=True):
        rows.append({"key": k, **_summarize_trades(buckets[k])})
    return rows


class PaperStateStore:
    def __init__(
        self,
        state_path: str = STATE_PATH,
        chart_path: str = CHART_CACHE_PATH,
        db_path: str = LEDGER_DB_PATH,
        archive_csv_path: str = TRADES_ARCHIVE_CSV_PATH,
        backups_dir: str = BACKUPS_DIR,
        charts_dir: str = CHARTS_DIR,
    ):
        self.state_path = state_path
        self.chart_path = chart_path
        self.db_path = db_path
        self.archive_csv_path = archive_csv_path
        self.backups_dir = backups_dir
        self.charts_dir = charts_dir
        self._lock = threading.RLock()
        self._last_backup_date: str | None = None

        os.makedirs(os.path.dirname(self.db_path) or RUNTIME_DIR, exist_ok=True)
        os.makedirs(self.backups_dir, exist_ok=True)
        os.makedirs(self.charts_dir, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = FULL")
        self._conn.execute("PRAGMA foreign_keys = ON")

        with self._lock:
            self._init_schema_unlocked()
            self._ensure_initialized_or_migrate_unlocked()
            self._sync_archive_csv_unlocked()
            self._maybe_daily_backup_unlocked()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    def _init_schema_unlocked(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS asset_prices (
                asset_key TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                last_price REAL NOT NULL,
                bar_time TEXT,
                updated_at TEXT,
                source TEXT
            );

            CREATE TABLE IF NOT EXISTS positions (
                asset_key TEXT PRIMARY KEY,
                id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                asset_name TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                lots INTEGER,
                lot_size INTEGER,
                entry_time TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                entry_bar_time TEXT NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL NOT NULL,
                last_mtm_bar_time TEXT,
                entry_cost_inr REAL NOT NULL,
                entry_reason TEXT,
                run_id TEXT,
                lpatch_signal TEXT,
                kronos_signal TEXT,
                gemini_decision TEXT,
                combined_score REAL,
                account_session INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trades (
                id TEXT PRIMARY KEY,
                account_session INTEGER NOT NULL,
                asset_key TEXT NOT NULL,
                symbol TEXT NOT NULL,
                asset_name TEXT NOT NULL,
                side TEXT NOT NULL,
                lots INTEGER,
                qty REAL NOT NULL,
                lot_size INTEGER,
                entry_time TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                entry_bar_time TEXT NOT NULL,
                entry_price REAL NOT NULL,
                entry_cost_inr REAL NOT NULL,
                exit_time TEXT NOT NULL,
                exit_date TEXT NOT NULL,
                exit_bar_time TEXT NOT NULL,
                exit_price REAL NOT NULL,
                exit_cost_inr REAL NOT NULL,
                gross_pnl REAL NOT NULL,
                fees_inr REAL NOT NULL,
                net_pnl REAL NOT NULL,
                return_pct REAL NOT NULL,
                return_bps REAL NOT NULL,
                lpatch_signal TEXT,
                kronos_signal TEXT,
                gemini_decision TEXT,
                combined_score REAL,
                entry_reason TEXT,
                exit_reason TEXT,
                run_id TEXT,
                exit_run_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_trades_asset_exit ON trades(asset_key, exit_date DESC, exit_time DESC);
            CREATE INDEX IF NOT EXISTS idx_trades_session_exit ON trades(account_session, exit_date DESC, exit_time DESC);
            CREATE INDEX IF NOT EXISTS idx_trades_exit_date ON trades(exit_date DESC);

            CREATE TABLE IF NOT EXISTS fills (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                account_session INTEGER NOT NULL,
                time TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                asset_key TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                side TEXT NOT NULL,
                lots INTEGER,
                qty REAL NOT NULL,
                price REAL NOT NULL,
                fee_inr REAL NOT NULL,
                realized_delta REAL NOT NULL,
                cash_after REAL NOT NULL,
                run_id TEXT,
                reason TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_fills_asset_time ON fills(asset_key, seq DESC);

            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                account_session INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                run_date TEXT NOT NULL,
                asset_key TEXT NOT NULL,
                symbol TEXT NOT NULL,
                data_source TEXT,
                bar_time TEXT,
                price REAL,
                lpatch_signal TEXT,
                kronos_signal TEXT,
                gemini_decision TEXT,
                combined_decision TEXT,
                combined_score REAL,
                action_taken TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_runs_asset_ts ON runs(asset_key, run_date DESC, timestamp DESC);

            CREATE TABLE IF NOT EXISTS equity_snapshots (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                account_session INTEGER NOT NULL,
                time TEXT NOT NULL,
                snap_date TEXT NOT NULL,
                asset_key TEXT,
                equity REAL NOT NULL,
                cash REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                price REAL,
                event TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_eq_session_seq ON equity_snapshots(account_session, seq DESC);
            """
        )
        self._conn.commit()

    def _get_meta(self, key: str, default=None):
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def _set_meta(self, key: str, value) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value, default=str)),
        )

    def _ensure_initialized_or_migrate_unlocked(self) -> None:
        if self._get_meta("initialized") is not None:
            # Ensure settings stay sanitized and asset_key populated
            s = sanitize_settings(self._get_meta("settings"))
            s["asset_key"] = canonical_asset_key(s.get("asset_key") or s.get("symbol"))
            self._set_meta("settings", s)
            self._conn.commit()
            return

        # Migrate legacy state.json cleanly if present
        if os.path.isfile(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    legacy = json.load(f)
                # Preserve a pre-migration JSON snapshot backup
                bk_name = f"state_pre_sqlite_{datetime.now(_IST).strftime('%Y%m%d_%H%M%S')}.json"
                shutil.copy2(self.state_path, os.path.join(self.backups_dir, bk_name))

                s = sanitize_settings(legacy.get("settings"))
                s["asset_key"] = canonical_asset_key(s.get("asset_key") or s.get("symbol"))
                acc = legacy.get("account") or {}
                cap = float(acc.get("starting_capital", s["starting_capital"]))
                cash = float(acc.get("cash", cap))
                realized = float(acc.get("realized_pnl", 0.0))
                fees = float(acc.get("total_fees_inr", 0.0))
                peak = float(acc.get("peak_equity", max(cap, cash)))
                mdd = float(acc.get("max_drawdown_pct", 0.0))
                ts = str(legacy.get("updated_at") or now_ist_str())

                self._set_meta("settings", s)
                self._set_meta("account_session", 1)
                self._set_meta("starting_capital", cap)
                self._set_meta("cash", cash)
                self._set_meta("realized_pnl", realized)
                self._set_meta("total_fees_inr", fees)
                self._set_meta("peak_equity", peak)
                self._set_meta("max_drawdown_pct", mdd)
                self._set_meta("created_at", str(legacy.get("created_at") or ts))
                self._set_meta("updated_at", ts)
                self._set_meta("migrated_from_state_json", ts)

                # Last price
                if acc.get("last_price") is not None:
                    ak = canonical_asset_key(s["symbol"])
                    self._conn.execute(
                        """INSERT OR REPLACE INTO asset_prices
                           (asset_key, symbol, last_price, bar_time, updated_at, source)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            ak, s["symbol"], float(acc["last_price"]),
                            acc.get("last_price_bar_time"), acc.get("last_price_updated_at") or ts,
                            acc.get("last_price_source") or "migrated",
                        ),
                    )

                # Open position (if any)
                pos = legacy.get("position")
                if isinstance(pos, dict):
                    pak = canonical_asset_key(pos.get("symbol") or s["symbol"])
                    preset = get_asset_preset(pak)
                    self._conn.execute(
                        """INSERT OR REPLACE INTO positions
                           (asset_key, id, symbol, asset_name, side, qty, lots, lot_size,
                            entry_time, entry_date, entry_bar_time, entry_price, current_price,
                            last_mtm_bar_time, entry_cost_inr, entry_reason, run_id,
                            lpatch_signal, kronos_signal, gemini_decision, combined_score, account_session)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            pak, str(pos.get("id") or uuid.uuid4().hex[:10]),
                            str(pos.get("symbol") or s["symbol"]),
                            preset["short_name"] if preset else pak,
                            str(pos["side"]), float(pos["qty"]), pos.get("lots"),
                            int(s.get("lot_size") or 1),
                            str(pos.get("entry_time") or ts),
                            _extract_date_str(pos.get("entry_bar_time") or pos.get("entry_time")),
                            str(pos.get("entry_bar_time") or ts),
                            float(pos["entry_price"]), float(pos.get("current_price") or pos["entry_price"]),
                            pos.get("last_mtm_bar_time"), float(pos.get("entry_cost_inr") or 0.0),
                            str(pos.get("entry_reason") or ""), pos.get("run_id"),
                            None, None, None, None, 1,
                        ),
                    )

                # Closed trades (oldest first)
                for t in reversed(legacy.get("trades") or []):
                    tak = canonical_asset_key(t.get("symbol") or s["symbol"])
                    preset = get_asset_preset(tak)
                    tot_fees = float(t.get("fees_inr") or 0.0)
                    self._conn.execute(
                        """INSERT OR IGNORE INTO trades
                           (id, account_session, asset_key, symbol, asset_name, side, lots, qty, lot_size,
                            entry_time, entry_date, entry_bar_time, entry_price, entry_cost_inr,
                            exit_time, exit_date, exit_bar_time, exit_price, exit_cost_inr,
                            gross_pnl, fees_inr, net_pnl, return_pct, return_bps,
                            lpatch_signal, kronos_signal, gemini_decision, combined_score,
                            entry_reason, exit_reason, run_id, exit_run_id)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            str(t.get("id") or uuid.uuid4().hex[:10]), 1, tak,
                            str(t.get("symbol") or s["symbol"]),
                            preset["short_name"] if preset else tak,
                            str(t["side"]), t.get("lots"), float(t["qty"]),
                            int(preset["lot_size"]) if preset else None,
                            str(t.get("entry_time") or ts),
                            _extract_date_str(t.get("entry_bar_time") or t.get("entry_time")),
                            str(t.get("entry_bar_time") or ts),
                            float(t["entry_price"]), round(tot_fees * 0.5, 2),
                            str(t.get("exit_time") or ts),
                            _extract_date_str(t.get("exit_bar_time") or t.get("exit_time")),
                            str(t.get("exit_bar_time") or ts),
                            float(t["exit_price"]), round(tot_fees * 0.5, 2),
                            float(t.get("gross_pnl") or 0.0), tot_fees,
                            float(t.get("net_pnl") or 0.0),
                            float(t.get("return_pct") or 0.0), float(t.get("return_bps") or 0.0),
                            None, None, None, None,
                            str(t.get("entry_reason") or ""), str(t.get("exit_reason") or ""),
                            t.get("run_id"), t.get("exit_run_id"),
                        ),
                    )

                # Pipeline runs (oldest first)
                for r in reversed(legacy.get("runs") or []):
                    rak = canonical_asset_key(r.get("symbol") or s["symbol"])
                    lp = r.get("lpatchtst") or {}
                    kr = r.get("kronos") or {}
                    gm = r.get("gemini") or {}
                    cm = r.get("combined") or {}
                    ex = r.get("execution") or {}
                    rts = str(r.get("timestamp") or ts)
                    self._conn.execute(
                        """INSERT OR IGNORE INTO runs
                           (id, account_session, timestamp, run_date, asset_key, symbol, data_source,
                            bar_time, price, lpatch_signal, kronos_signal, gemini_decision,
                            combined_decision, combined_score, action_taken, payload_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            str(r.get("id") or uuid.uuid4().hex[:10]), 1, rts,
                            _extract_date_str(r.get("bar_time") or rts), rak,
                            str(r.get("symbol") or s["symbol"]), str(r.get("data_source") or ""),
                            str(r.get("bar_time") or ""), r.get("price"),
                            lp.get("signal"), kr.get("signal"), gm.get("decision"),
                            cm.get("decision"), cm.get("score"), ex.get("action_taken"),
                            json.dumps(r, default=str),
                        ),
                    )

                # Equity curve points
                for eq in legacy.get("equity_curve") or []:
                    ets = str(eq.get("time") or ts)
                    self._conn.execute(
                        """INSERT INTO equity_snapshots
                           (account_session, time, snap_date, asset_key, equity, cash,
                            unrealized_pnl, realized_pnl, price, event)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            1, ets, _extract_date_str(ets), canonical_asset_key(s["symbol"]),
                            float(eq.get("equity", cap)), cash, 0.0, realized,
                            eq.get("price"), str(eq.get("event") or "migrated"),
                        ),
                    )

                self._set_meta("initialized", True)
                self._conn.commit()
                return
            except Exception:
                self._conn.rollback()

        # Brand new fresh ledger
        s = get_default_settings()
        cap = float(s["starting_capital"])
        ts = now_ist_str()
        self._set_meta("settings", s)
        self._set_meta("account_session", 1)
        self._set_meta("starting_capital", cap)
        self._set_meta("cash", cap)
        self._set_meta("realized_pnl", 0.0)
        self._set_meta("total_fees_inr", 0.0)
        self._set_meta("peak_equity", cap)
        self._set_meta("max_drawdown_pct", 0.0)
        self._set_meta("created_at", ts)
        self._set_meta("updated_at", ts)
        self._set_meta("initialized", True)
        self._conn.execute(
            """INSERT INTO equity_snapshots
               (account_session, time, snap_date, asset_key, equity, cash, unrealized_pnl, realized_pnl, price, event)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (1, ts, _extract_date_str(ts), s["asset_key"], cap, cap, 0.0, 0.0, None, "init"),
        )
        self._conn.commit()

    def _touch_unlocked(self) -> str:
        ts = now_ist_str()
        self._set_meta("updated_at", ts)
        return ts

    def _maybe_daily_backup_unlocked(self) -> None:
        today = datetime.now(_IST).strftime("%Y-%m-%d")
        if self._last_backup_date == today:
            return
        bk_path = os.path.join(self.backups_dir, f"ledger_{today}.db")
        try:
            self._conn.commit()
            dst = sqlite3.connect(bk_path)
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
            self._last_backup_date = today
        except Exception:
            pass

    def _sync_archive_csv_unlocked(self) -> None:
        """Write complete all-time Excel-ready CSV mirror atomically."""
        try:
            rows = self._conn.execute(
                "SELECT * FROM trades ORDER BY exit_date DESC, exit_time DESC"
            ).fetchall()
            tmp = f"{self.archive_csv_path}.tmp.{os.getpid()}"
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=_TRADE_CSV_COLS, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow(dict(r))
            os.replace(tmp, self.archive_csv_path)
        except Exception:
            pass

    def _get_asset_prices_unlocked(self) -> dict[str, dict]:
        rows = self._conn.execute("SELECT * FROM asset_prices").fetchall()
        return {r["asset_key"]: dict(r) for r in rows}

    def _get_all_positions_unlocked(self, prices: dict[str, dict] | None = None) -> list[dict]:
        prices = prices if prices is not None else self._get_asset_prices_unlocked()
        rows = self._conn.execute("SELECT * FROM positions ORDER BY asset_key").fetchall()
        out = []
        for r in rows:
            pos = dict(r)
            ak = pos["asset_key"]
            px_info = prices.get(ak)
            mark = float(px_info["last_price"]) if px_info else float(pos["current_price"])
            qty = float(pos["qty"])
            entry = float(pos["entry_price"])
            unreal = qty * (mark - entry)
            denom = abs(qty) * entry
            pos["current_price"] = round(mark, 2)
            pos["unrealized_pnl"] = round(unreal, 2)
            pos["unrealized_pct"] = round((unreal / denom * 100.0) if denom > 0 else 0.0, 4)
            pos["notional"] = round(abs(qty) * mark, 2)
            out.append(pos)
        return out

    def _compute_metrics_unlocked(self) -> tuple[dict, list[dict], dict[str, dict]]:
        settings = sanitize_settings(self._get_meta("settings"))
        buy_f, sell_f, rt_bps = side_cost_fracs(settings)
        prices = self._get_asset_prices_unlocked()
        positions = self._get_all_positions_unlocked(prices)
        lev = max(float(settings["max_leverage"]), 0.1)

        unrealized_total = 0.0
        notional_total = 0.0
        est_exit_total = 0.0
        margin_total = 0.0
        for pos in positions:
            qty = float(pos["qty"])
            notional = float(pos["notional"])
            unrealized_total += float(pos["unrealized_pnl"])
            notional_total += notional
            est_exit_total += notional * (sell_f if qty > 0 else buy_f)
            margin_total += notional / lev

        session = int(self._get_meta("account_session", 1))
        cap = float(self._get_meta("starting_capital", settings["starting_capital"]))
        cash = float(self._get_meta("cash", cap))
        realized = float(self._get_meta("realized_pnl", 0.0))
        total_fees = float(self._get_meta("total_fees_inr", 0.0))
        equity = cash + unrealized_total
        ret_pct = ((equity - cap) / cap * 100.0) if cap > 0 else 0.0
        peak = max(float(self._get_meta("peak_equity", equity)), equity, cap)
        dd_pct = ((equity - peak) / peak * 100.0) if peak > 0 else 0.0
        mdd = min(float(self._get_meta("max_drawdown_pct", 0.0)), dd_pct)
        self._set_meta("peak_equity", peak)
        self._set_meta("max_drawdown_pct", mdd)

        session_trades = [
            dict(r) for r in self._conn.execute(
                "SELECT * FROM trades WHERE account_session = ?", (session,)
            ).fetchall()
        ]
        all_count = int(self._conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0])
        all_net = float(self._conn.execute("SELECT COALESCE(SUM(net_pnl), 0) FROM trades").fetchone()[0])
        ts_stats = _summarize_trades(session_trades)

        buying_power = max(0.0, equity * float(settings["max_leverage"]) - notional_total)

        metrics = {
            "account_session": session,
            "starting_capital": round(cap, 2),
            "cash": round(cash, 2),
            "equity": round(equity, 2),
            "unrealized_pnl": round(unrealized_total, 2),
            "est_exit_cost_inr": round(est_exit_total, 2),
            "realized_pnl": round(realized, 2),
            "total_fees_inr": round(total_fees, 2),
            "total_return_pct": round(ret_pct, 4),
            "drawdown_pct": round(dd_pct, 4),
            "max_drawdown_pct": round(mdd, 4),
            "peak_equity": round(peak, 2),
            "notional_exposure": round(notional_total, 2),
            "margin_used": round(margin_total, 2),
            "buying_power": round(buying_power, 2),
            "cost_rt_bps": round(rt_bps, 2),
            "open_position_count": len(positions),
            "n_closed_trades": ts_stats["count"],
            "win_rate_pct": ts_stats["win_rate_pct"],
            "profit_factor": ts_stats["profit_factor"],
            "avg_trade_pnl": ts_stats["avg_pnl"],
            "all_time_trade_count": all_count,
            "all_time_net_pnl": round(all_net, 2),
        }
        return metrics, positions, prices

    def _push_equity_unlocked(self, asset_key: str, price: float | None, event: str) -> None:
        m, _, _ = self._compute_metrics_unlocked()
        ts = self._touch_unlocked()
        self._conn.execute(
            """INSERT INTO equity_snapshots
               (account_session, time, snap_date, asset_key, equity, cash,
                unrealized_pnl, realized_pnl, price, event)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                m["account_session"], ts, _extract_date_str(ts), asset_key,
                m["equity"], m["cash"], m["unrealized_pnl"], m["realized_pnl"],
                round(float(price), 2) if price is not None else None, event,
            ),
        )

    def _chart_path_for(self, asset_key: str) -> str:
        return os.path.join(self.charts_dir, f"{asset_key}.json")

    def save_chart_cache(self, chart_payload: dict, asset_key: str | None = None) -> None:
        ak = canonical_asset_key(asset_key or chart_payload.get("asset_key") or chart_payload.get("symbol"))
        chart_payload["asset_key"] = ak
        with self._lock:
            _atomic_write_json(self._chart_path_for(ak), chart_payload)
            _atomic_write_json(self.chart_path, chart_payload)

    def _load_chart_unlocked(self, asset_key: str) -> dict | None:
        for p in (self._chart_path_for(asset_key), self.chart_path):
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        d = json.load(f)
                    if p == self.chart_path:
                        dk = canonical_asset_key(d.get("asset_key") or d.get("symbol"))
                        if dk != asset_key:
                            return None
                    return d
                except (OSError, json.JSONDecodeError):
                    return None
        return None

    def get_settings(self) -> dict:
        with self._lock:
            s = sanitize_settings(self._get_meta("settings"))
            s["asset_key"] = canonical_asset_key(s.get("asset_key") or s.get("symbol"))
            return s

    def update_settings(self, patch: dict) -> dict:
        with self._lock:
            cur = sanitize_settings(self._get_meta("settings"))
            nxt = sanitize_settings(patch, base=cur)
            if "asset_key" in patch and patch["asset_key"]:
                nxt["asset_key"] = canonical_asset_key(patch["asset_key"])
            else:
                nxt["asset_key"] = canonical_asset_key(nxt.get("symbol"))
            self._set_meta("settings", nxt)
            self._touch_unlocked()
            self._conn.commit()
            return nxt

    def select_asset(self, asset_key_or_symbol: str) -> dict:
        """Switch active trading asset cleanly without disturbing other open positions."""
        ak = canonical_asset_key(asset_key_or_symbol)
        preset = get_asset_preset(ak)
        with self._lock:
            cur = sanitize_settings(self._get_meta("settings"))
            if preset:
                cur.update({
                    "asset_key": preset["key"],
                    "symbol": preset["symbol"],
                    "display_name": preset["display_name"],
                    "lot_size": preset["lot_size"],
                    "csv_path": preset["csv_path"],
                })
            else:
                cur["asset_key"] = ak
                cur["symbol"] = asset_key_or_symbol
            self._set_meta("settings", cur)
            self._touch_unlocked()
            self._conn.commit()
            return self.get_snapshot(include_chart=True)

    def get_snapshot(self, include_chart: bool = True) -> dict:
        with self._lock:
            settings = sanitize_settings(self._get_meta("settings"))
            ak = canonical_asset_key(settings.get("asset_key") or settings.get("symbol"))
            settings["asset_key"] = ak
            metrics, positions, prices = self._compute_metrics_unlocked()
            self._conn.commit()

            active_pos = next((p for p in positions if p["asset_key"] == ak), None)
            active_px = prices.get(ak) or {}
            session = metrics["account_session"]

            account = {
                "account_session": session,
                "starting_capital": metrics["starting_capital"],
                "cash": metrics["cash"],
                "realized_pnl": metrics["realized_pnl"],
                "total_fees_inr": metrics["total_fees_inr"],
                "peak_equity": metrics["peak_equity"],
                "max_drawdown_pct": metrics["max_drawdown_pct"],
                "last_price": active_px.get("last_price"),
                "last_price_bar_time": active_px.get("bar_time"),
                "last_price_updated_at": active_px.get("updated_at"),
                "last_price_source": active_px.get("source"),
            }

            trades = [
                dict(r) for r in self._conn.execute(
                    "SELECT * FROM trades ORDER BY exit_date DESC, exit_time DESC LIMIT 200"
                ).fetchall()
            ]
            fills = [
                dict(r) for r in self._conn.execute(
                    "SELECT * FROM fills ORDER BY seq DESC LIMIT 150"
                ).fetchall()
            ]
            runs = [
                json.loads(r["payload_json"])
                for r in self._conn.execute(
                    "SELECT payload_json FROM runs ORDER BY run_date DESC, timestamp DESC LIMIT 80"
                ).fetchall()
            ]
            eq_rows = self._conn.execute(
                """SELECT time, equity, price, event, asset_key FROM equity_snapshots
                   WHERE account_session = ? ORDER BY seq DESC LIMIT 500""",
                (session,),
            ).fetchall()
            eq_curve = [dict(r) for r in reversed(eq_rows)]

            all_trades = [
                dict(r) for r in self._conn.execute("SELECT asset_key, asset_name, exit_date, gross_pnl, fees_inr, net_pnl FROM trades").fetchall()
            ]
            by_month = _group_summary(all_trades, lambda t: str(t["exit_date"])[:7])
            by_asset = _group_summary(all_trades, lambda t: t["asset_key"])

            chart = self._load_chart_unlocked(ak) if include_chart else None
            return {
                "updated_at": self._get_meta("updated_at", now_ist_str()),
                "storage": {
                    "db_path": self.db_path,
                    "archive_csv_path": self.archive_csv_path,
                    "backups_dir": self.backups_dir,
                },
                "assets": list(ASSET_PRESETS.values()),
                "asset_prices": prices,
                "settings": settings,
                "account": account,
                "metrics": metrics,
                "position": active_pos,
                "positions": positions,
                "trades": trades,
                "fills": fills,
                "runs": runs,
                "summary_by_month": by_month,
                "summary_by_asset": by_asset,
                "equity_curve": eq_curve,
                "chart": chart,
            }

    def query_trades(
        self,
        asset_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        session_mode: str = "all",
        limit: int = 1000,
    ) -> dict:
        with self._lock:
            clauses, params = [], []
            if asset_key and asset_key.upper() != "ALL":
                clauses.append("asset_key = ?")
                params.append(canonical_asset_key(asset_key))
            if date_from:
                clauses.append("exit_date >= ?")
                params.append(str(date_from)[:10])
            if date_to:
                clauses.append("exit_date <= ?")
                params.append(str(date_to)[:10])
            if session_mode == "current":
                clauses.append("account_session = ?")
                params.append(int(self._get_meta("account_session", 1)))

            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = self._conn.execute(
                f"SELECT * FROM trades {where} ORDER BY exit_date DESC, exit_time DESC LIMIT ?",
                (*params, max(1, min(int(limit), 10000))),
            ).fetchall()
            trades = [dict(r) for r in rows]
            return {
                "trades": trades,
                "summary": _summarize_trades(trades),
                "by_month": _group_summary(trades, lambda t: str(t["exit_date"])[:7]),
                "by_asset": _group_summary(trades, lambda t: t["asset_key"]),
            }

    def reset_account(self, starting_capital: float | None = None) -> dict:
        """Start a fresh virtual-money session while preserving ALL historical trades/runs forever."""
        with self._lock:
            s = sanitize_settings(self._get_meta("settings"))
            if starting_capital is not None:
                s = sanitize_settings({"starting_capital": starting_capital}, base=s)
            cap = float(s["starting_capital"])
            new_sess = int(self._get_meta("account_session", 1)) + 1
            ts = now_ist_str()

            # Clear open positions for the fresh session (archive trades stay untouched!)
            self._conn.execute("DELETE FROM positions")
            self._set_meta("settings", s)
            self._set_meta("account_session", new_sess)
            self._set_meta("starting_capital", cap)
            self._set_meta("cash", cap)
            self._set_meta("realized_pnl", 0.0)
            self._set_meta("total_fees_inr", 0.0)
            self._set_meta("peak_equity", cap)
            self._set_meta("max_drawdown_pct", 0.0)
            self._set_meta("updated_at", ts)
            self._conn.execute(
                """INSERT INTO equity_snapshots
                   (account_session, time, snap_date, asset_key, equity, cash,
                    unrealized_pnl, realized_pnl, price, event)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (new_sess, ts, _extract_date_str(ts), canonical_asset_key(s["asset_key"]), cap, cap, 0.0, 0.0, None, "reset"),
            )
            self._conn.commit()
            self._maybe_daily_backup_unlocked()
            return self.get_snapshot(include_chart=True)

    def mark_to_market(
        self,
        price: float,
        bar_time: str,
        source: str = "tv",
        record_point: bool = True,
        symbol: str | None = None,
    ) -> dict:
        with self._lock:
            s = sanitize_settings(self._get_meta("settings"))
            sym = symbol or s["symbol"]
            ak = canonical_asset_key(sym)
            px = float(price)
            ts = now_ist_str()
            self._conn.execute(
                """INSERT INTO asset_prices (asset_key, symbol, last_price, bar_time, updated_at, source)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(asset_key) DO UPDATE SET
                     symbol=excluded.symbol, last_price=excluded.last_price,
                     bar_time=excluded.bar_time, updated_at=excluded.updated_at, source=excluded.source""",
                (ak, sym, px, str(bar_time), ts, source),
            )
            self._conn.execute(
                "UPDATE positions SET current_price = ?, last_mtm_bar_time = ? WHERE asset_key = ?",
                (px, str(bar_time), ak),
            )
            if record_point:
                self._push_equity_unlocked(ak, px, f"mtm:{ak}:{source}")
            else:
                self._compute_metrics_unlocked()
                self._touch_unlocked()
            self._conn.commit()
            return self.get_snapshot(include_chart=False)

    def _compute_order_qty_unlocked(self, side_dir: int, price: float, settings: dict) -> tuple[float, int | None, str | None]:
        metrics, _, _ = self._compute_metrics_unlocked()
        avail_notional = max(0.0, metrics["buying_power"] * float(settings["position_fraction"]))
        if avail_notional <= 0 or price <= 0:
            return 0.0, 0, "Insufficient equity/buying power."

        if settings["sizing_mode"] == "lots":
            lot_size = int(settings["lot_size"])
            contract_val = price * lot_size
            lots = int(avail_notional // contract_val)
            if lots < 1:
                return (
                    0.0,
                    0,
                    f"1 lot notional (₹{contract_val:,.0f}) exceeds available buying power "
                    f"(₹{avail_notional:,.0f}). Increase capital/leverage, close another position, or switch to fractional sizing.",
                )
            return float(side_dir * lots * lot_size), lots, None

        units = avail_notional / price
        return float(side_dir * round(units, 4)), None, None

    def _record_fill_unlocked(
        self,
        session: int,
        asset_key: str,
        symbol: str,
        action: str,
        side: str,
        lots: int | None,
        qty: float,
        price: float,
        fee_inr: float,
        realized_delta: float,
        cash_after: float,
        run_id: str | None,
        reason: str,
    ) -> None:
        ts = now_ist_str()
        self._conn.execute(
            """INSERT INTO fills
               (account_session, time, trade_date, asset_key, symbol, action, side,
                lots, qty, price, fee_inr, realized_delta, cash_after, run_id, reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session, ts, _extract_date_str(ts), asset_key, symbol, action, side,
                lots, abs(float(qty)), round(float(price), 2), round(float(fee_inr), 2),
                round(float(realized_delta), 2), round(float(cash_after), 2),
                run_id, reason,
            ),
        )

    def _close_position_unlocked(
        self,
        asset_key: str,
        price: float,
        bar_time: str,
        reason: str,
        settings: dict,
        run_id: str | None = None,
        fill_action: str = "CLOSE",
    ) -> dict | None:
        row = self._conn.execute("SELECT * FROM positions WHERE asset_key = ?", (asset_key,)).fetchone()
        if row is None:
            return None
        pos = dict(row)
        buy_f, sell_f, _ = side_cost_fracs(settings)
        qty = float(pos["qty"])
        entry_px = float(pos["entry_price"])
        exit_px = float(price)
        notional_exit = abs(qty) * exit_px
        exit_cost_inr = notional_exit * (sell_f if qty > 0 else buy_f)
        entry_cost_inr = float(pos["entry_cost_inr"])
        gross_pnl = qty * (exit_px - entry_px)
        net_pnl = gross_pnl - entry_cost_inr - exit_cost_inr

        cash = float(self._get_meta("cash", 0.0)) + gross_pnl - exit_cost_inr
        realized = float(self._get_meta("realized_pnl", 0.0)) + net_pnl
        total_fees = float(self._get_meta("total_fees_inr", 0.0)) + exit_cost_inr
        self._set_meta("cash", cash)
        self._set_meta("realized_pnl", realized)
        self._set_meta("total_fees_inr", total_fees)

        notional_entry = abs(qty) * entry_px
        exit_time = now_ist_str()
        exit_date = _extract_date_str(bar_time or exit_time)
        trade = {
            "id": uuid.uuid4().hex[:10],
            "account_session": int(pos["account_session"]),
            "asset_key": asset_key,
            "symbol": pos["symbol"],
            "asset_name": pos["asset_name"],
            "side": pos["side"],
            "lots": pos["lots"],
            "qty": abs(qty),
            "lot_size": pos["lot_size"],
            "entry_time": pos["entry_time"],
            "entry_date": pos["entry_date"],
            "entry_bar_time": pos["entry_bar_time"],
            "entry_price": round(entry_px, 2),
            "entry_cost_inr": round(entry_cost_inr, 2),
            "exit_time": exit_time,
            "exit_date": exit_date,
            "exit_bar_time": str(bar_time),
            "exit_price": round(exit_px, 2),
            "exit_cost_inr": round(exit_cost_inr, 2),
            "gross_pnl": round(gross_pnl, 2),
            "fees_inr": round(entry_cost_inr + exit_cost_inr, 2),
            "net_pnl": round(net_pnl, 2),
            "return_pct": round((net_pnl / notional_entry * 100.0) if notional_entry > 0 else 0.0, 4),
            "return_bps": round((net_pnl / notional_entry * 1e4) if notional_entry > 0 else 0.0, 2),
            "lpatch_signal": pos.get("lpatch_signal"),
            "kronos_signal": pos.get("kronos_signal"),
            "gemini_decision": pos.get("gemini_decision"),
            "combined_score": pos.get("combined_score"),
            "entry_reason": pos.get("entry_reason") or "",
            "exit_reason": reason,
            "run_id": pos.get("run_id"),
            "exit_run_id": run_id,
        }
        cols = list(trade.keys())
        self._conn.execute(
            f"INSERT INTO trades ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [trade[c] for c in cols],
        )
        self._conn.execute("DELETE FROM positions WHERE asset_key = ?", (asset_key,))
        self._record_fill_unlocked(
            int(pos["account_session"]), asset_key, pos["symbol"], fill_action,
            pos["side"], pos["lots"], qty, exit_px, exit_cost_inr,
            net_pnl, cash, run_id, reason,
        )
        return trade

    def _open_position_unlocked(
        self,
        asset_key: str,
        symbol: str,
        side_dir: int,
        price: float,
        bar_time: str,
        reason: str,
        settings: dict,
        run_id: str | None = None,
        signals_meta: dict | None = None,
    ) -> tuple[dict | None, str | None]:
        qty, lots, warn = self._compute_order_qty_unlocked(side_dir, price, settings)
        if qty == 0.0:
            return None, warn

        buy_f, sell_f, _ = side_cost_fracs(settings)
        entry_px = float(price)
        notional = abs(qty) * entry_px
        entry_cost_inr = notional * (buy_f if side_dir > 0 else sell_f)

        cash = float(self._get_meta("cash", 0.0)) - entry_cost_inr
        total_fees = float(self._get_meta("total_fees_inr", 0.0)) + entry_cost_inr
        self._set_meta("cash", cash)
        self._set_meta("total_fees_inr", total_fees)

        session = int(self._get_meta("account_session", 1))
        preset = get_asset_preset(asset_key)
        asset_name = preset["short_name"] if preset else asset_key
        entry_time = now_ist_str()
        entry_date = _extract_date_str(bar_time or entry_time)
        sm = signals_meta or {}

        pos = {
            "asset_key": asset_key,
            "id": uuid.uuid4().hex[:10],
            "symbol": symbol,
            "asset_name": asset_name,
            "side": "LONG" if side_dir > 0 else "SHORT",
            "qty": qty,
            "lots": lots,
            "lot_size": int(settings["lot_size"]),
            "entry_time": entry_time,
            "entry_date": entry_date,
            "entry_bar_time": str(bar_time),
            "entry_price": round(entry_px, 2),
            "current_price": round(entry_px, 2),
            "last_mtm_bar_time": str(bar_time),
            "entry_cost_inr": round(entry_cost_inr, 2),
            "entry_reason": reason,
            "run_id": run_id,
            "lpatch_signal": sm.get("lpatch_signal"),
            "kronos_signal": sm.get("kronos_signal"),
            "gemini_decision": sm.get("gemini_decision"),
            "combined_score": sm.get("combined_score"),
            "account_session": session,
        }
        cols = list(pos.keys())
        self._conn.execute(
            f"INSERT OR REPLACE INTO positions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
            [pos[c] for c in cols],
        )
        self._record_fill_unlocked(
            session, asset_key, symbol, "OPEN",
            pos["side"], lots, qty, entry_px, entry_cost_inr,
            0.0, cash, run_id, reason,
        )
        return pos, None

    def execute_target_action(
        self,
        target_signal: str,   # "LONG" | "SHORT" | "HOLD" | "CLOSE"
        price: float,
        bar_time: str,
        reason: str,
        run_id: str | None = None,
        hold_behavior: str | None = None,
        symbol: str | None = None,
        signals_meta: dict | None = None,
    ) -> dict:
        with self._lock:
            s = sanitize_settings(self._get_meta("settings"))
            sym = symbol or s["symbol"]
            ak = canonical_asset_key(sym)
            preset = get_asset_preset(ak)
            # Ensure lot size matches the traded asset even if called explicitly
            exec_settings = dict(s)
            if preset and symbol is not None and canonical_asset_key(s["symbol"]) != ak:
                exec_settings["lot_size"] = preset["lot_size"]

            px = float(price)
            self._conn.execute(
                """INSERT INTO asset_prices (asset_key, symbol, last_price, bar_time, updated_at, source)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(asset_key) DO UPDATE SET
                     symbol=excluded.symbol, last_price=excluded.last_price,
                     bar_time=excluded.bar_time, updated_at=excluded.updated_at""",
                (ak, sym, px, str(bar_time), now_ist_str(), "exec"),
            )

            hb = hold_behavior or exec_settings["hold_behavior"]
            row = self._conn.execute("SELECT side FROM positions WHERE asset_key = ?", (ak,)).fetchone()
            cur_side = str(row["side"]) if row else "FLAT"
            sig = str(target_signal).upper()

            closed_trade = None
            opened_pos = None
            warning = None
            action_taken = "NO_CHANGE"

            if sig == "CLOSE":
                if row is not None:
                    closed_trade = self._close_position_unlocked(ak, px, bar_time, reason, exec_settings, run_id=run_id, fill_action="CLOSE")
                    action_taken = f"CLOSED_{cur_side}"
            elif sig == "HOLD":
                if row is not None and hb == "flatten":
                    closed_trade = self._close_position_unlocked(ak, px, bar_time, f"HOLD->flatten: {reason}", exec_settings, run_id=run_id, fill_action="FLATTEN")
                    action_taken = f"FLATTENED_{cur_side}"
                else:
                    action_taken = f"HELD_{cur_side}"
            elif sig in ("LONG", "SHORT"):
                desired_dir = 1 if sig == "LONG" else -1
                if cur_side == sig:
                    action_taken = f"HELD_{cur_side}"
                else:
                    if row is not None:
                        closed_trade = self._close_position_unlocked(
                            ak, px, bar_time, f"Flip to {sig}: {reason}", exec_settings,
                            run_id=run_id, fill_action="FLIP_OUT",
                        )
                    opened_pos, warning = self._open_position_unlocked(
                        ak, sym, desired_dir, px, bar_time, reason, exec_settings,
                        run_id=run_id, signals_meta=signals_meta,
                    )
                    if opened_pos is not None:
                        action_taken = f"FLIP_{cur_side}_TO_{sig}" if closed_trade else f"OPEN_{sig}"
                    elif closed_trade is not None:
                        action_taken = f"CLOSED_{cur_side}_NO_REOPEN"
                    else:
                        action_taken = "BLOCKED_SIZE"

            self._push_equity_unlocked(ak, px, f"{ak}:{action_taken}")
            self._conn.commit()
            if closed_trade is not None:
                self._sync_archive_csv_unlocked()
            self._maybe_daily_backup_unlocked()

            return {
                "asset_key": ak,
                "symbol": sym,
                "action_taken": action_taken,
                "previous_side": cur_side,
                "target_signal": sig,
                "price": round(px, 2),
                "bar_time": str(bar_time),
                "closed_trade": closed_trade,
                "opened_position": opened_pos,
                "warning": warning,
            }

    def record_run(self, run_record: dict) -> None:
        with self._lock:
            ak = canonical_asset_key(run_record.get("asset_key") or run_record.get("symbol"))
            run_record["asset_key"] = ak
            session = int(self._get_meta("account_session", 1))
            lp = run_record.get("lpatchtst") or {}
            kr = run_record.get("kronos") or {}
            gm = run_record.get("gemini") or {}
            cm = run_record.get("combined") or {}
            ex = run_record.get("execution") or {}
            ts = str(run_record.get("timestamp") or now_ist_str())
            self._conn.execute(
                """INSERT OR REPLACE INTO runs
                   (id, account_session, timestamp, run_date, asset_key, symbol, data_source,
                    bar_time, price, lpatch_signal, kronos_signal, gemini_decision,
                    combined_decision, combined_score, action_taken, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(run_record["id"]), session, ts,
                    _extract_date_str(run_record.get("bar_time") or ts), ak,
                    str(run_record.get("symbol") or ""), str(run_record.get("data_source") or ""),
                    str(run_record.get("bar_time") or ""), run_record.get("price"),
                    lp.get("signal"), kr.get("signal"), gm.get("decision"),
                    cm.get("decision"), cm.get("score"), ex.get("action_taken"),
                    json.dumps(run_record, default=str),
                ),
            )
            self._touch_unlocked()
            self._conn.commit()
            self._maybe_daily_backup_unlocked()

    def update_run_gemini_override(
        self,
        run_id: str,
        gemini_result: dict,
        combined: dict,
        execution: dict | None = None,
    ) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            r = json.loads(row["payload_json"])
            r["gemini"] = gemini_result
            r["combined"] = combined
            if execution is not None:
                r["execution"] = execution
            self._conn.execute(
                """UPDATE runs SET gemini_decision = ?, combined_decision = ?, combined_score = ?,
                   action_taken = ?, payload_json = ? WHERE id = ?""",
                (
                    gemini_result.get("decision"),
                    combined.get("decision"),
                    combined.get("score"),
                    (r.get("execution") or {}).get("action_taken"),
                    json.dumps(r, default=str),
                    run_id,
                ),
            )
            self._touch_unlocked()
            self._conn.commit()
            return r

    def export_trades_csv(
        self,
        asset_key: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        session_mode: str = "all",
    ) -> str:
        res = self.query_trades(asset_key=asset_key, date_from=date_from, date_to=date_to, session_mode=session_mode, limit=10000)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=_TRADE_CSV_COLS, extrasaction="ignore")
        writer.writeheader()
        for t in res["trades"]:
            writer.writerow(t)
        return buf.getvalue()

    def make_db_snapshot_bytes(self) -> bytes:
        """Create a consistent point-in-time SQLite snapshot for download/backup."""
        with self._lock:
            self._conn.commit()
            tmp = os.path.join(self.backups_dir, f"_dl_{uuid.uuid4().hex[:8]}.db")
            dst = sqlite3.connect(tmp)
            try:
                self._conn.backup(dst)
            finally:
                dst.close()
            try:
                with open(tmp, "rb") as f:
                    return f.read()
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
