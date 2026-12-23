"""Sequential multi-model paper trading orchestrator (zero overlapping RAM)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import pandas as pd

from .combiner import combine_signals
from .config import (
    DEFAULT_HGB_PATH,
    DEFAULT_LPATCH_BUNDLE,
    DEFAULT_MCP_CLI,
    LATEST_CSV_PATH,
    REPO_ROOT,
    RUNTIME_DIR,
    canonical_asset_key,
    get_asset_preset,
)
from .gemini_research import parse_gemini_decision, run_gemini_research
from .state_store import PaperStateStore, now_ist_str

_TV_EVAL_DIR = os.path.join(REPO_ROOT, "tv_eval")
if _TV_EVAL_DIR not in sys.path:
    sys.path.insert(0, _TV_EVAL_DIR)

from tv_bridge import fetch_tv_ohlcv  # noqa: E402

_IST = timezone(timedelta(hours=5, minutes=30))


def _load_local_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = next((c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamps")), None)
    if tcol is None:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        df[tcol] = pd.to_datetime(df[tcol])
        df = df.set_index(tcol)
    df.columns = [c.lower().strip() for c in df.columns]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    hhmm = df.index.hour * 100 + df.index.minute
    df = df.loc[(hhmm >= 915) & (hhmm <= 1515)]
    df.index.name = "date"
    return df


def _extract_price_context(df: pd.DataFrame) -> dict:
    last_ts = df.index[-1]
    last_date = last_ts.date()
    today_bars = df[df.index.date == last_date]
    prev_bars = df[df.index.date < last_date]
    prev_close = float(prev_bars["close"].iloc[-1]) if len(prev_bars) else float(today_bars["open"].iloc[0])
    return {
        "bar_time": str(last_ts),
        "close": float(df["close"].iloc[-1]),
        "day_open": float(today_bars["open"].iloc[0]),
        "day_high": float(today_bars["high"].max()),
        "day_low": float(today_bars["low"].min()),
        "prev_close": prev_close,
    }


def _build_chart_payload(df: pd.DataFrame, symbol: str, forecast_candles: list[dict] | None = None) -> dict:
    tail = df.tail(72)
    bars = [
        {
            "time": str(ts),
            "open": round(float(r["open"]), 2),
            "high": round(float(r["high"]), 2),
            "low": round(float(r["low"]), 2),
            "close": round(float(r["close"]), 2),
        }
        for ts, r in tail.iterrows()
    ]
    return {
        "symbol": symbol,
        "updated_at": now_ist_str(),
        "bars": bars,
        "forecast_candles": forecast_candles or [],
    }


def _parse_worker_json(stdout: str, stderr: str, rc: int, model_name: str) -> dict:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith("__JSON_RESULT__"):
            return json.loads(line[len("__JSON_RESULT__"):])
    msg = (stderr or stdout or f"exit code {rc}").strip()
    return {"status": "error", "model": model_name, "error": msg[:600]}


def _find_kronos_python(kronos_repo: str) -> str:
    venv_py = os.path.join(os.path.expanduser(kronos_repo), ".venv", "bin", "python")
    if os.path.isfile(venv_py) and os.access(venv_py, os.X_OK):
        return venv_py
    return sys.executable


class PipelineManager:
    """Runs one sequential paper-trading pipeline job at a time with live status."""

    def __init__(self, store: PaperStateStore):
        self.store = store
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._active_proc: subprocess.Popen | None = None
        self._status = {
            "running": False,
            "job_id": None,
            "kind": None,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "current_step": "idle",
            "steps": {},
            "last_error": None,
            "last_run_id": None,
        }
        self._start_mono = 0.0

    def get_status(self) -> dict:
        with self._lock:
            st = dict(self._status)
            st["steps"] = {k: dict(v) for k, v in self._status["steps"].items()}
            if st["running"] and self._start_mono > 0:
                st["elapsed_sec"] = round(time.monotonic() - self._start_mono, 1)
            return st

    def _set_step(self, step: str, state: str, msg: str = "", elapsed: float | None = None) -> None:
        with self._lock:
            self._status["current_step"] = step
            entry = {"state": state, "msg": msg}
            if elapsed is not None:
                entry["elapsed_sec"] = round(elapsed, 2)
            self._status["steps"][step] = entry

    def cancel(self) -> dict:
        self._cancel_event.set()
        with self._lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        return self.get_status()

    def _run_subprocess(self, cmd: list[str], cwd: str, timeout: int, model_name: str) -> dict:
        if self._cancel_event.is_set():
            return {"status": "error", "model": model_name, "error": "Cancelled by user."}
        t0 = time.time()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            with self._lock:
                self._active_proc = proc
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return {"status": "error", "model": model_name, "error": f"Timed out after {timeout}s."}
            finally:
                with self._lock:
                    if self._active_proc is proc:
                        self._active_proc = None
            if self._cancel_event.is_set():
                return {"status": "error", "model": model_name, "error": "Cancelled by user."}
            res = _parse_worker_json(stdout, stderr, proc.returncode, model_name)
            res.setdefault("elapsed_sec", round(time.time() - t0, 2))
            return res
        except Exception as exc:
            return {"status": "error", "model": model_name, "error": str(exc)}

    def start_pipeline(self, overrides: dict | None = None) -> tuple[bool, dict]:
        with self._lock:
            if self._status["running"]:
                return False, dict(self._status)
            self._cancel_event.clear()
            job_id = uuid.uuid4().hex[:8]
            self._start_mono = time.monotonic()
            self._status = {
                "running": True,
                "job_id": job_id,
                "kind": "full_pipeline",
                "started_at": now_ist_str(),
                "finished_at": None,
                "elapsed_sec": 0.0,
                "current_step": "fetch",
                "steps": {
                    "fetch": {"state": "pending", "msg": "Waiting"},
                    "lpatchtst": {"state": "pending", "msg": "Waiting"},
                    "kronos": {"state": "pending", "msg": "Waiting"},
                    "gemini": {"state": "pending", "msg": "Waiting"},
                    "combine": {"state": "pending", "msg": "Waiting"},
                },
                "last_error": None,
                "last_run_id": None,
            }

        settings = self.store.get_settings()
        if isinstance(overrides, dict):
            settings = {**settings, **overrides}

        t = threading.Thread(target=self._execute_full, args=(job_id, settings), daemon=True)
        self._thread = t
        t.start()
        return True, self.get_status()

    def refresh_price_sync(self, source_override: str | None = None, asset_key: str | None = None) -> dict:
        """Fast price-only mark-to-market update (no ML models run)."""
        settings = self.store.get_settings()
        target_sym = settings["symbol"]
        target_csv = settings["csv_path"]
        if asset_key:
            preset = get_asset_preset(asset_key)
            if preset:
                target_sym = preset["symbol"]
                target_csv = preset["csv_path"]
        target_ak = canonical_asset_key(target_sym)
        src = source_override or settings["data_source"]
        if src == "csv":
            if not os.path.isfile(target_csv):
                raise FileNotFoundError(f"CSV not found: {target_csv}")
            df = _load_local_csv(target_csv)
            used_sym = target_sym
            used_src = "csv"
        else:
            scroll = settings["scroll_date"].strip() or None
            df, meta = fetch_tv_ohlcv(
                count=120,
                symbol=target_sym,
                timeframe=settings["timeframe"],
                scroll_date=scroll,
                drop_incomplete_live_bar=False,
                cli_path=DEFAULT_MCP_CLI,
            )
            used_sym = meta["symbol"]
            used_src = "tv_live"

        if df.empty:
            raise RuntimeError("No bars returned.")
        px = float(df["close"].iloc[-1])
        bar_ts = str(df.index[-1])
        snap = self.store.mark_to_market(px, bar_ts, source=used_src, record_point=True, symbol=used_sym)
        # Preserve previous Kronos forecast overlay if same asset
        old_chart = snap.get("chart") or {}
        old_ak = canonical_asset_key(old_chart.get("asset_key") or old_chart.get("symbol")) if old_chart else None
        old_fc = old_chart.get("forecast_candles") if (old_ak == target_ak and old_chart.get("bars")) else []
        chart_payload = _build_chart_payload(df, used_sym, forecast_candles=old_fc)
        self.store.save_chart_cache(chart_payload, asset_key=target_ak)
        snap["chart"] = chart_payload
        return snap

    def _execute_full(self, job_id: str, settings: dict) -> None:
        os.makedirs(RUNTIME_DIR, exist_ok=True)
        run_id = uuid.uuid4().hex[:10]
        lpatch_res = None
        kronos_res = None
        gemini_res = None
        exec_res = None
        err_top = None

        try:
            # Step 1: Fetch data (TV MCP or cached CSV)
            t0 = time.time()
            self._set_step("fetch", "running", "Fetching 30m OHLCV…")
            if settings["data_source"] == "csv":
                csv_path = settings["csv_path"]
                if not os.path.isfile(csv_path):
                    raise FileNotFoundError(f"Cached CSV not found: {csv_path}")
                df = _load_local_csv(csv_path)
                used_symbol = settings["symbol"]
                data_source_label = f"csv:{os.path.basename(csv_path)}"
            else:
                scroll = settings["scroll_date"].strip() or None
                df, meta = fetch_tv_ohlcv(
                    count=int(settings["fetch_count"]),
                    symbol=settings["symbol"],
                    timeframe=settings["timeframe"],
                    scroll_date=scroll,
                    drop_incomplete_live_bar=not bool(settings["keep_live_bar"]),
                    cli_path=DEFAULT_MCP_CLI,
                )
                used_symbol = meta["symbol"]
                data_source_label = f"tv:{used_symbol}"

            if len(df) < 40:
                raise RuntimeError(f"Too few bars loaded ({len(df)}).")

            df.to_csv(LATEST_CSV_PATH)
            last_px = float(df["close"].iloc[-1])
            last_bar_time = str(df.index[-1])
            used_ak = canonical_asset_key(used_symbol)
            price_ctx = _extract_price_context(df)
            self.store.mark_to_market(last_px, last_bar_time, source=data_source_label, record_point=False, symbol=used_symbol)
            self._set_step(
                "fetch", "done",
                f"{len(df):,} bars | {used_symbol} @ {last_px:,.2f} ({last_bar_time})",
                elapsed=time.time() - t0,
            )

            # Step 2: Quant Engine (7-Family Specialist Desk OR legacy LPatchTST; isolated subprocess!)
            if self._cancel_event.is_set():
                raise RuntimeError("Cancelled by user.")
            if settings.get("enable_lpatchtst", True):
                t1 = time.time()
                use_desk = (
                    settings.get("quant_engine", "specialist_desk") == "specialist_desk"
                    and os.path.isfile(os.path.join(REPO_ROOT, "models", "specialists_bundle.pt"))
                )
                if use_desk:
                    self._set_step("lpatchtst", "running", "Running 7-Family Specialist Desk…")
                    cmd = [
                        sys.executable, "-m", "paper_trader.workers.specialist_desk_worker",
                        "--csv", LATEST_CSV_PATH,
                        "--deadband", str(settings["lpatch_deadband"]),
                        "--demean", "1" if settings.get("specialist_demean", True) else "0",
                        "--device", str(settings["lpatch_device"]),
                    ]
                    lpatch_res = self._run_subprocess(cmd, cwd=REPO_ROOT, timeout=240, model_name="specialist_desk")
                    if lpatch_res.get("status") == "ok":
                        self._set_step(
                            "lpatchtst", "done",
                            f"{lpatch_res['signal']} ({lpatch_res['agree_count']}/{lpatch_res['total_slots']} agree, VT12={lpatch_res['vt12_scale']:.2f}x)",
                            elapsed=time.time() - t1,
                        )
                    else:
                        self._set_step("lpatchtst", "error", str(lpatch_res.get("error", "failed"))[:160], elapsed=time.time() - t1)
                else:
                    self._set_step("lpatchtst", "running", "Running LPatchTST (3-seed ensemble)…")
                    cmd = [
                        sys.executable, "-m", "paper_trader.workers.lpatchtst_worker",
                        "--csv", LATEST_CSV_PATH,
                        "--bundle", DEFAULT_LPATCH_BUNDLE,
                        "--hgb", DEFAULT_HGB_PATH,
                        "--deadband", str(settings["lpatch_deadband"]),
                        "--device", str(settings["lpatch_device"]),
                    ]
                    lpatch_res = self._run_subprocess(cmd, cwd=REPO_ROOT, timeout=180, model_name="lpatchtst")
                    if lpatch_res.get("status") == "ok":
                        self._set_step(
                            "lpatchtst", "done",
                            f"{lpatch_res['signal']} (z={lpatch_res['z_score']:+.2f}, conf={lpatch_res['confidence']:.2f})",
                            elapsed=time.time() - t1,
                        )
                    else:
                        self._set_step("lpatchtst", "error", str(lpatch_res.get("error", "failed"))[:160], elapsed=time.time() - t1)
            else:
                lpatch_res = {"status": "disabled", "model": "lpatchtst", "error": "disabled"}
                self._set_step("lpatchtst", "skipped", "Disabled")

            # Step 3: Kronos (sequential! isolated subprocess in its own venv -> frees all RAM on exit)
            if self._cancel_event.is_set():
                raise RuntimeError("Cancelled by user.")
            if settings.get("enable_kronos", True):
                t2 = time.time()
                self._set_step("kronos", "running", f"Running Kronos ({settings['kronos_pred_len']} bars × {settings['kronos_sample_count']} samples)…")
                k_py = _find_kronos_python(settings["kronos_repo"])
                worker_script = os.path.join(REPO_ROOT, "paper_trader", "workers", "kronos_worker.py")
                cmd = [
                    k_py, worker_script,
                    "--csv", LATEST_CSV_PATH,
                    "--kronos-repo", str(settings["kronos_repo"]),
                    "--lookback", str(settings["kronos_lookback"]),
                    "--pred-len", str(settings["kronos_pred_len"]),
                    "--freq-minutes", str(int(settings["timeframe"]) if str(settings["timeframe"]).isdigit() else 30),
                    "--sample-count", str(settings["kronos_sample_count"]),
                    "--temperature", str(settings["kronos_temperature"]),
                    "--top-p", str(settings["kronos_top_p"]),
                    "--signal-mode", str(settings["kronos_signal_mode"]),
                    "--threshold-bps", str(settings["kronos_threshold_bps"]),
                ]
                kronos_res = self._run_subprocess(
                    cmd, cwd=REPO_ROOT, timeout=int(settings["kronos_timeout_sec"]), model_name="kronos"
                )
                if kronos_res.get("status") == "ok":
                    self._set_step(
                        "kronos", "done",
                        f"{kronos_res['signal']} ({kronos_res['score_bps']:+.1f} bps, end={kronos_res['pred_end_close']:,.2f})",
                        elapsed=time.time() - t2,
                    )
                else:
                    self._set_step("kronos", "error", str(kronos_res.get("error", "failed"))[:160], elapsed=time.time() - t2)
            else:
                kronos_res = {"status": "disabled", "model": "kronos", "error": "disabled"}
                self._set_step("kronos", "skipped", "Disabled")

            # Step 4: Blind Gemini CLI Research (NEVER receives LPatchTST or Kronos!)
            if self._cancel_event.is_set():
                raise RuntimeError("Cancelled by user.")
            if settings.get("enable_gemini", True):
                t3 = time.time()
                prov = "agy" if settings.get("research_provider", "agy") == "agy" else "Gemini CLI"
                self._set_step("gemini", "running", f"{prov} researching market blindly…")
                gemini_res = run_gemini_research(settings, price_ctx=price_ctx)
                if gemini_res.get("status") == "ok":
                    self._set_step(
                        "gemini", "done",
                        f"{gemini_res['decision']} (conf={gemini_res['confidence']:.2f})",
                        elapsed=time.time() - t3,
                    )
                else:
                    self._set_step("gemini", "error", str(gemini_res.get("error", "failed"))[:160], elapsed=time.time() - t3)
            else:
                gemini_res = {"status": "disabled", "model": "gemini", "error": "disabled"}
                self._set_step("gemini", "skipped", "Disabled")

            # Step 5: Combine signals + optionally execute virtual trade
            t4 = time.time()
            self._set_step("combine", "running", "Combining votes & updating ledger…")
            combined = combine_signals(lpatch_res, kronos_res, gemini_res, settings)
            signals_meta = {
                "lpatch_signal": (lpatch_res or {}).get("signal") if isinstance(lpatch_res, dict) else None,
                "kronos_signal": (kronos_res or {}).get("signal") if isinstance(kronos_res, dict) else None,
                "gemini_decision": (gemini_res or {}).get("decision") if isinstance(gemini_res, dict) else None,
                "combined_score": combined.get("score"),
            }
            if settings.get("auto_execute", True):
                exec_res = self.store.execute_target_action(
                    target_signal=combined["decision"],
                    price=last_px,
                    bar_time=last_bar_time,
                    reason=f"[{run_id}] {combined['rationale']}",
                    run_id=run_id,
                    symbol=used_symbol,
                    signals_meta=signals_meta,
                )
            else:
                exec_res = {
                    "asset_key": used_ak,
                    "symbol": used_symbol,
                    "action_taken": "SUGGESTED_ONLY",
                    "target_signal": combined["decision"],
                    "price": round(last_px, 2),
                    "bar_time": last_bar_time,
                }

            # Strip bulky forecast candle array from run log (keep it in charts/{asset_key}.json!)
            kronos_slim = None
            fc_candles = []
            if isinstance(kronos_res, dict):
                kronos_slim = {k: v for k, v in kronos_res.items() if k != "forecast_candles"}
                fc_candles = kronos_res.get("forecast_candles") or []

            self.store.save_chart_cache(_build_chart_payload(df, used_symbol, forecast_candles=fc_candles), asset_key=used_ak)

            run_record = {
                "id": run_id,
                "timestamp": now_ist_str(),
                "asset_key": used_ak,
                "symbol": used_symbol,
                "data_source": data_source_label,
                "bar_time": last_bar_time,
                "price": round(last_px, 2),
                "lpatchtst": lpatch_res,
                "kronos": kronos_slim,
                "gemini": gemini_res,
                "combined": combined,
                "execution": exec_res,
            }
            self.store.record_run(run_record)
            self._set_step(
                "combine", "done",
                f"{combined['decision']} -> {exec_res['action_taken']}",
                elapsed=time.time() - t4,
            )
            with self._lock:
                self._status["last_run_id"] = run_id

        except Exception as exc:
            err_top = str(exc)
            with self._lock:
                cur_step = self._status["current_step"]
                self._status["last_error"] = err_top
                if cur_step in self._status["steps"] and self._status["steps"][cur_step]["state"] == "running":
                    self._status["steps"][cur_step] = {"state": "error", "msg": err_top[:180]}
        finally:
            with self._lock:
                self._status["running"] = False
                self._status["finished_at"] = now_ist_str()
                if self._start_mono > 0:
                    self._status["elapsed_sec"] = round(time.monotonic() - self._start_mono, 1)

    def apply_gemini_override(self, raw_json_text: str, run_id: str | None = None, execute: bool = True) -> dict:
        """Parse pasted Gemini JSON, re-combine with latest run's LPatchTST+Kronos, and optionally execute."""
        parsed = parse_gemini_decision(raw_json_text, source_tag="manual_paste")
        snap = self.store.get_snapshot(include_chart=False)
        runs = snap.get("runs", [])
        target = None
        if run_id:
            target = next((r for r in runs if r.get("id") == run_id), None)
        elif runs:
            target = runs[0]

        if target is None:
            raise ValueError("No pipeline run found yet. Run the pipeline first.")

        settings = self.store.get_settings()
        combined = combine_signals(target.get("lpatchtst"), target.get("kronos"), parsed, settings)
        exec_res = None
        if execute:
            target_sym = target.get("symbol") or settings["symbol"]
            target_ak = canonical_asset_key(target_sym)
            px_info = (snap.get("asset_prices") or {}).get(target_ak) or {}
            px = px_info.get("last_price") or target["price"]
            bt = px_info.get("bar_time") or target["bar_time"]
            signals_meta = {
                "lpatch_signal": (target.get("lpatchtst") or {}).get("signal"),
                "kronos_signal": (target.get("kronos") or {}).get("signal"),
                "gemini_decision": parsed.get("decision"),
                "combined_score": combined.get("score"),
            }
            exec_res = self.store.execute_target_action(
                target_signal=combined["decision"],
                price=float(px),
                bar_time=str(bt),
                reason=f"[{target['id']} gemini-override] {combined['rationale']}",
                run_id=target["id"],
                symbol=target_sym,
                signals_meta=signals_meta,
            )
        updated = self.store.update_run_gemini_override(target["id"], parsed, combined, execution=exec_res)
        return {"run": updated, "snapshot": self.store.get_snapshot(include_chart=True)}
