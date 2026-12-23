"""Zero-dependency local HTTP + JSON API server for the MIDCPNIFTY paper trader."""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from paper_trader.pipeline import PipelineManager  # noqa: E402
from paper_trader.state_store import PaperStateStore  # noqa: E402

HTML_PATH = os.path.join(_THIS_DIR, "index.html")


class PaperTraderServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, store: PaperStateStore, pipeline: PipelineManager):
        self.store = store
        self.pipeline = pipeline
        super().__init__(server_address, handler_cls)


class Handler(BaseHTTPRequestHandler):
    server: PaperTraderServer

    def log_message(self, fmt: str, *args) -> None:
        # Keep stdout clean (suppress rapid /api/status polling noise)
        if args and "/api/status" in str(args[0]):
            return
        super().log_message(fmt, *args)

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 2_000_000:
            raise ValueError("Payload too large")
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        qs = parse_qs(parsed_url.query)
        if path in ("/", "/index.html"):
            if not os.path.isfile(HTML_PATH):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html missing"})
                return
            with open(HTML_PATH, "rb") as f:
                body = f.read()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/state":
            snap = self.server.store.get_snapshot(include_chart=True)
            snap["job"] = self.server.pipeline.get_status()
            self._send_json(HTTPStatus.OK, snap)
            return

        if path == "/api/status":
            self._send_json(HTTPStatus.OK, {"job": self.server.pipeline.get_status()})
            return

        if path == "/api/ledger":
            asset = (qs.get("asset") or [None])[0]
            date_from = (qs.get("from") or [None])[0]
            date_to = (qs.get("to") or [None])[0]
            session_mode = (qs.get("session") or ["all"])[0]
            limit = int((qs.get("limit") or [1000])[0])
            res = self.server.store.query_trades(
                asset_key=asset, date_from=date_from, date_to=date_to,
                session_mode=session_mode, limit=limit,
            )
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/export/trades.csv":
            asset = (qs.get("asset") or [None])[0]
            date_from = (qs.get("from") or [None])[0]
            date_to = (qs.get("to") or [None])[0]
            session_mode = (qs.get("session") or ["all"])[0]
            csv_bytes = self.server.store.export_trades_csv(
                asset_key=asset, date_from=date_from, date_to=date_to, session_mode=session_mode
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="paper_trades_ledger.csv"')
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.end_headers()
            self.wfile.write(csv_bytes)
            return

        if path == "/api/export/ledger.db":
            db_bytes = self.server.store.make_db_snapshot_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-sqlite3")
            self.send_header("Content-Disposition", 'attachment; filename="paper_ledger_backup.db"')
            self.send_header("Content-Length", str(len(db_bytes)))
            self.end_headers()
            self.wfile.write(db_bytes)
            return

        if path == "/api/export/state.json":
            raw = json.dumps(self.server.store.get_snapshot(include_chart=False), indent=2, default=str).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="midcap_paper_state.json"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()

            if path == "/api/settings":
                updated = self.server.store.update_settings(body)
                self._send_json(HTTPStatus.OK, {"ok": True, "settings": updated})
                return

            if path == "/api/select_asset":
                ak = str(body.get("asset_key") or body.get("symbol") or "").strip()
                if not ak:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "asset_key required"})
                    return
                snap = self.server.store.select_asset(ak)
                snap["job"] = self.server.pipeline.get_status()
                self._send_json(HTTPStatus.OK, {"ok": True, **snap})
                return

            if path == "/api/refresh_price":
                snap = self.server.pipeline.refresh_price_sync(
                    source_override=body.get("source"),
                    asset_key=body.get("asset_key"),
                )
                snap["job"] = self.server.pipeline.get_status()
                self._send_json(HTTPStatus.OK, {"ok": True, **snap})
                return

            if path == "/api/run_pipeline":
                started, job = self.server.pipeline.start_pipeline(overrides=body.get("overrides"))
                code = HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT
                self._send_json(code, {"ok": started, "job": job})
                return

            if path == "/api/cancel":
                job = self.server.pipeline.cancel()
                self._send_json(HTTPStatus.OK, {"ok": True, "job": job})
                return

            if path == "/api/manual_trade":
                action = str(body.get("action", "")).upper()
                if action not in ("LONG", "SHORT", "CLOSE"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "action must be LONG, SHORT, or CLOSE"})
                    return
                snap_cur = self.server.store.get_snapshot(include_chart=False)
                sym = body.get("symbol") or snap_cur["settings"]["symbol"]
                from paper_trader.config import canonical_asset_key
                ak = canonical_asset_key(body.get("asset_key") or sym)
                px_info = (snap_cur.get("asset_prices") or {}).get(ak) or {}
                px = body.get("price") or px_info.get("last_price")
                if not px:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"ok": False, "error": f"No current price loaded for {ak} yet. Click Refresh Price first."},
                    )
                    return
                bt = px_info.get("bar_time") or snap_cur["updated_at"]
                res = self.server.store.execute_target_action(
                    target_signal=action,
                    price=float(px),
                    bar_time=str(bt),
                    reason=str(body.get("reason") or f"Manual {action}"),
                    symbol=sym,
                )
                snap = self.server.store.get_snapshot(include_chart=True)
                snap["job"] = self.server.pipeline.get_status()
                self._send_json(HTTPStatus.OK, {"ok": True, "execution": res, **snap})
                return

            if path == "/api/gemini_override":
                raw_text = str(body.get("raw_text") or "").strip()
                if not raw_text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Paste Gemini JSON text."})
                    return
                out = self.server.pipeline.apply_gemini_override(
                    raw_text,
                    run_id=body.get("run_id"),
                    execute=bool(body.get("execute", True)),
                )
                out["snapshot"]["job"] = self.server.pipeline.get_status()
                self._send_json(HTTPStatus.OK, {"ok": True, **out})
                return

            if path == "/api/reset":
                cap = body.get("starting_capital")
                snap = self.server.store.reset_account(float(cap) if cap is not None else None)
                snap["job"] = self.server.pipeline.get_status()
                self._send_json(HTTPStatus.OK, {"ok": True, **snap})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="NIFTY Midcap Select Multi-Model Paper Trading Platform")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    store = PaperStateStore()
    pipeline = PipelineManager(store)
    srv = PaperTraderServer((args.host, args.port), Handler, store, pipeline)
    url = f"http://{args.host}:{args.port}"
    print(f"MIDCPNIFTY Paper Trader running at {url}")
    print(f"HTML file: {HTML_PATH}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down…")
        pipeline.cancel()
        srv.server_close()


if __name__ == "__main__":
    main()
