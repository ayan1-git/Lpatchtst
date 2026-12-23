"""Blind Gemini CLI internet-research agent for NIFTY Midcap Select.

Strict independence guarantee:
  - Runs `gemini` CLI in an isolated empty temporary directory (`cwd=td`).
  - Prompt NEVER includes LPatchTST, Kronos, open position, or PnL.
  - Parses strict JSON decision (`LONG` | `SHORT` | `HOLD`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone

_IST = timezone(timedelta(hours=5, minutes=30))


_DEFAULT_SYSTEM_PROMPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_system_prompt.md")


def load_system_prompt(settings: dict | None = None) -> str:
    """Load the editable system prompt from `paper_trader/research_system_prompt.md`."""
    path = str((settings or {}).get("research_system_prompt_path") or _DEFAULT_SYSTEM_PROMPT_PATH).strip()
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        if txt:
            return txt
    return (
        "You are an independent Indian equity-index strategist researching NIFTY Midcap Select (MIDCPNIFTY). "
        "Do NOT inspect local files or reference other models. Use web search for today's technicals, "
        "fundamentals, macro/FII-DII flows, and event risks, and output ONLY valid JSON with decision "
        "(LONG|SHORT|HOLD), confidence (0..1), technical_score, fundamental_score, macro_flow_score, "
        "summary, key_factors, risks, and sources."
    )


def _build_blind_prompt(
    display_name: str,
    symbol: str,
    price_ctx: dict | None = None,
    system_prompt: str | None = None,
) -> str:
    today_ist = datetime.now(_IST).strftime("%Y-%m-%d %H:%M IST (%A)")
    ctx_line = ""
    if price_ctx:
        ctx_line = (
            f"Factual market snapshot only (last closed 30m bar): {price_ctx.get('bar_time')} "
            f"close={price_ctx.get('close'):.2f}, session_open={price_ctx.get('day_open', price_ctx.get('close')):.2f}, "
            f"day_high={price_ctx.get('day_high', price_ctx.get('close')):.2f}, "
            f"day_low={price_ctx.get('day_low', price_ctx.get('close')):.2f}, "
            f"prev_day_close={price_ctx.get('prev_close', price_ctx.get('close')):.2f}.\n"
        )
    sys_block = (system_prompt or load_system_prompt()).strip()

    return (
        f"<SYSTEM_INSTRUCTIONS>\n{sys_block}\n</SYSTEM_INSTRUCTIONS>\n\n"
        f"<TASK>\n"
        f"Instrument: {display_name} ({symbol})\n"
        f"Current date/time: {today_ist}\n"
        f"{ctx_line}"
        f"Conduct live web research now following all SYSTEM_INSTRUCTIONS strictly and return ONLY the JSON object.\n"
        f"</TASK>"
    )


def _extract_json_obj(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    # Direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Code fence parse
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Outermost braces fallback
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last > first:
        try:
            obj = json.loads(s[first: last + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def parse_gemini_decision(raw_text: str, source_tag: str = "gemini_cli") -> dict:
    """Parse Antigravity CLI (`agy`) or Gemini CLI `-o json` wrapper, or raw JSON text."""
    outer = _extract_json_obj(raw_text)
    inner = outer
    if isinstance(outer, dict):
        if isinstance(outer.get("structured_output"), dict):
            inner = outer["structured_output"]
        elif isinstance(outer.get("response"), str):
            parsed_inner = _extract_json_obj(outer["response"])
            if isinstance(parsed_inner, dict):
                inner = parsed_inner
        elif isinstance(outer.get("result"), str):
            parsed_inner = _extract_json_obj(outer["result"])
            if isinstance(parsed_inner, dict):
                inner = parsed_inner
        elif isinstance(outer.get("result"), dict) and "decision" in outer["result"]:
            inner = outer["result"]
        elif "error" in outer and "decision" not in outer:
            raise ValueError(str(outer["error"]))

    if not isinstance(inner, dict) or "decision" not in inner:
        raise ValueError(f"Could not find JSON with 'decision' field in Gemini output: {raw_text[:300]}")

    dec = str(inner.get("decision", "HOLD")).strip().upper()
    if dec in ("BUY", "BULLISH"):
        dec = "LONG"
    elif dec in ("SELL", "BEARISH"):
        dec = "SHORT"
    elif dec not in ("LONG", "SHORT", "HOLD"):
        dec = "HOLD"

    try:
        conf = max(0.0, min(1.0, float(inner.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5

    def _score(key: str) -> float:
        try:
            return max(-1.0, min(1.0, float(inner.get(key, 0.0))))
        except (TypeError, ValueError):
            return 0.0

    def _str_list(key: str) -> list[str]:
        val = inner.get(key, [])
        if isinstance(val, list):
            return [str(x)[:280] for x in val[:8]]
        return [str(val)[:280]] if val else []

    return {
        "status": "ok",
        "source": source_tag,
        "signal": dec,
        "decision": dec,
        "confidence": round(conf, 3),
        "horizon": str(inner.get("horizon", "1 trading day")),
        "technical_score": round(_score("technical_score"), 3),
        "fundamental_score": round(_score("fundamental_score"), 3),
        "macro_flow_score": round(_score("macro_flow_score"), 3),
        "summary": str(inner.get("summary", ""))[:1200],
        "key_factors": _str_list("key_factors"),
        "risks": _str_list("risks"),
        "sources": _str_list("sources"),
        "blind_to_models": True,
    }


_DECISION_SCHEMA = json.dumps({
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["LONG", "SHORT", "HOLD"]},
        "confidence": {"type": "number"},
        "horizon": {"type": "string"},
        "technical_score": {"type": "number"},
        "fundamental_score": {"type": "number"},
        "macro_flow_score": {"type": "number"},
        "summary": {"type": "string"},
        "key_factors": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "sources": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "decision", "confidence", "technical_score", "fundamental_score",
        "macro_flow_score", "summary", "key_factors",
    ],
})


def _resolve_agy_bin(configured: str) -> str:
    import shutil
    cand = os.path.expanduser(configured or "~/.gemini/bin/agy")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = shutil.which("agy")
    return found or cand


def run_agy_research(settings: dict, price_ctx: dict | None = None) -> dict:
    """Invoke Antigravity CLI (`agy`) in an isolated empty dir (uses Antigravity subscription)."""
    t0 = time.time()
    agy = _resolve_agy_bin(str(settings.get("agy_cli") or "~/.gemini/bin/agy"))
    model = str(settings.get("gemini_model") or "").strip()
    effort = str(settings.get("agy_effort") or "").strip()
    approval_mode = str(settings.get("gemini_approval_mode") or "default")
    timeout_sec = int(settings.get("gemini_timeout_sec", 120))
    use_price_ctx = bool(settings.get("gemini_include_price_context", True))

    if not (os.path.isfile(agy) and os.access(agy, os.X_OK)):
        return {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": (
                f"Antigravity CLI (`agy`) not found at `{agy}`. "
                "Install it or check `agy_cli` path in Settings."
            ),
            "blind_to_models": True,
        }

    # Fast auth preflight so an unsigned CLI fails in ~1s instead of hanging until timeout
    try:
        chk = subprocess.run([agy, "usage"], capture_output=True, text=True, timeout=12)
        chk_txt = ((chk.stdout or "") + " " + (chk.stderr or "")).strip()
        if chk.returncode != 0 and ("sign in" in chk_txt.lower() or "not logged in" in chk_txt.lower()):
            return {
                "status": "error",
                "elapsed_sec": round(time.time() - t0, 2),
                "error": (
                    f"Antigravity CLI (`{agy}`) is not signed in yet. "
                    f"Run `{agy} login` once in a terminal (uses your Antigravity subscription), then re-run."
                ),
                "blind_to_models": True,
            }
    except Exception:
        pass

    sys_prompt = load_system_prompt(settings)
    prompt = _build_blind_prompt(
        display_name=str(settings.get("display_name") or "NIFTY Midcap Select"),
        symbol=str(settings.get("symbol") or "NSE:NIFTY_MID_SELECT"),
        price_ctx=(price_ctx if use_price_ctx else None),
        system_prompt=sys_prompt,
    )

    cmd = [
        agy,
        "--output-format", "json",
        "--disable-slash-commands",
        "--no-server",
        "--print-timeout", f"{timeout_sec}s",
        "--json-schema", _DECISION_SCHEMA,
    ]
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if approval_mode == "yolo":
        cmd.append("--dangerously-skip-permissions")
    # Attach prompt directly with `=` so option parsing never swallows the next flag
    cmd.append(f"--print={prompt}")

    try:
        with tempfile.TemporaryDirectory(prefix="midcap_agy_blind_") as td:
            # Place the system prompt as AGENTS.md inside the isolated blind dir as well
            with open(os.path.join(td, "AGENTS.md"), "w", encoding="utf-8") as f:
                f.write(sys_prompt)
            proc = subprocess.run(
                cmd,
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_sec + 20,
            )
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": f"Antigravity CLI (`agy`) timed out after {timeout_sec}s.",
            "blind_to_models": True,
        }

    elapsed = round(time.time() - t0, 2)
    combined_out = (proc.stdout or "").strip()
    err_out = (proc.stderr or "").strip()
    if proc.returncode != 0:
        msg = err_out or combined_out or f"exit code {proc.returncode}"
        return {
            "status": "error",
            "exit_code": proc.returncode,
            "elapsed_sec": elapsed,
            "error": msg[:600],
            "blind_to_models": True,
        }

    try:
        parsed = parse_gemini_decision(combined_out, source_tag=f"agy:{model or 'default'}")
        parsed["elapsed_sec"] = elapsed
        return parsed
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_sec": elapsed,
            "error": f"{exc}",
            "raw_preview": combined_out[:400],
            "blind_to_models": True,
        }


def run_gemini_research(settings: dict, price_ctx: dict | None = None) -> dict:
    """Route blind research to Antigravity CLI (`agy`) or standalone `gemini` CLI."""
    provider = str(settings.get("research_provider") or "agy")
    if provider == "agy":
        return run_agy_research(settings, price_ctx=price_ctx)

    """Invoke local `gemini` CLI in an empty temp directory with blind prompt."""
    t0 = time.time()
    cli = str(settings.get("gemini_cli") or "gemini").strip()
    model = str(settings.get("gemini_model") or "").strip()
    auth_mode = str(settings.get("gemini_auth_mode") or "default")
    approval_mode = str(settings.get("gemini_approval_mode") or "default")
    allowed_tools = [x.strip() for x in str(settings.get("gemini_allowed_tools") or "").split(",") if x.strip()]
    timeout_sec = int(settings.get("gemini_timeout_sec", 120))
    use_price_ctx = bool(settings.get("gemini_include_price_context", True))

    sys_prompt = load_system_prompt(settings)
    prompt = _build_blind_prompt(
        display_name=str(settings.get("display_name") or "NIFTY Midcap Select"),
        symbol=str(settings.get("symbol") or "NSE:NIFTY_MID_SELECT"),
        price_ctx=(price_ctx if use_price_ctx else None),
        system_prompt=sys_prompt,
    )

    cmd = [cli, "-o", "json"]
    if model:
        cmd.extend(["-m", model])
    if approval_mode == "yolo":
        cmd.extend(["--approval-mode", "yolo"])
    elif allowed_tools:
        cmd.extend(["--allowed-tools", *allowed_tools])
    cmd.append(prompt)

    env = os.environ.copy()
    env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
    if auth_mode == "gca":
        env["GOOGLE_GENAI_USE_GCA"] = "true"
    elif auth_mode == "env_api_key" and not env.get("GEMINI_API_KEY"):
        return {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": "GEMINI_API_KEY is not set in the server shell environment.",
            "blind_to_models": True,
        }

    try:
        with tempfile.TemporaryDirectory(prefix="midcap_gemini_blind_") as td:
            proc = subprocess.run(
                cmd,
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
    except FileNotFoundError:
        return {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": f"Gemini CLI `{cli}` not found on PATH.",
            "blind_to_models": True,
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": f"Gemini CLI timed out after {timeout_sec}s.",
            "blind_to_models": True,
        }

    elapsed = round(time.time() - t0, 2)
    combined_out = (proc.stdout or "").strip()
    err_out = (proc.stderr or "").strip()

    if proc.returncode != 0:
        msg = err_out or combined_out or f"exit code {proc.returncode}"
        hint = ""
        if proc.returncode == 41 or "Auth method" in msg or "GEMINI_API_KEY" in msg:
            hint = (
                " | Setup: switch Provider to `agy` (Antigravity CLI) in Settings, "
                "or export GEMINI_API_KEY and pick auth mode `env_api_key`."
            )
        elif "no longer supported for Gemini Code Assist" in msg:
            hint = (
                " | Google retired individual sign-in on standalone gemini-cli. "
                "Switch Settings -> Research Provider to `Antigravity CLI (agy)` "
                "and run `~/.gemini/bin/agy login` once."
            )
        return {
            "status": "error",
            "exit_code": proc.returncode,
            "elapsed_sec": elapsed,
            "error": (msg[:500] + hint),
            "blind_to_models": True,
        }

    try:
        parsed = parse_gemini_decision(combined_out, source_tag=f"gemini_cli:{model or 'default'}")
        parsed["elapsed_sec"] = elapsed
        return parsed
    except Exception as exc:
        return {
            "status": "error",
            "elapsed_sec": elapsed,
            "error": f"{exc}",
            "raw_preview": combined_out[:400],
            "blind_to_models": True,
        }
