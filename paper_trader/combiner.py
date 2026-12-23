"""Pure signal combiner: LPatchTST + Kronos (price delta) + blind Gemini research."""
from __future__ import annotations

_DIR_MAP = {"LONG": 1.0, "BUY": 1.0, "HOLD": 0.0, "FLAT": 0.0, "SHORT": -1.0, "SELL": -1.0}


def _norm_signal(raw: str | None) -> str:
    s = str(raw or "HOLD").strip().upper()
    if s in ("LONG", "BUY"):
        return "LONG"
    if s in ("SHORT", "SELL"):
        return "SHORT"
    return "HOLD"


def combine_signals(
    lpatch_res: dict | None,
    kronos_res: dict | None,
    gemini_res: dict | None,
    settings: dict,
) -> dict:
    """Combine up to 3 independent model signals into a single auditable decision."""
    candidates = [
        ("lpatchtst", lpatch_res, float(settings.get("weight_lpatchtst", 0.40))),
        ("kronos", kronos_res, float(settings.get("weight_kronos", 0.30))),
        ("gemini", gemini_res, float(settings.get("weight_gemini", 0.30))),
    ]

    votes = []
    active = []
    for name, res, raw_w in candidates:
        ok = isinstance(res, dict) and res.get("status") == "ok"
        if ok:
            sig = _norm_signal(res.get("signal") or res.get("decision"))
            conf = max(0.0, min(1.0, float(res.get("confidence", 0.5))))
            val = _DIR_MAP[sig]
            item = {
                "model": name,
                "active": True,
                "signal": sig,
                "direction": val,
                "confidence": round(conf, 3),
                "weight": round(raw_w, 3),
                "contribution": round(raw_w * val * conf, 4),
            }
            active.append(item)
        else:
            err = (res or {}).get("error") if isinstance(res, dict) else "disabled"
            item = {
                "model": name,
                "active": False,
                "signal": "N/A",
                "direction": 0.0,
                "confidence": 0.0,
                "weight": round(raw_w, 3),
                "contribution": 0.0,
                "reason": err or "not run",
            }
        votes.append(item)

    mode = str(settings.get("combine_mode", "weighted_score"))
    score_cut = float(settings.get("score_threshold", 0.25))
    min_active = int(settings.get("min_active_models", 1))

    if len(active) < min_active:
        return {
            "decision": "HOLD",
            "mode": mode,
            "score": 0.0,
            "score_threshold": score_cut,
            "active_count": len(active),
            "min_active_models": min_active,
            "votes": votes,
            "rationale": f"Only {len(active)} active model(s) (< required {min_active}); defaulting to HOLD.",
        }

    total_w = sum(v["weight"] for v in active)
    if total_w <= 1e-9:
        total_w = float(len(active))
        for v in active:
            v["norm_weight"] = 1.0 / total_w
    else:
        for v in active:
            v["norm_weight"] = round(v["weight"] / total_w, 4)

    weighted_score = sum(v["norm_weight"] * v["direction"] * v["confidence"] for v in active)
    long_votes = sum(1 for v in active if v["signal"] == "LONG")
    short_votes = sum(1 for v in active if v["signal"] == "SHORT")
    hold_votes = sum(1 for v in active if v["signal"] == "HOLD")

    if mode == "unanimous":
        if long_votes == len(active):
            decision = "LONG"
        elif short_votes == len(active):
            decision = "SHORT"
        else:
            decision = "HOLD"
        rationale = f"Unanimous mode: {long_votes}L / {short_votes}S / {hold_votes}H across {len(active)} active."
    elif mode == "majority_vote":
        needed = (len(active) // 2) + 1
        if long_votes >= needed:
            decision = "LONG"
        elif short_votes >= needed:
            decision = "SHORT"
        else:
            decision = "HOLD"
        rationale = f"Majority vote ({needed}/{len(active)}): {long_votes}L / {short_votes}S / {hold_votes}H."
    else:
        if weighted_score >= score_cut:
            decision = "LONG"
        elif weighted_score <= -score_cut:
            decision = "SHORT"
        else:
            decision = "HOLD"
        rationale = (
            f"Weighted score {weighted_score:+.3f} vs ±{score_cut:.2f} "
            f"({long_votes}L / {short_votes}S / {hold_votes}H across {len(active)} active)."
        )

    return {
        "decision": decision,
        "mode": mode,
        "score": round(weighted_score, 4),
        "score_threshold": score_cut,
        "active_count": len(active),
        "long_votes": long_votes,
        "short_votes": short_votes,
        "hold_votes": hold_votes,
        "votes": votes,
        "rationale": rationale,
    }
