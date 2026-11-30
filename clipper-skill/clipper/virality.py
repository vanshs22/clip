"""Virality score 0-100 per candidate clip: an ESTIMATE of how likely a stranger is to stop, watch to the end and share, from what was measured and judged.
It is not a prediction and is not calibrated on view counts (no such data here): use it to rank and to stop weak clips, not to promise results.
virality = 0.55 judge (hook .25 payoff .20 emotion .20 shareability .20 value .15) + 0.20 evidence (signal strength over the video's own baseline)
         + 0.10 audience (chat / viewer clips, when present) + 0.15 completeness (boundary quality); multiplied down by judge flags, a weak hook or an
unfinished ending. Unjudged clips are capped at 60: the local score alone is never enough to move forward."""
from . import judge as JG

MIN_VIRALITY = 65
UNJUDGED_CAP = 60
CLAIM_PENALTY = 0.85  # x virality when story.proof == 'claimed'
STORY_PENALTY = 0.8   # x virality for a judged clip whose judge gave no valid `story`


def _ev(c):
    z = c.get("evidence")
    return 0.0 if z is None else max(0.0, min(1.0, (z - 1.0) / 6.0))  # z 1 -> 0, z 7+ -> 1


def score(c):
    """-> {"virality": int, "parts": {...}, "why": [str]}; c is a plan clip (or candidate) dict."""
    j = c.get("judge")
    parts = {"judge": JG.total(j) if j else min(c.get("score", 0.0), 0.6), "evidence": _ev(c), "audience": max((c.get("signals") or {}).get("chat", 0), (c.get("signals") or {}).get("clips", 0)),
             "complete": c.get("boundary_quality", 1.0) if c.get("boundary_quality") is not None else 1.0}
    v = 0.55 * parts["judge"] + 0.20 * parts["evidence"] + 0.10 * parts["audience"] + 0.15 * parts["complete"]
    why = []
    if j and j.get("hook", 10) < 5:
        v *= 0.85
        why.append("weak hook (<5): opening does not earn the scroll")
    if j and not c.get("story") and c.get("kind") != "event":  # a viewer must be able to retell it: hook, payoff, and ONE specific wow (judge `story`); loud nothing is not a story
        v *= STORY_PENALTY
        why.append("no story: no stated hook / payoff / wow a viewer could retell")
    if j and (c.get("story") or {}).get("proof") == "claimed":  # the payoff is only SAID, the picture cannot prove it
        v *= CLAIM_PENALTY
        why.append("payoff is only claimed in words: the viewer cannot see it")
    if j and j.get("end_ok") is False and not c.get("judge_fixed_edges"):
        v *= 0.85
        why.append("ending judged unfinished")
    if j and j.get("standalone") is False:
        v *= 0.85
        why.append("needs earlier context")
    for f in c.get("flags") or []:
        if f in ("sensitive", "misleading_cut", "copyright_music"):
            v *= 0.85
            why.append(f"flag: {f}")
    if c.get("weak_evidence"):
        why.append("no signal clearly above this video's baseline")
    out = round(100 * v)
    if not j:
        out = min(out, UNJUDGED_CAP)
        why.append("not judged yet (capped at 60)")
    return {"virality": out, "parts": {k: round(x, 2) for k, x in parts.items()}, "why": why}


def rank(clips, minimum=MIN_VIRALITY):
    """-> [{"id", "virality", "advance": bool, ...}] best first. `advance` = virality >= minimum, judged, and no blocking issue on the clip."""
    rows = []
    for c in clips:
        if c.get("dropped"):
            continue
        s = score(c)
        blocked = [i for i in c.get("issues") or [] if i in ("ends_mid_sentence", "starts_mid_sentence", "truncates_word", "too_long")]
        rows.append({"id": c["id"], "title": c.get("title", ""), "start": c["final_start"], "end": c["final_end"], **s, "blocked_by": blocked, "advance": s["virality"] >= minimum and "judge" in c and not blocked})
    return sorted(rows, key=lambda r: -r["virality"])
