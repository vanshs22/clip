"""Viral card: for every clip, the evidence for and against it, a SEPARATE critic's verdict, a pairwise tournament among the best, and one ship/revise/drop decision.
It is an ESTIMATE until `outcomes import` has real numbers; the card says so. Pure logic + small JSON files in JOB/review/viral/; the critic and the pairwise reader are sub-agents
the editor starts with ONLY the packet (never the judge's conversation), so the person who picked a clip is not the only one who scored it."""
import json
from pathlib import Path

from . import virality

CRITIC_FIELDS = ("veto", "top_risk", "hook_2s", "would_share", "score")
MIN_CRITIC = 6.0      # critic score (0-10) below this = revise
MAX_PAIR = 5


def _rec(j, name, cid):
    p = Path(j.p("review", "viral", f"{name}_{cid:02d}.json"))
    return json.loads(p.read_text()) if p.exists() else None


def decide(v, opening, blind, critic, verify=None, pair_rank=None):
    """-> (decision, reasons). decision: ship | revise | drop | needs_critic. v = virality dict, opening = [(sev, code, ...)], blind/critic/verify = records or None."""
    why = []
    blockers = [o for o in opening if o[0] == "blocker" or o[1] == "slow_open"]
    if v["virality"] < virality.MIN_VIRALITY:
        why.append(f"estimated virality {v['virality']} < {virality.MIN_VIRALITY}")
    if blockers:
        why += [f"opening: {b[1]}" for b in blockers]
    if blind is not None and not blind.get("passed"):
        why.append(f"stranger test {blind.get('verdict')}: {blind.get('next')}")
    if verify and verify.get("captions", {}).get("assessable") and (verify["captions"].get("median") or 0) and abs(verify["captions"]["median"]) > 0.25:
        why.append(f"captions {verify['captions']['median']:+.2f}s off the audio")
    if critic is None:
        return ("needs_critic" if not why else "revise"), why + ([] if why else ["no separate critic has reviewed it yet"])
    if critic.get("veto"):
        why.append("critic veto: " + str(critic.get("top_risk")))
    if float(critic.get("score", 0)) < MIN_CRITIC:
        why.append(f"critic score {critic.get('score')} < {MIN_CRITIC}")
    if not critic.get("would_share"):
        why.append("critic would not share it")
    if critic.get("hook_2s") in (False, "no"):
        why.append("critic: the first 3 s give no reason to stay")
    if why:
        return ("drop" if critic.get("veto") and v["virality"] < virality.MIN_VIRALITY else "revise"), why
    return "ship", ["passed the estimate, the opening test, the stranger test and a separate critic"] + ([f"won the pairwise round (rank {pair_rank})"] if pair_rank else [])


def validate_critic(sub):
    errs = [f"missing {k}" for k in CRITIC_FIELDS if k not in sub]
    if "score" in sub and not (isinstance(sub["score"], (int, float)) and 0 <= sub["score"] <= 10):
        errs.append("score must be 0-10")
    for k in ("veto", "would_share"):
        if k in sub and not isinstance(sub[k], bool):
            errs.append(f"{k} must be true/false")
    return errs


def tournament(pairs):
    """pairs: [{"a": id, "b": id, "winner": id}] -> ids ranked by wins (ties keep the lower id first)."""
    wins = {}
    for p in pairs:
        wins.setdefault(p["a"], 0)
        wins.setdefault(p["b"], 0)
        wins[p["winner"]] += 1
    return sorted(wins, key=lambda i: (-wins[i], i))


def critic_packet(c, strip_png, words_text, dur=None):
    """Text for the critic sub-agent: facts only, no judge reasoning, and an instruction to try to reject."""
    dur = dur or (c["final_end"] - c["final_start"])  # the RENDERED length when known: --tighten / skips / cold open change it
    return (f"You are a skeptical editor for short-form video. Your job is to find reasons this clip will FAIL. Do not be polite.\n"
            f"Clip length {dur:.0f}s. Image: one frame per second (first 3 s every 0.25 s): {strip_png}\nWords on screen: {words_text}\n"
            f"Headline on screen: {(c.get('hook_text') or c.get('title') or '(none)') if c.get('headline') in (True, 'auto') else (c.get('headline') or '(none)')}\n"
            f"Answer as JSON: {{\"veto\": bool (true if it should not be posted), \"top_risk\": \"the single biggest reason it fails\", \"hook_2s\": bool (does the first 3 s give a stranger "
            f"a reason to keep watching), \"would_share\": bool (would you send it to a friend), \"score\": 0-10}}")
