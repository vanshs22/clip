"""Stranger test: can someone who knows NOTHING about the stream retell the clip? A fresh reader (a sub-agent with no context) gets only what a scrolling viewer gets
(frames every second + the caption words) and answers three questions; the editor compares the retelling with the real story and applies the obstacle rule.
Idea from hubpost-clipper (MIT); the code is ours. Honest limit: the reader is a model, so this tests 'is it self-explanatory', not 'is it funny'."""
import json
from pathlib import Path

BRIEF = """You are a stranger scrolling short videos. You have never seen this stream, streamer or game.
You get one image (a frame every second of one short video, in order, time under each frame) and the words shown on screen as captions.
Answer from what you SEE and READ only. Do not guess names or games you cannot see. Do not grade the video and do not suggest edits.
A. What happens in this video? Two sentences.
B. What is the payoff, and at which second does it land?
C. What is the one thing that confused you or got in the way of understanding it? Say "nothing" if nothing did.
Reply as JSON: {"A": "...", "B": "...", "C": "..."}"""
FIXES = {"start_earlier": "the cause of the reaction is missing: start earlier (edit --start-sentences -1 or --start-shift)",
         "end_later": "the point is cut off: end later (edit --end-sentences 1 or --complete)",
         "end_earlier": "something opens and never closes, or the clip trails on: end earlier (edit --end-sentences -1)",
         "none": "no change needed"}
MAX_ROUNDS = 2


def build_packet(j, cid, clip_file, words_json, out_dir):
    """-> dict(paths) with the strip image, the words text and the brief. NO title, hook text field, context, streamer or game name is written."""
    from . import attention
    from .util import probe
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dur = probe(str(clip_file))["duration"]
    png = attention.strip(clip_file, dur, out / f"clip_{cid:02d}_blind.png", None)
    words = json.loads(Path(words_json).read_text()) if words_json and Path(words_json).exists() else []
    text = " ".join(f"[{w['s']:.0f}s] {w['w']}" if k % 8 == 0 else w["w"] for k, w in enumerate(words))
    (out / f"clip_{cid:02d}_blind.txt").write_text(text or "(no captions)")
    (out / "brief.md").write_text(BRIEF)
    return {"image": png, "words": str(out / f"clip_{cid:02d}_blind.txt"), "brief": str(out / "brief.md"), "duration": round(dur, 1)}


def validate_submission(sub):
    """sub = {"A","B","C","match": bool, "fix": one of FIXES}. -> list of errors (empty = ok)."""
    errs = [f"missing or empty {k}" for k in ("A", "B", "C") if not str(sub.get(k) or "").strip()]
    if not isinstance(sub.get("match"), bool):
        errs.append("match must be true/false: did the retelling (A and B) match what really happens?")
    if sub.get("fix") not in FIXES:
        errs.append(f"fix must be one of {sorted(FIXES)}")
    if sub.get("match") is False and sub.get("fix") == "none":
        errs.append("a failed retelling needs a fix from the obstacle (C)")
    return errs


def record(path, sub):
    """Append a round to the clip's blind record. -> the record with 'rounds', 'passed', 'verdict' (passed | retry | not_understood)."""
    p = Path(path)
    rec = json.loads(p.read_text()) if p.exists() else {"rounds": []}
    rec["rounds"].append({k: sub[k] for k in ("A", "B", "C", "match", "fix")})
    last = rec["rounds"][-1]
    fails = sum(1 for r in rec["rounds"] if not r["match"])
    rec["passed"] = bool(last["match"])
    rec["verdict"] = "passed" if last["match"] else ("not_understood" if fails >= MAX_ROUNDS else "retry")
    rec["next"] = None if rec["passed"] else (FIXES[last["fix"]] if rec["verdict"] == "retry" else "two failed rounds: drop this clip or say it needs context")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec
