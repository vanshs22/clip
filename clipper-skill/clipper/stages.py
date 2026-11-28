"""Review workflow: the user approves each step, in order, and nothing moves on without it.
clips -> design -> captions -> final.   State lives in JOB/approvals.json; an approval is tied to the plan it was given for (a hash of what that step
decided), so changing the clips after approval un-approves everything after it. `check` (the model's own review of rendered files) must have passed for the
current plan before a design/final approval can be recorded. Approvals are recorded only after the USER said yes: never record one on their behalf."""
import time
from .util import digest, jload, jsave

ORDER = ("clips", "design", "captions", "final")
SCOPE = {  # what each step decided: an approval is void when any of these change
    "clips": ("id", "final_start", "final_end", "dropped"),
    "design": ("zooms", "music", "sfx", "tighten", "layout", "regions", "pct", "swap"),
    "captions": ("caption", "headline", "progress"),
    "final": ("id",),
}


def _sig(plan, stage):
    keep = SCOPE[stage]
    return digest([{k: c.get(k) for k in keep} for c in plan["clips"] if not c.get("dropped") or stage == "clips"])


def load(j):
    return jload(j.p("approvals.json"), {}) or {}


def status(j):
    """-> {"stage": next stage needing approval or "done", "approved": [...], "stale": [...], "needs_check": bool}"""
    plan = jload(j.p("plan.json"))
    ap, done, stale = load(j), [], []
    for s in ORDER:
        a = ap.get(s)
        if a and plan and a["sig"] == _sig(plan, s) and not stale:
            done.append(s)
        else:
            if a:
                stale.append(s)
            break
    nxt = next((s for s in ORDER if s not in done), "done")
    chk = jload(j.p("checks.json"), {}) or {}
    return {"stage": nxt, "approved": done, "stale": stale, "check_passed": bool(plan and chk.get("passed") and chk.get("plan_sig") == digest(plan["clips"]))}


def approve(j, stage, note="", override_check=False):
    st = status(j)
    if stage not in ORDER:
        raise SystemExit(f"unknown step {stage!r}; steps: {', '.join(ORDER)}")
    if stage != st["stage"]:
        raise SystemExit(f"next step to approve is {st['stage']!r}, not {stage!r} (approved so far: {st['approved'] or 'none'}" + (f"; went stale: {st['stale']}" if st["stale"] else "") + ")")
    if stage in ("design", "final") and not st["check_passed"] and not override_check:
        raise SystemExit(f"the self-check has not passed for the current clips: run `clipper check {j.id}` (it reviews the rendered files, fixes what it can, and records the result) before asking for approval")
    plan = jload(j.p("plan.json"))
    ap = load(j)
    ap[stage] = {"sig": _sig(plan, stage), "at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "override_check": bool(override_check)}
    jsave(j.p("approvals.json"), ap)
    return status(j)


def require(j, stage):
    """Gate for commands that leave the machine (export): every step before `stage` must be approved; stage "done" = all four."""
    st = status(j)
    need = ORDER if stage == "done" else ORDER[:ORDER.index(stage)]
    miss = [s for s in need if s not in st["approved"]]
    if miss:
        raise SystemExit(f"review mode: step {miss[0]!r} is not approved (or went stale). Show it to the user and run `clipper approve {j.id} {miss[0]}` after they say yes.")


def resign(j, note=""):
    """After a change the USER asked for on already-approved work (a music swap after a copyright flag): re-sign the steps that were approved so they stay
    approved for the new plan. Only steps that were approved before are touched; nothing new is approved."""
    st, plan, ap = status(j), jload(j.p("plan.json")), load(j)
    for s_ in ORDER:
        if s_ in ap:
            ap[s_] = {**ap[s_], "sig": _sig(plan, s_), "note": (ap[s_].get("note", "") + f" | re-signed: {note}").strip(" |")}
    jsave(j.p("approvals.json"), ap)
