"""Per-clip scorecard: ONE number the agent team and the user can gate on, built only from what was measured or looked at.
composite = 0.30 retention + 0.25 cut/ending + 0.15 captions/framing + 0.15 audio + 0.15 moment, renormalised over the groups that were assessed
(a group nobody assessed is listed as not assessed and left out, never counted as 0 or as a pass)."""
from . import critics as C, judge as JG
from .util import jload, jsave

GROUPS = {"retention": (.30, ("story", "pace", "vision")), "cut_ending": (.25, ("cut",)), "captions_framing": (.15, ("captions", "framing", "frames")),
          "audio": (.15, ("audio",)), "moment": (.15, ())}
EDGE_PENALTY = 20  # a probable cut word is the one defect the user said must never ship
MIN_SCORE = 80


def _group_score(reps, cid, names):
    vals = []
    for n in names:
        r = reps.get(n)
        if not r or r.get("assessment") == "NOT PERFORMED":
            continue
        cl = r["clips"].get(str(cid))
        if cl:
            vals.append(cl["score"])
    return round(sum(vals) / len(vals)) if vals else None


def card(j, c, reps, qc_clip):
    """One clip: groups, composite, blockers, and what was not assessed."""
    g = {k: _group_score(reps, c["id"], names) for k, (_, names) in GROUPS.items() if names}
    jd = c.get("judge")
    g["moment"] = round(100 * (JG.total(jd) if jd else min(1.0, c.get("final_score", 0)))) if (jd or "final_score" in c) else None
    warns = (qc_clip or {}).get("warnings", [])
    edge = [w for w in warns if w.startswith("edge_speech_")]
    if edge and g["cut_ending"] is not None:
        g["cut_ending"] = max(0, g["cut_ending"] - EDGE_PENALTY * len(edge))
    findings = [f for r in reps.values() for f in (r["clips"].get(str(c["id"])) or {}).get("findings", [])]
    blockers = [f"{f['code']}: {f['problem']}" for f in findings if f["severity"] == "blocker"] + list((qc_clip or {}).get("issues", []))
    use = {k: v for k, v in g.items() if v is not None}
    tot = sum(GROUPS[k][0] for k in use)
    comp = round(sum(GROUPS[k][0] * v for k, v in use.items()) / tot) if tot else None
    return {"clip": c["id"], "composite": comp, "groups": g, "not_assessed": sorted(k for k, v in g.items() if v is None), "blockers": blockers,
            "warnings": warns, "gate": "not_assessed" if comp is None else "pass" if comp >= MIN_SCORE and not blockers else "fail"}


def compute(j, write=True):
    plan, rep = jload(j.p("plan.json")), jload(j.p("report.json"), {}) or {}
    reps, qc = C.load_reports(j), {c["id"]: c for c in rep.get("clips", [])}
    cards = [card(j, c, reps, qc.get(c["id"])) for c in plan["clips"] if not c.get("dropped")]
    if write:
        for k in cards:
            jsave(j.p("scorecards", f"clip_{k['clip']:02d}.json"), k)
    return cards
