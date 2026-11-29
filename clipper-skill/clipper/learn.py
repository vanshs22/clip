"""Self-learning from our own work, kept in ~/.clipper/memory.json (no secrets). After a job, `record` stores per clip what we made and what the USER did with it
(approved, dropped, which chat edits they asked for). `priors` turns that into counts per niche; a prior is only reported with n >= MIN_N. Priors are SHOWN and suggested,
never silently applied. `outcomes` (views / % viewed from the user) are stored too and shown beside predictions."""
import json
import os
from pathlib import Path

MIN_N = 5


def path():
    return Path(os.environ.get("CLIPPER_MEMORY") or Path.home() / ".clipper" / "memory.json")


def load():
    try:
        return json.loads(path().read_text())
    except (OSError, ValueError):
        return {"clips": [], "outcomes": []}


def save(db):
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(db, indent=1, ensure_ascii=False))


def record(job_id, niche, clips, approved_ids=(), edits=None):
    """clips: plan clips. approved_ids: ids the user approved. edits: {clip_id: [edit op names the user asked for]}. Replaces earlier records of the same job. -> number stored."""
    db = load()
    db["clips"] = [c for c in db["clips"] if c.get("job") != job_id]
    for c in clips:
        j = c.get("judge") or {}
        db["clips"].append({"job": job_id, "clip": c["id"], "niche": niche, "style": (c.get("caption") or {}).get("style") or "auto", "layout": c.get("layout"), "hook_type": j.get("hook_type"),
                            "length": round(c["final_end"] - c["final_start"], 1), "cold_open": bool(c.get("cold_open")), "virality": c.get("virality"), "approved": c["id"] in set(approved_ids) if approved_ids else None,
                            "dropped": bool(c.get("dropped")), "edits": sorted(set((edits or {}).get(c["id"], [])))})
    save(db)
    return len([c for c in db["clips"] if c.get("job") == job_id])


def record_outcome(job_id, clip, views=None, avg_viewed=None, shares=None):
    db = load()
    db["outcomes"] = [o for o in db["outcomes"] if (o["job"], o["clip"]) != (job_id, clip)] + [{"job": job_id, "clip": clip, "views": views, "avg_viewed": avg_viewed, "shares": shares}]
    save(db)


def priors(niche=None, min_n=MIN_N):
    """-> {"style": {name: {"n": total, "approved": k, "rate": k/n}}, "layout": {...}, "hook_type": {...}, "edits_asked": {op: count}} for entries whose n >= min_n; the rest are omitted
    (no learning from tiny samples)."""
    rows = [c for c in load()["clips"] if (niche is None or c.get("niche") == niche) and c.get("approved") is not None]
    out = {}
    for field in ("style", "layout", "hook_type"):
        agg = {}
        for c in rows:
            v = c.get(field)
            if v:
                a = agg.setdefault(v, {"n": 0, "approved": 0})
                a["n"] += 1
                a["approved"] += bool(c["approved"])
        out[field] = {k: {**a, "rate": round(a["approved"] / a["n"], 2)} for k, a in agg.items() if a["n"] >= min_n}
    asked = {}
    for c in rows:
        for e in c.get("edits") or []:
            asked[e] = asked.get(e, 0) + 1
    out["edits_asked"] = {k: v for k, v in sorted(asked.items(), key=lambda kv: -kv[1]) if v >= min_n}
    out["n_clips"] = len(rows)
    return out
