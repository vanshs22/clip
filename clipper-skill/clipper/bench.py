"""Golden-set benchmark: does a change make selection and boundaries better? `clipper bench golden.json`.
golden.json: {"entries":[{"video": path, "transcript": path?, "chat": path?, "profile": "podcast",
                          "refs": [{"start": sec, "end": sec}, ...]}]}   refs = manually reviewed good clips."""
import json
from pathlib import Path
from . import job as J
from .util import jload, jsave


def _iou(a, b):
    i = min(a[1], b[1]) - max(a[0], b[0])
    return max(0.0, i) / (max(a[1], b[1]) - min(a[0], b[0]))


def edge_metrics(src, clips, words):
    """What the user cares about most, measured on the SOURCE audio at each planned cut: word_cut_rate = share of clips with speech-level energy right at
    either edge (a word cut in half); ending_complete_rate = share whose last word ends a sentence and is not an unanswered question; tail_seconds = mean
    silence/non-speech kept after the last word. Needs the source file; every metric is None when it cannot be read."""
    from . import boundaries as B, edges
    cut = done = 0
    tails, n = [], 0
    for c in clips:
        f = c.get("final_words")
        if not f or c.get("kind") == "event" or not words:
            continue
        n += 1
        last = words[f[1]]
        done += bool(B.END.search(last["w"])) and not B.QUESTION.search(last["w"])
        tails.append(max(0.0, c["final_end"] - last["e"]))
        bad = False
        for side, t in (("start", c["final_start"]), ("end", c["final_end"])):
            x = edges.pcm(src, max(0.0, t - 1.5), 3.0)
            bad = bad or (x is not None and edges.speech_at_edge(x, 16000, t - max(0.0, t - 1.5), side))
        cut += bad
    if not n:
        return {"word_cut_rate": None, "ending_complete_rate": None, "tail_seconds": None}
    return {"word_cut_rate": round(cut / n, 3), "ending_complete_rate": round(done / n, 3), "tail_seconds": round(sum(tails) / len(tails), 2)}


def score_plan(clips, refs, thr=0.5):
    """recall: refs matched by a selected clip (IoU >= thr). precision: selected clips that match a ref. start_err/end_err: mean abs seconds on matched.
    issue_rate: clips failing the boundary validator. incomplete_rate: clips that start/end mid-sentence. duplicates: selected pairs overlapping > 30%.
    missed: refs with no match. false_positives: selected clips matching no ref. boundary_quality: mean score."""
    hit, se, ee, matched = 0, [], [], set()
    for r in refs:
        best = max(clips, key=lambda c: _iou((c["final_start"], c["final_end"]), (r["start"], r["end"])), default=None)
        if best and _iou((best["final_start"], best["final_end"]), (r["start"], r["end"])) >= thr:
            hit += 1
            matched.add(id(best))
            se.append(abs(best["final_start"] - r["start"]))
            ee.append(abs(best["final_end"] - r["end"]))
    n = max(1, len(clips))
    inc = sum(1 for c in clips if {"starts_mid_sentence", "ends_mid_sentence", "truncates_word"} & set(c.get("issues") or []))
    dup = sum(1 for i, a in enumerate(clips) for b in clips[i + 1:] if _iou((a["final_start"], a["final_end"]), (b["final_start"], b["final_end"])) > 0.3)
    bq = [c["boundary_quality"] for c in clips if c.get("boundary_quality") is not None]
    return {"recall": round(hit / max(1, len(refs)), 3), "precision": round(len(matched) / n, 3), "start_err": round(sum(se) / len(se), 2) if se else None,
            "end_err": round(sum(ee) / len(ee), 2) if ee else None, "issue_rate": round(sum(bool(c.get("issues")) for c in clips) / n, 3),
            "incomplete_rate": round(inc / n, 3), "duplicates": dup, "missed": len(refs) - hit, "false_positives": len(clips) - len(matched),
            "boundary_quality": round(sum(bq) / len(bq), 3) if bq else None, "n_refs": len(refs), "n_clips": len(clips)}


def run(golden, root="clipper-bench", n=None):
    g, rows = jload(golden), []
    for e in g["entries"]:
        j = J.create(e["video"], root, clips=n or max(10, len(e["refs"]) * 2), mode="disabled", profile=e.get("profile", "auto"),
                     transcript=e.get("transcript"), chat=e.get("chat"), speakers="off")
        J.run(j, "select", log=lambda *_: None)
        plan = jload(j.p("plan.json"))["clips"]
        rows.append({"video": e["video"], "type": e.get("type", e.get("profile", "auto")), **score_plan(plan, e["refs"]),
                     **edge_metrics(jload(j.p("source.json"))["path"], plan, jload(j.p("transcript.json"))["words"])})
    by = {}
    for r in rows:
        by.setdefault(r["type"], []).append(r)
    cov = {t: {"videos": len(v), "refs": sum(x["n_refs"] for x in v)} for t, v in by.items()}
    jsave(Path(root) / "bench.json", {"rows": rows, "coverage": cov, "note": "Coverage is the truth: types with no row have NO human-labelled data."})
    return rows


def dataset(golden, root="clipper-bench", thr=0.3):
    """Candidate-level training rows for scripts/fit_weights.py: one row per candidate {profile, features: {signal: rank 0-1}, label: 1 if it overlaps a
    reference moment (IoU >= thr)}. Run with CLIPPER_EXCLUDE_SIGNALS=clips when the references came from viewer clips (the signal would predict its own label)."""
    g, rows = jload(golden), []
    for e in g["entries"]:
        j = J.create(e["video"], root, clips=10, mode="disabled", profile=e.get("profile", "auto"), transcript=e.get("transcript"), chat=e.get("chat"), speakers="off")
        J.run(j, "candidates", log=lambda *_: None)
        cd = jload(j.p("candidates.json"))
        for c in cd["candidates"]:
            lab = int(any(_iou((c["final_start"], c["final_end"]), (r["start"], r["end"])) >= thr for r in e["refs"]))
            rows.append({"profile": cd.get("profile", "auto"), "features": c.get("signals") or {}, "label": lab, "video": e["video"]})
    return rows
