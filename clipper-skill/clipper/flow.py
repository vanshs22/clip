"""One-shot workflows: `run` (recorded video) and `watch` (livestream). Everything an agent needs in a single call:
process -> render -> editor-critic polish -> export, with a final honest report. Live: record -> detect -> finalize -> the same pipeline."""
import json, os, shutil, signal, threading, time
from pathlib import Path
from . import critics as C, job as J, live
from .util import hms, jload, jsave, redact, skipped


def polish(j, rounds=C.MAX_ROUNDS, log=print):
    """critique -> apply mechanical fixes -> re-render, up to `rounds` times; ends with a final render + critique so the report matches the files."""
    for r in range(1, rounds + 1):
        J.run(j, "qc", log=lambda *_: None)
        C.run_critics(j)
        done, esc = C.apply_fixes(j)
        log(f"polish round {r}: applied {len(done)}")
        if not done:
            break
    J.run(j, "qc", log=lambda *_: None)
    C.run_critics(j)
    return C.summarize(j)


def export(j, out, include_failing=False, min_score=None, ids=None, gate=True, variants=()):
    rep, plan = jload(j.p("report.json")), jload(j.p("plan.json"))
    if j.opts.get("review") and gate:
        from . import stages
        stages.require(j, "done")  # the user said yes to clips, design, captions and the final video
    if j.opts.get("draft"):
        raise SystemExit("last render was a draft; render without --draft before exporting")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta, skipped_clips = [], []
    gate = {}
    if min_score is not None:  # opt-in: composite from scorecard.py (unassessed groups are left out, never counted as passing)
        from . import scorecard
        gate = {k["clip"]: k for k in scorecard.compute(j)}
    for c in rep["clips"]:
        if ids is not None and c["id"] not in ids:
            continue
        k = gate.get(c["id"])
        if k is not None and not ((k["composite"] or 0) >= min_score and not k["blockers"]):
            skipped_clips.append({"id": c["id"], "issues": c["issues"] + [f"score {k['composite']} < {min_score}" if not k["blockers"] else f"blockers: {k['blockers']}"]})
            continue
        if c["file"] and (c["pass"] or include_failing):
            shutil.copy(c["file"], out / Path(c["file"]).name)
            p = next(p for p in plan["clips"] if p["id"] == c["id"])
            from . import platforms
            ht = (p.get("judge") or {}).get("hook_type")
            meta.append({"file": Path(c["file"]).name, "title": p.get("title", ""), "social": {"title": (p.get("headline") if p.get("headline") not in (None, "auto") else None) or p.get("hook_text") or p.get("title", ""),
                         "description": (p.get("reason") or "")[:200], "hashtags": platforms.hashtags(p.get("title", ""), ht, j.opts.get("platform", "universal"))},
                         "start": c["start"], "end": c["end"], "text": p["text"], "score": c["score"],
                         "boundary_quality": c.get("boundary_quality"), "warnings": c.get("warnings", []), "issues": c["issues"]})
            if "nomusic" in variants and p.get("music"):  # the same clip without the music bed: the platform's own trending sound goes on in the app
                nm = J.render_variant(j, p, music=None)
                shutil.copy(nm, out / (Path(c["file"]).stem + "_nomusic.mp4"))
                meta[-1]["nomusic_file"] = Path(c["file"]).stem + "_nomusic.mp4"
        else:
            skipped_clips.append({"id": c["id"], "issues": c["issues"]})
    notes(j, out, meta, plan)
    summary = final_report(j)
    jsave(out / "metadata.json", {"clips": meta, "not_exported": skipped_clips, "run": rep.get("run"), "verdicts": summary})
    return meta, skipped_clips


def notes(j, out, meta, plan):
    """upload_notes.md: per clip, the music's licence (or that there is none), the check to run before posting, and the niche's trending sounds to add IN THE APP."""
    from . import music as MU
    tr = MU.load_trends()
    top = [f"{e.get('artist') + ' - ' if e.get('artist') else ''}{e['title']} ({e['uses']} videos)" for e in (tr or {}).get("sounds", [])[:5]]
    lines = ["# Upload notes", "", "Run the platform's own copyright check on every file BEFORE posting. If it flags the music, ask for a swap: `clipper music-swap JOB --claimed \"TITLE\"`.", ""]
    for m in meta:
        p = next((x for x in plan["clips"] if m["file"].startswith(f"clip_{x['id']:02d}")), None) or {}
        mu = p.get("music")
        lines += [f"## {m['file']}", f"- title: {m.get('social', {}).get('title', '')}", f"- hashtags: {' '.join(m.get('social', {}).get('hashtags', []))}"]
        if mu:
            lines.append(f"- music in the file: {mu.get('title')} | licence: {mu.get('license')} | source: {mu.get('source')}" + (f" | attribution: {mu['attribution']}" if mu.get("attribution") else "") + ("  (PLACEHOLDER bed)" if mu.get("placeholder") else ""))
            if "user-supplied" in str(mu.get("license", "")).lower():
                lines.append("- CLAIM RISK: user-supplied track, not cleared by this tool. Platform check before posting.")
        else:
            lines.append("- music in the file: none")
        if m.get("nomusic_file"):
            lines.append(f"- no-music version for adding a trending sound in the app: {m['nomusic_file']}")
        lines.append("")
    if top:
        lines += ["## Trending sounds in this niche (from the scout; add inside the app, where they are licensed)"] + [f"- {t}" for t in top] + [""]
    (Path(out) / "upload_notes.md").write_text("\n".join(lines), encoding="utf-8")


def final_report(j):
    """Honest end-of-job summary: how much the IDE model judged, local models, skipped features, per-clip critic verdicts (and what was NOT assessed)."""
    rep = jload(j.p("report.json"), {}) or {}
    try:
        verdicts = {cid: {k: v[k] for k in ("overall", "verdict", "assessed", "unassessed")} for cid, v in C.summarize(j).items()}
    except Exception:
        verdicts = {}
    return {"run": rep.get("run"), "clips_passing": sum(c["pass"] for c in rep.get("clips", [])), "clips_total": len(rep.get("clips", [])), "verdicts": verdicts}


def awaiting_judge(j):
    """True while the model has not scored the candidates yet (and there is something to score)."""
    plan = jload(j.p("plan.json"), {}) or {}
    return bool(plan.get("clips")) and not j.p("judgments.json").exists()


def run_video(src, root, clips=10, export_dir=None, auto_polish=True, log=print, judge=True, **opts):
    """judge=True (default): stop after selection until the IDE model has scored the candidates (`clipper judge JOB`, then re-run this same command).
    judge=False: unattended, local scoring only."""
    j = J.create(src, root, clips=clips, **opts)
    log(f"job {j.id}")
    J.run(j, "select", log=log)
    if judge and awaiting_judge(j):
        log("selected with LOCAL scores; waiting for the model to judge them")
        return j, {"state": "awaiting_judge", "job": j.id, "next": [f"clipper judge {j.id}   (read judge/packet.json, write a submission)", f"clipper judge {j.id} --submit FILE",
                                                                  f"clipper continue {j.id} --export DIR   (or --no-judge on the first command to skip scoring)"]}
    return finish(j, export_dir, auto_polish, log)


def finish(j, export_dir=None, auto_polish=True, log=print):
    """render -> QC -> editor-critic polish -> export, using the options stored in the job. In review mode (`--review`) nothing is exported here: the user
    approves each step first (`clipper stage JOB`), and `clipper export` is gated on all four approvals."""
    J.run(j, "qc", log=log)
    if auto_polish:
        polish(j, log=log)
    if j.opts.get("review"):
        log(f"review mode: rendered, not exported. Next: clipper stage {j.id}")
        return j, final_report(j)
    meta, bad = export(j, export_dir or j.p("export")) if export_dir is not False else ([], [])
    fr = final_report(j)
    log(f"exported {len(meta)} clips to {export_dir or j.p('export')}; {len(bad)} not exported (failing QC)")
    return j, fr


def watch_stream(src, out, clips=10, judge=True, style="auto", quality="high", auto_finalize=True, auto_polish=True, latency=8.0,
                 chat_file=None, channel=None, max_seconds=None, resume=False, log=print, warmup=10, pre=live.PRE, post=live.POST, stt=True, **opts):
    """Record + detect + (automatically) finalize + process + polish + export. No second command."""
    out = Path(out)
    sess = live.Session(out)
    stop = threading.Event()
    cancelled = threading.Event()

    def on_signal(signum, frame):  # Ctrl-C / SIGTERM: stop recording gracefully, then finalize as usual
        stop.set()
    for sg in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sg, on_signal)
        except ValueError:  # not the main thread (e.g. called from a test thread): the caller controls stop via the CANCEL file / max_seconds
            pass

    def watch_cancel():
        while not stop.is_set():
            if (out / "CANCEL").exists():
                cancelled.set()
                stop.set()
            time.sleep(1)
    threading.Thread(target=watch_cancel, daemon=True).start()
    try:
        if not (resume and sess.d.get("state") in ("finalizing", "processing", "recording", "waiting_for_stream")):
            chat_src = live.chat_source(src, channel, chat_file)
            live.monitor(src, out, chat_src, latency, True, log=log, max_seconds=max_seconds, stt=stt, warmup=warmup, pre=pre, post=post, stop_event=stop, session=sess)
        if cancelled.is_set():
            sess.set("cancelled")
            return None, {"state": "cancelled"}
        if not auto_finalize:
            return None, {"state": sess.d["state"], "next": f"clipper watch {src} --out {out} --resume"}
        fin = live.finalize(out)
        sess.set("processing", **fin)
        j, fr = run_video(fin["record"], out / "jobs", clips=clips, export_dir=out / "export", auto_polish=auto_polish, log=log, judge=judge, style=style, quality=quality,
                          chat=fin["chat"], live_events=fin["events"], **opts)
        if fr.get("state") == "awaiting_judge":
            sess.set("awaiting_judge", job=j.id, record=fin["record"], export=str(out / "export"))
            fr["next"] = [f"clipper judge {j.id}", f"clipper judge {j.id} --submit FILE", f"clipper continue {j.id} --export {out / 'export'}"]
            return j, fr
        sess.set("done", job=j.id, export=str(out / "export"))
        return j, fr
    except BaseException as e:
        sess.set("failed", error=redact(str(e))[:300])
        raise


def check(j, log=print):
    """The model's own review before the user is asked anything: render, run the automatic critics, apply mechanical fixes (max rounds), compute the
    scorecards, and record whether the clips PASS (composite >= 80, no blockers) AND the vision step is resolved (contact sheets viewed and submitted, or
    recorded as unavailable). Returns the record, also saved to checks.json together with a signature of the plan it was made for."""
    from . import scorecard, stages
    from .util import digest
    polish(j, log=log)
    cards = scorecard.compute(j)
    reps = C.load_reports(j)
    vision = "performed" if reps.get("vision") and reps["vision"].get("assessment") != "NOT PERFORMED" else "unavailable" if reps.get("vision_unavailable") else "pending"
    plan = jload(j.p("plan.json"))
    passed = bool(cards) and all(k["gate"] == "pass" for k in cards) and vision != "pending"
    nxt = []
    if vision == "pending":
        nxt.append(f"look at the clips: clipper critique {j.id} --packet, open every sheet, then --submit (or --unavailable WHY if you cannot view images), then clipper check {j.id} again")
    for k in cards:
        if k["gate"] != "pass":
            nxt.append(f"clip {k['clip']}: {k['gate']} composite={k['composite']} blockers={k['blockers']}: fix with clipper edit, or drop it")
    rec = {"passed": passed, "plan_sig": digest(plan["clips"]), "vision": vision, "clips": cards, "next": nxt}
    jsave(j.p("checks.json"), rec)
    return rec


def reel(j, out, top=6, per=10.0, max_s=75.0):
    """Highlight reel of the video: the best ~`per` seconds (around each clip's peak) of the top clips, in order of appearance in the source, joined into one vertical file.
    Built from the FINISHED renders (captions, framing and audio exactly as reviewed). -> (path, [clip ids]). Each clip keeps its own music bed: say so when you show it."""
    from . import render as R
    from .util import ffmpeg, probe, run
    plan, ren = jload(j.p("plan.json")), jload(j.p("render.json"), {}) or {}
    files = ren.get("files", {})
    best = sorted([c for c in plan["clips"] if not c.get("dropped") and files.get(str(c["id"]))], key=lambda c: -c.get("final_score", 0))[:top]
    best.sort(key=lambda c: c["final_start"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    segs, total, ids = [], 0.0, []
    for c in best:
        f = files[str(c["id"])]
        d = probe(f)["duration"]
        n = min(per, d, max_s - total)
        if n < 4:
            break
        mid = (c.get("peak", c["final_start"] + d / 2) - c["final_start"])
        a = max(0.0, min(d - n, mid - n * 0.4))
        seg = out / f"_reel_{c['id']:02d}.mp4"
        r = run([ffmpeg(), "-y", "-v", "error", "-ss", f"{a:.2f}", "-i", f, "-t", f"{n:.2f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(seg)], timeout=600)
        if r.returncode == 0 and seg.exists():
            segs.append(seg)
            ids.append(c["id"])
            total += n
    if not segs:
        raise SystemExit("no rendered clips to build a reel from: render first")
    lst = out / "_reel.txt"
    lst.write_text("".join(f"file '{s.resolve()}'\n" for s in segs))
    final = out / "highlight_reel.mp4"
    r = run([ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(final)], timeout=600)
    for s_ in segs:
        s_.unlink(missing_ok=True)
    lst.unlink(missing_ok=True)
    if r.returncode:
        raise SystemExit(f"could not join the reel: {(r.stderr or '')[-200:]}")
    jsave(out / "highlight_reel.json", {"clips": ids, "seconds": round(total, 1)})
    return str(final), ids
