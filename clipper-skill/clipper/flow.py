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


def export(j, out, include_failing=False, min_score=None):
    rep, plan = jload(j.p("report.json")), jload(j.p("plan.json"))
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
        else:
            skipped_clips.append({"id": c["id"], "issues": c["issues"]})
    summary = final_report(j)
    jsave(out / "metadata.json", {"clips": meta, "not_exported": skipped_clips, "run": rep.get("run"), "verdicts": summary})
    return meta, skipped_clips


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
    """render -> QC -> editor-critic polish -> export, using the options stored in the job."""
    J.run(j, "qc", log=log)
    if auto_polish:
        polish(j, log=log)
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
