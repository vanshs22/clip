"""clipper CLI: the single agent-facing interface (MCP/HTTP wrappers call these same commands)."""
import argparse, importlib, importlib.util, json, os, shutil, sys
from pathlib import Path
from . import boundaries as B, captions as CAP, job as J, layouts as LAY, render as R
from .util import ffmpeg, hms, probe, jload, jsave, safe_path, validate_source

ROOT = os.environ.get("CLIPPER_JOBS", "clipper-jobs")
STYLE_CHOICES = ["auto", *CAP.PRESETS, *CAP.ALIASES, "custom", "none"]  # auto = chosen per clip (captions.auto_style)  # aliases = names other clippers use (default, pop, clean, minimal, podcast)
LAYOUT_CHOICES = ["fill", "fit", *LAY.LAYOUTS]
PROFILE_CHOICES = ["podcast", "interview", "gaming", "irl", "comedy", "sports", "auto"]
HELP = {
    "ingest": ("download/inspect the source", "clipper run SRC --export DIR"),
    "transcribe": ("local Whisper (resumable per 20-min chunk)", "pass --transcript words.json to skip"),
    "signals": ("audio/visual/speech/chat/heatmap series", "pass --chat chat.jsonl when you have chat"),
    "candidates": ("fuse signals, snap boundaries, dedupe (event-only clips for speech-free highlights)", ""),
    "select": ("rank candidates (local score + the IDE model's judgments), write plan.json", "run `clipper judge JOB` so the model scores them; REVIEW plan.json; fix with `clipper edit`"),
    "speakers": ("whole-video active-speaker map (cached)", "--speakers off to skip"),
    "render": ("ffmpeg per clip (cached per clip)", "use --draft for a quick 540x960 look first"),
    "qc": ("boundary/size/audio/black-frame/frozen/decode checks", "`clipper polish JOB` fixes mechanical issues"),
}


def load_config():
    """Defaults from ./clipper.toml or ~/.config/clipper/config.toml (Python 3.11+). Environment/CLI always win. Never holds secrets."""
    try:
        import tomllib
    except ImportError:
        return {}
    for p in (Path("clipper.toml"), Path.home() / ".config" / "clipper" / "config.toml"):
        if p.is_file():
            try:
                return {k.replace("-", "_"): v for k, v in tomllib.loads(p.read_text()).items() if "key" not in k}
            except Exception as e:
                print(f"ignoring unreadable config {p}: {e}", file=sys.stderr)
    return {}


from .platforms import CHOICES as PLATFORM_CHOICES
COMMON = ("clips", "profile", "style", "model", "chat", "cookies", "transcript", "draft", "upscale", "speakers",
          "quality", "style_file", "logo", "fade", "fast", "chat_full", "platform", "review", "lite", "transcript_source", "windows")


def opts_of(a):
    return {k: getattr(a, k, None) for k in COMMON if getattr(a, k, None) is not None and not (k in ("draft", "fade", "fast", "chat_full", "review", "lite") and getattr(a, k) is False)}


def get(a):
    j = J.Job(ROOT, a.job)
    if not j.p("job.json").exists():
        sys.exit(f"no job {a.job} in {ROOT}")
    return j


def cmd_process(a):
    j = J.create(a.src, ROOT, **opts_of(a))
    if a.force_from:
        j.invalidate(a.force_from)
    nxt = J.run(j, a.stop_after)
    print(f"job {j.id}  next={nxt or 'complete'}  ->  clipper status {j.id}")


def cmd_run(a):
    """Recorded video, start to finish: process -> render -> editor-critic polish -> export. No questions, sensible defaults."""
    from . import flow
    o = opts_of(a)
    o.pop("clips", None)
    j, fr = flow.run_video(a.src, ROOT, clips=a.clips or 0, export_dir=a.export or None,
                           auto_polish=not a.no_polish, judge=not a.no_judge, **o)
    print(json.dumps({"job": j.id, **fr}, indent=1))


def cmd_watch(a):
    """Livestream, start to finish: record, detect, finalize automatically, process, polish, export."""
    from . import flow
    o = opts_of(a)
    o.pop("clips", None)
    j, fr = flow.watch_stream(a.src, a.out, clips=a.clips or 10, auto_finalize=not a.no_finalize, auto_polish=not a.no_polish, latency=a.latency, chat_file=a.chat_file,
                              channel=a.channel, max_seconds=a.max_seconds, resume=a.resume, warmup=a.warmup_bins, pre=a.pre, post=a.post, stt=not a.no_stt, judge=not a.no_judge, **o)
    print(json.dumps({"job": j.id if j else None, **fr}, indent=1))


def cmd_judge(a):
    """Model-in-the-loop scoring. No provider call is made: the IDE model reads the packet and writes the submission."""
    from . import judge as JG, ingest, score as SC
    j = get(a)
    if not j.done("candidates"):
        sys.exit(f"no candidates yet: clipper process {j.opts['src']!r} --stop-after candidates")
    pk_path = j.p("judge", "packet.json")
    if a.reset:  # start the judging over: forget the scores AND the per-clip edits (drops, captions, layouts) carried over from earlier sessions
        for f in ("judgments.json", "plan.prev.json"):
            j.p(f).unlink(missing_ok=True)
        j.invalidate("select")
        j.p("plan.prev.json").unlink(missing_ok=True)  # invalidate() snapshots the plan for carry-over: that snapshot is exactly what --reset must not keep
        J.run(j, "select", log=lambda *_: None)
        print("judgments and carried-over edits cleared; candidates re-ranked with local scores only")
        return
    if a.order:  # head-to-head ranking of the finalists: {"order": [key, ...]} best first
        pk = jload(pk_path)
        if not pk:
            sys.exit(f"no packet: run `clipper judge {j.id}` first")
        try:
            keys, errs = JG.validate_order(json.loads(Path(a.order).read_text()), pk)
        except (OSError, json.JSONDecodeError) as e:
            sys.exit(f"order file unreadable: {e}")
        if errs:
            sys.exit("REJECTED: " + "; ".join(errs))
        cur = JG.load(j.p("judgments.json"))
        cur["__order__"] = keys
        jsave(j.p("judgments.json"), cur)
        j.invalidate("select")
        J.run(j, "select", log=lambda *_: None)
        print(f"ranking of {len(keys)} finalists applied (weight {JG.ORDER_W:.0%} of the final score)")
        return
    if a.submit:
        pk = jload(pk_path)
        if not pk:
            sys.exit(f"no packet: run `clipper judge {j.id}` first")
        f = Path(a.submit)
        if not f.is_file() or f.stat().st_size > 2_000_000:
            sys.exit("submission must be a JSON file under 2 MB")
        try:
            sub = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            sys.exit(f"submission is not valid JSON: {e}")
        items, errs = JG.validate(sub, pk)
        for e in errs:
            print("REJECTED:", e)
        if not items:
            sys.exit("nothing accepted: fix the items above and resubmit")
        JG.merge(j.p("judgments.json"), items)
        j.invalidate("select")
        J.run(j, "select", log=lambda *_: None)  # instant: the plan now reflects your scores, so captions/layouts can be reviewed before rendering
        plan = jload(j.p("plan.json"))
        left = [c["key"] for c in pk["candidates"] if c["key"] not in JG.load(j.p("judgments.json"))]
        print(f"accepted {len(items)}/{len(pk['candidates'])}; unjudged: {left or 'none'}")
        for c in plan["clips"]:
            print(f"  clip {c['id']}  {hms(c['final_start'])}-{hms(c['final_end'])}  score {c['final_score']:.2f}  {c.get('title', '')[:60]}")
        print(f"NEXT: review captions (clipper captions {j.id} N) and layouts (clipper layout {j.id} N), then clipper continue {j.id} --export DIR")
        return
    src, cd = jload(j.p("source.json")), jload(j.p("candidates.json"))
    words = jload(j.p("transcript.json"))["words"]
    chat = ingest.load_chat(src["chat"]) if src.get("chat") else []
    pk = JG.packet(words, cd["candidates"], SC.clip_count(src.get("orig_duration") or src["info"]["duration"], j.opts.get("clips")), j.id, chat, cd.get("profile"), jload(j.p("signals.json"), {}) or {})
    jsave(pk_path, pk)
    # gaming/sports/event candidates and unreliable transcripts are judged WITH frames by default: the words are the weakest evidence there (use --no-frames to skip)
    want_frames = a.frames or (not a.no_frames and (cd.get("profile") in ("gaming", "sports") or any(c.get("kind") == "event" or c.get("frames_first") for c in pk["candidates"])))
    if want_frames:
        from . import extras
        for c in pk["candidates"]:
            c["frames"] = extras.frame_strip(src["path"], c["start"], c["end"], j.p("judge", f"{c['key']}.png"), label=f"KEY {c['key']}  {hms(c['start'])}-{hms(c['end'])}")
        pk["frame_sheets"] = extras.contact_sheets([c.get("frames") for c in pk["candidates"]], j.p("judge"))  # 5 labelled rows per image, in rank order
        jsave(pk_path, pk)
    print(json.dumps({"packet": str(pk_path), "candidates": len(pk["candidates"]), "frame_sheets": pk.get("frame_sheets"), "rubric": list(JG.RUBRIC), "next": f"read the packet, write {{\"results\":[...]}} to a file, then: clipper judge {j.id} --submit FILE"}, indent=1))


def cmd_captions(a):
    """Show a clip's captions (words with transcript indices) or apply the model's edits: fix text, emphasis words, emoji. Only that clip re-renders."""
    from . import captions as CAP
    j = get(a)
    plan, words = jload(j.p("plan.json")), jload(j.p("transcript.json"))["words"]
    c = next((c for c in plan["clips"] if c["id"] == a.clip), None)
    if c is None:
        sys.exit(f"no such clip {a.clip}")
    if a.preview_styles is not None:  # the user picks a look from THEIR clip: one sheet, several styles, numbered
        from . import stylepreview
        out = a.preview_styles or str(j.p("preview", f"styles_clip_{a.clip}.png"))
        png, shown = stylepreview.sheet(j, c, words, out, a.styles.split(",") if a.styles else None)
        print(f"{png}\nstyles shown, in order: {shown}\nOpen the image, show it to the user, and ask which one. Then: clipper edit {j.id} {a.clip} --captions NAME")
        return
    ops = {}
    if a.set:
        f = Path(a.set)
        if not f.is_file() or f.stat().st_size > 500_000:
            sys.exit("edits must be a JSON file under 500 KB")
        try:
            ops["caption_edits"] = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            sys.exit(f"edits file is not valid JSON: {e}")
    if a.clear:
        ops["caption_edits"] = {}
    if a.emoji:
        ops["caption_emoji"] = a.emoji == "on"
    if a.emphasis:
        ops["caption_emphasis"] = a.emphasis == "on"
    if ops:
        c = J.edit_clip(j, a.clip, ops)
        print(f"clip {a.clip}: captions updated -> clipper render {j.id}   (or clipper continue {j.id})")
    sname = CAP.effective_style(c["caption"].get("style") or j.opts.get("style"), plan.get("profile") or "", c, bool((jload(j.p("speakers.json"), {}) or {}).get("reliable")))
    st = CAP.style(sname, j.opts.get("style_file"))
    f0, f1 = c["final_words"]
    cw = [dict(words[i], i=i) for i in range(f0, f1 + 1)]
    pw = CAP.prepare(cw, st, c["caption"])
    print(json.dumps({"clip": a.clip, "style": sname, "auto": (c["caption"].get("style") or j.opts.get("style") or "auto") == "auto", "word_range": [f0, f1], "edits": c["caption"].get("edits", {}),
                      "emphasis": [w["i"] for w in pw if w["_em"]], "auto_emoji": [{"t": e["t"], "emoji": Path(e["file"]).stem} for e in CAP.emoji_events(cw, c["final_start"], st, c["caption"], c["final_end"] - c["final_start"])],
                      "text": " ".join(f"[{w['i']}]{w['w']}" for w in cw), "emoji_names": sorted(CAP.EMOJI),
                      "edit_format": {"text": {"<idx>": "fixed word"}, "emphasis": ["<idx>"], "unemphasis": ["<idx>"], "emoji": [{"word": "<idx>", "emoji": "fire", "dur": 1.4}], "no_emoji": ["<idx>"]}}, indent=1))


def cmd_layout(a):
    """Layout for one clip, with the user in the loop: (no flags) frame with a 10% grid + options; --propose NAME + boxes -> preview image; --approve applies it
    (ONLY after the user said yes); --reject discards it."""
    j = get(a)
    plan, src = jload(j.p("plan.json")), jload(j.p("source.json"))
    c = next((c for c in plan["clips"] if c["id"] == a.clip), None)
    if c is None:
        sys.exit(f"no such clip {a.clip}")
    t = (c["final_start"] + c["final_end"]) / 2
    d = j.p("layout")
    if a.approve or a.reject:
        J.edit_clip(j, a.clip, {"layout_approve": True} if a.approve else {"layout_reject": True})
        print(("approved: layout is now " + str(jload(j.p("plan.json"))["clips"][a.clip - 1]["layout"]) + f" -> clipper continue {j.id}") if a.approve else "proposal discarded")
        return
    if a.propose:
        regions = {k: getattr(a, k) for k in LAY.REGIONS if getattr(a, k)}
        try:
            boxes = {k: LAY.parse_box(v) for k, v in regions.items()}
        except ValueError as e:
            sys.exit(str(e))
        if a.auto_cam and "cam" not in boxes:
            from . import webcam
            det = webcam.detect(src["path"], src["info"])
            if not det:
                sys.exit("no webcam found automatically (needs opencv + the face model, and a small face that stays in one place): give --cam x,y,w,h from the grid frame")
            boxes["cam"] = det["box"]
            print(f"auto webcam box {det['box']} (seen in {det['hits']}/{det['frames']} frames): check the preview before approving")
            adv = webcam.advice(det["box"], src["info"]["width"])
            print(("WARNING: " if adv["split_upscale"] > 1.8 and a.propose in webcam.BIG_STRIP else "note: ") + adv["advice"], file=sys.stderr)
        elif boxes.get("cam") and a.propose in webcam_BIG():   # an explicit --cam box gets the same sharpness advice (and the --cam-sr option)
            from . import webcam
            adv = webcam.advice(boxes["cam"], src["info"]["width"])
            print(("WARNING: " if adv["split_upscale"] > 1.8 else "note: ") + adv["advice"] + (" Or keep this layout and try `edit --cam-sr on` (slow on CPU)." if adv["split_upscale"] > 1.8 else ""), file=sys.stderr)
        pr = {"layout": a.propose, "regions": boxes or None, "pct": a.layout_pct, "swap": bool(a.swap) or None, "filler": str(Path(a.filler).resolve()) if a.filler else None, "reason": a.reason}
        if a.propose in LAY.LAYOUTS:
            miss = LAY.missing(a.propose, boxes, pr["filler"])
            if miss:
                sys.exit(f"layout {a.propose} still needs: {miss} (boxes are x,y,w,h fractions of the SOURCE frame; read them off the grid frame)")
        pr["card"] = a.card
        lay = {"regions": boxes, "pct": a.layout_pct, "swap": a.swap} if a.propose in LAY.LAYOUTS else None
        card = ((a.card or c.get("hook_text") or c.get("title")) if a.propose in LAY.CARD else None)
        if a.propose in LAY.CARD and not card:
            sys.exit("a card layout needs text: --card 'TEXT' (or judge the clip first so it has a title/hook_text)")
        pip = None
        if a.propose == "speaker_pip":  # needs the two people: run the (cached) framing pass now
            cuts = (jload(j.p("signals.json"), {}) or {}).get("cuts", [])
            R.plan_framing(src["path"], c, R.shot_cuts(c["final_start"], c["final_end"], cuts), src["info"], jload(j.p("speakers.json"), {}))
            jsave(j.p("plan.json"), plan)
            if not c.get("pair_auto"):
                sys.exit("speaker_pip needs two people visible in this clip and none were found: use fill, or split with boxes")
            pip = tuple(c["pair_auto"])
        png = R.preview_frame(src["path"], src["info"], t, a.propose, d / f"clip_{a.clip}_proposal.png", lay=lay, filler=pr["filler"], card=card, pip=pip)
        J.edit_clip(j, a.clip, {"layout_proposal": pr})
        print(json.dumps({"proposal": pr, "preview": png, "NEXT": f"SHOW the user {png} and ask. If yes: clipper layout {j.id} {a.clip} --approve ; if no: --reject"}, indent=1))
        return
    grid = R.preview_frame(src["path"], src["info"], t, "fill", d / f"clip_{a.clip}_grid.png", grid=True)
    spk = (jload(j.p("speakers.json"), {}) or {})
    rec = LAY.recommend((plan.get("profile") or ""), src["info"]["width"] / max(1, src["info"]["height"]), 2 if c.get("split_auto") else None)
    from . import webcam
    cam = webcam.detect(src["path"], src["info"]) if src["info"]["width"] / max(1, src["info"]["height"]) > 9 / 16 + 0.01 else None
    if cam:
        cam.update(webcam.advice(cam["box"], src["info"]["width"]))
    print(json.dumps({"clip": a.clip, "current": c.get("layout"), "proposal": c.get("layout_proposal"), "grid_frame": grid, "recommended_by_local_rules": rec, "webcam_detected": cam,
                      "layouts": {k: {"needs": list(v[1]), "what": v[2]} for k, v in LAY.LAYOUTS.items()} | {"fill": {"needs": [], "what": "9:16 crop following the subject"}, "fit": {"needs": [], "what": "whole frame over a blurred backdrop"}},
                      "how": f"look at grid_frame (lines every 10%; labels are fractions of width/height), then: clipper layout {j.id} {a.clip} --propose NAME --cam x,y,w,h --game x,y,w,h --reason '...'"}, indent=1))


def cmd_continue(a):
    from . import flow
    j = get(a)
    fr = flow.finish(j, a.export or None, not a.no_polish)[1]
    print(json.dumps({"job": j.id, **fr}, indent=1))


def cmd_status(a):
    j = get(a)
    st = {s: j.done(s) for s in J.STAGES}
    plan, rep = jload(j.p("plan.json")), jload(j.p("report.json"))
    out = {"job": j.id, "stages": st, "next": J.next_step(j)}
    if plan:
        out["clips"] = [{k: c.get(k) for k in ("id", "final_score", "title", "issues", "layout", "dropped")} | {"start": hms(c["final_start"]), "end": hms(c["final_end"]), "text": c["text"][:90]} for c in plan["clips"]]
        out["judging"] = plan["judging"]
        out["awaiting_judge"] = bool(plan["clips"]) and not j.p("judgments.json").exists()
    if rep:
        out["qc"] = [{"id": c["id"], "pass": c["pass"], "issues": c["issues"]} for c in rep["clips"]]
    print(json.dumps(out, indent=1))


def cmd_next(a):
    j = get(a)
    st = J.next_step(j)
    if st in ("speakers", "render", "qc") and (jload(j.p("plan.json"), {}) or {}).get("clips") and not j.p("judgments.json").exists():
        print(f"NEXT: clipper judge {j.id}   (you score the candidates; skip with --no-judge)")
        return
    if not st:
        rep = jload(j.p("report.json"))
        bad = [c for c in rep["clips"] if not c["pass"]]
        crit = {f.stem for f in j.p("review", "critics").glob("*.json")} if j.p("review", "critics").exists() else set()
        if bad:
            print(f"NEXT: fix {[c['id'] for c in bad]} (see issues in status), then render")
        elif not crit:
            print(f"NEXT: clipper polish {j.id}   (editor-critic: critique, fix, re-render, max 3 rounds)")
        elif not crit & {"vision", "vision_unavailable"}:
            print(f"NEXT: clipper critique {j.id} --packet   (open every sheet, then --submit, or --unavailable WHY)")
        else:
            print(f"NEXT: show the user the verdicts, then clipper export {j.id}")
        return
    what, tip = HELP[st]
    print(f"NEXT: {st}  ({what})\nrun : clipper process {j.opts['src']!r} --stop-after {st}\ntip : {tip}")


def cmd_edit(a):
    """Structured edit ops on one clip; only that clip re-renders."""
    j = get(a)
    ops = {k: v for k, v in dict(
        start_shift=a.start_shift, end_shift=a.end_shift, captions=a.captions, caption_scale=a.caption_scale, caption_y=a.caption_y, zoom=a.zoom, layout=a.layout,
        focus_x=a.focus_x, drop=a.drop or None, broll_dir=a.broll_dir, no_broll=a.no_broll or None, music=a.music, music_db=a.music_db,
        audio=a.audio, upscale=a.upscale, interpolate=a.interpolate or None, zooms_clear=a.no_zooms or None, logo=a.logo, fade=a.fade or None,
        regions={k: getattr(a, k) for k in LAY.REGIONS if getattr(a, k)} or None, pct=a.layout_pct, swap=a.swap or None, filler=a.filler, card=a.card, hook=a.hook,
        progress=a.progress or None, end_sentences=a.end_sentences, sfx=a.sfx, tighten=a.tighten, headline_full=a.headline_full, mask_caps=a.mask_caps, cold_open=a.cold_open, skip=a.skip, av_lag=a.av_lag, hook_style=a.hook_style, nocaps=a.nocaps, cam_sr=a.cam_sr, captions_trust=a.captions_trust, start_sentences=a.start_sentences, complete=a.complete or None).items() if v is not None}
    if a.zoom_at is not None:
        ops["zoom_add"] = {"t": a.zoom_at, "dur": a.zoom_for, "amt": a.zoom_amt}
    c = J.edit_clip(j, a.clip, ops)
    print(f"clip {a.clip}: {hms(c['final_start'])}-{hms(c['final_end'])} issues={c.get('issues')}  -> clipper render {j.id}")


def cmd_score(a):
    """Composite score per clip from plan, QC report and critic reports; writes JOB/scorecards/."""
    from . import scorecard
    for k in scorecard.compute(get(a)):
        print(f"clip {k['clip']:>2} {k['gate'].upper():12} composite={k['composite']} groups={k['groups']}" + (f" NOT ASSESSED: {k['not_assessed']}" if k["not_assessed"] else "") + (f"\n        BLOCKERS: {k['blockers']}" if k["blockers"] else ""))


def cmd_report(a):
    """Step 1 of the review: every selected clip with its virality estimate, quality and why. `advance` clips are the ones worth moving forward."""
    from . import virality
    j = get(a)
    plan = jload(j.p("plan.json"))
    if not plan:
        sys.exit("no plan yet: judge the candidates first (clipper judge JOB)")
    rows = virality.rank(plan["clips"], a.min_virality)
    by = {c["id"]: c for c in plan["clips"]}
    print(f"virality is an ESTIMATE (judge 55%, evidence 20%, audience 10%, completeness 15%); advance = score >= {a.min_virality}, judged, no boundary defect\n")
    for r in rows:
        c = by[r["id"]]
        secs = (jload(j.p("source.json"), {}) or {}).get("sections")
        orig = ""
        if secs:  # lite digest: show where in the ORIGINAL video this is
            from . import lite
            o0 = lite.to_orig(secs, r["start"] + 0.5)
            orig = f"  [source {hms(o0)}]" if o0 is not None else ""
        print(f"{'ADVANCE' if r['advance'] else 'hold   '} clip {r['id']:>2}  virality {r['virality']:>3}  {hms(r['start'])}-{hms(r['end'])} ({r['end'] - r['start']:.0f}s){orig}  {r['title'][:70]}")
        print(f"          hook: {(c.get('hook_text') or '')[:60]!r}  boundary_quality={c.get('boundary_quality')} issues={c.get('issues') or 'none'} edges={c.get('edge_flags') or 'ok'}")
        print(f"          parts={r['parts']}" + (f"  why: {'; '.join(r['why'])}" if r["why"] else "") + (f"  BLOCKED BY: {r['blocked_by']}" if r["blocked_by"] else ""))
        print(f"          \"{c['text'][:160]}\"")
    print(f"\nShow the user the table (and draft previews: clipper render {j.id} --draft). When they pick: clipper approve {j.id} clips --ids {','.join(str(r['id']) for r in rows if r['advance'])}")


def cmd_stage(a):
    from . import stages
    j = get(a)
    st = stages.status(j)
    how = {"clips": f"clipper report {j.id}  -> user picks clips -> clipper approve {j.id} clips --ids ...",
           "design": f"clipper design {j.id}  -> clipper render {j.id} --draft -> clipper check {j.id} -> show the user -> clipper approve {j.id} design",
           "captions": f"clipper captions {j.id} N --preview-styles OUT.png  -> user picks -> clipper edit {j.id} N --captions NAME -> clipper approve {j.id} captions",
           "final": f"clipper render {j.id} -> clipper check {j.id} (open the sheets) -> show the user -> clipper approve {j.id} final -> clipper export {j.id}",
           "done": f"all approved: clipper export {j.id}"}[st["stage"]]
    print(json.dumps({"job": j.id, **st, "how": how}, indent=1))


def cmd_approve(a):
    """Record the user's yes for ONE step. Only run this after they said yes in this conversation."""
    from . import stages, virality
    j = get(a)
    if a.step == "clips":
        plan = jload(j.p("plan.json"))
        ids = {int(x) for x in a.ids.split(",")} if a.ids else {r["id"] for r in virality.rank(plan["clips"], a.min_virality) if r["advance"]}
        known = {c["id"] for c in plan["clips"]}
        if not ids or ids - known:
            sys.exit(f"--ids must be clip ids from the plan ({sorted(known)}); got {sorted(ids)}")
        for c in plan["clips"]:
            if c["id"] not in ids and not c.get("dropped"):
                J.edit_clip(j, c["id"], {"drop": True})
        print(f"kept clips {sorted(ids)}; the rest are dropped")
    st = stages.approve(j, a.step, a.note or "", a.override_check)
    print(json.dumps(st, indent=1))


def cmd_check(a):
    """The model reviews its own work before the user is asked: render, critics, fixes, scorecards; records pass/fail for the current clips."""
    from . import flow
    j = get(a)
    rec = flow.check(j)
    print(json.dumps({"passed": rec["passed"], "vision": rec["vision"], "next": rec["next"], "clips": [{k: c[k] for k in ("clip", "gate", "composite", "blockers", "not_assessed")} for c in rec["clips"]]}, indent=1))


def cmd_attention(a):
    """Viewer-attention review of the rendered clips: motion/event curve, scroll-away stalls, dead first second, plus a dense frame strip to LOOK at."""
    from . import critics
    j = get(a)
    rep = critics.run_critics(j, ["attention"])["attention"]
    for cid, r in rep["clips"].items():
        if a.clip and int(cid) != a.clip:
            continue
        print(json.dumps({"clip": int(cid), "verdict": r["verdict"], "strip": str(j.p("review", "attention", f"clip_{int(cid):02d}.png")),
                          "findings": [{k: f[k] for k in ("severity", "code", "timestamp_sec", "problem", "fix")} for f in r["findings"]]}, ensure_ascii=False, indent=1))


def cmd_sync(a):
    """Caption timing vs the real audio for one clip: best lag, share of words that start in silence. --apply adds the lag to the clip's words."""
    j = get(a)
    plan = jload(j.p("plan.json"))
    c = next((c for c in plan["clips"] if c["id"] == a.clip), None)
    if c is None:
        raise SystemExit(f"no such clip {a.clip}")
    r = J.sync_clip(j, c, apply=a.apply)
    if r.get("applied"):
        j.invalidate("render")
    print(json.dumps(r, indent=1))


def cmd_verify(a):
    """Check a FINISHED clip against its own audio: caption timing (re-transcribe the render) and picture/sound lag (facecam mouth vs voice). --apply sets av_lag."""
    from . import verify as V
    j = get(a)
    plan, ren = jload(j.p("plan.json")), jload(j.p("render.json")) or {"files": {}}
    c = next((c for c in plan["clips"] if c["id"] == a.clip), None)
    f = (ren.get("files") or {}).get(str(a.clip))
    if c is None or not f or not Path(f).is_file():
        raise SystemExit("render the clip first (clipper render JOB)")
    words_f = Path(f).with_name(f"clip_{a.clip:02d}.words.json")
    cw = json.loads(words_f.read_text()) if words_f.exists() else []
    lang = (jload(j.p("source.json")) or {}).get("captions_lang") or None
    out = {"clip": a.clip, "captions": V.verify_caption_timing(f, cw, a.model, lang, j.p("cache", "verify")) if cw else {"assessable": False, "why": "no caption words (captions off)"}}
    cr = out["captions"]
    if cr.get("assessable") and (cr["matched"] >= 20 or (cr["matched"] >= 8 and cr["late_share"] <= 0.15)) and abs(cr["median"]) >= 0.15 and cr["late_share"] <= 0.3:  # short clips cannot match 20 words: a tight (late_share <= 0.15) 8+ is enough  # a CONSTANT offset: correctable; scattered offsets are not
        cr["suggest_cap_shift"] = round((c.get("cap_shift") or 0.0) + cr["median"], 3)
        if a.apply:
            J.edit_clip(j, a.clip, {"cap_shift": cr["suggest_cap_shift"]})
            cr["applied"] = True
    cam = ((c.get("regions") or {}).get("cam"))
    src = jload(j.p("source.json"))
    if cam and src.get("info", {}).get("width"):
        W_, H_ = src["info"]["width"], src["info"]["height"]
        box = (int(cam[0] * W_), int(cam[1] * H_), int(cam[2] * W_), int(cam[3] * H_))
        lag, corr = V.av_lag_mouth(src["path"], max(0.0, c["final_start"]), min(40.0, c["final_end"] - c["final_start"]), box)
        out["av_lag"] = {"lag": lag, "corr": corr, "assessable": lag is not None}
        if a.apply and lag is not None and abs(lag) >= 0.04:
            J.edit_clip(j, a.clip, {"av_lag": lag})
            out["av_lag"]["applied"] = True
    else:
        out["av_lag"] = {"assessable": False, "why": "no facecam region on this clip"}
    jsave(j.p("review", "verify", f"clip_{a.clip:02d}.json"), out)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def cmd_blind(a):
    """Stranger test. Without --submit: build the blind packet (frames + caption words, no title/context) and print what a FRESH sub-agent must be given.
    With --submit FILE: store the reader's answers + the editor's match/fix verdict."""
    from . import blind as B_
    j = get(a)
    ren = jload(j.p("render.json")) or {"files": {}}
    f = (ren.get("files") or {}).get(str(a.clip))
    if not f or not Path(f).is_file():
        raise SystemExit("render the clip first (clipper render JOB)")
    rec_path = j.p("review", "blind", f"clip_{a.clip:02d}.json")
    if a.submit:
        sub = json.loads(Path(a.submit).read_text())
        errs = B_.validate_submission(sub)
        if errs:
            raise SystemExit("; ".join(errs))
        print(json.dumps(B_.record(rec_path, sub), indent=1, ensure_ascii=False))
        return
    pk = B_.build_packet(j, a.clip, f, Path(f).with_name(f"clip_{a.clip:02d}.words.json"), j.p("review", "blind"))
    print(json.dumps({**pk, "NEXT": "Start a FRESH sub-agent (no conversation context). Give it ONLY the image, the words file and the brief. Then compare its A/B with what really happens; "
                      "write {A,B,C,match,fix} and run: clipper blind JOB N --submit answers.json"}, indent=1))


def cmd_more(a):
    """More clips from the same video: the next-best moments, appended (existing clips keep ids and edits; rejected ones never return)."""
    j = get(a)
    added = J.more_clips(j, a.n)
    for c in added:
        print(f"clip {c['id']}: {hms(c['final_start'])}-{hms(c['final_end'])} score {c.get('final_score')} {c.get('title') or ''}")
    print(f"{len(added)} new clip(s) -> clipper render {j.id} (judge them first if the job is in review mode)")


def cmd_viral(a):
    """Viral card per clip: estimate + opening + stranger test + a SEPARATE critic + pairwise ranking -> ship / revise / drop / needs_critic."""
    from . import viralcard as VC, virality as V, critics as CR, boundaries as B_
    j = get(a)
    plan, words = jload(j.p("plan.json")), jload(j.p("transcript.json"))["words"]
    cuts = (jload(j.p("signals.json")) or {}).get("cuts", [])
    ren = jload(j.p("render.json")) or {"files": {}}
    clips = [c for c in plan["clips"] if not c.get("dropped")]
    def wtxt(c):
        f = (ren.get("files") or {}).get(str(c["id"]))
        wf = Path(f).with_name(f"clip_{c['id']:02d}.words.json") if f else Path("/nonexistent")
        return " ".join(w["w"] for w in json.loads(wf.read_text())) if wf.exists() else c.get("text", "")
    if a.critic:
        sub = json.loads(Path(a.critic).read_text())
        errs = VC.validate_critic(sub)
        if errs:
            raise SystemExit("; ".join(errs))
        jsave(j.p("review", "viral", f"critic_{a.clip:02d}.json"), sub)
        print(f"critic for clip {a.clip} stored")
        return
    if a.pairs:
        pr = json.loads(Path(a.pairs).read_text())
        jsave(j.p("review", "viral", "pairs.json"), {"pairs": pr, "rank": VC.tournament(pr)})
        print("pairwise rank:", VC.tournament(pr))
        return
    if a.packet:
        from . import attention as AT
        for c in clips:
            f = (ren.get("files") or {}).get(str(c["id"]))
            png = j.p("review", "attention", f"clip_{c['id']:02d}.png")
            if not f or not Path(png).exists():  # a clip that was never rendered/reviewed has nothing to show a critic
                print(f"--- clip {c['id']}: skipped (render it and run `clipper attention {j.id} {c['id']}` first)\n")
                continue
            print(f"--- clip {c['id']} (give a FRESH sub-agent ONLY this text and the image {png}; store its JSON with: clipper viral {j.id} --clip {c['id']} --critic FILE)\n{VC.critic_packet(c, png, wtxt(c), (probe(f) or {}).get('duration'))}\n")
        return
    pairs = jload(j.p("review", "viral", "pairs.json")) or {}
    rank = {cid: n + 1 for n, cid in enumerate(pairs.get("rank", []))}
    out = []
    for c in clips:
        v = V.score(c)
        op = [(s_, code) for s_, code, *_ in CR.opening_findings(c, words, cuts)]
        d, why = VC.decide(v, op, jload(j.p("review", "blind", f"clip_{c['id']:02d}.json")), VC._rec(j, "critic", c["id"]),
                           jload(j.p("review", "verify", f"clip_{c['id']:02d}.json")), rank.get(c["id"]))
        out.append({"clip": c["id"], "virality": v["virality"], "decision": d, "why": why, "title": c.get("title")})
        print(f"clip {c['id']:>2} {d.upper():12} virality {v['virality']:>3}  {c.get('title') or ''}\n          " + "; ".join(why))
    jsave(j.p("review", "viral", "cards.json"), {"cards": out, "note": "an ESTIMATE until outcomes import has real view data"})
    if a.check and any(o["decision"] != "ship" for o in out):
        raise SystemExit(1)


def cmd_competitors(a):
    """Scan a niche (and channels) for outlier videos from public metadata: what they share. Metadata only; patterns, not causes."""
    from . import competitors as CP
    home = Path(os.environ.get("CLIPPER_HOME") or Path.home() / ".clipper") / "competitors"
    rep = CP.scan(a.niche, a.channels or (), a.n, home, a.shorts)
    print(json.dumps({"niche": rep["niche"], "videos": rep["n_videos"], "errors": rep["errors"], "fingerprint": rep["fingerprint"], "note": rep["note"]}, indent=1, ensure_ascii=False))
    for x in rep["top"][:10]:
        print(f"{x['outlier']:>7}x  {x['views']:>10,} views  {x.get('duration') or '?':>5}s  {x['channel'][:22]:22}  {x['title'][:70]}")


def cmd_learn(a):
    """Learning memory: --job JOB records what we made and what you did with it; --show prints priors (only where n >= 5); --outcome logs real results."""
    from . import learn as LN
    if a.outcome:
        job, clip, views, pct = (a.outcome + [None, None])[:4]
        LN.record_outcome(job, int(clip), views=int(views) if views else None, avg_viewed=float(pct) if pct else None)
        print("outcome stored")
        return
    if a.job:
        j = get(argparse.Namespace(job=a.job))
        plan = jload(j.p("plan.json"))
        st = jload(j.p("stages.json")) or {}
        approved = [int(x) for x in ((st.get("approvals") or {}).get("clips", {}) or {}).get("ids", [])] if isinstance(st.get("approvals"), dict) else []
        edits = {}
        lp = j.p("edits.log.jsonl")
        if lp.exists():
            for line in lp.read_text().splitlines():
                try:
                    e = json.loads(line)
                    edits.setdefault(e["clip"], []).extend(e["ops"])
                except ValueError:
                    pass
        n = LN.record(j.id, plan.get("profile") or "auto", [c for c in plan["clips"]], approved, edits)
        print(f"recorded {n} clips from {j.id} (approved ids: {approved or 'none recorded'})")
    print(json.dumps(LN.priors(a.niche), indent=1, ensure_ascii=False))


def cmd_fetch_plan(a):
    """Pick the best windows of a long video from captions + comments + heatmap + live-chat spikes (no media), and write a download script for YOUR computer."""
    from . import lite, score
    work = Path(a.out)
    info, words, tags, comments, lang = lite.fetch_scan_data(a.url, a.cookies, work / "scan")
    d = float(info.get("duration") or 0)
    n = score.clip_count(d, a.clips)
    chat = lite.fetch_live_chat(a.url, a.cookies, work / "scan") if info.get("was_live") or info.get("live_status") in ("was_live", "is_live") else []
    wins = lite.pick_windows(words, tags, comments, info.get("heatmap"), d, min(36, max(4, n * 3)), "gaming", chat=chat)
    if not wins:
        raise SystemExit("no captions, comments, heatmap or chat to pick windows from")
    p = lite.write_fetch_plan(a.url, wins, work)
    print(f"{len(wins)} windows ({sum(b - a_ for a_, b, _ in wins) / 60:.0f} min of {d / 3600:.1f} h), signals: chat {len(chat)} msgs, captions {len(words)} words, comments {len(comments)}")
    for a_, b, why in wins[:12]:
        print(f"  {hms(a_)}-{hms(b)}  {why}")
    print(f"\nOn YOUR computer: python {p.name}   (BROWSER=chrome for age-restricted videos)   ->  windows/ folder")
    print(f"Then here: clipper run URL --review --lite --windows <that folder>")


def cmd_cookies(a):
    """Check a cookies.txt (no values printed) and, with --probe, whether yt-dlp can read a public video's metadata with it. Export tip: private window, log in, open youtube.com/robots.txt, export, CLOSE the window."""
    from . import ingest as IG
    from .util import run
    h = IG.cookie_health(a.file)
    print(json.dumps(h, indent=1))
    if a.probe:
        yd = IG.ytdlp()
        r = run([*yd, "--skip-download", "--print", "%(id)s|%(age_limit)s|%(title).40s", *IG.YT, *IG._cookies(a.file), "--", a.probe], timeout=120) if yd else None
        print("probe:", (r.stdout.strip() or (r.stderr.strip().splitlines() or ["no output"])[-1][:160]) if r else "yt-dlp missing")
        print("A metadata probe passing does NOT prove the media downloads: a datacenter IP can still get HTTP 403 on video data (see `clipper fetch-plan` and the PO-token note in SKILL.md).")


def webcam_BIG():
    from . import webcam
    return webcam.BIG_STRIP


def IG_ytdlp():
    from . import ingest as IG
    return IG.ytdlp() or ["yt-dlp"]


def cmd_proxies(a):
    """FREE proxy pool as a fallback for refused downloads: --scan builds it (scrape, cheap test, real YouTube media test); --list shows what is still fresh. Read the limits in clipper/proxypool.py."""
    from . import proxypool as PP
    if a.tunnel_help:
        print(PP.tunnel_help(a.vps or "USER@YOUR-VPS", a.port))
        return
    if a.check:
        px = a.proxy or os.environ.get("CLIPPER_PROXY")
        if not px:
            raise SystemExit("no proxy to check: pass --proxy URL or set CLIPPER_PROXY (see `clipper proxies --tunnel-help`)")
        ok = True
        for s_ in PP.check_proxy_url(px, ytdlp=IG_ytdlp()):
            print(("PASS " if s_["ok"] else "FAIL ") + f"{s_['step']}: {s_['detail']}")
            ok = ok and s_["ok"]
        print("RESULT:", "this proxy can carry YouTube downloads" if ok else "not usable for downloads yet (see the failed step)")
        raise SystemExit(0 if ok else 1)
    if a.scan:
        found, rep = PP.scrape()
        print("sources:", json.dumps(rep))
        if not found:
            raise SystemExit("no proxies scraped (the sources may be blocked from here: run this on the VPS)")
        good = PP.build(found, yt_top=a.top)
        if good:
            print("saved", PP.save(good))
        else:
            print("no proxy fetched real YouTube media this time (normal for free proxies: datacenter IPs are mostly blocked). Use a PO token, a paid residential proxy (CLIPPER_PROXY) or local download.")
    fresh = PP.load()
    print(f"{len(fresh)} fresh proxies in {PP.pool_path()}")
    for e in fresh[:15]:
        print(f"  {e['proxy']:<22} {e['latency']:>5} ms  {e['anonymity']:<11} score {e['score']}")


def cmd_potoken(a):
    """Is a PO-token route ready? (plugin + provider server, or a manual token in the environment). Prints the exact next steps."""
    from . import potoken
    if a.start:
        ok, msg = potoken.start(a.port)
        print(("started: " if ok else "FAILED: ") + msg)
    print(json.dumps(potoken.status(), indent=1))


def cmd_design(a):
    """Place zooms, pushes, jump cuts, sound effects and background music per clip (rules; every choice has a reason). --set FILE lets the model rewrite one clip's design."""
    from . import design as D, music as MU
    j = get(a)
    plan, words = jload(j.p("plan.json")), jload(j.p("transcript.json"))["words"]
    cat = [] if a.no_music else MU.catalog()
    cuts = (jload(j.p("signals.json")) or {}).get("cuts", [])
    for c in plan["clips"]:
        if c.get("dropped") or (a.clip and c["id"] != a.clip):
            continue
        if a.set:
            dz = json.loads(Path(a.set).read_text())
            dz["by"] = "model"
        else:
            dz = D.propose(c, words, plan.get("profile", ""), cuts, cat, not a.no_music, MU.trend_moods(MU.load_trends()), a.music_title, jload(j.p("signals.json")))
            if a.music_file:
                dz["music"] = {"file": str(Path(a.music_file).resolve()), "title": Path(a.music_file).stem, "license": "user-supplied", "source": "user"}
        ops = {"design": {**dz, "music": dz.get("music") if "music" in dz else None} if (a.no_music or "music" in dz) else {k: v for k, v in dz.items() if k != "music"}}
        if c.get("headline") is None and (c.get("hook_text") or c.get("title")):  # real run: the judge's hook_text never reached the picture, so the first 3 s had no headline
            ops["hook"] = "auto"
            dz.setdefault("why", []).append(f"headline on the first 3 s: '{c.get('hook_text') or c.get('title')}' (turn off: clipper edit JOB {c['id']} --hook off)")
        co = dz.pop("cause_ops", None) or {}
        ops["design"].pop("cause_ops", None)
        J.edit_clip(j, c["id"], ops)
        if co.get("start_shift"):  # the clip's bounds move first: the skip is clip-relative to the NEW start
            J.edit_clip(j, c["id"], {"start_shift": co["start_shift"]})
        for k in ("skip", "hook", "end_shift"):  # each on its own: a skip that cannot be applied (too short once snapped between words) must not stop the headline or the rest of design
            if co.get(k):
                try:
                    J.edit_clip(j, c["id"], {k: co[k]})
                except SystemExit as e:
                    print(f"   - cause edit '{k}' not applied: {e}")
        print(f"clip {c['id']}: zooms={[(z['t'], z['kind']) for z in dz.get('zooms', [])]} sfx={dz.get('sfx')} tighten={dz.get('tighten')} music={(dz.get('music') or {}).get('title')}")
        for w in dz.get("why", []):
            print(f"   - {w}")
        if dz.get("music_options"):
            print("   music options (ASK THE USER: use #1, another, their own file, or none): " + "; ".join(f"{k + 1}. {o['title']} [{'/'.join(o['mood'])}; {o['license']}]" for k, o in enumerate(dz["music_options"])))
    print(f"\nNext: clipper render {j.id} --draft   (look at it), then clipper check {j.id}, show the user, clipper approve {j.id} design")


def cmd_trends(a):
    """Which sounds are working in the niche (metadata only: nothing is downloaded). Saves music_trends.json for `design` and upload_notes.md."""
    from . import music as MU, trends
    rep = trends.scout(a.niche or "", a.urls or [], a.days, a.per_source, a.cookies, out=a.out)
    print(f"scanned {rep['videos_scanned']} videos ({rep['videos_in_window']} in the last {a.days} days); no music info on {rep['dropped_no_music_info']}, original sound on {rep['dropped_original_sound']}")
    for e in rep["sounds"][:15]:
        ms, bpm = MU.moods_from(f"{e['title']} {' '.join(e['tags'])}")
        print(f"  {e['uses']:>3} videos {e['views']:>11,} views  {(e['artist'] + ' - ' if e['artist'] else '') + e['title'][:60]}  [{','.join(e['platforms'])}]  moods~{ms[:2] or '?'}")
    for src, why in rep["gaps"].items():
        print(f"GAP {src}: {why}")
    if not rep["sounds"]:
        print("no sounds found: platforms often hide their sound library from extractors; try more channel/hashtag URLs, or --cookies for Instagram/Facebook")
    print(f"saved {a.out}. Licensed lookalikes: clipper music suggest {a.out}")


def cmd_music_suggest(a):
    from . import music as MU
    rep = MU.load_trends(a.report)
    if not rep or not rep.get("sounds"):
        sys.exit("no trends report: run clipper trends scout first")
    cat = MU.catalog()
    for e in rep["sounds"][:a.top]:
        q = MU.search_queries(e)
        best = MU.rank({"id": 0}, "", cat, q["moods"])[:1]
        print(f"{e['uses']:>3} videos  {e['title'][:50]}  moods~{q['moods'][:2] or '?'} bpm~{q['bpm'] or '?'}  (from the title/tags, not the audio)")
        print(f"      closest licensed track in your library: {best[0]['title'] if best else 'none: library empty'}")
        print(f"      find a licensed lookalike: search \"{q['query']}\" on {q['links'][0]}  |  {q['links'][2]}")


def cmd_music_swap(a):
    """After the platform's copyright check flags a track: replace it in every clip that used it, re-render only those, write them to export/replacements/."""
    from . import flow, music as MU, stages
    j = get(a)
    plan = jload(j.p("plan.json"))
    hit = [c for c in plan["clips"] if not c.get("dropped") and (c.get("music") or {}).get("title") == a.claimed]
    if not hit:
        sys.exit(f"no clip uses a track titled {a.claimed!r}: " + str(sorted({(c.get("music") or {}).get("title") for c in plan["clips"] if c.get("music")})))
    was_done = stages.status(j)["stage"] == "done"
    trend = MU.trend_moods(MU.load_trends())
    for c in hit:
        if a.file:
            new = {"file": str(Path(a.file).resolve()), "title": Path(a.file).stem, "license": a.license or "user-supplied", "source": a.source or "user"}
        else:
            new = MU.pick(c, plan.get("profile", ""), None, trend, exclude={a.claimed})
            if not new:
                sys.exit("no other track in the library: add one (clipper music add ...) or pass --file")
        J.edit_clip(j, c["id"], {"music_entry": new})
        print(f"clip {c['id']}: {a.claimed!r} -> {new['title']!r}")
    if was_done:
        stages.resign(j, f"music swap {a.claimed}")
    J.run(j, "qc", log=lambda *_: None)
    out = j.p("export", "replacements")
    meta, bad = flow.export(j, out, ids={c["id"] for c in hit}, gate=False, variants=("nomusic",) if a.nomusic else ())
    swaps = jload(j.p("music_swaps.json"), []) or []
    jsave(j.p("music_swaps.json"), swaps + [{"claimed": a.claimed, "clips": [c["id"] for c in hit], "at": __import__("time").strftime("%Y-%m-%d %H:%M:%S")}])
    print(f"wrote {len(meta)} replacement clips to {out} ({len(bad)} failed QC). Run the platform check on them again before posting.")


def cmd_music(a):
    from . import music as MU
    if a.action == "beds":
        print(f"{len(MU.make_beds())} placeholder beds in {MU.home()} (generated, CC0; replace with real tracks)")
    elif a.action == "add":
        e = MU.add(a.file, a.mood.split(","), a.bpm, a.license or "", a.source or "", a.attribution or "", a.title)
        print(json.dumps(e, indent=1))
    else:
        for e in MU.catalog():
            print(f"{e['title'][:34]:34} {','.join(e['mood']):22} bpm={e.get('bpm')} {e['license'][:40]}" + ("  [placeholder]" if e.get("placeholder") else "") + (f"  ATTRIBUTION: {e['attribution']}" if e.get("attribution") else ""))
        if not MU.catalog():
            print(f"library {MU.home()} is empty: clipper music beds | clipper music add FILE --mood upbeat --license '...' --source URL")


def cmd_retranscribe(a):
    """Stronger Whisper on ONE clip's window (default model: medium). Captions come back automatically if the new text passes the reliability gate."""
    j = get(a)
    c = J.retranscribe_clip(j, a.clip, a.model, keep_text=(False if a.whisper_text else None), language=a.language)
    print(f"clip {a.clip}: {len(c['text'].split())} words, transcript {'STILL UNRELIABLE: ' + '; '.join(c['transcript']['reasons']) if c['transcript']['unreliable'] else 'looks reliable'}  -> clipper render {j.id}")


def cmd_variants(a):
    """A/B version of a clip: a different hook headline and caption look (the judge's `hook_alt`, or --headline)."""
    j = get(a)
    if a.trial:
        vs = J.add_trial(j, a.clip)
        print(f"trial reel: {len(vs)} variants of clip {a.clip}: " + "; ".join(f"{v['id']}={v['headline']!r}" for v in vs) + f" -> clipper render {j.id}; post all same day, keep the best 3-s hold")
        return
    if not a.headline:
        raise SystemExit("give --headline or --trial")
    v = J.add_variant(j, a.clip, a.headline, a.style)
    print(f"clip {v['id']} = variant of {a.clip}: headline {v['headline']!r}, captions {v['caption']['style']} -> clipper render {j.id}")


def cmd_split(a):
    j = get(a)
    p1, p2 = J.split_clip(j, a.clip, a.at)
    print(f"clip {a.clip} split into {p1['id']} ({p1['final_end'] - p1['final_start']:.0f}s) and {p2['id']} ({p2['final_end'] - p2['final_start']:.0f}s) -> clipper render {j.id}")


def cmd_reel(a):
    from . import flow
    j = get(a)
    path, ids = flow.reel(j, a.out or j.p("export"), a.top, a.per, a.max)
    print(f"{path}  (from clips {ids}; each keeps its own music bed: show it to the user before posting)")


def cmd_timings(a):
    """Seconds per stage (latest run of each stage, from the job's JSON-lines log) and what that means for time-to-first-look."""
    j = get(a)
    log = j.p("run.log")
    last = {}
    for line in (log.read_text(errors="ignore").splitlines() if log.exists() else []):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("event") == "stage_done":
            last[e["stage"]] = e.get("seconds", 0.0)
    tot = 0.0
    for st in J.STAGES:
        if st in last:
            tot += last[st]
            print(f"{st:12s} {last[st]:8.1f} s")
    print(f"{'total':12s} {tot:8.1f} s  ({tot / 60:.1f} min). Not included: the model's judging time, a download that was already cached, and stages re-run later.")


def cmd_render(a):
    j = get(a)
    o = dict(j.opts)
    if a.draft is not None:
        o["draft"] = a.draft
    o["render_only"] = [int(x) for x in a.clips.split(",")] if a.clips else None   # None = every clip
    jsave(j.p("job.json"), o)
    j.invalidate("render")
    J.run(j, "qc")
    rep = jload(j.p("report.json"))
    for c in rep["clips"]:
        print(f"clip {c['id']:>2} {'OK ' if c['pass'] else 'FIX'} {c['start']}-{c['end']} {c['issues'] or ''} {c['file']}")


def show_critique(j):
    from . import critics as C
    for n, r in C.load_reports(j).items():
        for cid, cl in r["clips"].items():
            for f in cl["findings"]:
                print(f"{f['severity'].upper():7} clip {cid} {n}/{f['code']}" + (f" @{f['timestamp_sec']}s" if f.get("timestamp_sec") is not None else "") +
                      f"\n        {f['problem']}\n        evidence: {f['evidence']}\n        expected: {f['expected']}\n        editor: {f['editor_note']}\n"
                      f"        fix [{f['fix_target']}]: {C.edit_cli(j.id, f) or f['fix']}")
        if r.get("assessment") == "NOT PERFORMED":
            print(f"NOT PERFORMED  vision critic: {r['reason']}")
    print("--- editor's verdict (Murch-weighted over what was assessed)")
    for cid, v in C.summarize(j).items():
        print(f"clip {cid}: {v['verdict'].upper():6} {v['overall']}/100  assessed={v['assessed']}" + (f"  NOT ASSESSED: {v['unassessed']}" if v["unassessed"] else ""))


def cmd_critique(a):
    from . import critics as C
    j = get(a)
    if not j.done("render"):
        sys.exit("render first: clipper render JOB (critics read the real files)")
    if a.packet:
        imgs = C.vision_packet(j)
        print(f"open every image, then fill {j.p('review', 'findings.template.json')} and run: clipper critique {j.id} --submit FILE\nread {j.p('review', 'packet.md')}\n" + "\n".join(imgs))
    elif a.submit:
        C.vision_submit(j, a.submit)
        show_critique(j)
    elif a.unavailable:
        C.vision_unavailable(j, a.unavailable)
        print("recorded: vision checks were NOT performed")
    else:
        C.run_critics(j, a.names or None)
        show_critique(j)


def cmd_fix(a):
    from . import critics as C
    j = get(a)
    done, esc = C.apply_fixes(j)
    print("\n".join(["applied:"] + done) if done else "nothing mechanical to apply")
    if esc:
        print("needs a human/agent decision:\n  " + "\n  ".join(esc))
    if done:
        print(f"next: clipper render {j.id}  then  clipper critique {j.id}")


def cmd_polish(a):
    """critique -> auto-fix -> re-render, max 3 rounds; then hand the rest to the user."""
    from . import critics as C, flow
    j = get(a)
    flow.polish(j, log=print)
    show_critique(j)
    print(f"\nIf findings remain after {C.MAX_ROUNDS} rounds, show them to the user. Eyes still needed: clipper critique {j.id} --packet")


def cmd_export(a):
    from . import flow
    j = get(a)
    meta, bad = flow.export(j, a.out or j.p("export"), a.all, min_score=a.min_score, variants=tuple(a.variants))
    print(f"exported {len(meta)} clips to {a.out or j.p('export')} ({len(bad)} failing clips not exported; use --all to include them)")


def cmd_bench(a):
    from . import bench
    for r in bench.run(a.golden, n=a.clips):
        print(json.dumps(r))


def cmd_sync_check(a):
    from . import live
    skew, ct, at = live.sync_check(a.out)
    print(f"busiest chat second t={ct}s, loudest audio second t={at}s: chat is {skew:+d}s {'later' if skew > 0 else 'earlier'} than the video.\n"
          f"Re-run with --latency <current {'+' if skew > 0 else ''}{skew}> (only meaningful if that loud moment is what chat reacted to).")


def cmd_monitor(a):
    from . import live
    cs = live.chat_source(a.src, a.channel, a.chat_file)
    if not cs:
        print("no chat adapter for this source: audio (+ speech) spikes only. Twitch: automatic. YouTube: set YOUTUBE_API_KEY. Kick/others: --chat-file relay.jsonl")
    sess = live.monitor(a.src, a.out, cs, a.latency, not a.no_record, max_seconds=a.max_seconds, stt=not a.no_stt, warmup=a.warmup_bins, pre=a.pre, post=a.post)
    print(f"stopped. Finalize + process automatically next time with `clipper watch`; now: clipper watch {a.src} --out {a.out} --resume")


def cmd_serve(a):
    from . import server
    server.http(a.port)


def cmd_mcp(a):
    from . import server
    server.mcp()


def cmd_kick_relay(a):
    from . import kick
    kick.serve(a.port, a.out, bind=a.bind)


def cmd_ingest_server(a):
    from . import ingest_server
    p = ingest_server.start(a.port, {"MTX_RTMPADDRESS": f"{a.bind}:{a.port}"})
    print(f"RTMP ingest on {a.bind}:{a.port}. Push to rtmp://<host>:{a.port}/live/<key>, then: clipper watch rtmp://127.0.0.1:{a.port}/live/<key> --out live-out", flush=True)
    try:
        p.wait()
    except KeyboardInterrupt:
        p.terminate()


def capabilities():
    """What works on THIS machine (used by `doctor --json` and the MCP get_system_capabilities tool)."""
    from . import models

    def can(m):
        try:
            importlib.import_module(m)
            return True
        except Exception:
            return False
    try:
        ff, enc = ffmpeg(), R.encoder()
    except SystemExit:
        ff, enc = None, None
    pk = {n: can(m) for n, m in (("yt-dlp", "yt_dlp"), ("faster-whisper", "faster_whisper"), ("opencv", "cv2"), ("numpy", "numpy"), ("torch", "torch"), ("speechbrain", "speechbrain"),
                                 ("panns-inference", "panns_inference"), ("rapidocr", "rapidocr_onnxruntime"), ("python_speech_features", "python_speech_features"))}
    pk["yt-dlp"] = pk["yt-dlp"] or bool(shutil.which("yt-dlp"))
    caps = {"ffmpeg": bool(ff), "encoder": enc, "packages": pk, "gpu_nvidia": bool(shutil.which("nvidia-smi")), "offline": models.offline(),
            "youtube_api_key": bool(os.environ.get("YOUTUBE_API_KEY")),
            "tools": {t: bool(shutil.which(t)) for t in ("streamlink", "mediamtx", "node", "deno", "bun", "realesrgan-ncnn-vulkan", "rife-ncnn-vulkan")},
            "models": models.status()}
    caps["features"] = {
        "transcribe_local": pk["faster-whisper"], "url_download": pk["yt-dlp"], "face_framing": pk["opencv"] and pk["numpy"],
        "speaker_following": pk["opencv"] and pk["speechbrain"] and pk["torch"], "sound_events": pk["panns-inference"] and pk["torch"],
        "ocr": pk["rapidocr"], "live_chat_twitch": True, "live_chat_kick": True, "live_chat_youtube": caps["youtube_api_key"], "vod_chat_twitch": True, "vod_chat_kick": True,
        "judging": "the IDE model (clipper judge)", "ai_upscale_opt_in": caps["tools"]["realesrgan-ncnn-vulkan"]}
    return caps


def cmd_doctor(a):
    caps = capabilities()
    if a.chat:
        from . import chat as chat_mod
        caps["chat_endpoints"] = {k: {"ok": ok, "detail": d} for k, (ok, d) in chat_mod.selfcheck().items()}
    if a.json:
        print(json.dumps(caps, indent=1))
        return
    fixes = {"yt-dlp": "pip install yt-dlp  (URL sources)", "faster-whisper": "pip install faster-whisper  (or pass --transcript; also enables live speech)",
             "opencv": "pip install opencv-python-headless  (if import fails with libGL: pip uninstall opencv-python && pip install --force-reinstall opencv-python-headless)",
             "numpy": "pip install numpy", "torch": "pip install torch  (CPU build is fine)", "speechbrain": "pip install speechbrain  (active-speaker following)",
             "panns-inference": "pip install panns-inference  (laughter/cheering signal)", "rapidocr": "pip install rapidocr-onnxruntime --no-deps (see INSTALLATION.md)",
             "python_speech_features": "pip install python_speech_features"}
    print(f"{'ok  ' if caps['ffmpeg'] else 'MISS'} ffmpeg" + ("" if caps["ffmpeg"] else "   -> install ffmpeg or `pip install imageio-ffmpeg`"))
    print(f"     encoder in use: {caps['encoder']} (test-encoded)")
    for n, ok in caps["packages"].items():
        print(f"{'ok  ' if ok else 'MISS'} {n}" + ("" if ok else f"   -> {fixes.get(n, '')}"))
    for t, ok in caps["tools"].items():
        print(f"{'ok  ' if ok else 'MISS'} {t}   (optional)")
    for k in ("youtube_api_key", "gpu_nvidia"):
        print(f"{'ok  ' if caps[k] else 'MISS'} {k}   (optional)")
    for k, v in (caps.get("chat_endpoints") or {}).items():
        print(f"{'ok  ' if v['ok'] else 'FAIL'} {k}   {v['detail']}")
    inst = [m for m in caps["models"] if m["installed"]]
    print(f"models: {len(inst)}/{len(caps['models'])} installed (clipper models list)")


def cmd_models(a):
    from . import models
    if a.action == "list":
        for m in models.status():
            print(f"{'ok  ' if m['verified'] else ('BAD ' if m['installed'] else '    ')} {m['name']:28s} {m['size_mb']:7.1f} MB  {m['license']}  ({m['needed_for']})")
        return
    names = [n for n in models.MANIFEST if not n.startswith("_")] if a.name in (None, "all") else [a.name]
    total = sum(models.MANIFEST[n]["size"] for n in names if n in models.MANIFEST and not models.dest(n).exists()) / 1e6
    if total > 100 and not a.yes:
        sys.exit(f"this would download {total:.0f} MB; re-run with --yes to confirm")
    for n in names:
        try:
            print(f"{n}: {models.ensure(n)}")
        except models.ModelUnavailable as e:
            print(f"{n}: UNAVAILABLE ({e})")


def cmd_styles(a):
    """List caption presets; --preview OUT.png renders each one over a sample frame (uses the bundled fonts)."""
    from . import captions
    names = list(CAP.PRESETS)
    if not a.preview:
        for n in names:
            st = captions.style(n)
            print(f"{n:16s} font={st['font']:18s} size={st['size']} mode={st['mode']} words/line={st['words']}")
        return
    from .util import run
    words = [{"w": w, "s": 0.0 + i * 0.3, "e": 0.28 + i * 0.3} for i, w in enumerate("This is the moment nobody saw coming".split())]
    work = Path(a.preview).resolve().parent / "_styles"
    work.mkdir(parents=True, exist_ok=True)
    captions.install_fonts(work)
    pngs = []
    for n in names:
        (work / f"{n}.ass").write_text(captions.build(words, 0.0, n), encoding="utf-8")
        r = run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x2b4a6f:s=1080x1920:d=2", "-vf", f"ass={n}.ass:fontsdir=fonts:shaping=complex", "-ss", "1.0", "-frames:v", "1", f"{n}.png"], cwd=work)
        if r.returncode:
            print(f"{n}: preview failed: {r.stderr[-200:]}")
        else:
            pngs.append(work / f"{n}.png")
    ins = sum((["-i", str(p)] for p in pngs), [])
    run([ffmpeg(), "-y", "-v", "error", *ins, "-filter_complex", "".join(f"[{i}:v]scale=270:480[s{i}];" for i in range(len(pngs))) + "".join(f"[s{i}]" for i in range(len(pngs))) + f"hstack=inputs={len(pngs)}[o]", "-map", "[o]", "-frames:v", "1", a.preview])
    print(f"preview of {len(pngs)} styles written to {a.preview}")


def cmd_selftest(a):
    """Runs the offline test suite (unit + integration + agents; add --live for the RTMP end-to-end tests). Needs: pip install clipper[dev]."""
    try:
        import pytest
    except ImportError:
        sys.exit("pytest is not installed: pip install \"clipper[dev]\"")
    root = next((r for r in (Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[1]) if (r / "tests" / "test_unit.py").is_file()), None)  # works from an installed package too
    if root is None:
        sys.exit("tests/ not found: run `clipper selftest` from the source folder (the one containing tests/)")
    files = ["tests/test_unit.py", "tests/test_integration.py", "tests/test_agents.py"] + (["tests/test_live.py"] if a.live else [])
    sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "-m", "live or not live" if a.live else "not live", *[str(root / f) for f in files]]))


def add_common(s):
    s.add_argument("--clips", type=int, help="how many clips (default: derived from the source length: ~1 per 5 minutes + 2, 3..40)")
    s.add_argument("--profile", choices=PROFILE_CHOICES, help="default: auto-detected from the content")
    s.add_argument("--style", choices=STYLE_CHOICES), s.add_argument("--style-file", help="JSON overrides for --style custom")
    s.add_argument("--model", help="light|balanced|quality|<whisper model>"), s.add_argument("--quality", choices=["draft", "normal", "high"])
    s.add_argument("--chat"), s.add_argument("--cookies"), s.add_argument("--transcript"), s.add_argument("--logo"), s.add_argument("--fade", action="store_true"), s.add_argument("--transcript-source", choices=["auto", "whisper", "captions"], help="auto (default): YouTube captions for non-English videos in --lite mode, Whisper otherwise"), s.add_argument("--windows", metavar="DIR", help="folder of win_<start>_<end>.mp4 files you downloaded yourself (see `clipper fetch-plan`): used on their original timeline instead of downloading"), s.add_argument("--lite", action="store_true", help="pick moments from captions/comments/heatmap WITHOUT downloading the video, then download only those sections (long videos: minutes, not an hour)"), s.add_argument("--review", action="store_true", help="REVIEW MODE: the user approves clips, design, captions and the final video in order; nothing is exported before that"), s.add_argument("--platform", choices=PLATFORM_CHOICES, help="caption safe zone + length warning: universal (default) | tiktok | shorts | reels | none")
    s.add_argument("--draft", action="store_true"), s.add_argument("--speakers", choices=["auto", "off"])
    s.add_argument("--upscale", choices=["auto", "ai", "off"], help="auto: lanczos+sharpen (default). ai: Real-ESRGAN, opt-in, LOOK at a frame: the default model cartoonises faces")
    s.add_argument("--fast", action="store_true", help="long sources (>15 min): transcribe only the windows loudness/chat/motion point at (about 3x --clips windows) instead of everything")
    s.add_argument("--chat-full", action="store_true", help="Twitch/Kick VOD: read (nearly) every chat message instead of sampling + the hottest windows (minutes, many requests)")
    s.add_argument("--no-judge", action="store_true", help="skip the model-scoring pause: select with local scores and render straight away")


def main(argv=None):
    p = argparse.ArgumentParser("clipper", description="AI video clipping toolkit. One-shot: `clipper run URL --export out/`  or  `clipper watch LIVE_URL --out live/`")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("run", help="recorded video, start to finish (process + render + polish + export)")
    s.add_argument("src"), add_common(s)
    s.add_argument("--export", nargs="?", const="", default=None, help="export folder (default: <job>/export)"), s.add_argument("--no-polish", action="store_true")
    s.add_argument("--auto-polish", action="store_true", help="(default on) accepted for compatibility")
    s.set_defaults(f=cmd_run)
    s = sp.add_parser("judge", help="the IDE model scores the candidates: writes judge/packet.json; --submit FILE applies the model's scores")
    s.add_argument("job"), s.add_argument("--submit", metavar="FILE"), s.add_argument("--order", metavar="FILE", help='{"order":[key,...]} best first: head-to-head ranking of the finalists'), s.add_argument("--no-frames", action="store_true", help="skip the default frame strips for gaming/event/unreliable-transcript candidates"), s.add_argument("--frames", action="store_true", help="also write a labelled frame strip per candidate and contact sheets (for event/gaming clips)"), s.add_argument("--reset", action="store_true", help="forget all scores and carried-over edits (drops, captions, layouts) and start the judging over")
    s.set_defaults(f=cmd_judge)
    s = sp.add_parser("captions", help="show a clip's captions / apply the model's edits (fix text, emphasis words, emoji)")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--set", metavar="FILE"), s.add_argument("--clear", action="store_true")
    s.add_argument("--emoji", choices=["on", "off"]), s.add_argument("--emphasis", choices=["on", "off"])
    s.add_argument("--preview-styles", nargs="?", const="", metavar="OUT.png", help="one numbered sheet of caption styles on THIS clip's frame, for the user to choose from")
    s.add_argument("--styles", help="comma-separated style names for the sheet (default: the clip's auto pick + 7 popular ones)")
    s.set_defaults(f=cmd_captions)
    s = sp.add_parser("layout", help="layout for one clip, USER-approved: grid frame -> --propose (preview image) -> --approve")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--propose", choices=LAYOUT_CHOICES), s.add_argument("--approve", action="store_true"), s.add_argument("--reject", action="store_true")
    s.add_argument("--reason")
    for r in LAY.REGIONS:
        s.add_argument(f"--{r}", help=f"{r} box as x,y,w,h fractions of the SOURCE frame")
    s.add_argument("--layout-pct", type=float), s.add_argument("--swap", action="store_true"), s.add_argument("--filler"), s.add_argument("--card", help="text for the story_card / story_filler layouts")
    s.add_argument("--auto-cam", action="store_true", help="find the streamer webcam box automatically (opencv + face model) instead of --cam")
    s.set_defaults(f=cmd_layout)
    s = sp.add_parser("continue", help="after judging/editing: render + QC + polish + export with the options stored in the job")
    s.add_argument("job"), s.add_argument("--export", nargs="?", const="", default=None), s.add_argument("--no-polish", action="store_true")
    s.set_defaults(f=cmd_continue)
    s = sp.add_parser("watch", help="livestream, start to finish (record + detect + auto-finalize + process + polish + export)")
    s.add_argument("src"), add_common(s)
    s.add_argument("--out", default="live-out"), s.add_argument("--channel"), s.add_argument("--chat-file")
    s.add_argument("--latency", type=float, default=8.0, help="chat-vs-video delay in seconds (measure with `clipper sync-check`)")
    s.add_argument("--max-seconds", type=float), s.add_argument("--no-stt", action="store_true"), s.add_argument("--no-finalize", action="store_true"), s.add_argument("--no-polish", action="store_true")
    s.add_argument("--auto-finalize", action="store_true", help="(default on) accepted for compatibility"), s.add_argument("--export", nargs="?", const="", default=None)
    s.add_argument("--resume", action="store_true", help="continue a session that was interrupted (finalize + process what was recorded)")
    s.add_argument("--warmup-bins", type=int, default=10), s.add_argument("--pre", type=float, default=120), s.add_argument("--post", type=float, default=60)
    s.set_defaults(f=cmd_watch)
    s = sp.add_parser("process", help="stage-by-stage control: download/transcribe/detect/rank (use `run` for everything)")
    s.add_argument("src"), add_common(s)
    s.add_argument("--stop-after", default="qc", choices=J.STAGES), s.add_argument("--force-from", choices=J.STAGES)
    s.set_defaults(f=cmd_process)
    for n, f in (("status", cmd_status), ("next", cmd_next)):
        sp.add_parser(n).add_argument("job"), sp.choices[n].set_defaults(f=f)
    s = sp.add_parser("edit")
    s.add_argument("job"), s.add_argument("clip", type=int)
    s.add_argument("--start-shift", type=float), s.add_argument("--end-shift", type=float)
    s.add_argument("--mask-caps", choices=["on", "off"], help="mask profanity in the CAPTIONS only (f*****); the audio is not changed"), s.add_argument("--captions-trust", choices=["on", "off"], help="vouch for a clip whose transcript was flagged unreliable: automatic captions go back on"), s.add_argument("--tighten", choices=["on", "off"], help="jump-cut pauses longer than 0.8 s inside the clip (default off; look at the result)"), s.add_argument("--headline-full", choices=["on", "off"], help="keep the headline on screen for the whole clip instead of the first 3 s"), s.add_argument("--cam-sr", choices=["on", "off"], help="super-resolve the facecam region only (Real-ESRGAN general ONNX): sharper than Lanczos when the cam is enlarged; slow on CPU, look at the result"), s.add_argument("--nocaps", help="no captions while the GAME talks: seconds from the clip start as A-B (e.g. 12-18); 'off' restores"), s.add_argument("--hook-style", choices=["box", "card"], help="headline look: box = red box, card = white rounded card with black text (no emoji, <= 9 words)"), s.add_argument("--av-lag", type=float, help="seconds the picture trails the sound (from `clipper verify`); the sound is delayed by this much"), s.add_argument("--skip", help="drop a rambling stretch: seconds from the clip start as A-B (e.g. 9-19), snapped between words; 'off' restores"), s.add_argument("--cold-open", choices=["on", "off", "auto"], help="show the payoff beat first (1.2-3 s, with a riser and a hit at the flip), then rewind to the start"), s.add_argument("--sfx", choices=["on", "off"], help="a synthesised pop at the headline and a whoosh before each punch-in (default off)"), s.add_argument("--end-sentences", type=int, help="+N adds N sentences at the end (ending not finished / payoff cut), -N removes N")
    s.add_argument("--start-sentences", type=int, help="-N pulls N earlier sentences in (needs setup), +N drops N from the front")
    s.add_argument("--complete", action="store_true", help="finish a cut-off thought and any question's answer at the end")
    s.add_argument("--captions", choices=STYLE_CHOICES), s.add_argument("--caption-scale", type=float), s.add_argument("--caption-y", type=int, help="move captions up (+) or down (-) by N px of 1920 (they hide a face / sit under the platform UI)")
    s.add_argument("--zoom", type=float, help="1.0 = none"), s.add_argument("--layout", choices=LAYOUT_CHOICES, help="; ".join(f"{k}: {v[2]}" for k, v in LAY.LAYOUTS.items()))
    s.add_argument("--focus-x", type=float), s.add_argument("--drop", action="store_true")
    s.add_argument("--zoom-at", type=float, help="punch-in at clip-relative seconds (use on a named punchline)")
    s.add_argument("--zoom-for", type=float, default=2.0), s.add_argument("--zoom-amt", type=float, default=1.12), s.add_argument("--no-zooms", action="store_true")
    s.add_argument("--broll-dir", help="folder of images/videos named after spoken keywords (pizza.png)"), s.add_argument("--no-broll", action="store_true")
    s.add_argument("--music", help="your own royalty-cleared track; ducked under speech"), s.add_argument("--music-db", type=float, default=-22.0)
    s.add_argument("--interpolate", action="store_true", help="2x frames with RIFE (opt-in; look at a frame)"), s.add_argument("--audio", choices=["clean", "raw"], help="clean = high-pass + denoise")
    s.add_argument("--upscale", choices=["auto", "ai", "off"]), s.add_argument("--logo"), s.add_argument("--fade", action="store_true")
    for r in LAY.REGIONS:
        s.add_argument(f"--{r}", help=f"{r} box in the SOURCE frame as x,y,w,h fractions (e.g. 0.02,0.65,0.25,0.3) for the multi-region layouts")
    s.add_argument("--layout-pct", type=float, help="height share of the webcam/top strip, 0.15-0.6"), s.add_argument("--swap", action="store_true", help="game/content on top, strip at the bottom")
    s.add_argument("--filler", help="looping video for --layout filler (your own footage)"), s.add_argument("--card", help="text on the story-card layouts (default: the judge's hook_text or the title)")
    s.add_argument("--hook", nargs="?", const="auto", help="headline box for the first 3 s; no value = the clip title"), s.add_argument("--progress", action="store_true", help="progress bar along the bottom")
    s.set_defaults(f=cmd_edit)
    s = sp.add_parser("report", help="step 1 of review mode: clips with virality estimate, quality, reasons")
    s.add_argument("job"), s.add_argument("--min-virality", type=int, default=65), s.set_defaults(f=cmd_report)
    s = sp.add_parser("stage", help="review mode: which step needs the user's approval next")
    s.add_argument("job"), s.set_defaults(f=cmd_stage)
    s = sp.add_parser("approve", help="record the user's yes for ONE step (clips | design | captions | final); only after they said yes")
    s.add_argument("job"), s.add_argument("step", choices=["clips", "design", "captions", "final"]), s.add_argument("--ids", help="clips only: comma-separated clip ids to keep (default: those that advance)")
    s.add_argument("--min-virality", type=int, default=65), s.add_argument("--note"), s.add_argument("--override-check", action="store_true", help="approve although the self-check did not pass (the user was told why)")
    s.set_defaults(f=cmd_approve)
    s = sp.add_parser("check", help="the model's own review (render, critics, fixes, scorecards) that must pass before the user is asked to approve design/final")
    s.add_argument("job"), s.set_defaults(f=cmd_check)
    s = sp.add_parser("sync", help="caption timing vs the real audio for one clip (lag, words starting in silence); --apply fixes a constant lag")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--apply", action="store_true"), s.set_defaults(f=cmd_sync)
    s = sp.add_parser("verify", help="check a finished clip against its own audio: caption timing (re-transcribe) and picture/sound lag")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--model", default="large-v3", help="the reference must be STRONGER than the model that timed the captions (default large-v3; `small` against small cannot see its own bias)"), s.add_argument("--apply", action="store_true"), s.set_defaults(f=cmd_verify)
    s = sp.add_parser("blind", help="stranger test: a fresh reader retells the clip from frames + captions only; --submit stores the verdict")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--submit", metavar="FILE"), s.set_defaults(f=cmd_blind)
    s = sp.add_parser("more", help="the next-best moments of the same video, appended as new clips")
    s.add_argument("job"), s.add_argument("n", type=int, nargs="?", default=5), s.set_defaults(f=cmd_more)
    s = sp.add_parser("viral", help="viral card per clip: estimate + opening + stranger test + a separate critic + pairwise ranking -> ship / revise / drop")
    s.add_argument("job"), s.add_argument("--clip", type=int), s.add_argument("--packet", action="store_true", help="print the critic packets"), s.add_argument("--critic", metavar="FILE"), s.add_argument("--pairs", metavar="FILE")
    s.add_argument("--check", action="store_true", help="exit 1 unless every clip ships"), s.set_defaults(f=cmd_viral)
    s = sp.add_parser("competitors", help="scan a niche / channels for outlier videos (public metadata only): lengths, title patterns, what they share")
    s.add_argument("--niche"), s.add_argument("--channels", nargs="*"), s.add_argument("--n", type=int, default=40), s.add_argument("--shorts", action="store_true", help="only videos of 61 s or less"), s.set_defaults(f=cmd_competitors)
    s = sp.add_parser("learn", help="learning memory: record a job's clips + what you did with them, show priors (n >= 5 only), log real outcomes")
    s.add_argument("--job"), s.add_argument("--niche"), s.add_argument("--outcome", nargs="+", metavar="JOB CLIP [VIEWS PCT]"), s.set_defaults(f=cmd_learn)
    s = sp.add_parser("fetch-plan", help="pick the best windows of a long video (no media) and write a download script to run on YOUR computer")
    s.add_argument("url"), s.add_argument("--cookies"), s.add_argument("--clips", type=int, default=0), s.add_argument("--out", default="fetch_plan"), s.set_defaults(f=cmd_fetch_plan)
    s = sp.add_parser("cookies", help="check a cookies.txt (login cookies present, expiry; no values printed), optionally probe a video")
    s.add_argument("file"), s.add_argument("--probe", metavar="URL"), s.set_defaults(f=cmd_cookies)
    s = sp.add_parser("proxies", help="free-proxy fallback pool for refused downloads (tested against real YouTube media; no cookies through it)")
    s.add_argument("--check", action="store_true", help="test CLIPPER_PROXY / --proxy URL against real YouTube media"), s.add_argument("--proxy"), s.add_argument("--tunnel-help", action="store_true", help="print the SSH-tunnel / Tailscale commands for a home exit"), s.add_argument("--vps"), s.add_argument("--port", type=int, default=1080)
    s.add_argument("--scan", action="store_true"), s.add_argument("--top", type=int, default=40, help="how many of the best cheap-test survivors get the YouTube media test"), s.set_defaults(f=cmd_proxies)
    s = sp.add_parser("po-token", help="check the YouTube PO-token route (bgutil plugin + provider server, or CLIPPER_PO_TOKEN) and print the next steps")
    s.add_argument("--start", action="store_true", help="start the bundled loopback provider (potoken_server/, needs Node 20+)"), s.add_argument("--port", type=int, default=4416)
    s.set_defaults(f=cmd_potoken)
    s = sp.add_parser("attention", help="short-attention viewer review of the rendered clips: stalls, dead first second, frame strip to look at")
    s.add_argument("job"), s.add_argument("clip", type=int, nargs="?"), s.set_defaults(f=cmd_attention)
    s = sp.add_parser("design", help="place zooms, pushes, jump cuts, sfx and music per clip (with reasons); --set FILE to rewrite one clip's design")
    s.add_argument("job"), s.add_argument("clip", type=int, nargs="?"), s.add_argument("--set", metavar="FILE"), s.add_argument("--no-music", action="store_true"), s.add_argument("--music-file"), s.add_argument("--music-title", help="use this library track (title as in `clipper music list`) instead of the top pick")
    s.set_defaults(f=cmd_design)
    s = sp.add_parser("trends", help="scout the niche: which sounds are working in recent videos (yt-dlp metadata only; nothing is downloaded)")
    s.add_argument("--niche"), s.add_argument("--urls", nargs="*", help="channel / hashtag / playlist / video URLs on any site yt-dlp reads"), s.add_argument("--days", type=int, default=30)
    s.add_argument("--per-source", type=int, default=30), s.add_argument("--cookies"), s.add_argument("--out", default="music_trends.json"), s.set_defaults(f=cmd_trends)
    s = sp.add_parser("music-suggest", help="licensed lookalikes for the trending sounds: closest library track + what to search")
    s.add_argument("report", nargs="?", default=None), s.add_argument("--top", type=int, default=8), s.set_defaults(f=cmd_music_suggest)
    s = sp.add_parser("music-swap", help="the platform flagged a track: replace it in every clip that used it and re-export just those")
    s.add_argument("job"), s.add_argument("--claimed", required=True, help="title of the flagged track, as in plan/`clipper music list`"), s.add_argument("--file"), s.add_argument("--license"), s.add_argument("--source")
    s.add_argument("--nomusic", action="store_true", help="also write the no-music versions"), s.set_defaults(f=cmd_music_swap)
    s = sp.add_parser("music", help="background-music library: list | beds (generated placeholders) | add FILE --mood ... --license ... --source ...")
    s.add_argument("action", choices=["list", "beds", "add"]), s.add_argument("file", nargs="?"), s.add_argument("--mood", default="calm"), s.add_argument("--bpm", type=int)
    s.add_argument("--license"), s.add_argument("--source"), s.add_argument("--attribution"), s.add_argument("--title"), s.set_defaults(f=cmd_music)
    s = sp.add_parser("score", help="composite score per clip (retention, cut/ending, captions/framing, audio, moment); writes scorecards/")
    s.add_argument("job"), s.set_defaults(f=cmd_score)
    s = sp.add_parser("retranscribe", help="second pass with a stronger Whisper model on ONE clip's window (unreliable transcript, wrong names)")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--model", default="medium", help="light|balanced|quality|<whisper model id>"), s.add_argument("--language", help="force the language (e.g. hi)"), s.add_argument("--whisper-text", action="store_true", help="use Whisper's own words instead of keeping the caption spelling"), s.set_defaults(f=cmd_retranscribe)
    s = sp.add_parser("variants", help="A/B version of a clip: different hook headline + caption look")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--headline"), s.add_argument("--style"), s.add_argument("--trial", action="store_true", help="3 hook variants of the clip (claim / question / answer)"), s.set_defaults(f=cmd_variants)
    s = sp.add_parser("split", help="Part 1 / Part 2: split a long clip at the sentence end nearest --at seconds (default: middle)")
    s.add_argument("job"), s.add_argument("clip", type=int), s.add_argument("--at", type=float), s.set_defaults(f=cmd_split)
    s = sp.add_parser("reel", help="highlight reel from the top rendered clips (best ~10 s of each)")
    s.add_argument("job"), s.add_argument("--top", type=int, default=6), s.add_argument("--per", type=float, default=10.0), s.add_argument("--max", type=float, default=75.0), s.add_argument("--out"), s.set_defaults(f=cmd_reel)
    s = sp.add_parser("timings", help="seconds per stage of this job")
    s.add_argument("job"), s.set_defaults(f=cmd_timings)
    s = sp.add_parser("render")
    s.add_argument("job"), s.add_argument("--draft", action=argparse.BooleanOptionalAction, default=None), s.add_argument("--clips", help="render only these clip ids (e.g. 1,3); the others keep their last render")
    s.set_defaults(f=cmd_render)
    s = sp.add_parser("export")
    s.add_argument("job"), s.add_argument("--out"), s.add_argument("--all", action="store_true"), s.add_argument("--variants", choices=["nomusic"], nargs="*", default=[], help="nomusic: also write each clip without the music bed (add the platform's trending sound in the app)"), s.add_argument("--min-score", type=int, help="export only clips whose composite score is at least N and that have no blockers (default: no gate)")
    s.set_defaults(f=cmd_export)
    s = sp.add_parser("monitor", help="low-level: record + detect only (use `watch` for the full automatic workflow)")
    s.add_argument("src"), s.add_argument("--out", default="live-out"), s.add_argument("--channel"), s.add_argument("--chat-file")
    s.add_argument("--latency", type=float, default=8.0), s.add_argument("--no-record", action="store_true")
    s.add_argument("--warmup-bins", type=int, default=10), s.add_argument("--pre", type=float, default=120), s.add_argument("--post", type=float, default=60)
    s.add_argument("--max-seconds", type=float), s.add_argument("--no-stt", action="store_true")
    s.set_defaults(f=cmd_monitor)
    s = sp.add_parser("serve", help="local HTTP API (127.0.0.1, bearer token printed at start)")
    s.add_argument("--port", type=int, default=8765)
    s.set_defaults(f=cmd_serve)
    sp.add_parser("mcp", help="MCP server over stdio").set_defaults(f=cmd_mcp)
    s = sp.add_parser("ingest-server", help="local RTMP ingest (MediaMTX) for OBS/ffmpeg pushes")
    s.add_argument("--port", type=int, default=1935), s.add_argument("--bind", default="127.0.0.1", help="use 0.0.0.0 only on a trusted network")
    s.set_defaults(f=cmd_ingest_server)
    s = sp.add_parser("kick-relay", help="receive Kick's official chat webhooks (signature-verified) into a jsonl for --chat-file")
    s.add_argument("--port", type=int, default=8787), s.add_argument("--out", default="kick-chat.jsonl"), s.add_argument("--bind", default="127.0.0.1", help="expose via a tunnel; 0.0.0.0 only if you must")
    s.set_defaults(f=cmd_kick_relay)
    s = sp.add_parser("sync-check", help="measure chat-vs-video skew from a finished run")
    s.add_argument("out"), s.set_defaults(f=cmd_sync_check)
    s = sp.add_parser("critique", help="editor-critic review of the real files (auto critics, or --packet/--submit/--unavailable for the vision critic)")
    s.add_argument("job"), s.add_argument("names", nargs="*", help="cut story pace captions framing frames audio"), s.add_argument("--packet", action="store_true")
    s.add_argument("--submit"), s.add_argument("--unavailable", metavar="WHY")
    s.set_defaults(f=cmd_critique)
    sp.add_parser("fix", help="apply the critics' mechanical edits (once per clip+issue)").add_argument("job"), sp.choices["fix"].set_defaults(f=cmd_fix)
    sp.add_parser("polish", help="critique -> fix -> re-render, max 3 rounds").add_argument("job"), sp.choices["polish"].set_defaults(f=cmd_polish)
    s = sp.add_parser("bench", help="score selection/boundaries against reviewed reference timestamps")
    s.add_argument("golden"), s.add_argument("--clips", type=int)
    s.set_defaults(f=cmd_bench)
    s = sp.add_parser("doctor", help="what works on this machine")
    s.add_argument("--json", action="store_true"), s.add_argument("--chat", action="store_true", help="also probe the Twitch/Kick chat endpoints (network)"), s.set_defaults(f=cmd_doctor)
    s = sp.add_parser("models", help="list/fetch optional AI models (verified, resumable; large ones need --yes)")
    s.add_argument("action", choices=["list", "fetch"]), s.add_argument("name", nargs="?"), s.add_argument("--yes", action="store_true")
    s.set_defaults(f=cmd_models)
    s = sp.add_parser("styles", help="list caption presets; --preview sheet.png renders them")
    s.add_argument("--preview"), s.set_defaults(f=cmd_styles)
    s = sp.add_parser("selftest", help="run the offline test suite (pytest)")
    s.add_argument("--live", action="store_true", help="also run the RTMP/MediaMTX end-to-end tests (minutes)"), s.set_defaults(f=cmd_selftest)
    a = p.parse_args(argv)
    for k, v in load_config().items():  # config-file defaults fill only what the user did not set
        if hasattr(a, k) and getattr(a, k) in (None, False):
            setattr(a, k, v)
    for k in ("src",):
        if hasattr(a, k):
            try:
                validate_source(getattr(a, k))
            except ValueError as e:
                sys.exit(f"invalid source: {e}")
    a.f(a)


if __name__ == "__main__":
    main()
