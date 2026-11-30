"""Resumable pipeline. Every stage writes one artifact; a stage whose artifact exists is skipped.
So a crash, a failed render or an edit never repeats download, transcription or analysis."""
import concurrent.futures as cf, json, os, re, shutil, time, uuid
from pathlib import Path
from . import chat as chat_mod, edges, ingest, judge, layouts, render as R, score, signals as S, transcribe as T
from .util import check_disk, digest, file_fingerprint, hms, jload, jsave, log_event, note_skipped, pid_alive, probe, skipped, validate_source

FAST_MIN_S = 900  # --fast only matters (and only applies) to sources longer than this
STAGES = ["ingest", "transcribe", "signals", "candidates", "select", "speakers", "render", "qc"]
ART = {"ingest": "source.json", "transcribe": "transcript.json", "signals": "signals.json", "candidates": "candidates.json",
       "select": "plan.json", "speakers": "speakers.json", "render": "render.json", "qc": "report.json"}
DEFAULTS = {"clips": 0, "profile": "auto", "style": "auto", "model": "balanced", "chat": None, "cookies": None,
            "transcript": None, "fast": False, "chat_full": False, "draft": False, "upscale": "auto", "speakers": "auto",
            "quality": "normal", "live_events": None, "style_file": None, "logo": None, "fade": False, "platform": "universal", "review": False, "lite": False, "transcript_source": "auto", "windows": None}
# which options each stage's result depends on. Upstream stages are chained in automatically, so e.g. `clips` (select) invalidates
# select/speakers?/render/qc but never ingest/transcribe/signals/candidates; `style` is only consulted at render time.
STAGE_OPTS = {
    "ingest": ("cookies", "chat_full", "lite", "windows"), "transcribe": ("model", "transcript", "fast", "transcript_source"), "signals": ("chat",),
    "candidates": ("profile", "live_events"),
    "select": ("clips", "upscale"),
    "speakers": ("speakers",), "render": ("draft", "style", "style_file", "logo", "fade", "quality", "upscale", "platform"), "qc": ("draft",),
}
DEPS = {"ingest": [], "transcribe": ["ingest"], "signals": ["transcribe"], "candidates": ["signals"], "select": ["candidates"],
        "speakers": ["transcribe", "select"], "render": ["select", "speakers"], "qc": ["render"]}


def source_fingerprint(src):
    """Local file: size + sampled content hash. URL: the URL itself (the downloaded file is fingerprinted at ingest)."""
    p = Path(src)
    return "file:" + file_fingerprint(p) if p.exists() and p.is_file() else "url:" + digest(src)


def _optval(o, k):
    v = o.get(k)
    if k in ("chat", "transcript", "live_events", "style_file", "logo") and v and Path(str(v)).is_file():
        return [str(v), file_fingerprint(v)]  # an edited chat/transcript file must invalidate what depends on it
    return v


class Job:
    def __init__(self, root, jid):
        self.dir = Path(root) / jid
        self.id = jid

    def p(self, *a):
        return self.dir.joinpath(*a)

    @property
    def opts(self):
        return jload(self.p("job.json"), {})

    def log(self, event, **kw):
        log_event(self.p("run.log"), event, job=self.id, **kw)

    def expected_hash(self, st):
        """Hash of everything this stage's output depends on: its options, the source, and the hashes of upstream stages."""
        o = self.opts
        src = jload(self.p("source.json"), {}) if st != "ingest" else {}
        base = o.get("src_fp") if st == "ingest" else src.get("fingerprint")
        if st == "ingest":  # a local file is re-fingerprinted on every run: editing/replacing the file invalidates everything
            base = source_fingerprint(o.get("src", ""))
        extra = file_fingerprint(self.p("judgments.json")) if st == "select" and self.p("judgments.json").exists() else None  # agent scores change the selection
        if st == "transcribe" and o.get("fast"):
            extra = o.get("clips")  # fast mode transcribes ~3x `clips` windows, so the window count is an input there (and only there)
        return digest(st, base, {k: _optval(o, k) for k in STAGE_OPTS[st]}, [self.stored_hash(d) or "?" for d in DEPS[st]], extra, "v5")

    def stored_hash(self, st):
        return (jload(self.p("stages.json"), {}) or {}).get(st)

    def mark(self, st, h):
        d = jload(self.p("stages.json"), {}) or {}
        d[st] = h
        jsave(self.p("stages.json"), d)

    def done(self, st):
        """Artifact exists AND was produced from inputs identical to the current ones (chained through upstream stages)."""
        if not self.p(ART[st]).exists():
            return False
        stored = self.stored_hash(st)
        return bool(stored) and stored == self.expected_hash(st) and all(self.done(d) for d in DEPS[st])

    def invalidate(self, frm):
        """Remove `frm` and every stage that (transitively) depends on it."""
        todo, seen = [frm], set()
        while todo:
            st = todo.pop()
            if st in seen:
                continue
            seen.add(st)
            if st == "render" and self.p(ART[st]).exists():  # `render --clips`: the clips not being re-rendered keep their last file
                shutil.copyfile(self.p(ART[st]), self.p("render.prev.json"))
            if st == "select" and self.p(ART[st]).exists():  # keep the user's/model's per-clip edits: _select carries them over to the same clips by key
                shutil.copyfile(self.p(ART[st]), self.p("plan.prev.json"))
            self.p(ART[st]).unlink(missing_ok=True)
            todo += [s for s, d in DEPS.items() if st in d]
        h = jload(self.p("stages.json"), {}) or {}
        for st in seen:
            h.pop(st, None)
        jsave(self.p("stages.json"), h)

    def lock(self):
        """One writer per job: a lock file naming this pid; a stale lock (dead pid) is taken over."""
        lf = self.p("job.lock")
        self.dir.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(lf, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    pid = int(lf.read_text() or 0)
                except (OSError, ValueError):
                    pid = 0
                if pid_alive(pid) and pid != os.getpid():
                    return False
                lf.unlink(missing_ok=True)
        return False

    def unlock(self):
        self.p("job.lock").unlink(missing_ok=True)


def create(src, root, **opts):
    """One job directory per SOURCE content (so the expensive download/transcription is shared by every run on that source); options
    live in job.json and per-stage input hashes decide what is stale. Each run gets its own run_id for the report."""
    src = validate_source(src)
    jid = digest(source_fingerprint(src))[:10]
    j = Job(root, jid)
    # options are NOT inherited from earlier runs on this source: omitted means default (stage hashes keep what is still valid cached)
    new = {**DEFAULTS, "src": src, **{k: v for k, v in opts.items() if v is not None}, "run_id": uuid.uuid4().hex[:12]}
    jsave(j.p("job.json"), new)
    return j


def next_step(j):
    for st in STAGES:
        if not j.done(st):
            return st
    return None


def run_stage(j, st):
    o = j.opts
    t0 = time.time()
    j.log("stage_start", stage=st)
    globals()[f"_{st}"](j, o)
    j.mark(st, j.expected_hash(st))
    if skipped():
        jsave(j.p("features.json"), {**(jload(j.p("features.json"), {}) or {}), **skipped()})
    dt = round(time.time() - t0, 1)
    j.log("stage_done", stage=st, seconds=dt)
    return dt


def run(j, stop_after="qc", log=print):
    """Run stale stages in order. A stage whose inputs changed is re-run (and its downstream with it); finished stages are skipped."""
    if not j.lock():
        raise SystemExit(f"job {j.id} is being processed by another process (job.lock)")
    try:
        while (st := next_step(j)) and STAGES.index(st) <= STAGES.index(stop_after):
            if j.p(ART[st]).exists():  # stale: remove it and everything downstream
                j.invalidate(st)
            log(f"[{st}] ...")
            log(f"[{st}] done in {run_stage(j, st)}s")
    finally:
        j.unlock()
    return next_step(j)


EDIT_KEYS = {"captions_trust", "music_entry", "design", "tighten", "sfx", "caption_y", "start_sentences", "end_sentences", "complete", "start_shift", "end_shift", "captions", "caption_scale", "zoom", "layout", "focus_x", "drop", "broll_dir", "no_broll", "music",
             "music_db", "audio", "upscale", "interpolate", "zooms_clear", "zoom_add", "logo", "fade", "regions", "pct", "swap", "filler", "hook", "progress",
             "caption_edits", "caption_emoji", "caption_emphasis", "layout_proposal", "headline_full", "mask_caps", "cap_shift", "cold_open", "skip", "av_lag", "hook_style", "nocaps", "cam_sr", "layout_approve", "layout_reject", "card"}


def _music_from(m):
    """Plan form of a music choice: a catalog entry (file relative to the library, or absolute) or a user-supplied dict -> {"file", "db", licence fields}, or None."""
    from . import music as MU
    if not isinstance(m, dict):
        return None
    f = Path(m["file"]) if Path(m["file"]).is_absolute() else MU.home() / m["file"]
    return {"file": str(f), "db": -20.0, "start": float(m.get("start") or 0.0), **{k: m.get(k) for k in ("title", "license", "source", "attribution", "placeholder")}}


def _by_sentence(c, words, ops):
    """Chat edits in the editor's units: whole sentences (boundaries.shift_sentences). The audio edge check runs afterwards."""
    from . import boundaries as B
    p = B.shift_sentences(words, c["final_words"], end=ops.get("end_sentences") or 0, start=ops.get("start_sentences") or 0, complete=bool(ops.get("complete")))
    grow = (p["final_end"] - p["final_start"]) - (c["final_end"] - c["final_start"]) if "final_end" in c and "final_start" in c else 0.0
    if ops.get("complete") and not (ops.get("end_sentences") or ops.get("start_sentences")) and grow > COMPLETE_MAX_GROW_S:
        c["issues"] = list(dict.fromkeys(list(c.get("issues", [])) + ["no_sentence_end_nearby"]))  # unpunctuated stream speech: "finish the sentence" would add minutes; keep the cut, say so
        return
    c["final_start"], c["final_end"], c["final_words"] = p["final_start"], p["final_end"], p["final_words"]


COMPLETE_MAX_GROW_S = 25.0   # `--complete` may add at most this much; a runaway "sentence" in unpunctuated speech is refused (real run: 20 s clip -> 84 s)
VARIANT_STYLES = ["seam", "kinetic", "highlighter", "comic", "stagedir", "cleanpro"]


def add_variant(j, cid, headline, style=None):
    """A second version of one moment with a different hook headline and caption look, for A/B posting. It is a normal plan clip (own id, reviewed, rendered, exported) marked
    `variant_of`. Variants are not re-created by a later re-judge: add them after the clips are final. -> the new clip."""
    import copy
    plan = jload(j.p("plan.json"))
    c = next((c for c in plan["clips"] if c["id"] == cid), None)
    if c is None:
        raise SystemExit(f"no such clip {cid}")
    nid = max(x["id"] for x in plan["clips"]) + 1
    cur = (c.get("caption") or {}).get("style")
    v = copy.deepcopy(c)
    v.update(id=nid, key=f"{c.get('key')}_v{nid}", variant_of=cid, headline=str(headline)[:60], dropped=False, title=f"{c.get('title', '')} (variant)".strip())
    v["caption"] = {**(v.get("caption") or {}), "style": style or next((x for x in VARIANT_STYLES if x != cur), VARIANT_STYLES[0])}
    plan["clips"].append(v)
    jsave(j.p("plan.json"), plan)
    j.invalidate("render")
    return v


def trial_headlines(c):
    """claude-editing-skills trial reel: the SAME clip with 3 different promises (not 3 fonts): the claim, the question/post-headline, the number or answer. -> up to 3 distinct headlines."""
    st = c.get("story") or {}
    raw = [c.get("hook_text") or c.get("headline"), st.get("hook") or c.get("hook_alt") or c.get("title"), st.get("answer") or st.get("label") or st.get("payoff")]
    out = []
    for h in raw:
        h = " ".join(str(h or "").split()[:8]).strip()
        if h and h.lower() not in [o.lower() for o in out]:
            out.append(h)
    return out


def add_trial(j, cid):
    """3 variants (one headline + caption style each) of one moment: post all the same day, keep the best 3-second hold. -> list of new clips (the first headline stays on the original)."""
    plan = jload(j.p("plan.json"))
    c = next((c for c in plan["clips"] if c["id"] == cid), None)
    if c is None:
        raise SystemExit(f"no such clip {cid}")
    hs = trial_headlines(c)
    return [add_variant(j, cid, h, VARIANT_STYLES[k % len(VARIANT_STYLES)]) for k, h in enumerate(hs[1:], 1)]


def split_clip(j, cid, at=None):
    """Part 1 / Part 2: cut a long clip (>= 40 s) at the sentence end nearest `at` seconds (clip-relative; default: the middle), preferring a real pause, so part 1 ends on
    a beat and part 2 starts on a thought. The original is dropped; the two parts are normal clips titled "(1/2)" and "(2/2)". -> (part1, part2)."""
    import copy
    from . import boundaries as B
    plan, words = jload(j.p("plan.json")), jload(j.p("transcript.json"))["words"]
    c = next((c for c in plan["clips"] if c["id"] == cid), None)
    if c is None:
        raise SystemExit(f"no such clip {cid}")
    if c["final_end"] - c["final_start"] < 40:
        raise SystemExit("a clip under 40 s is not worth splitting")
    sents = B.sentences(words)
    f0, f1 = c["final_words"]
    k0, k1 = B._sent_of(sents, f0), B._sent_of(sents, f1)
    target = c["final_start"] + (at if at is not None else (c["final_end"] - c["final_start"]) / 2)
    def cost(k):
        gap = words[sents[k + 1][0]]["s"] - words[sents[k][1]]["e"]
        return abs(words[sents[k][1]]["e"] - target) - (3.0 if gap >= 0.5 else 0.0)
    if k1 <= k0:
        raise SystemExit("one sentence: nothing to split at")
    k = min(range(k0, k1), key=cost)
    nid = max(x["id"] for x in plan["clips"]) + 1
    out = []
    for n, (a, b) in enumerate(((sents[k0][0], sents[k][1]), (sents[k + 1][0], sents[k1][1])), 1):
        p_ = B._pack(words, a, b, a, b)
        v = copy.deepcopy(c)
        v.update(id=nid + n - 1, key=f"{c.get('key')}_p{n}", part_of=cid, part=n, dropped=False, final_start=p_["final_start"], final_end=p_["final_end"], final_words=[a, b], text=p_["text"],
                 title=f"{c.get('title', '')} ({n}/2)".strip(), headline=f"PART {n}", zooms=[], issues=B.validate(words, {**v, "final_words": [a, b], "final_start": p_["final_start"], "final_end": p_["final_end"]}))
        v.pop("peak", None)
        out.append(v)
    c["dropped"] = True
    plan["clips"] += out
    jsave(j.p("plan.json"), plan)
    j.invalidate("render")
    return out


def channel_of(j):
    """The source's channel/uploader name (lower-case key for the streamer profile) or ''."""
    m = (jload(j.p("source.json")) or {}).get("meta") or {}
    return str(m.get("channel") or m.get("uploader") or "")


def more_clips(j, n=5):
    """Deliver the next-best moments: raise the clip count by n, re-select, and APPEND the new ones with fresh ids (existing clips keep their ids, edits, approvals and
    `dropped` marks; a clip the user rejected is never brought back). -> the new clips."""
    old = jload(j.p("plan.json"))
    if not old:
        raise SystemExit("no plan yet: run the job first")
    base = len(old["clips"])
    o = j.opts
    o["clips"] = base + n
    jsave(j.p("job.json"), o)
    j.invalidate("select")
    run(j, "select")
    new = jload(j.p("plan.json"))
    known = {c.get("key"): c for c in old["clips"]}
    top_id = max(c["id"] for c in old["clips"])
    merged = [c for c in old["clips"]]
    added = []
    for c in new["clips"]:
        if c.get("key") in known:
            continue
        top_id += 1
        c["id"] = top_id
        merged.append(c)
        added.append(c)
    new["clips"] = merged
    jsave(j.p("plan.json"), new)
    j.invalidate("render")
    return added


def retranscribe_clip(j, cid, model="medium", pad=3.0, keep_text=None, language=None):
    """Second pass on ONE chosen clip with a stronger Whisper model (profile name or model id): the words inside the clip window (plus `pad` s) are replaced, the clip's
    word range, text, issues and reliability are recomputed, and only that clip re-renders. Use it when a clip's transcript was flagged unreliable or captions need to be right."""
    from . import boundaries as B, reliability
    plan, tr = jload(j.p("plan.json")), jload(j.p("transcript.json"))
    c = next((c for c in plan["clips"] if c["id"] == cid), None)
    if c is None:
        raise SystemExit(f"no such clip {cid}")
    src = jload(j.p("source.json"))
    a, b = max(0.0, c["final_start"] - pad), c["final_end"] + pad
    old_win = [w for w in tr["words"] if a <= w["s"] < b]
    from_captions = bool(old_win) and sum(w.get("src") == "yt" for w in old_win) >= len(old_win) / 2
    keep_text = from_captions if keep_text is None else keep_text   # YouTube captions: keep their spelling, take Whisper's measured times
    new = T.transcribe_ranges(src["path"], [(a, b)], j.p("cache", "whisper2", re.sub(r"\W+", "_", model)), model, language=language)
    if keep_text and old_win and new:
        from . import retime
        al, st = retime.align_words(old_win, new)
        if st["matched"] >= 0.4:
            new = [{**w, "src": "yt+whisper"} for w in al]
        else:  # Whisper cannot hear the speech either (loud game audio): keep the caption text and place it on the voiced audio instead
            x = edges.pcm(src["path"], a, b - a)
            if x is not None:
                new = retime.respace(old_win, x, 16000, a)
                note_skipped("retime", f"only {st['matched']:.0%} of the caption words matched Whisper: kept the caption text and re-spaced it on the voiced audio")
    words = sorted([w for w in tr["words"] if not (a <= w["s"] < b)] + new, key=lambda w: w["s"])
    jsave(j.p("transcript.json"), {**tr, "words": words})
    ids = [i for i, w in enumerate(words) if w["s"] >= c["final_start"] - 0.05 and w["e"] <= c["final_end"] + 0.05]
    if ids:
        c["final_words"] = [ids[0], ids[-1]]
        c["text"] = " ".join(w["w"] for w in words[ids[0]:ids[-1] + 1])
        c["issues"] = B.validate(words, c)
    c["transcript"] = reliability.window_reliability(words, c["final_start"], c["final_end"])
    c["sync"] = sync_clip(j, c, words)
    c["caption"].pop("edits", None)  # word indices changed: old per-word edits no longer point at the same words
    jsave(j.p("plan.json"), plan)
    j.invalidate("render")
    return c


def sync_clip(j, c, words=None, apply=True, min_lag=0.12):
    """Measure the clip's caption timing against the real audio (retime.sync_report). With apply, a lag of at least min_lag that clearly helps is added to the
    clip's words in transcript.json. -> the report dict (plus "applied")."""
    from . import retime
    tr = jload(j.p("transcript.json"))
    words = tr["words"] if words is None else words
    src = jload(j.p("source.json"))["path"]
    t0 = max(0.0, c["final_start"] - 1.0)
    x = edges.pcm(src, t0, c["final_end"] - t0 + 1.0)
    cw = [w for w in words if c["final_start"] - 0.01 <= w["s"] < c["final_end"] - 0.05]
    if x is None or not cw:
        return {"lag": 0.0, "gain": 0.0, "applied": False, "silent_starts": None, "silent_after": None}
    r = retime.sync_report(cw, x, 16000, t0)
    r["applied"] = False
    if apply and r.get("assessable") and abs(r["lag"]) >= min_lag and r["gain"] >= 0.05:
        ids = {id(w) for w in cw}
        tr["words"] = [({**w, "s": round(w["s"] + r["lag"], 3), "e": round(w["e"] + r["lag"], 3)} if id(w) in ids else w) for w in words]
        jsave(j.p("transcript.json"), tr)
        r["applied"] = True
    return r


def _source_motion(j, c):
    """(t0, per-0.25 s mean frame change) of the clip's span in the source, or None when it cannot be decoded: lets the cold open pick a teaser the viewer can SEE."""
    try:
        from . import attention as AT
        src = jload(j.p("source.json"))["path"]
        s, e = c["final_start"], c["final_end"]
        fr = AT.frames_range(src, s, e - s)
        return (s, [float(x) for x in AT.motion(fr)]) if fr is not None and len(fr) > 4 else None
    except Exception:
        return None


def edit_clip(j, cid, ops, log=True):
    """The single place clips are modified (CLI, MCP and critic auto-fixes all come here). Invalidates only the render."""
    from . import boundaries as B, extras
    bad = set(ops) - EDIT_KEYS
    if bad:
        raise SystemExit(f"unknown edit op(s): {sorted(bad)}")
    if log:  # what the USER asked for in chat (auto-fixes pass log=False): the learning memory counts the edits people keep asking for
        try:
            with open(j.p("edits.log.jsonl"), "a") as f:
                f.write(json.dumps({"clip": cid, "ops": sorted(k for k, v in ops.items() if v is not None)}) + "\n")
        except OSError:
            pass
    plan, words = jload(j.p("plan.json")), jload(j.p("transcript.json"))["words"]
    c = next((c for c in plan["clips"] if c["id"] == cid), None)
    if c is None:
        raise SystemExit(f"no such clip {cid}")
    if any(ops.get(k) for k in ("end_sentences", "start_sentences", "complete")):
        _by_sentence(c, words, ops)
    if ops.get("start_shift") or ops.get("end_shift"):
        c["focus_auto"] = None  # shots changed
        c["final_start"] = round(max(0.0, c["final_start"] + ops.get("start_shift", 0)), 3)
        c["final_end"] = round(c["final_end"] + ops.get("end_shift", 0), 3)
    if "captions" in ops:
        c["caption"]["style"] = ops["captions"]
    if ops.get("caption_edits") is not None:  # the model's fixes/emphasis/emoji: strict, all-or-nothing, indices must be inside this clip
        from . import captions as CAP
        ed, errs = CAP.validate_edits(ops["caption_edits"], *c["final_words"])
        if errs:
            raise SystemExit("caption edits rejected, nothing applied:\n  " + "\n  ".join(errs))
        cur = c["caption"].setdefault("edits", {})
        for k, v in ed.items():
            cur[k] = {**cur.get(k, {}), **v} if isinstance(v, dict) else sorted({*cur.get(k, []), *v} if k != "emoji" else v, key=lambda x: x if isinstance(x, int) else x["word"])
    if ops.get("caption_edits") == {}:
        c["caption"].pop("edits", None)
    for k, ck in (("caption_emoji", "emoji"), ("caption_emphasis", "emphasis")):
        if k in ops:
            c["caption"][ck] = ops[k]
    if ops.get("design") is not None:  # {"zooms": [...], "sfx": bool, "tighten": bool, "music": catalog entry | None | "off"}
        from . import design as D
        dz = ops["design"]
        clean, errs = D.validate(dz, c["final_end"] - c["final_start"])
        if errs:
            raise SystemExit("design rejected, nothing applied:\n  " + "\n  ".join(errs))
        c["zooms"], c["sfx"] = clean["zooms"], clean.get("sfx", True)
        if "cues" in dz:
            c["cues"] = clean["cues"]
        if "tighten" in clean:
            c["tighten"] = clean["tighten"]
        if "music" in dz:
            c["music"] = _music_from(dz["music"])
        c["design"] = {"why": dz.get("why", []), "by": dz.get("by", "rules")}
    if "music_entry" in ops:  # only the music: a catalog entry/dict, or None for no music (used by `music swap`, `design --music-*`)
        c["music"] = _music_from(ops["music_entry"])
    if "tighten" in ops:  # remove pauses over 0.8 s inside the clip (jump cuts); opt-in
        c["tighten"] = ops["tighten"] == "on"
    if "captions_trust" in ops:  # the user (or you, after fixing the words) vouches for this clip's text: automatic captions go back on
        c["captions_trust"] = ops["captions_trust"] == "on"
    if "sfx" in ops:  # synthesised pop at the headline + whoosh before each punch-in (opt-in)
        c["sfx"] = ops["sfx"] == "on"
    if "caption_y" in ops:  # px: + moves the captions UP (bottom margin grows), - down; clamped so they stay on the frame
        c["caption"]["y"] = max(-300, min(900, int(ops["caption_y"])))
    if "caption_scale" in ops:
        c["caption"]["scale"] = ops["caption_scale"]
    if "zoom" in ops:
        c["zoom"] = None if ops["zoom"] <= 1 else ops["zoom"]
    if "zoom_add" in ops:
        c.setdefault("zooms", []).append(ops["zoom_add"])
    if ops.get("zooms_clear"):
        c["zooms"] = []
    if ops.get("layout") not in (None, "fill", "fit") and ops["layout"] not in layouts.LAYOUTS:
        raise SystemExit(f"unknown layout {ops['layout']!r}; choose from fill, fit, {', '.join(layouts.LAYOUTS)}")
    if ops.get("layout") in layouts.LAYOUTS:  # the USER decides on multi-region layouts: propose, show the preview, then approve
        raise SystemExit(f"layout {ops['layout']!r} needs the user's approval: clipper layout {j.id} {cid} --propose {ops['layout']} ... (shows a preview), then --approve")
    if ops.get("layout_proposal") is not None:
        pr = ops["layout_proposal"]
        if pr.get("layout") not in layouts.LAYOUTS and pr.get("layout") not in ("fill", "fit"):
            raise SystemExit(f"unknown layout {pr.get('layout')!r}")
        c["layout_proposal"] = {**pr, "status": "proposed"}
    if ops.get("layout_reject"):
        c.pop("layout_proposal", None)
    if ops.get("layout_approve"):
        pr = c.get("layout_proposal")
        if not pr or pr.get("status") != "proposed":
            raise SystemExit("no proposed layout for this clip: clipper layout JOB CLIP --propose NAME ...")
        c["layout"] = pr["layout"]
        for k in ("regions", "pct", "swap", "filler", "card"):
            if pr.get(k) is not None:
                c[k] = pr[k]
        c["layout_proposal"] = {**pr, "status": "approved"}
        try:  # an approved layout is remembered for the channel: the next job proposes it again (still needing a yes)
            from . import streamers
            if channel_of(j) and pr.get("regions"):
                streamers.save(channel_of(j), layout=pr["layout"], cam=(pr["regions"] or {}).get("cam"), game=(pr["regions"] or {}).get("game"))
        except Exception:
            pass
    if ops.get("layout") in ("fill", "fit"):
        c.pop("layout_proposal", None)
    for k in ("layout", "focus_x", "audio", "upscale", "interpolate", "logo", "fade", "pct", "swap", "progress", "card"):
        if k in ops:
            c[k] = ops[k]
    if "skip" in ops:  # drop a section (clip-relative seconds "A-B", snapped between words): the editor's cut of a rambling stretch; "off" restores
        if ops["skip"] in ("off", "none", ""):
            c.pop("skips", None)
        else:
            try:
                a_rel, b_rel = (float(x) for x in str(ops["skip"]).split("-", 1))
            except ValueError:
                raise SystemExit("skip: give seconds from the clip start as A-B, e.g. --skip 9-19 (or off)")
            sp = extras.skip_span(words, c["final_start"], c["final_end"], a_rel, b_rel)
            if sp is None:
                raise SystemExit("skip: that range is under 1 s once snapped between words, or touches the opening")
            c["skips"] = [{"a": x, "b": y} for x, y in extras.merge_spans([(k["a"], k["b"]) for k in c.get("skips") or []] + [sp])]
    if "cold_open" in ops:  # show the payoff beat first, then rewind (a PROPOSAL the user sees in the draft); "off" removes it
        from . import design as D
        if ops["cold_open"] in ("on", "auto"):
            r = D.cold_open_range(c, words, cuts=(jload(j.p("signals.json")) or {}).get("cuts", []), motion=_source_motion(j, c))
            if r is None:
                raise SystemExit("cold open: this clip has no peak far enough from its start (it already opens on the payoff), nothing to flip")
            c["cold_open"] = r
        else:
            c.pop("cold_open", None)
    if "nocaps" in ops:  # "A-B" clip seconds where the game (not the streamer) is talking: no captions there; "off" restores
        if ops["nocaps"] in ("off", "none", ""):
            c.pop("nocaps", None)
        else:
            try:
                a_rel, b_rel = (float(x) for x in str(ops["nocaps"]).split("-", 1))
            except ValueError:
                raise SystemExit("nocaps: give seconds from the clip start as A-B, e.g. --nocaps 12-18 (or off)")
            if b_rel - a_rel < 0.3:
                raise SystemExit("nocaps: that range is under 0.3 s")
            c["nocaps"] = (c.get("nocaps") or []) + [{"a": round(c["final_start"] + a_rel, 3), "b": round(c["final_start"] + b_rel, 3)}]
    if "cam_sr" in ops:  # super-resolve the facecam region only (clipper/sr.py): slow on CPU (~0.7 s per cam frame at 12 fps), looked at before delivery
        c["cam_sr"] = ops["cam_sr"] == "on"
    if "hook_style" in ops:  # "card" = white rounded card with black text; "box" (default) = the red headline box
        c["hook_style"] = None if ops["hook_style"] in ("box", "", None) else ops["hook_style"]
    if "av_lag" in ops:  # measured picture/sound skew in seconds (clipper verify); 0 clears it
        c["av_lag"] = float(ops["av_lag"]) or None
    if "cap_shift" in ops:  # constant caption lag measured by `verify` (seconds, + = later)
        c["cap_shift"] = round(float(ops["cap_shift"]), 3)
    if "mask_caps" in ops:  # mask profanity in the captions (audio untouched)
        c["mask_caps"] = ops["mask_caps"] == "on"
    if "headline_full" in ops:  # keep the headline box on screen for the whole clip (working Shorts do), not only the first 3 s
        c["headline_full"] = ops["headline_full"] == "on"
    if "hook" in ops:  # the headline box text ("auto" = the judge's hook_text, else the title). NOT c["hook"]: that is the local hook SCORE the critics read
        c["headline"] = False if ops["hook"] in ("off", "none") else ops["hook"]
    if ops.get("regions"):  # {cam|cam2|game|ui: "x,y,w,h"} fractions of the SOURCE frame
        bad = set(ops["regions"]) - set(layouts.REGIONS)
        if bad:
            raise SystemExit(f"unknown region(s): {sorted(bad)}; use {layouts.REGIONS}")
        try:
            c.setdefault("regions", {}).update({k: layouts.parse_box(v) for k, v in ops["regions"].items()})
        except ValueError as ex:
            raise SystemExit(str(ex))
    if ops.get("filler"):
        if not Path(ops["filler"]).is_file():
            raise SystemExit(f"filler video not found: {ops['filler']}")
        c["filler"] = str(Path(ops["filler"]).resolve())
    if "broll_dir" in ops:
        c["broll"] = extras.match_broll(words, ops["broll_dir"], c["final_start"], c["final_end"])
    if ops.get("no_broll"):
        c["broll"] = []
    if ops.get("music"):
        c["music"] = {"file": str(Path(ops["music"]).resolve()), "db": ops.get("music_db", -22.0)}
    if ops.get("drop"):
        c["dropped"] = True
    if any(k in ops for k in ("start_shift", "end_shift", "end_sentences", "start_sentences", "complete")):
        c["bounds_locked"] = True  # the user/critic chose these bounds: re-selection must not silently undo them
        c["edge_flags"] = []
    ids = [i for i, w in enumerate(words) if w["s"] >= c["final_start"] - 0.05 and w["e"] <= c["final_end"] + 0.05]
    if ids:
        c["final_words"] = [ids[0], ids[-1]]
        c["issues"] = B.validate(words, c)
        judge.waive_edges(c)
    if c.get("bounds_locked") and not c.get("edge_flags") and c.get("kind") != "event" and ids:  # same audio check as selection: a cut never lands inside a word
        try:
            edges.snap_clip(jload(j.p("source.json"))["path"], c, words)
        except Exception as e:
            note_skipped("audio edge verification", str(e)[:120])
    jsave(j.p("plan.json"), plan)
    j.invalidate("render")
    return c


# ---- stages -------------------------------------------------------------------------------------------------
def _ingest(j, o):
    check_disk(j.dir, float(os.environ.get("CLIPPER_MIN_FREE_GB", 2)))
    if o.get("lite") and re.match(r"https?://", str(o["src"])):  # moments from captions/comments/heatmap, then ONLY those sections are downloaded
        from . import lite
        dg = lite.build_digest(o["src"], j.p("media"), o["cookies"], int(o.get("clips") or 0), windows_dir=o.get("windows"))
        info = probe(dg["path"])
        jsave(j.p("source.json"), {"path": dg["path"], "info": info, "meta": dg["meta"], "viewer_clips": None, "chat": dg.get("chat"), "fingerprint": file_fingerprint(dg["path"]), "heatmap": None,
                                   "sections": dg["sections"], "orig_duration": dg["meta"]["duration"], "url": o["src"],
                                   "captions_words": dg.get("captions_words"), "captions_lang": dg.get("captions_lang")})
        return
    meta = ingest.inspect(o["src"], o["cookies"])
    if meta["state"] == "live":
        raise SystemExit("This source is LIVE. Use `clipper watch <url>` (records, finds moments, finalizes automatically).")
    if meta["state"] in ("auth_required", "unavailable"):
        raise SystemExit(f"{meta['state']}: {meta.get('error')} {meta.get('hint', '')}".strip())
    path = o["src"] if meta["kind"] == "file" else str(ingest.download(o["src"], j.p("media"), o["cookies"]))
    if not path or path == "None" or not Path(path).exists():
        raise SystemExit("download produced no media file")
    info = probe(path)
    if info["duration"] <= 0 or not (info["width"] or info["audio"]):  # a failed download / renamed text file: stop here with a clear reason, not 0 clips and exit 0
        raise SystemExit(f"not a decodable media file (no video/audio stream or zero duration): {path}")
    chat = o["chat"] or next((str(p) for p in j.p("media").glob("*live_chat*")), None) or ingest.fetch_chat(o["src"], j.p("media"), info["duration"], bool(o.get("chat_full")))
    jsave(j.p("source.json"), {"path": str(Path(path).resolve()), "info": info, "meta": {k: v for k, v in meta.items() if k != "heatmap"},
                               "viewer_clips": ingest.fetch_clips(o["src"], j.p("media")), "chat": chat, "fingerprint": file_fingerprint(path), "heatmap": meta.get("heatmap")})


def _transcribe(j, o):
    """Whisper, with the transcript-free signal passes running beside it (CLIPPER_OVERLAP=0 turns that off): wall time is the slower of the two, not the sum."""
    th = None
    if os.environ.get("CLIPPER_OVERLAP", "1") != "0" and not o.get("transcript") and not o.get("fast"):
        import threading
        def go():
            try:
                _heavy_signals(j)
            except BaseException:  # the signals stage recomputes (and reports) if this failed
                pass
        th = threading.Thread(target=go, daemon=True)
        th.start()
    try:
        _transcribe_inner(j, o)
    finally:
        if th:
            th.join()


def _transcribe_inner(j, o):
    src = jload(j.p("source.json"))
    m = src.get("meta") or {}
    prompt = T.vocab_prompt(m.get("title", ""), m.get("uploader") or m.get("channel") or "", T.chat_tokens(ingest.load_chat(src["chat"]) if src.get("chat") else []))
    mode = o.get("transcript_source", "auto")
    use_caps = src.get("captions_words") and not o["transcript"] and (mode == "captions" or (mode == "auto" and not str(src.get("captions_lang") or "en").startswith("en")))
    if o["transcript"]:
        words = T.from_file(o["transcript"])
    elif use_caps:  # non-English video with YouTube captions: they beat Whisper `small` (Hindi: Whisper dropped half the speech and garbled the rest); no Whisper pass at all
        words = jload(src["captions_words"], [])
        note_skipped("Whisper", f"used YouTube's {src['captions_lang']} captions as the transcript (rough punctuation-free ASR; word ends estimated; cuts are still verified in the audio). `--transcript-source whisper` overrides")
    else:
        try:
            if o.get("fast") and src["info"]["duration"] > FAST_MIN_S:  # opt-in: only transcribe the windows the cheap signals (audio, chat, motion) point at
                words = T.transcribe_ranges(src["path"], _fast_ranges(src, o), j.p("cache", "whisper"), o["model"], prompt=prompt)
            else:
                words = T.transcribe(src["path"], src["info"]["duration"], j.p("cache", "whisper"), o["model"], prompt=prompt)
        except ImportError:
            # degrade, do not abort: audio/visual/chat highlights still work without words (event-only clips, no captions)
            note_skipped("transcription", "faster-whisper not installed: speech-based selection and captions are off (pip install faster-whisper, or pass --transcript)")
            words = []
    try:  # word fixes the user saved for this channel ("lucia" -> "Lucia")
        from . import streamers
        prof = streamers.get(channel_of(j))
        if prof and prof.get("fixes"):
            words = streamers.apply_fixes(words, prof["fixes"])
    except Exception:
        pass
    jsave(j.p("transcript.json"), {"words": words})


def _fast_ranges(src, o):
    """Windows worth transcribing, from signals that need no transcript: loudness + chat rate (+ motion for video). ~3x the clips wanted, 150 s each."""
    d, path = src["info"]["duration"], src["path"]
    series = []
    if src["info"]["audio"]:
        series.append(S.audio_rms(path, d))
    if src.get("chat"):
        series.append(S.chat_series_covered(ingest.load_chat(src["chat"]), d, chat_mod.load_coverage(src["chat"])))
    if src["info"]["width"]:
        series.append(S.motion_series(path, d))
    from .util import percentile_rank
    sig = [S.box(percentile_rank(x), 20) for x in series if x and any(x)]
    comb = [sum(s[i] for s in sig) for i in range(int(d) + 1)] if sig else [0.0] * (int(d) + 1)
    return T.pick_ranges(comb, d, max(10, 3 * score.clip_count(d, o["clips"])))


def _heavy_signals(j):
    """The passes that need no transcript (loudness, motion+cuts, sound events, on-screen text), cached in cache/raw_signals.json. Called by the signals stage AND
    started early beside Whisper (overlap) so the two no longer run one after the other."""
    f = j.p("cache", "raw_signals.json")
    got = jload(f)
    if got:
        return got
    src = jload(j.p("source.json"))
    d = src["info"]["duration"]
    vid, has_a = bool(src["info"]["width"]), src["info"]["audio"]
    grp, ocr_hits = {}, {}
    with cf.ThreadPoolExecutor(5) as ex:  # independent ffmpeg/model passes over the same file: run side by side (wall time = the slowest, not the sum)
        f_audio = ex.submit(S.audio_rms, src["path"], d) if has_a else None
        f_vis = ex.submit(S.visual_pass, src["path"], d) if vid else None  # cuts + motion from a single decode
        f_events = ex.submit(S.audio_events, src["path"], d, groups=grp) if has_a else None
        f_ocr = ex.submit(S.ocr_series, src["path"], d, hits=ocr_hits) if vid else None
        audio = [x + 90 for x in f_audio.result()] if f_audio else []
        cutd, cuts, motion, detail = f_vis.result() if f_vis else ([], [], [], [])
        events, ocr = (f_events.result() if f_events else []), (f_ocr.result() if f_ocr else [])
    raw = {"audio": audio, "cutd": cutd, "cuts": cuts, "motion": motion, "detail": detail, "events": events, "ocr": ocr,
           "groups": {g: [round(x, 3) for x in v] for g, v in grp.items()}, "ocr_hits": {str(k): v for k, v in ocr_hits.items()}}
    tmp = Path(str(f) + ".tmp")
    jsave(tmp, raw)
    os.replace(tmp, f)  # a half-written cache must never be read as complete
    return raw


def _signals(j, o):
    src, words = jload(j.p("source.json")), jload(j.p("transcript.json"))["words"]
    d = src["info"]["duration"]
    chat = ingest.load_chat(src["chat"]) if src.get("chat") else []
    raw = _heavy_signals(j)
    audio, cuts, detail, events, ocr, grp, ocr_hits = raw["audio"], raw["cuts"], raw["detail"], raw["events"], raw["ocr"], raw["groups"], raw["ocr_hits"]
    visual = S.fuse_visual(raw["motion"], raw["cutd"]) if raw["motion"] or raw["cutd"] else []
    shift = 0.0
    if chat and audio and chat_mod.load_align(src.get("chat")):  # Kick VOD chat: wall-clock stamps -> measure the real offset against the loudness bursts
        shift, _ = chat_mod.estimate_shift(chat, audio)
        chat = [{**c, "t": c["t"] + shift} for c in chat] if shift else chat
    chat_s, chat_info = S.chat_series_covered(chat, d, chat_mod.load_coverage(src.get("chat")), with_info=True) if chat else ([], {})
    if chat_info is not None and chat:
        chat_info["aligned_shift_s"] = shift
    sig = {"speech": S.text_series(words, d), "audio": audio, "visual": visual, "chat": chat_s, "heat": S.heat_series(src.get("heatmap"), d), "events": events, "ocr": ocr,
           "clips": S.clips_series(jload(src["viewer_clips"], []), d) if src.get("viewer_clips") else []}
    jsave(j.p("signals.json"), {**sig, "event_groups": grp, "ocr_hits": ocr_hits, "cuts": cuts, "detail": detail, "chat_spikes": S.spikes(sig["chat"], min_abs=8) if chat else [], "chat_info": chat_info,
                                "models": [m for m, k in (("PANNs", "events"), ("RapidOCR", "ocr")) if any(sig[k])]})


def _candidates(j, o):
    src, words, sig = jload(j.p("source.json")), jload(j.p("transcript.json"))["words"], jload(j.p("signals.json"))
    d = src["info"]["duration"]
    secs = src.get("sections")
    prof = score.auto_profile(words, d, sig) if o["profile"] == "auto" else o["profile"]
    skip = set(os.environ.get("CLIPPER_EXCLUDE_SIGNALS", "").split(","))  # benchmarks labelled from viewer clips must not also use them as a signal (circular)
    series = {k: ([] if k in skip else sig.get(k, [])) for k in ("speech", "audio", "visual", "chat", "events", "ocr", "heat", "clips")}
    cs = score.candidates(words, d, series, prof, n=min(120, max(40, score.clip_count(d, o["clips"]) * 4)), cuts=sig.get("cuts"), reaction=sig.get("events"))
    if secs:  # lite digest: a candidate must stay inside one downloaded section
        from . import lite
        cs = lite.clamp_to_sections(cs, secs)
    if o.get("live_events") and Path(o["live_events"]).exists():  # candidates found during the stream: same refinement, small evidence bonus
        cs = score.dedupe(sorted(cs + score.live_candidates(words, d, jload(o["live_events"], []), sig.get("cuts")), key=lambda c: -c["score"]))
    flat = [c for c in cs if S.flat_share(sig.get("detail"), c["final_start"], c["final_end"]) >= S.FLAT_SHARE]  # ad breaks, "starting soon", solid/blurred slates are not moments
    cs = [c for c in cs if c not in flat]
    jsave(j.p("candidates.json"), {"candidates": cs, "profile": prof, "dropped_flat": [[round(c["final_start"], 1), round(c["final_end"], 1)] for c in flat]})


def auto_zoom(c, layout):
    """Conservative: at most ONE punch-in, only on a strong clip, on the fused peak, in fill layout. Render drops it if a cut is near."""
    d, t = c["final_end"] - c["final_start"], c["peak"] - c["final_start"] - 0.5
    ok = layout == "fill" and c["score"] >= 0.7 and d >= 15 and 1.5 <= t <= d - 3
    return [{"t": round(t, 2), "dur": 2.0, "amt": 1.12}] if ok else []


CARRY = ("captions_trust", "mask_caps", "cap_shift", "caption", "layout", "regions", "pct", "swap", "filler", "layout_proposal", "headline", "headline_full", "cold_open", "skips", "av_lag", "hook_style", "nocaps", "cam_sr", "card", "progress", "zoom", "focus_x", "dropped", "broll", "music", "audio", "interpolate", "logo", "fade")


def _select(j, o):
    words, cd = jload(j.p("transcript.json"))["words"], jload(j.p("candidates.json"))
    cs, prof = cd["candidates"], cd.get("profile", o["profile"])
    top, cost = judge.select(words, cs, score.clip_count((jload(j.p("source.json")).get("orig_duration") or jload(j.p("source.json"))["info"]["duration"]), o["clips"]), judge.load(j.p("judgments.json")), reaction=(jload(j.p("signals.json"), {}) or {}).get("events"))
    dur = jload(j.p("source.json"))["info"]["duration"]
    src_path = jload(j.p("source.json"))["path"]
    for c in top:  # transcripts can run past the media (rounding, a trimmed file): never plan beyond what exists
        if c.get("kind") != "event" and not c.get("edge_flags") and not o.get("no_edge_snap"):
            try:
                edges.snap_clip(src_path, c, words)  # word timestamps are claims: move each cut to the real onset/offset in the audio (never into a neighbour word)
            except Exception as e:  # an unreadable audio track must not stop the job; the word-based cut stays
                note_skipped("audio edge verification", str(e)[:120])
        c["final_end"] = round(min(c["final_end"], dur), 3)
        if c["final_end"] - c["final_start"] < 3:
            c["issues"] = list(c.get("issues", [])) + ["clipped_by_media_end"]
    from . import reliability
    for c in top:  # is the text under this clip worth captioning? (looped / low-confidence recogniser output is not)
        c["transcript"] = reliability.window_reliability(words, c["final_start"], c["final_end"])
    layout = score.PROFILES.get(prof, score.PROFILES["auto"])["layout"]
    clips = [{**c, "id": i + 1, "key": judge.key(c), "caption": {"style": None, "scale": 1.0}, "layout": layout, "zoom": None, "focus_x": None, "upscale": o["upscale"],
              "zooms": auto_zoom(c, layout)} for i, c in enumerate(top)]  # style None = the job default, resolved at render time
    try:  # a layout approved for this channel before is PROPOSED again (never applied: layouts need the user's yes each time)
        from . import streamers
        sprof = streamers.get(channel_of(j))  # NOT `prof`: that name holds the content profile ("irl", "gaming") that is written to plan.json below (real bug: it was overwritten with this dict)
        if sprof and sprof.get("cam") and sprof.get("layout"):
            for c in clips:
                c["layout_proposal"] = {"layout": sprof["layout"], "regions": {k: sprof[k] for k in ("cam", "game") if sprof.get(k)}, "status": "proposed", "reason": f"saved for {channel_of(j)}"}
    except Exception:
        pass
    prev = {c.get("key"): c for c in (jload(j.p("plan.prev.json"), {}) or {}).get("clips", []) if c.get("key")}
    for c in clips:  # re-selection (new scores, --clips) must not silently undo what was edited/approved for the same moment
        old = prev.get(c["key"])
        for k in CARRY if old else ():
            if k in old:
                c[k] = old[k]
        if old and old.get("bounds_locked"):
            for k in ("final_start", "final_end", "final_words", "text", "issues", "bounds_locked", "edge_flags"):
                if k in old:
                    c[k] = old[k]
    jsave(j.p("plan.json"), {"clips": clips, "judging": cost, "profile": prof})


def _speakers(j, o):
    """Whole-video active-speaker map (optional: off for single-speaker sources, gaming/sports, and when models are unavailable)."""
    src, words = jload(j.p("source.json")), jload(j.p("transcript.json"))["words"]
    prof = (jload(j.p("plan.json")) or {}).get("profile", o["profile"])
    spk = {"reliable": False, "reason": "off"}
    if o["speakers"] != "off" and src["info"]["width"] and prof not in ("gaming", "sports"):
        try:
            from . import speaker
            spk = speaker.timeline(src["path"], words, src["info"]["duration"])
        except ImportError as e:
            note_skipped("speaker following", f"opencv/numpy/speechbrain not installed: {e}")
            spk = {"reliable": False, "reason": "not installed"}
        except Exception as e:  # an optional model must never fail the render
            note_skipped("speaker following", f"{type(e).__name__}: {e}")
            spk = {"reliable": False, "reason": "error"}
    jsave(j.p("speakers.json"), spk)


QUALITY = {"draft": {"crf": 28, "preset": "veryfast"}, "normal": {"crf": 20, "preset": "medium"}, "high": {"crf": 17, "preset": "slow", "fps": None}}


def render_variant(j, c, **change):
    """Render ONE clip with a few fields changed (e.g. music=None for the no-music export) with exactly the job's settings; the render cache keeps both files. -> path."""
    o = j.opts
    src, words, plan = jload(j.p("source.json")), jload(j.p("transcript.json"))["words"], jload(j.p("plan.json"))
    ro = {"style": o["style"], "profile": (plan or {}).get("profile") or o.get("profile"), "style_file": o.get("style_file"), "logo": o.get("logo"), "fade": o.get("fade"),
          "platform": o.get("platform", "universal"), "src_fp": src["fingerprint"], "quality": QUALITY.get(o.get("quality", "normal"), QUALITY["normal"])}
    return str(R.render_clip(src["path"], {**c, **change}, j.p("renders"), words, src["info"], o["draft"], cuts=(jload(j.p("signals.json")) or {}).get("cuts", []), spk=jload(j.p("speakers.json")), opts=ro))


def _render(j, o):
    src, words, plan = jload(j.p("source.json")), jload(j.p("transcript.json"))["words"], jload(j.p("plan.json"))
    cuts = (jload(j.p("signals.json")) or {}).get("cuts", [])
    spk = jload(j.p("speakers.json"))
    ro = {"style": o["style"], "profile": (plan or {}).get("profile") or o.get("profile"), "style_file": o.get("style_file"), "logo": o.get("logo"), "fade": o.get("fade"), "platform": o.get("platform", "universal"), "src_fp": src["fingerprint"],
          "quality": QUALITY.get(o.get("quality", "normal"), QUALITY["normal"])}
    out, log = {}, []
    todo = [c for c in plan["clips"] if not c.get("dropped")]
    only = {int(x) for x in (o.get("render_only") or [])}
    if only:  # render just these clips; the others keep their previous render (same draft/final kind) so qc and the critics still see every clip
        prev = jload(j.p("render.prev.json")) or {}
        if bool(prev.get("draft")) == bool(o["draft"]):
            out = {int(k): v for k, v in (prev.get("files") or {}).items() if int(k) not in only and Path(v).is_file()}
        todo = [c for c in todo if c["id"] in only]

    def one(c):
        try:
            return c["id"], str(R.render_clip(src["path"], c, j.p("renders"), words, src["info"], o["draft"], cuts=cuts, spk=spk, opts=ro)), None
        except RuntimeError as e:
            return c["id"], None, f"clip {c['id']}: {e}"  # one bad clip must not discard the others
    with cf.ThreadPoolExecutor(R.render_workers()) as ex:  # ffmpeg runs as a child process per clip: threads are enough
        for cid, f, err in ex.map(one, todo):
            if f:
                out[cid] = f
            if err:
                log.append(err)
    jsave(j.p("plan.json"), plan)  # framing discovered during render is persisted
    jsave(j.p("render.json"), {"files": out, "errors": log, "draft": o["draft"], "encoder": R.encoder(), "not_rendered": sorted(c["id"] for c in plan["clips"] if not c.get("dropped") and only and c["id"] not in only and c["id"] not in out)})


def _qc(j, o):
    plan, ren = jload(j.p("plan.json")), jload(j.p("render.json"))
    rep = {"clips": [], "judging": plan["judging"]}
    for c in plan["clips"]:
        if c.get("dropped"):
            continue
        f = ren["files"].get(str(c["id"]))
        iss = list(c.get("issues", []))
        warns = list(c.get("warn", []))
        if f:
            ri, _, rw = R.qc(f, c, ren["draft"], detail=(jload(j.p("signals.json"), {}) or {}).get("detail"), platform=o.get("platform", "universal"))
            iss += ri
            warns += rw
        elif c["id"] in (ren.get("not_rendered") or []):
            warns.append("not_rendered_this_round")  # left out by `render --clips`, not a failure
        else:
            iss.append("render_failed")
        rep["clips"].append({"id": c["id"], "file": f, "start": hms(c["final_start"]), "end": hms(c["final_end"]), "score": c["final_score"],
                             "title": c.get("title", ""), "issues": iss, "warnings": warns, "boundary_quality": c.get("boundary_quality"), "pass": not iss and bool(f)})
    sig, spk = jload(j.p("signals.json"), {}), jload(j.p("speakers.json"), {})
    rep["errors"] = ren["errors"]
    rep["run"] = {"run_id": o.get("run_id"), "profile": plan.get("profile"), "judging": plan["judging"],
                  "local_models": sorted(set(["faster-whisper" if not o.get("transcript") else "(transcript supplied)"] + sig.get("models", []) +
                                             (["YuNet", "SpeechBrain ECAPA"] if spk.get("reliable") else []))),
                  "features_skipped": {**(jload(j.p("features.json"), {}) or {}), **skipped()}, "encoder": ren.get("encoder")}
    jsave(j.p("report.json"), rep)
