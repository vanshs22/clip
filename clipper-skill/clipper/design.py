"""Edit design for ONE clip: where the zooms, pushes, jump cuts, sound effects and music go. Rules, not taste: every placement has a reason the user can read.
Sparing by design (research and every editor agree: too many effects read as noise): at most one event per ~8 s, none in the first 1.5 s, none within
1.5 s of a scene cut (the renderer also drops those), a push only on the payoff. The model may rewrite the result with `clipper design JOB N --set FILE`."""
import re
from . import boundaries as B, extras, music
from .captions import POWER

MAX_EVENTS, MIN_GAP, FIRST_FREE = 4, 6.0, 1.5
INTERRUPT_GAP = 6.5   # s: a still stretch longer than this gets a gentle punch-in
KINDS = {"zoom": {"amt": 1.10, "dur": 1.6, "ramp": 0.30}, "push": {"amt": 1.18, "dur": 2.0, "ramp": 0.12}}


def _zoom(kind, t):
    return {"t": round(t, 2), "kind": kind, **KINDS[kind]}


SURPRISE = re.compile(r"(\bwait\b|\bwhat\b|\bno way\b|\bomg\b|\bbro\b|\bhold on\b|\bwtf\b|अरे|ओए|एक मिनट|क्या हो गया|नहीं नहीं|हे भगवान|अबे|\bहै ना\b)", re.I)
COLD_MIN, COLD_MAX, COLD_AFTER = 1.2, 3.8, 6.0   # teaser length bounds (s); the peak must sit at least COLD_AFTER into the clip or the opening already is the payoff


def _cold_open_range(clip, words, peak=None, cuts=(), motion=None):
    """The beat to show FIRST (cold open: payoff, then rewind): -> {"a", "b"} source seconds on word boundaries, COLD_MIN..COLD_MAX long, or None when the clip
    already opens on its peak or has no usable peak. Prefers the sentence that holds the peak; otherwise the words around it."""
    s, e = clip["final_start"], clip["final_end"]
    peak = clip.get("peak") if peak is None else peak
    if peak is not None and s <= peak < s + COLD_AFTER:
        return None  # the clip already opens on its peak
    if peak is None or not (s + COLD_AFTER <= peak <= e - 1.0):
        peak = s + 0.6 * (e - s)  # no usable peak signal: score candidates by their words alone, centred late in the clip
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    if not cw:
        return None
    best, best_sc = None, 0.0
    for a, b in B.sentences(cw):
        t0, t1 = cw[a]["s"], cw[b]["e"]
        if t0 < s + COLD_AFTER or not (COLD_MIN <= t1 - t0 <= COLD_MAX) or t1 > e - 1.0:
            continue
        txt = " ".join(w["w"] for w in cw[a:b + 1])
        sc = 2.0 * bool(re.search(r"[!?]", txt)) + 2.0 * bool(SURPRISE.search(txt)) + sum(1 for w in cw[a:b + 1] if POWER.match(w["w"].strip(".,!?")))
        sc += 2.0 * (t0 - 0.3 <= peak <= t1 + 0.3) + max(0.0, 1.0 - abs((t0 + t1) / 2 - peak) / 6.0)
        if sc > best_sc:
            best, best_sc = (t0, t1), sc
    for k, w in enumerate(cw):  # auto-captions have no punctuation, so sentences run long: a surprise word opens its own COLD_MAX window
        if SURPRISE.search(w["w"]) and w["s"] >= s + COLD_AFTER and w["s"] + COLD_MIN <= e - 1.0:
            nxt = [x for x in cw[k:] if x["e"] <= w["s"] + COLD_MAX]
            t0, t1 = w["s"], nxt[-1]["e"]
            sc = 3.0 + max(0.0, 1.0 - abs((t0 + t1) / 2 - peak) / 12.0)
            if t1 - t0 >= COLD_MIN and sc > best_sc:
                best, best_sc = (t0, t1), sc
    if best and motion is not None:  # motion = (t0_abs, [mean change per 0.25 s]): the picture must carry the teaser too; slide it onto the busiest COLD_MAX window within 8 s after the words
        t0m, m = motion
        step = 0.25
        n = int(COLD_MAX / step)
        lo, hi = int((best[0] - t0m) / step), int((best[0] + 8.0 - t0m) / step)
        cand = [(sum(m[i:i + n]) / n, i) for i in range(max(0, lo), min(hi, len(m) - n))]
        if cand:
            _, i = max(cand)
            ta = t0m + i * step
            nw = [w for w in cw if ta - 0.05 <= w["s"] and w["e"] <= ta + COLD_MAX]
            if nw and nw[-1]["e"] <= e - 1.0 and nw[-1]["e"] - nw[0]["s"] >= COLD_MIN and ta >= s + COLD_AFTER:
                best = (nw[0]["s"], nw[-1]["e"])
    if best and cuts:  # words come a little before the picture that explains them: start the teaser at the scene change that follows (within 6 s) so the viewer SEES it
        nxt = [c for c in cuts if best[0] <= c <= best[0] + 6.0 and c + COLD_MIN <= e - 1.0]
        if nxt:
            t0 = max(s + COLD_AFTER, nxt[0] - 0.5)
            nw = [w for w in cw if t0 - 0.05 <= w["s"] and w["e"] <= t0 + COLD_MAX]
            t0 = nw[0]["s"] if nw and nw[0]["s"] - t0 < 0.8 else t0
            best = (t0, max(nw[-1]["e"] if nw else t0 + COLD_MIN, t0 + COLD_MIN))
    if best and best_sc >= 2.0:
        return {"a": round(best[0], 3), "b": round(min(best[1] + 0.05, best[0] + COLD_MAX), 3)}
    lo = next((w for w in cw if w["e"] >= peak - 0.6), None)
    hi = [w for w in cw if w["s"] <= peak + 1.6 and (lo is None or w["s"] >= lo["s"])]
    if lo is None or not hi:
        return None
    a, b = lo["s"], hi[-1]["e"] + 0.05
    return {"a": round(a, 3), "b": round(min(b, a + COLD_MAX), 3)} if b - a >= COLD_MIN else None


LULL_MIN = 7.0   # s of talk with nothing to react to


def lull_range(clip, words):
    """The longest stretch (>= LULL_MIN s, clip-relative, trimmed 0.5 s each side, never in the first 4 s or last 5 s) where nothing is said that a viewer reacts to:
    no surprise word, exclamation, question, number or power word, and no zoom. -> (a_rel, b_rel) or None. A SUGGESTION only: the stretch may carry the logic the payoff needs."""
    s, e = clip["final_start"], clip["final_end"]
    d = e - s
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    hot = [w["s"] - s for w in cw if SURPRISE.search(w["w"]) or POWER.match(w["w"].strip(".,!?")) or re.search(r"[!?]", w["w"])]
    hot += [z["t"] for z in clip.get("zooms") or []]
    pts = [0.0] + sorted(t for t in hot) + [d]
    best = None
    for x, y in zip(pts, pts[1:]):
        a, b = max(x + 1.2, 4.0), min(y - 1.2, d - 5.0)
        if b - a >= LULL_MIN and (best is None or b - a > best[1] - best[0]):
            best = (round(a + 0.5, 1), round(b - 0.5, 1))
    return best


CUE_GROUPS = {"crash": "*CRASH*", "explosion": "*BOOM*", "gunfire": "*SHOTS*", "scream": "*SCREAM*", "crowd": "*CROWD*", "laughter": "*LAUGHS*", "siren": "*SIREN*", "music": None}
CUE_OCR = {"wasted": "*WASTED*", "busted": "*BUSTED*", "mission passed": "*MISSION PASSED*", "eliminated": "*ELIMINATED*", "victory": "*VICTORY*", "game over": "*GAME OVER*", "you died": "*YOU DIED*"}
LAUGH_TOK = re.compile(r"^(ha(ha)+h?|ha ha|hehe+|hihi+|lol|lmao|हा(हा)+|हाहा+|हीही+)[.!?]*$", re.I)
SCREAM_TOK = re.compile(r"^(a{3,}h*|aa+h+|ahh+|ऐ{2,}|आ{3,}|अरे{2,}|nooo+|नहीं{2,})[.!?]*$", re.I)
CUE_MIN_GAP, CUE_MAX = 3.0, 3


def cold_open_range(clip, words, peak=None, cuts=(), motion=None):
    """_cold_open_range, with the teaser clamped INSIDE the clip: the picker could return a range ending a fraction of a second after the clip's own end (real run), and the
    renderer then silently dropped the teaser. A range shorter than COLD_MIN after the clamp is no teaser."""
    r = _cold_open_range(clip, words, peak, cuts, motion)
    if not r:
        return r
    b = min(r["b"], round(clip["final_end"] - 0.05, 3))
    return {"a": r["a"], "b": b} if b - r["a"] >= COLD_MIN else None


def auto_cues(clip, words, signals=None):
    """Stage directions for non-speech beats, shown as a pill above the captions: from detected sound groups (crash/explosion/scream/... when the sound model ran), on-screen banner
    words (WASTED, BUSTED...), and the streamer's own laughter/screams in the transcript. Times are SOURCE seconds like words. At most CUE_MAX, CUE_MIN_GAP apart, never in the first
    1 s or last 1 s. -> [{"s","e","text"}]. A suggestion shown in `design`; nothing is invented when no signal exists."""
    s, e = clip["final_start"], clip["final_end"]
    cand = []
    for g, ts in ((signals or {}).get("event_groups") or {}).items():
        txt = CUE_GROUPS.get(g)
        cand += [(float(t), txt) for t in ts if txt and s + 1 <= float(t) <= e - 1]
    for t, ws in ((signals or {}).get("ocr_hits") or {}).items():
        for w in ws if isinstance(ws, list) else [ws]:
            txt = CUE_OCR.get(str(w).lower())
            if txt and s + 1 <= float(t) <= e - 1:
                cand.append((float(t), txt))
    for w in words:
        if s + 1 <= w["s"] <= e - 1:
            tok = w["w"].strip()
            if LAUGH_TOK.match(tok):
                cand.append((w["s"], "*LAUGHS*"))
            elif SCREAM_TOK.match(tok):
                cand.append((w["s"], "*SCREAMS*"))
    out = []
    for t, txt in sorted(cand):
        if all(abs(t - c["s"]) >= CUE_MIN_GAP for c in out):
            out.append({"s": round(t, 2), "e": round(t + 1.4, 2), "text": txt})
    return out[:CUE_MAX]


OPEN_BEFORE_CAUSE = 0.3   # the clip opens this long before the cause becomes visible: frame 0 should be the flash, not a dark pre-event shot (critic: 'murky first 3 s')


def cause_edits(clip, words):
    """Editor rule: CAUSE BEFORE REACTION. clip['cause'] = {"what", "t"} (the judge's event and the source second it becomes visible). -> {"ops": {...edit ops...}, "cue": {...} | None, "why": [..]}.
    - trim a SILENT lead-in so the clip opens OPEN_BEFORE_CAUSE (0.3 s) before the cause (never cut speech);
    - cut the silence between the cause and the first spoken reaction when it is longer than 1.2 s (keep 0.5 s of the event, 0.4 s before the word);
    - name the event in the headline unless the judge's headline already does, and mark it with a stage-direction pill at the cause second."""
    cz = clip.get("cause")
    if not cz:
        return {"ops": {}, "cue": None, "why": []}
    s, e, t = clip["final_start"], clip["final_end"], float(cz["t"])
    ops, why = {}, []
    if not (s <= t <= e - 2.0):
        return {"ops": {}, "cue": None, "why": [f"cause at {t:.1f}s is outside the clip: ignored"]}
    spoken = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    lead = [w for w in spoken if w["s"] < t - OPEN_BEFORE_CAUSE]
    if t - s > OPEN_BEFORE_CAUSE + 0.4 and len(lead) <= 2:  # a stray fragment of the previous scene (<= 2 words) does not block opening on the cause
        ops["start_shift"] = round(t - OPEN_BEFORE_CAUSE - s, 2)
        why.append(f"opens on the cause: {ops['start_shift']:.1f}s of silent lead-in trimmed")
        s += ops["start_shift"]
    first = next((w for w in spoken if w["s"] >= t), None)
    if first and first["s"] - t > 1.2:
        a, b = round(t + 0.5 - s, 2), round(first["s"] - 0.4 - s, 2)
        if b - a >= 0.6:
            ops["skip"] = f"{a}-{b}"
            why.append(f"silence between the cause and the first reaction cut ({b - a:.1f}s)")
    what = cz["what"].strip()
    ht = (clip.get("hook_text") or "").lower()
    if what and not any(len(x) > 3 and x in ht for x in what.lower().split()):
        ops["hook"] = what.upper()[:40]
        why.append(f"headline now names the cause: '{ops['hook']}'")
    cue = {"s": round(t, 2), "e": round(t + 1.8, 2), "text": f"*{what.upper()[:20].strip()}*", "cause": True} if what else None
    return {"ops": ops, "cue": cue, "why": why}


STORY_MIN_S = 15.0   # references: winners 8-31 s (median 16), claude-shorts 15-55, hubpost/gta 15-60: a 6 s claim-only clip is not a story
BUTTON_S = 3.0   # seconds the clip keeps running after the payoff lands: the reaction/button, then out. Longer = the viewer feels the story is over and leaves.


def _button_end(words, pt, e):
    """Where the clip should end: about BUTTON_S after the payoff, but on the end of a phrase (terminal punctuation or the widest pause near the target), never mid-phrase.
    No usable pause in the window = continuous speech: keep the current end (never cut inside a phrase to hit a number)."""
    lo, hi = pt + BUTTON_S - 0.8, min(e, pt + BUTTON_S + 2.2)
    if not any(lo - 0.2 <= w["s"] <= e for w in words):   # a silent tail: nothing to cut into
        return round(min(e, pt + BUTTON_S), 3)
    best = None
    for k, w in enumerate(words):
        if not (lo <= w["e"] <= hi):
            continue
        nxt = words[k + 1] if k + 1 < len(words) else None
        gap = (nxt["s"] - w["e"]) if nxt else 0.6
        punct = bool(re.search(r"[.!?]$", w["w"].strip()))
        if (punct or gap >= 0.12) and (best is None or (punct, gap) > best[0]):
            best = ((punct, gap), w)
    return round(min(e, best[1]["e"] + 0.15), 3) if best else e


def story_edits(clip, words):
    """Editor rule: a clip is a STORY, not a slice. clip['story'] = {"hook", "payoff", "wow", "payoff_t" (source seconds)}. -> {"ops": {...edit ops...}, "cue": {...} | None, "why": [..]}.
    - the headline IS the hook question/promise (what makes a stranger stay), not a description of the scene;
    - the payoff gets a stage-direction label and a punch-in (cue flagged `cause`, which the window layout turns into a zoom) so the one wow is impossible to miss;
    - the clip ends BUTTON_S after the payoff: everything after that is the viewer leaving (end_shift)."""
    st = clip.get("story")
    if not st:
        return {"ops": {}, "cue": None, "why": []}
    s, e, pt = clip["final_start"], clip["final_end"], float(st["payoff_t"])
    if not (s + 1.0 <= pt <= e):
        return {"ops": {}, "cue": None, "why": [f"story payoff at {pt:.1f}s is outside the clip: ignored"]}
    ops, why = {}, []
    su = st.get("setup_t")
    end_t = _button_end(words, pt, e)
    new_s = s
    if su is not None and su - s > 1.0 and su < pt - 0.5:  # drop build-up before the setup, but never below STORY_MIN_S (keep the streamer's build and reaction beats)
        new_s = max(s, min(float(su) - 0.3, end_t - STORY_MIN_S))
    if new_s - s > 1.0:
        ops["start_shift"] = round(new_s - s, 2)
        why.append(f"story starts at its setup: {ops['start_shift']:.1f}s of build-up cut (clip kept >= {STORY_MIN_S:.0f}s)")
    if end_t - new_s < STORY_MIN_S - 0.5:
        why.append(f"story clip is only {end_t - new_s:.1f}s: references run 15-35 s; widen the candidate (judge: earlier setup / later reaction) or drop it")
    if st.get("hook"):
        ops["hook"] = st["hook"]
        why.append(f"headline is the hook: '{st['hook']}'")
    if e - end_t > 0.6:
        ops["end_shift"] = round(end_t - e, 2)
        why.append(f"ends {end_t - pt:.1f}s after the payoff, on a pause ({e - end_t:.1f}s of tail cut)")
    lab = (st.get("label") or "").strip() or st["wow"][:22].rsplit(" ", 1)[0] if len(st["wow"]) > 22 else (st.get("label") or st["wow"]).strip()   # explicit label, else the wow cut at a word boundary
    cue = {"s": round(pt - 0.1, 2), "e": round(pt + 1.9, 2), "text": f"*{lab.upper()[:22].strip()}*", "cause": True}
    why.append(f"payoff '{st['payoff']}' labelled and punched in at {pt - s:.1f}s")
    return {"ops": ops, "cue": cue, "why": why}


PUNCH_MAX, PUNCH_GAP, PUNCH_DUR, PUNCH_AMT = 2, 3.0, 1.5, 1.2   # gta-clipper: max 2 per clip, >= 3 s apart, 1.5 s, gameplay zoom 1.2


def highlight_punches(clip, words):
    """gta-clipper rule: punch in on the FIRST occurrence of a highlight phrase (the streamer's surprise word, the story payoff); max PUNCH_MAX, >= PUNCH_GAP apart.
    -> [{"t": clip-relative s, "kind": "zoom", "amt", "dur", "ramp"}]"""
    s, e = clip["final_start"], clip["final_end"]
    seen, cands = set(), []
    st = clip.get("story") or {}
    if st.get("payoff_t") is not None and s + 1.0 <= float(st["payoff_t"]) <= e - 1.0:
        cands.append((0, float(st["payoff_t"]) - s))
    for w in words:
        if not (s + FIRST_FREE <= w["s"] <= e - 1.5):
            continue
        k = re.sub(r"\W+", "", w["w"].lower())
        if k and k not in seen and SURPRISE.search(w["w"]):
            seen.add(k)
            cands.append((1, w["s"] - s))
    out = []
    for _, t in sorted(cands):
        if len(out) < PUNCH_MAX and all(abs(t - o["t"]) >= PUNCH_GAP for o in out):
            out.append({"t": round(t, 2), "kind": "zoom", "amt": PUNCH_AMT, "dur": PUNCH_DUR, "ramp": 0.2})
    return sorted(out, key=lambda z: z["t"])


def hook_issues(text, words, n=8):
    """claude-shorts/gta-clipper hook rules: <= n words, and it must not repeat the first spoken words (the viewer reads what they are about to hear)."""
    hw = re.findall(r"\w+", str(text or "").lower())
    sp = [re.sub(r"\W+", "", w["w"].lower()) for w in words[:3]]
    out = []
    if len(hw) > n:
        out.append(f"hook is {len(hw)} words (max {n})")
    if len(hw) >= 3 and len(sp) >= 3 and hw[:3] == sp[:3]:
        out.append("hook repeats the first spoken words")
    return out


def propose(clip, words, profile="", cuts=(), cat=None, music_ok=True, trend=(), music_title=None, signals=None):
    """-> the design dict (zooms, sfx, tighten, music, why). `words`: the full transcript; `cuts`: source scene cuts (not used for placement here, the renderer drops zooms near a cut)."""
    s, e = clip["final_start"], clip["final_end"]
    d = e - s
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    why, zooms = [], []
    sents = B.sentences(cw) if cw else []
    # 1) the payoff: a push on the start of the last sentence (the beat the clip exists for), if it is far enough from the opening
    if len(sents) >= 2:
        t = cw[sents[-1][0]]["s"] - s
        if t >= FIRST_FREE + 2 and d - t >= 2.5:
            zooms.append(_zoom("push", t))
            why.append(f"push at {t:.1f}s: the last sentence is the payoff")
    # 2) emphasis beats: a gentle zoom where a sentence starts after a real pause (a new thought), spaced out
    for a, b in sents[1:-1]:
        t = cw[a]["s"] - s
        gap = cw[a]["s"] - cw[a - 1]["e"] if a > 0 else 0
        if gap >= 0.5 and t >= FIRST_FREE and all(abs(t - z["t"]) >= MIN_GAP for z in zooms) and len(zooms) < min(MAX_EVENTS, max(1, int(d / 10))) and d - t >= 2.0:
            zooms.append(_zoom("zoom", t))
            why.append(f"zoom at {t:.1f}s: new thought after a {gap:.1f}s pause")
    for z in highlight_punches(clip, words):   # highlight phrases win over generic emphasis zooms that sit within PUNCH_GAP
        zooms = [q for q in zooms if abs(q["t"] - z["t"]) >= PUNCH_GAP]
        zooms.append(z)
        why.append(f"punch-in at {z['t']:.1f}s on the highlight phrase (x{z['amt']}, {z['dur']}s)")
    zooms.sort(key=lambda z: z["t"])
    # 3) pattern interrupts: a short-attention viewer needs a change every few seconds; fill any long still stretch with a gentle punch-in (never a hard cut into the talk)
    for _ in range(MAX_EVENTS + 2 - len(zooms)):
        pts = [0.0] + [z["t"] for z in zooms] + [d]
        gap, k = max(((b - a, i) for i, (a, b) in enumerate(zip(pts, pts[1:]))), default=(0, 0))
        if gap <= INTERRUPT_GAP:
            break
        t = pts[k] + gap / 2
        if not (FIRST_FREE + 1 <= t <= d - 2.0):
            break
        zooms.append({"t": round(t, 2), "kind": "zoom", "amt": 1.06, "dur": 1.3, "ramp": 0.25})
        why.append(f"punch-in at {t:.1f}s: {gap:.0f}s with nothing changing (pattern interrupt)")
        zooms.sort(key=lambda z: z["t"])
    gone = sum(b - a for a, b in extras.tighten_plan(words, s, e))
    tighten = gone >= 1.0
    if tighten:
        why.append(f"jump cuts: {gone:.1f}s of dead air in pauses over {extras.TIGHT_GAP}s (each cut gets a punch-in and a whoosh)")
    opts = music.rank(clip, profile, cat, trend)[:3] if music_ok else []
    m = next((e for e in opts if e["title"] == music_title), None) if music_title else (opts[0] if opts else None)
    if m:
        why.append(f"music: '{m['title']}' ({'/'.join(m['mood'])}, {m['license']})" + (" PLACEHOLDER bed: add real tracks with `clipper music add`" if m.get("placeholder") else ""))
    elif music_ok:
        why.append("no music: library is empty (`clipper music beds` makes placeholders, `clipper music add` adds real tracks)")
    for iss in hook_issues(clip.get("headline") or clip.get("hook_text"), cw):
        why.append("hook: " + iss)
    cues = auto_cues(clip, words, signals)
    if cues:
        why.append("stage directions: " + ", ".join(f"{c['text']} at {c['s'] - s:.1f}s" for c in cues))
    ce = cause_edits(clip, words)
    se = story_edits(clip, words)
    why += ce["why"] + se["why"]
    ce["ops"] = {**ce["ops"], **se["ops"]}   # the story's hook and button win over the cause's headline
    for cue_ in (ce["cue"], se["cue"]):
        if cue_ and all(abs(cue_["s"] - c["s"]) >= CUE_MIN_GAP for c in cues):
            cues = sorted(cues + [cue_], key=lambda c: c["s"])[:CUE_MAX]
    return {"cause_ops": ce["ops"], "zooms": zooms, "sfx": True, "tighten": tighten, "cues": cues, "music": m, "why": why, "music_options": [{"title": e["title"], "mood": e["mood"], "license": e["license"], "placeholder": bool(e.get("placeholder"))} for e in opts]}


def validate(d, dur):
    """The model's own design: all-or-nothing checks (times inside the clip, known kinds, sane counts). -> (clean, errors)"""
    errs, zs = [], []
    for k, z in enumerate(d.get("zooms") or []):
        if not isinstance(z, dict) or z.get("kind") not in KINDS or not isinstance(z.get("t"), (int, float)) or isinstance(z.get("t"), bool):
            errs.append(f"zooms[{k}]: needs kind in {sorted(KINDS)} and a numeric t")
            continue
        t = float(z["t"])
        if not FIRST_FREE <= t <= dur - 1.5:
            errs.append(f"zooms[{k}]: t={t} must be inside {FIRST_FREE}..{dur - 1.5:.1f}s")
            continue
        zs.append(_zoom(z["kind"], t))
    if len(zs) > MAX_EVENTS + 2:
        errs.append(f"too many zoom events ({len(zs)}): more than {MAX_EVENTS + 2} reads as noise")
    cues = []
    for k, c in enumerate(d.get("cues") or []):
        if not (isinstance(c, dict) and isinstance(c.get("s"), (int, float)) and isinstance(c.get("text"), str) and 0 < len(c["text"]) <= 24):
            errs.append(f"cues[{k}]: needs numeric s (source seconds) and a text of 1-24 characters")
            continue
        cues.append({"s": float(c["s"]), "e": float(c.get("e", c["s"] + 1.4)), "text": c["text"], **({"cause": True} if c.get("cause") is True else {})})  # the cause flag drives the punch-in
    if len(cues) > CUE_MAX + 2:
        errs.append(f"too many stage directions ({len(cues)})")
    return ({"zooms": sorted(zs, key=lambda z: z["t"]), "cues": cues, **{k: d[k] for k in ("sfx", "tighten") if isinstance(d.get(k), bool)}}, errs)
