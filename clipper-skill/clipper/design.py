"""Edit design for ONE clip: where the zooms, pushes, jump cuts, sound effects and music go. Rules, not taste: every placement has a reason the user can read.
Sparing by design (research and every editor agree: too many effects read as noise): at most one event per ~8 s, none in the first 1.5 s, none within
1.5 s of a scene cut (the renderer also drops those), a push only on the payoff. The model may rewrite the result with `clipper design JOB N --set FILE`."""
from . import boundaries as B, extras, music

MAX_EVENTS, MIN_GAP, FIRST_FREE = 4, 6.0, 1.5
KINDS = {"zoom": {"amt": 1.10, "dur": 1.6, "ramp": 0.30}, "push": {"amt": 1.18, "dur": 2.0, "ramp": 0.12}}


def _zoom(kind, t):
    return {"t": round(t, 2), "kind": kind, **KINDS[kind]}


COLD_MIN, COLD_MAX, COLD_AFTER = 1.2, 3.0, 6.0   # teaser length bounds (s); the peak must sit at least COLD_AFTER into the clip or the opening already is the payoff


def cold_open_range(clip, words, peak=None):
    """The beat to show FIRST (cold open: payoff, then rewind): -> {"a", "b"} source seconds on word boundaries, COLD_MIN..COLD_MAX long, or None when the clip
    already opens on its peak or has no usable peak. Prefers the sentence that holds the peak; otherwise the words around it."""
    s, e = clip["final_start"], clip["final_end"]
    peak = clip.get("peak") if peak is None else peak
    if peak is None or not (s + COLD_AFTER <= peak <= e - 1.0):
        return None
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    if not cw:
        return None
    for a, b in B.sentences(cw):
        if cw[a]["s"] - 0.05 <= peak <= cw[b]["e"] + 0.3 and COLD_MIN <= cw[b]["e"] - cw[a]["s"] <= COLD_MAX:
            return {"a": round(cw[a]["s"], 3), "b": round(cw[b]["e"] + 0.05, 3)}
    lo = next((w for w in cw if w["e"] >= peak - 0.6), None)
    hi = [w for w in cw if w["s"] <= peak + 1.6 and (lo is None or w["s"] >= lo["s"])]
    if lo is None or not hi:
        return None
    a, b = lo["s"], hi[-1]["e"] + 0.05
    return {"a": round(a, 3), "b": round(min(b, a + COLD_MAX), 3)} if b - a >= COLD_MIN else None


def propose(clip, words, profile="", cuts=(), cat=None, music_ok=True, trend=(), music_title=None):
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
    return {"zooms": zooms, "sfx": True, "tighten": tighten, "music": m, "why": why, "music_options": [{"title": e["title"], "mood": e["mood"], "license": e["license"], "placeholder": bool(e.get("placeholder"))} for e in opts]}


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
    return ({"zooms": sorted(zs, key=lambda z: z["t"]), **{k: d[k] for k in ("sfx", "tighten") if isinstance(d.get(k), bool)}}, errs)
