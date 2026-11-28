"""Pure helpers for reframing and b-roll. Detectors (YOLO/Haar) live in render.py; everything here is testable without models."""
import re
from pathlib import Path
from .util import median

MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".mkv", ".webm"}


def smooth_track(samples, dead=0.08, ramp=0.8):
    """samples: [(t, x|None)] inside ONE shot, t clip-relative. -> keyframes [(t, x)].
    Median-of-3 de-noising, then hysteresis: hold still until the subject leaves a dead zone around the crop,
    then glide to the new position over `ramp` s. Natural framing beats constant camera movement."""
    pts = [(t, x) for t, x in samples if x is not None]
    if not pts:
        return [(samples[0][0] if samples else 0.0, 0.5)]
    xs = [median([pts[max(0, i - 1)][1], pts[i][1], pts[min(len(pts) - 1, i + 1)][1]]) for i in range(len(pts))]
    kf, cur = [(pts[0][0], xs[0])], xs[0]
    for (t, _), x in zip(pts[1:], xs[1:]):
        if abs(x - cur) > dead:
            if kf[-1][0] < t:
                kf.append((t, cur))
            kf.append((t + ramp, x))
            cur = x
    return [(round(t, 2), round(x, 3)) for t, x in kf]


def pair_of(samples, min_gap=0.25, share=0.6):
    """samples: [[(x, size), ...] per sampled frame]. Two people persistently apart -> (left_x, right_x), else None."""
    pairs = []
    for fr in samples:
        top = sorted(sorted(fr, key=lambda d: -d[1])[:2], key=lambda d: d[0])
        if len(top) == 2 and top[1][0] - top[0][0] >= min_gap:
            pairs.append((top[0][0], top[1][0]))
    if not samples or len(pairs) / len(samples) < share:
        return None
    return round(median([p[0] for p in pairs]), 3), round(median([p[1] for p in pairs]), 3)


def match_broll(words, folder, clip_start, clip_end, max_n=3, dur=2.0, gap=6.0):
    """Keyword match between file names (pizza.png, golden_goal.mp4) and spoken words. Returns [{"file","t","dur"}], t clip-relative."""
    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in MEDIA]
    out = []
    for p in files:
        key = {k for k in re.split(r"[_\-\s]+", p.stem.lower()) if len(k) >= 4}
        hit = next((w for w in words if clip_start <= w["s"] <= clip_end - dur - 0.5 and re.sub(r"\W", "", w["w"].lower()) in key), None)
        if hit:
            out.append({"file": str(p.resolve()), "t": round(hit["s"] - clip_start, 2), "dur": dur})
    out.sort(key=lambda b: b["t"])
    keep = []
    for b in out:  # spacing: b-roll is seasoning
        if not keep or b["t"] - keep[-1]["t"] >= gap:
            keep.append(b)
    return keep[:max_n]


def frame_strip(src, start, end, out, n=4, h=360, label=None):
    """n evenly spaced frames of [start, end] side by side in one PNG (what a model can look at to judge a speech-free or gaming moment). -> path or None.
    label: text burned into the top-left corner (the candidate key + times). Images carry no name of their own and a model that opens several at once can get
    them back in a different order than it asked for: it happened (two candidates were judged from each other's pictures), so the picture says what it is."""
    from .util import ffmpeg, run
    from . import captions
    ts = [start + (end - start) * (k + .5) / n for k in range(n)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg(), "-hide_banner", "-y", "-v", "error"]
    for t in ts:
        cmd += ["-ss", f"{t:.2f}", "-i", str(src)]
    fl = "".join(f"[{i}:v]scale=-2:{h}[f{i}];" for i in range(n)) + "".join(f"[f{i}]" for i in range(n)) + f"hstack=inputs={n}"
    if label:
        font = str(captions.FONTS / "Poppins-Bold.ttf").replace("\\", "/").replace(":", "\\:")
        txt = "".join(ch for ch in str(label) if ch.isalnum() or ch in " -_.")[:60]  # no characters that mean something to drawtext
        fl += f",drawtext=fontfile='{font}':text='{txt}':x=12:y=12:fontsize={max(18, h // 11)}:fontcolor=white:box=1:boxcolor=black@0.75:boxborderw=8"
    fl += "[o]"
    r = run([*cmd, "-filter_complex", fl, "-map", "[o]", "-frames:v", "1", str(out)], timeout=120)
    return str(out) if r.returncode == 0 and Path(out).exists() else None


def contact_sheets(strips, out_dir, per=5, width=1600):
    """Stack labelled frame strips (each already carries its KEY) into sheets of `per` rows: ONE image to open instead of many, so there is no order to mix up.
    -> [paths]."""
    from .util import ffmpeg, run
    out_dir, paths = Path(out_dir), []
    strips = [s for s in strips if s and Path(s).exists()]
    for k in range(0, len(strips), per):
        grp, dst = strips[k:k + per], out_dir / f"sheet_{k // per + 1}.png"
        cmd = [ffmpeg(), "-hide_banner", "-y", "-v", "error"]
        for p in grp:
            cmd += ["-i", str(p)]
        fl = "".join(f"[{i}:v]scale={width}:-2[s{i}];" for i in range(len(grp))) + "".join(f"[s{i}]" for i in range(len(grp))) + f"vstack=inputs={len(grp)}[o]"
        r = run([*cmd, "-filter_complex", fl, "-map", "[o]", "-frames:v", "1", str(dst)], timeout=120)
        if r.returncode == 0 and dst.exists():
            paths.append(str(dst))
    return paths


SFX = {  # synthesised with ffmpeg lavfi: no sample library, no licence question. name -> (lavfi source, level dB under the voice)
    "whoosh":      ("anoisesrc=d=0.45:c=pink:a=0.6:r=48000,highpass=f=500,lowpass=f=7000,afade=t=in:d=0.2,afade=t=out:st=0.2:d=0.25", -16),
    "whoosh_long": ("anoisesrc=d=0.9:c=pink:a=0.6:r=48000,highpass=f=400,lowpass=f=6500,afade=t=in:d=0.55,afade=t=out:st=0.55:d=0.35", -17),
    "pop":         ("aevalsrc='sin(2*PI*(1100-5000*t)*t)*exp(-28*t)':d=0.16:s=48000", -14),
    "tick":        ("aevalsrc='sin(2*PI*2400*t)*exp(-120*t)':d=0.06:s=48000", -20),
    "ding":        ("aevalsrc='(sin(2*PI*1568*t)+0.5*sin(2*PI*2093*t))*exp(-6*t)*0.6':d=0.8:s=48000", -17),
    "hit":         ("aevalsrc='(sin(2*PI*(110-70*t)*t)*exp(-12*t))+0.25*(random(0)-0.5)*exp(-70*t)':d=0.4:s=48000", -13),
    "boom":        ("aevalsrc='sin(2*PI*(70-35*t)*t)*exp(-3.2*t)':d=1.1:s=48000", -13),
    "subdrop":     ("aevalsrc='sin(2*PI*(120-90*t)*t)*exp(-2.6*t)':d=1.0:s=48000", -14),
    "scratch":     ("anoisesrc=d=0.35:c=white:a=0.5:r=48000,highpass=f=1500,lowpass=f=6000,tremolo=f=22:d=0.9,afade=t=out:st=0.2:d=0.15", -17),
    "riser":       ("aevalsrc='sin(2*PI*(300+1500*t)*t)*t*0.7':d=0.9:s=48000", -18),
    "glitch":      ("anoisesrc=d=0.18:c=white:a=0.4:r=48000,acrusher=bits=4:mode=log:aa=1,afade=t=out:st=0.1:d=0.08", -18),
    "shutter":     ("anoisesrc=d=0.09:c=white:a=0.6:r=48000,highpass=f=2500,afade=t=out:st=0.03:d=0.06", -18),
}


def sfx_wav(kind, out_dir):
    """Cached wav of a synthesised effect ('whoosh' | 'pop') -> path or None if ffmpeg could not make it."""
    from .util import ffmpeg, run
    f = Path(out_dir) / f"_sfx_{kind}.wav"
    if not f.exists():
        r = run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", SFX[kind][0], "-ac", "1", str(f)], timeout=60)
        if r.returncode:
            f.unlink(missing_ok=True)
            return None
    return str(f)


MIN_SFX_GAP = 0.7  # seconds between two effects: sound design is sparing, two sounds on top of each other read as noise


def sfx_db(kind):
    return SFX[kind][1]


def sfx_events(clip, hook):
    """Where effects go, in priority order (earlier wins when two fall within MIN_SFX_GAP). -> [(t_seconds, kind)].
    headline pop; cold-open: riser into a hit at the flip; punch-in: whoosh then (push) a hit; stage-direction cue: pop; a cut-to-payoff caption: ding."""
    ev = [(0.08, "pop")] if hook else []
    co = clip.get("cold_flip") or 0
    if co:
        ev += [(max(0.0, co - 0.9), "riser"), (co, "hit")]
    for z in clip.get("zooms") or []:
        ev.append((max(0.0, z["t"] - 0.12), "whoosh"))
        if z.get("kind") == "push":
            ev.append((z["t"], "hit"))  # a push lands a beat: the thump is the payoff, the whoosh is the approach
    for cu in clip.get("cues") or []:
        ev.append((max(0.0, cu["s"] - clip.get("final_start", 0.0)), "pop"))
    kept = []
    for t, k in ev:
        if all(abs(t - t2) >= MIN_SFX_GAP for t2, _ in kept):
            kept.append((round(t, 3), k))
    return sorted(kept)


TIGHT_GAP, TIGHT_KEEP = 0.8, 0.25   # remove a pause longer than this between two words, leaving this much silence


def merge_spans(spans):
    """Sorted, overlap-free copy of [(a, b)] spans."""
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def skip_span(words, s, e, a_rel, b_rel):
    """Clip-relative seconds [a_rel, b_rel] -> a source-time span that starts right after the last word ending before a and ends just before the first word starting
    after b, so both cuts fall between words. None if it would remove under 1 s or touch the clip's first 2 s."""
    a, b = s + a_rel, s + b_rel
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    before = [w for w in cw if w["e"] <= a + 0.02]
    after = [w for w in cw if w["s"] >= b - 0.02]
    if not before or not after or s + 2.0 > before[-1]["e"] and a_rel < 2.0:
        return None
    ga, gb = round(before[-1]["e"] + 0.05, 3), round(after[0]["s"] - 0.05, 3)
    return (ga, gb) if gb - ga >= 1.0 else None


def tighten_plan(words, s, e):
    """Dead air inside the clip [s, e]: -> removed [(g0, g1)] in SOURCE time. Each pause longer than TIGHT_GAP between two spoken words loses its middle, so
    both cuts fall in silence (a word is never touched) and TIGHT_KEEP of the pause stays for breathing room. Leading/trailing silence is not handled here."""
    cw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    out = []
    for a, b in zip(cw, cw[1:]):
        gap = b["s"] - a["e"]
        if gap > TIGHT_GAP:
            out.append((round(a["e"] + TIGHT_KEEP * 0.45, 3), round(b["s"] - TIGHT_KEEP * 0.55, 3)))
    return out


def time_map(removed, s):
    """-> f(t): clip-relative time of source time t after the removed spans are gone. A time inside a removed span maps to its start."""
    def f(t):
        cut = 0.0
        for g0, g1 in removed:
            if t >= g1:
                cut += g1 - g0
            elif t > g0:
                cut += t - g0
        return round(t - s - cut, 3)
    return f


def kept_expr(removed, s, e):
    """ffmpeg select() expression (t relative to the clip start) that keeps everything except the removed spans."""
    pts, k = [0.0], []
    for g0, g1 in removed:
        k.append((pts[-1], g0 - s))
        pts.append(g1 - s)
    k.append((pts[-1], e - s))
    return "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in k)


SFX["hit"] = ("aevalsrc='(0.9*sin(2*PI*(48+60*exp(-18*t))*t)+0.25*(random(0)*2-1)*exp(-40*t))*exp(-7*t)':d=0.5:s=48000", -13)  # low thump with a noise click: lands a payoff
