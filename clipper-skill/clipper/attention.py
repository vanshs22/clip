"""Attention review: the closest thing to 'watching it like a viewer with a short attention span' that can be measured.
Honest limit: nothing here plays or hears the video. It samples the finished file densely where the scroll decision is made (first 3 s at 4 fps,
then 1 fps), measures change (frame difference), speech/loudness, and the clip's own events (captions, zooms, SFX, headline), flags stretches where
nothing changes, and writes a strip of frames with the events printed under them so a model or a person can look at exactly what a viewer sees.
analyse() is pure (numbers in, findings out) so it is testable without video."""
import subprocess
from pathlib import Path
import numpy as np

W, H = 72, 128          # analysis size (gray)
FPS = 4                 # samples per second
STALL_S = 3.0           # a stretch this long with no change and no event is a scroll-away risk
MOTION_MIN = 3.0        # mean abs gray difference (0-255) that counts as 'something changed'
WINNER_MOTION = 19.9    # median mean-motion of 13 working GTA Shorts (validation/reference-shorts.md); lowest quartile ~10.5
EXCLAIM = {"no", "oh", "god", "way", "wow", "omg", "holy", "what", "bro", "dude", "damn", "jesus"}   # tokens that make a burst of reaction
CAUSE_WIN = (3.0, 1.0)   # a visible event must sit within 3 s before .. 1 s after the first exclamation
OPEN_S = 1.0            # the first second must already have motion, words or a headline


def frames(path, dur):
    """-> (n, H, W) uint8 gray frames at FPS, or None."""
    from .util import ffmpeg
    r = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-t", f"{dur:.2f}", "-vf", f"fps={FPS},scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, timeout=300)
    if r.returncode or not r.stdout:
        return None
    a = np.frombuffer(r.stdout, dtype="uint8")
    n = len(a) // (W * H)
    return a[:n * W * H].reshape(n, H, W)


def frames_range(path, t0, dur):
    """Like frames() for [t0, t0+dur) of a source file."""
    from .util import ffmpeg
    r = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{dur:.2f}", "-i", str(path), "-vf", f"fps={FPS},scale={W}:{H},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True, timeout=300)
    if r.returncode or not r.stdout:
        return None
    a = np.frombuffer(r.stdout, dtype="uint8")
    n = len(a) // (W * H)
    return a[:n * W * H].reshape(n, H, W)


def motion(fr):
    """Mean absolute difference between consecutive samples, per sample (len n-1, first value copied so len == n)."""
    d = np.abs(fr[1:].astype("int16") - fr[:-1].astype("int16")).mean(axis=(1, 2))
    return np.concatenate([[d[0] if len(d) else 0.0], d])


def loudness_per_second(path, dur, sr=16000):
    from .edges import pcm
    x = pcm(path, 0, dur, sr)
    if x is None or len(x) < sr:
        return None
    n = len(x) // sr
    return 20 * np.log10(np.sqrt((x[:n * sr].reshape(n, sr) ** 2).mean(1)) + 1e-9)


def events_per_second(dur, words=(), start=0.0, zooms=(), sfx=(), cues=(), headline_s=0.0):
    """-> array of counts per second of clip time: caption word starts, zooms, SFX, cues, +1 while the headline is up."""
    n = max(1, int(np.ceil(dur)))
    ev = np.zeros(n)

    def add(t):
        if 0 <= t < dur:
            ev[min(n - 1, int(t))] += 1
    for w in words:
        add(w["s"] - start)
    for z in zooms:
        add(z.get("t", -1))
    for t, _k in sfx:
        add(t)
    for c in cues:
        add(c["s"] - start)
    for t in range(int(min(headline_s, dur))):
        ev[t] += 1
    return ev


def analyse(dur, mot, loud=None, ev=None, speech_db=-38.0):
    """-> {"curve": [...], "findings": [(severity, code, t, problem, fix)], "stats": {...}}.
    mot: motion per sample (FPS/s). loud: dB per second or None. ev: event count per second."""
    n = max(1, int(np.ceil(dur)))
    mps = np.array([mot[int(i * FPS):int((i + 1) * FPS)].mean() if len(mot[int(i * FPS):int((i + 1) * FPS)]) else 0.0 for i in range(n)])
    ev = np.zeros(n) if ev is None else np.asarray(ev, dtype=float)
    loud = np.full(n, -90.0) if loud is None else np.pad(np.asarray(loud, dtype=float), (0, max(0, n - len(loud))), constant_values=-90.0)[:n]
    speaking = loud > speech_db
    alive = (mps >= MOTION_MIN) | (ev > 0)      # something to look at or read this second
    curve = np.clip(mps / (MOTION_MIN * 3), 0, 1) * 0.5 + np.clip(ev, 0, 2) / 2 * 0.3 + speaking * 0.2
    out = []
    first = slice(0, max(1, int(OPEN_S + 0.999)))
    if not (alive[first].any() or speaking[first].any()):
        out.append(("blocker", "dead_open", 0.0, f"Nothing moves, shows text or is said in the first {OPEN_S:.0f} s", "start on the action or add a headline and a punch-in by 1 s"))
    run = 0
    for i in range(n):
        run = 0 if alive[i] else run + 1
        if run >= int(STALL_S):
            out.append(("major", "stall", float(i - run + 1), f"{run} s with no movement, text or event (a viewer's thumb moves here)",
                        "add a punch-in, caption pop or cut at this point, or cut the stretch"))
            run = -999  # report each stall once
    if dur > 3 and mps[:3].mean() < MOTION_MIN * 0.6 and ev[:3].sum() < 2:
        out.append(("minor", "slow_first_3s", 0.0, f"Low change in the first 3 s (motion {mps[:3].mean():.1f}, events {int(ev[:3].sum())})", "add a zoom at 1.5 s or start nearer the peak"))
    if dur > 6 and speaking.mean() > 0.2 and (ev.max() if len(ev) else 0) > 0:
        wps = ev[:-1].max() if len(ev) > 1 else ev.max()
        if wps > 5:
            out.append(("minor", "caption_flood", float(np.argmax(ev)), f"{int(wps)} caption/events in one second: too fast to read", "fewer words per group or smaller captions"))
    if dur > 6 and mps.mean() < WINNER_MOTION * 0.55:
        out.append(("minor", "low_energy", 0.0, f"Average change {mps.mean():.1f} is under 55% of what working Shorts show ({WINNER_MOTION})", "more cuts, punch-ins or a busier layout; or pick a livelier moment"))
    quiet = [i for i in range(1, n - 1) if loud[i] < -50 and loud[i - 1] > speech_db and loud[i + 1] > speech_db]
    if quiet:
        out.append(("minor", "audio_hole", float(quiet[0]), f"Sound drops out at {quiet[0]} s between two spoken seconds", "check for a bad cut or a missing track"))
    stats = {"dur": round(dur, 1), "motion_mean": round(float(mps.mean()), 2), "changes_per_s": round(float(alive.mean()), 2), "speech_share": round(float(speaking.mean()), 2),
             "events_first3": int(ev[:3].sum()), "motion_first3": round(float(mps[:3].mean()), 2) if n >= 1 else 0.0}
    return {"curve": [round(float(x), 2) for x in curve], "findings": out, "stats": stats}


def reaction_bursts(words, start=0.0, gap=2.0, min_tokens=3):
    """Clip-relative start times of reaction bursts: >= min_tokens exclamation tokens (EXCLAIM, ignoring punctuation/masking) with no gap over `gap` s between them."""
    import re as _re
    toks = [w for w in words if _re.sub(r"[^a-z]", "", str(w["w"]).lower()) in EXCLAIM]
    out, cur = [], []
    for w in toks:
        if cur and w["s"] - cur[-1]["s"] > gap:
            if len(cur) >= min_tokens:
                out.append(round(cur[0]["s"] - start, 2))
            cur = []
        cur.append(w)
    if len(cur) >= min_tokens:
        out.append(round(cur[0]["s"] - start, 2))
    return out


def cause_findings(bursts, mps, cues_rel=(), luma=None, dark_floor=70.0):
    """Editor rule: a reaction needs a visible CAUSE. For each burst time t (clip seconds): ok when a cause cue lies in [t-3, t+1], or the picture changes (motion per second >= 2x MOTION_MIN)
    somewhere in that window, and the footage is not too dark to read. -> [(severity, code, t, problem, fix)]."""
    out = []
    for t in bursts:
        lo, hi = max(0.0, t - CAUSE_WIN[0]), t + CAUSE_WIN[1]
        marked = any(lo <= c <= hi for c in cues_rel)
        moving = any(mps[i] >= MOTION_MIN * 2 for i in range(int(lo), min(len(mps), int(hi) + 1)))
        if not marked and not moving:
            out.append(("major", "reaction_without_cause", float(t), f"'no way'-type reaction at {t:.1f} s but nothing visible changes in the 3 s before it",
                        "start at the event (clip start_shift), cut the silence between event and reaction, add a cause label/punch-in, or pick another clip"))
        elif luma is not None and luma < dark_floor and not marked:
            out.append(("minor", "cause_too_dark", float(t), f"the event before the reaction at {t:.1f} s is on very dark footage (luma {luma:.0f})", "lift the footage (window_cam lifts it automatically) or zoom on the action"))
    return out


def story_findings(c):
    """Story-arc check on a plan clip (source seconds): a clip must be a STORY, not a slice. -> [(severity, code, t, problem, fix)].
    no_story: the judge stated no hook / payoff / wow a viewer could retell; dead_tail_after_payoff: the clip keeps running long after the reveal (the viewer has already left);
    payoff_front_loaded: the reveal lands in the first fifth with no cold open, so there is nothing to wait for."""
    if c.get("kind") == "event":
        return []
    st, s, e = c.get("story"), c["final_start"], c["final_end"]
    if not st:
        return [("major", "no_story", 0.0, "no stated hook / payoff / wow: a viewer could not retell this to a friend",
                 "judge writes `story` {hook, payoff_t, payoff, wow} (SKILL.md 5c3); if the wow can only be 'reaction' or 'no way', drop the clip and pick a moment with a reveal")]
    out, pt = [], float(st["payoff_t"])
    if e - pt > 4.5:
        out.append(("major", "dead_tail_after_payoff", pt - s, f"{e - pt:.1f} s of clip after the payoff: the viewer leaves when the story is over", "end 2.6 s after the payoff (design does this; or edit --end-shift)"))
    if (pt - s) < 0.2 * (e - s) and not c.get("cold_open"):
        out.append(("minor", "payoff_front_loaded", pt - s, "the reveal lands in the first fifth of the clip: nothing to wait for", "start earlier (the setup) or cut the build-up out"))
    return out


def dead_frame(frame, rows=(0.34, 0.66), std_max=14.0):
    """True when the middle band of a gray frame (where the picture sits in every layout) is near-uniform: a black/credits card, a frozen blank. Real finding: a clip ended on a dark empty
    window with one caption word on it."""
    import numpy as _np
    h = frame.shape[0]
    band = frame[int(rows[0] * h):max(int(rows[1] * h), int(rows[0] * h) + 1)]
    return bool(_np.std(band) < std_max)


def strip(path, dur, out_png, labels=None):
    """Contact strip: 0-3 s every 0.25 s, then every second. Each frame has its time and the clip's events printed under it. -> out_png or None."""
    from .util import ffmpeg
    from PIL import Image, ImageDraw
    ts = [i * 0.25 for i in range(13)] + [3 + i for i in range(1, int(max(0, dur - 3)))] + ([dur - 0.1] if dur > 3.2 else [])
    ims = []
    for t in ts:
        r = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{max(0, t):.2f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=150:267", "-f", "image2pipe", "-vcodec", "png", "-"],
                           capture_output=True, timeout=60)
        if r.returncode or not r.stdout:
            continue
        import io
        ims.append((t, Image.open(io.BytesIO(r.stdout)).convert("RGB")))
    if not ims:
        return None
    cols = 13
    rows = int(np.ceil(len(ims) / cols))
    cw, ch = 150, 267 + 34
    sheet = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for k, (t, im) in enumerate(ims):
        x, y = (k % cols) * cw, (k // cols) * ch
        sheet.paste(im, (x, y))
        d.text((x + 3, y + 269), f"{t:.2f}s", fill=(255, 255, 255))
        d.text((x + 3, y + 281), (labels or {}).get(k, "")[:24], fill=(120, 220, 255))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return str(out_png)


def review(path, dur, words=(), start=0.0, zooms=(), sfx=(), cues=(), headline_s=0.0, out_png=None):
    """Everything above for one rendered clip. -> analyse() dict plus 'strip' (png path)."""
    fr = frames(path, dur)
    if fr is None or len(fr) < 2:
        return {"curve": [], "findings": [("major", "unreadable", 0.0, "could not decode the clip for the attention review", "re-render")], "stats": {}, "strip": None}
    mot = motion(fr)
    res = analyse(dur, mot, loudness_per_second(path, dur), events_per_second(dur, words, start, zooms, sfx, cues, headline_s))
    n = max(1, int(np.ceil(dur)))
    mps = [float(mot[int(i * FPS):int((i + 1) * FPS)].mean()) if len(mot[int(i * FPS):int((i + 1) * FPS)]) else 0.0 for i in range(n)]
    if len(fr) > 4 and dead_frame(fr[-2]):
        res["findings"].append(("major", "dead_last_frame", max(0.0, dur - 0.3), "the clip ends on a blank / near-uniform frame (credits card, black): the viewer's last impression is nothing",
                                "end before the cut to the card (trim to the scene cut), or hold the last good frame"))
    res["findings"] += cause_findings(reaction_bursts(words, start), mps, [c["s"] - start for c in cues if c.get("cause")], float(fr.mean()))
    ts = [i * 0.25 for i in range(13)] + [3 + i for i in range(1, int(max(0, dur - 3)))] + ([dur - 0.1] if dur > 3.2 else [])
    labels = {}

    def put(t, text):  # label the frame nearest to the event
        if ts:
            k = min(range(len(ts)), key=lambda i: abs(ts[i] - t))
            labels[k] = (labels.get(k, "") + " " + text).strip()
    for t, kind in sfx:
        put(t, f"sfx:{kind}")
    for z in zooms:
        put(z.get("t", 0), "zoom")
    res["strip"] = strip(path, dur, out_png, labels) if out_png else None
    return res
