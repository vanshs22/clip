"""FFmpeg renderer + QC. One clip = one cached file; the cache key is the full clip spec PLUS the source fingerprint, resolved caption style,
and quality settings, so an edit re-renders only that clip and a render from a different source/config is never reused."""
import numpy as np
import json, os, re, shutil, sys, threading
from pathlib import Path
from . import captions, extras, speaker, upscale, layouts, platforms
from .util import digest, ffmpeg, probe, run, jsave, note_skipped, sha256_file

W, H = 1080, 1920
FILLER = ("filler", "story_filler")  # layouts that take a looping filler video as an extra ffmpeg input
LOW_RES_UP = 2.2  # warn only when the picture is stretched more than this: a 1080p source cropped to 9:16 is 1.78x and is normal, 720p is 2.67x
_ENC = []

# encoder -> function(crf) giving quality arguments. NVENC/QSV/AMF/VideoToolbox have no -crf: each uses its own constant-quality control.
ENC_ARGS = {
    "libx264": lambda q: ["-preset", q["preset"], "-crf", str(q["crf"])],
    "h264_nvenc": lambda q: ["-preset", "p5", "-rc", "vbr", "-cq", str(q["crf"] + 1), "-b:v", "0"],
    "h264_qsv": lambda q: ["-global_quality", str(q["crf"] + 2), "-preset", "medium"],
    "h264_amf": lambda q: ["-quality", "quality", "-rc", "cqp", "-qp_i", str(q["crf"] + 2), "-qp_p", str(q["crf"] + 3)],
    "h264_videotoolbox": lambda q: ["-q:v", str(max(30, 80 - 2 * q["crf"] + 20))],
}


RENDER_REV = 13  # bump when caption/filter output changes: the cache key is built from inputs only, so a code fix alone left stale renders in place

def _test_encode(enc):
    """A real 0.2 s test encode: an encoder that is merely listed (no GPU, wrong driver) fails here, not mid-render."""
    r = run([ffmpeg(), "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:r=25:d=0.2", "-pix_fmt", "yuv420p",
             "-c:v", enc, *ENC_ARGS[enc]({"preset": "ultrafast", "crf": 23}), "-f", "null", "-"], timeout=60)
    return r.returncode == 0


def encoder(force=None):
    """Best encoder that actually works here: hardware first (NVENC / QSV / AMF / VideoToolbox), libx264 as the guaranteed fallback.
    CLIPPER_ENCODER overrides (still test-encoded; falls back if it fails)."""
    if _ENC and not force:
        return _ENC[0]
    listed = run([ffmpeg(), "-hide_banner", "-encoders"], timeout=30).stdout
    want = force or os.environ.get("CLIPPER_ENCODER")
    order = ([want] if want else []) + (["h264_videotoolbox"] if sys.platform == "darwin" else ["h264_nvenc", "h264_qsv", "h264_amf"])
    pick = "libx264"
    for e in order:
        if e in ENC_ARGS and e in listed and _test_encode(e):
            pick = e
            break
        elif e in ENC_ARGS and e != "libx264":
            note_skipped(f"hardware encoder {e}", "listed by ffmpeg but a test encode failed or it is not available")
    if not force:
        _ENC[:] = [pick]
    return pick


def shot_framing(src, a, b, s, spk=None):
    """Crop keyframes [(t_rel_to_clip, x)] for ONE shot [a,b] plus the people seen as [(x,size)] per frame.
    Whole-video speaker map reliable -> follow the active speaker (min dwell before switching). Otherwise: one person gets a smoothed
    follow; two or more with an unknown speaker keep the centre (plan_framing may then stack both). Needs OpenCV; else centre."""
    if spk and spk.get("reliable"):
        kf = speaker.keyframes_from_timeline(spk, a, b, s)
        if kf:
            if kf[0][0] > a - s:
                kf.insert(0, (round(a - s, 2), kf[0][1]))
            return kf, []
    try:
        an = speaker.analyze(src, a, b, fps=6)
    except ImportError:
        return [(round(a - s, 2), 0.5)], []
    keys = speaker.main_tracks(an)
    frames = [[(t_["x"][i], t_["size"][i]) for t_ in an["tracks"] if t_["x"][i] is not None] for i in range(len(an["t"]))]
    if len(keys) != 1:
        # two or more people, speaker unknown. Real finding (two-shot IRL clip): the fixed centre crop split both of them at the frame edge. Frame the pair if they fit in one
        # 9:16 crop (aim at their midpoint), else follow the person with the most face area; plan_framing may still stack them (`frames`).
        med = [float(np.median([x for x in an["tracks"][k]["x"] if x is not None])) if any(x is not None for x in an["tracks"][k]["x"]) else None for k in keys]
        med = [m for m in med if m is not None]
        if len(med) >= 2 and max(med) - min(med) <= 0.26:
            return [(round(a - s, 2), round((max(med) + min(med)) / 2, 3))], frames
        if len(med) >= 2:
            return extras.smooth_track([(t - s, x) for t, x in zip(an["t"], an["tracks"][keys[0]]["x"])]), frames
        return [(round(a - s, 2), 0.5)], frames
    return extras.smooth_track([(t - s, x) for t, x in zip(an["t"], an["tracks"][keys[0]]["x"])]), frames


def shot_cuts(s, e, cuts, min_len=1.5):
    """Clip-relative cut times. Cuts within min_len of an edge or of each other are ignored (detector noise)."""
    out = []
    for c in sorted(cuts):
        r = c - s
        if min_len <= r <= (e - s) - min_len and (not out or r - out[-1] >= min_len):
            out.append(round(r, 2))
    return out


def _lerp(kf, tail):
    """Piecewise-linear expression through keyframes [(t,x)], constant after the last one."""
    expr = f"{kf[-1][1]:.3f}"
    for (t0, x0), (t1, x1) in reversed(list(zip(kf, kf[1:]))):
        expr = f"if(lt(t,{t1}),{x0:.3f}+({x1 - x0:.3f})*(t-{t0})/{max(t1 - t0, 0.01):.2f},{expr})"
    return expr


def dark_lift(path, ss, dur, box=None, floor=80.0):
    """Gamma that lifts dark footage so the event is READABLE: mean luma (0-255) of the clip's game region, sampled at 1 fps through ffmpeg signalstats. >= floor -> None (no change);
    below it a bounded lift (1.0-1.6). Real run: a night-time chase at luma ~40 was a black window nobody could read the cause in."""
    import re as _re
    x, y, w, h = box or (0, 0, 1, 1)
    vf = f"fps=1,crop=iw*{w:.3f}:ih*{h:.3f}:iw*{x:.3f}:ih*{y:.3f},scale=160:-2,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-"
    try:
        r = run([ffmpeg(), "-hide_banner", "-nostats", "-ss", f"{max(0.0, ss):.2f}", "-t", f"{dur:.2f}", "-i", str(path), "-an", "-vf", vf, "-f", "null", "-"])
        v = [float(m) for m in _re.findall(r"YAVG=([\d.]+)", (r.stdout or "") + (r.stderr or ""))]
    except Exception:
        return None
    if not v:
        return None
    m = sum(v) / len(v)
    return None if m >= floor else round(min(1.7, 1.0 + (floor - m) / 55.0), 2)


def action_center(path, t0, dur, game=None, cam=None):
    """Where the action is: centroid of frame-to-frame change over [t0, t0+dur) of the source, as fractions (x, y) of the GAME region; the stream's own webcam corner is masked
    out (it moves with the streamer, not with the game). Falls back to the centre. Motion centroid, not object recognition."""
    import numpy as np
    from . import attention as AT
    fr = AT.frames_range(path, t0, dur)
    if fr is None or len(fr) < 3:
        return (0.5, 0.5)
    d = np.abs(fr[1:].astype("int16") - fr[:-1].astype("int16")).sum(axis=0).astype("float64")
    Hh, Ww = d.shape
    if cam:
        d[:int(cam[1] * Hh + cam[3] * Hh) + 1, :int(cam[0] * Ww + cam[2] * Ww) + 1] = 0
    gx, gy, gw, gh = game or (0, 0, 1, 1)
    sub = d[int(gy * Hh):max(int(gy * Hh) + 1, int((gy + gh) * Hh)), int(gx * Ww):max(int(gx * Ww) + 1, int((gx + gw) * Ww))]
    if sub.sum() <= 0:
        return (0.5, 0.5)
    ys, xs = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    cx, cy = float((xs * sub).sum() / sub.sum()) / sub.shape[1], float((ys * sub).sum() / sub.sum()) / sub.shape[0]
    return (round(min(max(cx, 0.15), 0.85), 3), round(min(max(cy, 0.15), 0.85), 3))


def _answer(clip, s, dur):
    """(text, t_rel, dur) for the headline flip: the story's answer shows from the payoff cue (clip-relative) to the end of the clip, or None."""
    st = clip.get("story") or {}
    causes = [q for q in clip.get("cues") or [] if q.get("cause")]
    cue = max(causes, key=lambda q: q["s"]) if (causes and st.get("answer")) else None   # the payoff cue is the last cause cue (times already on the render clock)
    return (st["answer"], round(cue["s"] - s, 2), dur) if cue else None


def crop_expr(shots, cuts_rel):
    """shots: per-shot keyframes [[t,x],..] (clip-relative). One expression: it moves only INSIDE a shot, and jumps AT a cut.
    If everything sits within 6% of width, a single static value is used: no needless movement."""
    allx = [x for kf in shots for _, x in kf]
    if max(allx) - min(allx) < 0.06:
        return f"{sorted(allx)[len(allx) // 2]:.3f}"
    expr = _lerp([tuple(k) for k in shots[-1]], None)
    for i in range(len(cuts_rel) - 1, -1, -1):
        expr = f"if(lt(t,{cuts_rel[i]}),{_lerp([tuple(k) for k in shots[i]], None)},{expr})"
    return expr


def zoom_expr(base, zooms):
    """Scale factor over time: `base` plus an eased punch-in (0.3 s ramps) for each motivated zoom."""
    return str(base) + "".join(f"+{z['amt'] - 1:.3f}*max(0,min(1,min((t-{z['t']:.2f})/{z.get('ramp', 0.3):.2f},({z['t'] + z['dur']:.2f}-t)/{z.get('ramp', 0.3):.2f})))" for z in zooms)


def vfilter(info, layout, fx, ass, zoom, w=W, h=H, zooms=(), sharp=False, split=None, broll=(), first_extra=1, logo=None, fade=None, lay=None, emojis=(), first_emoji=0, pip=None):
    """filter_complex ending in [v]. fx: crop position expression. fill = 9:16 crop on the subject; fit = blurred backdrop + full frame;
    split = two people stacked (split=(left_x, right_x)). lay = multi-region layout (layouts.py): {regions,pct,swap,filler_idx}. broll: [{t,dur}] overlays from inputs first_extra.. ."""
    z = ""
    if zoom or zooms:
        ze = zoom_expr(zoom or 1, zooms)
        z = f",scale=w='trunc({w}*({ze})/2)*2':h='trunc({h}*({ze})/2)*2':eval=frame,crop={w}:{h}"
    sc = "flags=lanczos" + (",unsharp=5:5:0.5" if sharp else "")
    hh = h // 2
    if split:
        cw = f"ih*{w / hh:.4f}"
        a = (info["height"] * w / hh) / info["width"]
        cx = lambda v: f"clip(({v:.3f}-{a / 2:.4f})/{max(1 - a, 0.01):.4f},0,1)"
        base = (f"[0:v]split[a][b];[a]crop={cw}:ih:'(iw-{cw})*{cx(split[0])}':0,scale={w}:{hh}:{sc}[t];"
                f"[b]crop={cw}:ih:'(iw-{cw})*{cx(split[1])}':0,scale={w}:{hh}:{sc}[u];[t][u]vstack[base]")
    elif layout == "speaker_pip" and pip:
        # main: the usual 9:16 crop that follows the speaker (fx); window: a round crop on whichever of the two people is NOT the one fx points at
        L_, R_ = pip
        a = info["height"] * 9 / 16 / info["width"]
        sq = info["height"] / info["width"]
        d = int(w * .30) // 2 * 2
        other = f"if(lt(abs(({fx})-{L_:.3f}),abs(({fx})-{R_:.3f})),{R_:.3f},{L_:.3f})"
        base = (f"[0:v]split[m][p];[m]crop=ih*9/16:ih:'(iw-ih*9/16)*clip((({fx})-{a / 2:.4f})/{1 - a:.4f},0,1)':0,scale={w}:{h}:{sc}[mm];"
                f"[p]crop=ih:ih:'(iw-ih)*clip((({other})-{sq / 2:.4f})/{max(1 - sq, 0.01):.4f},0,1)':0,scale={d}:{d}:{sc},setsar=1,format=yuva420p,"
                f"geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='if(lte(hypot(X-{d / 2},Y-{d / 2}),{d / 2}),255,0)'[pp];[mm][pp]overlay={int(w * .62)}:{int(h * .06)}:format=auto[base]")
    elif lay:
        base = layouts.graph(layout, lay.get("regions"), w, h, info["fps"], lay.get("pct"), lay.get("swap"), lay.get("filler_idx"), sc, lay.get("cam_idx"), lay.get("cam_up"), lay.get("lift"), lay.get("zoom_ze"), lay.get("fit_wh"), lay.get("focus") or (0.5, 0.5), lay.get("fit_src"))
    elif layout == "fit":
        base = (f"[0:v]split[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},boxblur=30:5[bg];"
                f"[b]scale={w}:-2:{sc}[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2{z}[base]")
    elif info["width"] / max(1, info["height"]) <= 9 / 16 + 0.01:  # already vertical
        base = f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase:{sc},crop={w}:{h}{z}[base]"
    else:
        a = info["height"] * 9 / 16 / info["width"]  # crop width as a share of frame width; fx is where the SUBJECT is (0 left..1 right), so centre the crop on it
        base = f"[0:v]crop=ih*9/16:ih:'(iw-ih*9/16)*clip((({fx})-{a / 2:.4f})/{1 - a:.4f},0,1)':0,scale={w}:{h}:{sc}{z}[base]"
    cur = "base"
    for i, b in enumerate(broll):  # picture over the upper third while the keyword is spoken
        k = first_extra + i
        base += (f";[{k}:v]setpts=PTS-STARTPTS+{b['t']}/TB,scale={w}:-2[br{i}];"
                 f"[{cur}][br{i}]overlay=0:{int(h * .1)}:enable='between(t,{b['t']},{b['t'] + b['dur']})'[o{i}]")
        cur = f"o{i}"
    if logo:  # fixed corner overlay, under the captions
        k = first_extra + len(broll)
        sc = int(w * logo.get("scale", 0.14))
        mx = int(w * 0.04)
        pos = {"tl": f"{mx}:{mx + int(h * .05)}", "tr": f"W-w-{mx}:{mx + int(h * .05)}", "bl": f"{mx}:H-h-{int(h * .26)}", "br": f"W-w-{mx}:H-h-{int(h * .26)}"}[logo.get("pos", "tr")]
        base += f";[{k}:v]scale={sc}:-2[lg];[{cur}][lg]overlay={pos}[ol]"
        cur = "ol"
    f = w / W
    for i, e in enumerate(emojis):  # caption emoji: a PNG that pops in (0.15 s) above the caption block, then holds
        sz, t0 = int(150 * f), e["t"]
        base += (f";[{first_emoji + i}:v]format=rgba,setpts=PTS-STARTPTS+{t0:.2f}/TB,scale=w='trunc({sz}*min(1,0.5+(t-{t0:.2f})/0.15)/2)*2':h=-2:eval=frame[em{i}];"
                 f"[{cur}][em{i}]overlay=x=(W-w)/2:y={int(e['y'] * f)}+({sz}-h)/2:enable='between(t,{t0:.2f},{t0 + e['dur']:.2f})':eval=frame[eo{i}]")
        cur = f"eo{i}"
    base += f";[{cur}]{'ass=' + ass + ':fontsdir=fonts:shaping=complex' if ass else 'null'}"
    if fade:  # soft video fade in/out (opt-in)
        base += f",fade=t=in:st=0:d=0.12,fade=t=out:st={max(0.0, fade - 0.12):.2f}:d=0.12"
    return base + "[v]"


def _ffesc(p):
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def preview_frame(src, info, t, layout, out, lay=None, filler=None, w=540, h=960, grid=False, card=None, pip=None):
    """One still of how `layout` frames the source at time t (what the user approves), or the source frame with a labelled 10% grid (grid=True: so the model can
    read off region boxes). -> path or None."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg(), "-hide_banner", "-y", "-v", "error", "-ss", f"{max(0.0, t):.2f}", "-i", os.path.abspath(src)]
    if grid:
        fnt = _ffesc(Path(captions.FONTS) / "Poppins-Bold.ttf")
        fs = max(14, int(1280 * info["height"] / max(1, info["width"]) / 28))  # drawtext's fontsize cannot use ih
        labels = "".join(f",drawtext=fontfile='{fnt}':text='{k / 10:.1f}':x=w*{k}/10+4:y=4:fontsize={fs}:fontcolor=yellow:box=1:boxcolor=black@0.6"
                         f",drawtext=fontfile='{fnt}':text='{k / 10:.1f}':x=4:y=h*{k}/10+4:fontsize={fs}:fontcolor=yellow:box=1:boxcolor=black@0.6" for k in range(1, 10))
        vf = f"[0:v]scale=1280:-2,drawgrid=w=iw/10:h=ih/10:t=2:c=white@0.55{labels}[v]"
    else:
        if lay and layout in FILLER:
            lay = {**lay, "filler_idx": 1}
            cmd += ["-stream_loop", "-1", "-i", filler]
        ass = None
        if card:  # the text card is an ASS drawing: write a tiny caption file next to the preview and let libass draw it
            (out.parent / "card.ass").write_text(captions.build([], 0, "bold_pop", card=(card, int(layouts.band(layout, (lay or {}).get("pct")) * H), 1.0)), encoding="utf-8")
            captions.install_fonts(out.parent)
            ass = "card.ass"
        vf = vfilter(info, layout, "0.5", ass, None, w, h, lay=lay, pip=pip)
    r = run([*cmd, "-filter_complex", vf, "-map", "[v]", "-frames:v", "1", str(out)], timeout=120, cwd=out.parent)
    return str(out) if r.returncode == 0 and out.exists() else None


def afilter(has_audio, clean, music_idx, music_db, dur=None, sfx=(), av_lag=0.0):
    """Audio graph ending in [a]: optional cleanup, optional ducked music, loudness normalisation to -14 LUFS (resampled to 48 kHz: loudnorm
    otherwise upsamples to 192 kHz), and 15/30 ms edge fades so a cut never clicks."""
    if not has_audio:
        return None
    voice = "highpass=f=80,afftdn=nf=-25," if clean else ""
    if abs(av_lag) >= 0.04:  # measured picture-vs-sound skew (clipper verify): + = the picture trails the sound, so delay the sound; - = the picture leads, so start the sound later in the file
        voice = (f"adelay={int(av_lag * 1000)}:all=1," if av_lag > 0 else f"atrim=start={-av_lag:.3f},asetpts=PTS-STARTPTS,") + voice
    edge = f",aresample=48000,afade=t=in:st=0:d=0.015" + (f",afade=t=out:st={max(0.0, dur - 0.03):.3f}:d=0.03" if dur else "")
    src, pre = "[0:a]", ""
    if sfx:  # sfx: [(input_index, t_seconds, dB)] mixed into the voice BEFORE loudness normalisation, so the finished clip still lands on -14 LUFS
        pre = (f"[0:a]{voice}anull[vo];" + "".join(f"[{i}:a]adelay={int(t * 1000)}:all=1,volume={db}dB[x{k}];" for k, (i, t, db) in enumerate(sfx)) +
               "[vo]" + "".join(f"[x{k}]" for k in range(len(sfx))) + f"amix=inputs={len(sfx) + 1}:duration=first:normalize=0[vm];")
        src, voice = "[vm]", ""
    if music_idx is None:
        return f"{pre}{src}{voice}loudnorm=I=-14:TP=-1.5:LRA=11{edge}[a]"
    fade = f",afade=t=in:st=0:d=0.8" + (f",afade=t=out:st={max(0.0, dur - 1.4):.3f}:d=1.4" if dur and dur > 4 else "")  # a bed that starts or stops dead is the tell of a cheap edit
    return (f"{pre}{src}{voice}asplit[v1][v2];[{music_idx}:a]volume={music_db}dB{fade}[m];[m][v2]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[d];"
            f"[v1][d]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11{edge}[a]")


def layout_is_fill(clip, info):
    return clip.get("layout", "fill") == "fill" and info["width"] / max(1, info["height"]) > 9 / 16 + 0.01


def plan_framing(src, clip, cr, info, spk=None):
    """Detect once per clip (cached in the plan, not in the render key). A steady two-person shot whose speaker could not be
    decided gets the stacked split so both stay visible."""
    s, e = clip["final_start"], clip["final_end"]
    if clip.get("focus_auto") is not None and len(clip["focus_auto"]) == len(cr) + 1 and "split_auto" in clip and "pair_auto" in clip:
        return
    edges = [s] + [s + c for c in cr] + [e]
    shots, people = [], []
    for a, b in zip(edges, edges[1:]):
        kf, fr = shot_framing(src, a, b, s, spk)
        shots.append([list(k) for k in kf])
        people += fr
    clip["focus_auto"] = shots
    pair = extras.pair_of(people)
    clip["pair_auto"] = list(pair) if pair else None  # both people seen (speaker_pip uses it even when the speaker is followed)
    follows = any(len(kf) > 1 for kf in shots)
    clip["split_auto"] = list(pair) if (pair and not cr and not follows) else None


def _speaker_lookup(spk):
    """spk timeline [(t, track)] -> function(t) -> track index of the nearest earlier window (None if > 2.5 s away)."""
    tl = sorted((spk or {}).get("tl") or []) if (spk or {}).get("reliable") else []
    if not tl:
        return None
    ts = [t for t, _ in tl]
    import bisect
    def at(t):
        i = bisect.bisect_right(ts, t) - 1
        return tl[i][1] if i >= 0 and t - ts[i] <= 2.5 else None
    return at


_FRAMING_LOCK = threading.Lock()


def render_workers():
    """How many clips to encode at once: a GPU encoder takes ~2 sessions; libx264 already uses every core per clip, so 2 only helps on big machines.
    CLIPPER_RENDER_WORKERS overrides."""
    try:
        return max(1, int(os.environ["CLIPPER_RENDER_WORKERS"]))
    except (KeyError, ValueError):
        return 2 if (encoder() != "libx264" or (os.cpu_count() or 1) >= 16) else 1


def fps_cap(draft, opts):
    """Output frame-rate ceiling: 30 for drafts and normal quality (half the frames of a 60 fps source = about half the render time; platforms re-encode anyway); `quality high`
    sets fps None = keep the source rate (up to its own)."""
    q = (opts or {}).get("quality") or {}
    return 30 if draft else q.get("fps", 30)


def _cap_expr(src, cap):
    """'fps=30,' when the source is faster than the cap, else ''."""
    try:
        return f"fps={cap}," if cap and probe(src)["fps"] > cap + 1 else ""
    except Exception:
        return ""


def _tightened(src, clip, out_dir, words, cuts, cap=30):
    """Cut the clip's dead air into an intermediate file (full source resolution, near-lossless, cached) -> (path, clip', words', cuts') for a normal render of
    it, or None when there is nothing worth removing (under 0.4 s). Clip', words' and cuts' are on the new, shorter clock."""
    s, e = clip["final_start"], clip["final_end"]
    rem = extras.tighten_plan(words, s, e) if clip.get("tighten") else []
    rem = extras.merge_spans(rem + [(k["a"], k["b"]) for k in clip.get("skips") or [] if s <= k["a"] < k["b"] <= e])  # skips: sections the editor drops outright
    gone = sum(b - a for a, b in rem)
    if gone < 0.4:
        return None
    fn = extras.time_map(rem, s)
    tmp = Path(out_dir) / f"_tight_{clip['id']:02d}_{digest([src, s, e, rem])}.mkv"
    if not tmp.exists():
        for old in Path(out_dir).glob(f"_tight_{clip['id']:02d}_*.mkv"):
            old.unlink()
        ex = extras.kept_expr(rem, s, e)
        r = run([ffmpeg(), "-hide_banner", "-y", "-v", "error", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}", "-i", os.path.abspath(src), "-filter_complex",
                 f"[0:v]{_cap_expr(src, cap)}select='{ex}',setpts=N/FRAME_RATE/TB[v];[0:a]aselect='{ex}',asetpts=N/SR/TB[a]", "-map", "[v]", "-map", "[a]",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-c:a", "aac", "-b:a", "256k", str(tmp)], timeout=1800)
        if r.returncode:
            tmp.unlink(missing_ok=True)
            note_skipped("tighten", "ffmpeg could not build the tightened intermediate; rendered without jump cuts")
            return None
    new_dur = (e - s) - gone
    in_clip = [w for w in words if s - 0.01 <= w["s"] < e - 0.05 and not any(g0 <= w["s"] < g1 for g0, g1 in rem)]  # words inside a skipped section go with it
    w2 = [{**w, "s": fn(w["s"]), "e": fn(w["e"])} for w in in_clip]
    z2 = [{**z, "t": fn(s + z["t"])} for z in clip.get("zooms") or [] if not any(g0 <= s + z["t"] <= g1 for g0, g1 in rem)]
    for k, (g0, g1) in enumerate(rem):  # the classic jump-cut look: every other cut lands on a slightly tighter frame, with a quick ramp so it reads as an edit
        t = fn(g0)
        if k % 2 == 0 and not any(abs(t - z["t"]) < 1.5 for z in z2):
            z2.append({"t": round(t, 2), "kind": "zoom", "amt": 1.08, "dur": 1.8, "ramp": 0.12})
    z2.sort(key=lambda z: z["t"])
    co = clip.get("cold_open")
    co2 = {"a": fn(co["a"]), "b": fn(co["b"])} if co and not any(g0 <= co["a"] <= g1 or g0 <= co["b"] <= g1 for g0, g1 in rem) else None  # teaser times on the new clock
    cu2 = [{**q, "s": fn(q["s"]), "e": fn(q["e"])} for q in clip.get("cues") or [] if not any(g0 <= q["s"] <= g1 for g0, g1 in rem)]   # stage directions follow the picture through the cuts (fn gives the new clip-relative time)
    c2 = {**clip, "cues": cu2, "cold_open": co2, "tighten": False, "final_start": 0.0, "final_end": round(new_dur, 3), "zooms": z2, "tight_key": digest(rem), "focus_auto": None, "tightened_s": round(gone, 2)}
    return str(tmp), c2, w2, [round(fn(c), 3) for c in cuts if s < c < e and not any(g0 <= c <= g1 for g0, g1 in rem)]


def _cold_opened(src, clip, out_dir, words, cuts, cap=30):
    """Prepend the payoff beat clip['cold_open'] = {a, b} (source seconds on THIS clip's clock) to the clip in an intermediate file: teaser, then the whole clip from
    its start. -> (path, clip', words', cuts') on the new clock (flip at clip'['cold_flip']), or None. Words, zooms and cues are shifted; the teaser's words are repeated."""
    co = clip.get("cold_open") or {}
    a, b, s, e = co.get("a"), co.get("b"), clip["final_start"], clip["final_end"]
    if a is None or b is None or not (s <= a < b <= e):
        return None
    T = b - a
    tmp = Path(out_dir) / f"_cold_{clip['id']:02d}_{digest([src, s, e, a, b])}.mkv"
    if not tmp.exists():
        for old in Path(out_dir).glob(f"_cold_{clip['id']:02d}_*.mkv"):
            old.unlink()
        has_a = probe(src)["audio"]
        ra, rb, rd = a - s, b - s, e - s   # the input is opened at s, so trims are relative to it
        fc = (f"[0:v]{_cap_expr(src, cap)}split[va][vb];[va]trim={ra:.3f}:{rb:.3f},setpts=PTS-STARTPTS[v0];[vb]trim=0:{rd:.3f},setpts=PTS-STARTPTS[v1];" +
              (f"[0:a]atrim={ra:.3f}:{rb:.3f},asetpts=PTS-STARTPTS,afade=t=out:st={max(0, T - 0.04):.3f}:d=0.04[a0];[0:a]atrim=0:{rd:.3f},asetpts=PTS-STARTPTS[a1];"
               "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]" if has_a else "[v0][v1]concat=n=2:v=1:a=0[v]"))
        r = run([ffmpeg(), "-hide_banner", "-y", "-v", "error", "-ss", f"{s:.3f}", "-t", f"{rd:.3f}", "-i", os.path.abspath(src), "-filter_complex", fc, "-map", "[v]"] +
                (["-map", "[a]"] if has_a else []) + ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16"] + (["-c:a", "aac", "-b:a", "256k"] if has_a else []) + [str(tmp)], timeout=1800)
        if r.returncode:
            tmp.unlink(missing_ok=True)
            note_skipped("cold_open", "ffmpeg could not build the cold-open intermediate; rendered without it")
            return None
    inw = [w for w in words if s - 0.01 <= w["s"] < e - 0.05]
    w2 = [{**w, "s": round(w["s"] - a, 3), "e": round(w["e"] - a, 3)} for w in inw if a - 0.01 <= w["s"] < b - 0.02] + \
         [{**w, "s": round(w["s"] - s + T, 3), "e": round(w["e"] - s + T, 3)} for w in inw]
    z2 = [{**z, "t": round(z["t"] + T, 2)} for z in clip.get("zooms") or []] + [{"t": 0.0, "kind": "zoom", "amt": 1.08, "dur": 1.6, "ramp": 0.15}]
    cu = [{**c, "s": c["s"] - s + T, "e": c["e"] - s + T} for c in clip.get("cues") or []]
    c2 = {**clip, "cold_open": None, "cold_flip": round(T, 3), "final_start": 0.0, "final_end": round(T + e - s, 3), "zooms": sorted(z2, key=lambda z: z["t"]),
          "cues": cu, "focus_auto": None, "tightened_s": clip.get("tightened_s")}
    return str(tmp), c2, w2, [round(c - s + T, 3) for c in cuts if s < c < e]


def render_clip(src, clip, out_dir, words, info, draft=False, force=False, cuts=(), spk=None, opts=None):
    """clip: plan entry. cuts: absolute scene-cut times. opts: job-level render options (default caption style, style file, logo, fade, quality, src_fp).
    Returns the output path. The cache key covers the clip spec, the SOURCE fingerprint and every resolved option."""
    opts = opts or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if clip.get("nocaps"):  # spans where the GAME talks (it subtitles itself): flag those words so no caption is drawn, but jump-cut/time maps still see them
        sp = [(k["a"], k["b"]) for k in clip["nocaps"]]
        words = [{**w, "nocap": True} if any(a <= w["s"] < b for a, b in sp) else w for w in words]
        clip = {**clip, "nocaps": None, "nocaps_key": digest(sp)}
    if clip.get("mask_caps"):  # profanity masked in the CAPTION text only (audio unchanged); times and counts stay identical
        words = [{**w, "w": captions.mask(w["w"])} for w in words]
    if (clip.get("tighten") or clip.get("skips")) and probe(src)["audio"]:  # opt-in jump cuts: render from an intermediate without the long pauses, times remapped
        t = _tightened(src, clip, out_dir, words, cuts, fps_cap(draft, opts))
        if t:
            tsrc, clip2, words2, cuts2 = t
            return render_clip(tsrc, clip2, out_dir, words2, probe(tsrc), draft, force, cuts=cuts2, spk=None, opts=opts)
    if clip.get("cold_open"):  # payoff first, then rewind: after the jump cuts, on the same (shorter) clock
        t = _cold_opened(src, clip, out_dir, words, cuts, fps_cap(draft, opts))
        if t:
            tsrc, clip2, words2, cuts2 = t
            return render_clip(tsrc, clip2, out_dir, words2, probe(tsrc), draft, force, cuts=cuts2, spk=None, opts=opts)
    cap = clip.get("caption") or {}
    sty = cap.get("style") or opts.get("style") or "auto"  # clip override > job default
    sty = captions.effective_style(sty, opts.get("profile") or "", clip, bool((spk or {}).get("reliable")))  # `auto` -> this clip's preset; the RESULT is what the cache key sees
    skip_caps = bool((clip.get("transcript") or {}).get("unreliable")) and not cap.get("edits") and not clip.get("captions_trust")
    if skip_caps:  # never caption with looped/low-confidence text: no captions until the words are fixed (`captions --set`) or vouched for (`edit --captions-trust on`)
        sty = "none"
    sfile = opts.get("style_file")
    spec = {k: clip.get(k) for k in ("final_start", "final_end", "layout", "zoom", "zooms", "focus_x", "id", "broll", "music", "audio", "upscale", "interpolate",
                                     "regions", "pct", "swap", "filler", "headline", "headline_full", "mask_caps", "cap_shift", "story", "cold_open", "cold_flip", "skips", "av_lag", "hook_style", "nocaps_key", "cam_sr", "progress", "card", "sfx", "tight_key")}
    spec.update(style=sty, cap=cap, emoji_v=1, render_rev=RENDER_REV, fps_cap=fps_cap(draft, opts), style_file=sha256_file(sfile) if sfile and Path(sfile).is_file() else None, draft=draft,
                src=opts.get("src_fp"), logo=opts.get("logo"), fade=opts.get("fade"), platform=opts.get("platform"), cap_v=2, quality=opts.get("quality"), intro=opts.get("intro"), outro=opts.get("outro"),
                reliable_spk=bool((spk or {}).get("reliable")))
    out = out_dir / f"clip_{clip['id']:02d}{'_draft' if draft else ''}_{digest(spec)}.mp4"
    if out.exists() and not force:
        return out
    for old in out_dir.glob(f"clip_{clip['id']:02d}{'_draft' if draft else ''}_*.mp4"):
        old.unlink()  # stale render of an earlier spec
    s, e = clip["final_start"], clip["final_end"]
    dur = e - s
    layout, lay, card = clip.get("layout", "fill"), None, None
    if layout in layouts.LAYOUTS and layout != "speaker_pip":  # multi-region layout: needs its source boxes / filler / card text, else fall back to fit
        filler = clip.get("filler") if clip.get("filler") and Path(clip["filler"]).is_file() else None
        miss = layouts.missing(layout, clip.get("regions"), filler)
        text = (clip.get("card") or clip.get("hook_text") or clip.get("title")) if layout in layouts.CARD else None
        if layout in layouts.CARD and not text:
            miss = [*miss, "card text"]
        if miss:
            note_skipped(f"layout {layout}", f"missing {miss}: used fit")
            layout = "fit"
        else:
            lay = {"regions": clip.get("regions"), "pct": clip.get("pct"), "swap": clip.get("swap")}
            if layout in layouts.CARD:
                card = (text, int(layouts.band(layout, clip.get("pct")) * H), dur)
    sh = float(clip.get("cap_shift") or 0.0)  # measured constant caption lag from `verify --apply` (seconds added to the CAPTION times only; cuts and audio keep their own clock)
    cw = [dict(w, i=i, s=round(w["s"] + sh, 3), e=round(w["e"] + sh, 3)) if sh else dict(w, i=i) for i, w in enumerate(words) if s - 0.01 <= w["s"] < e - 0.05 and not w.get("nocap")]  # by START: a word that begins after the cut is not in the clip
    try:  # the caption words on THIS render's clock (after jump cuts, skips and cold open): what `clipper verify` compares with the audio of the finished file
        (out_dir / f"clip_{clip['id']:02d}.words.json").write_text(json.dumps([{"w": w["w"], "s": round(w["s"] - s, 3), "e": round(w["e"] - s, 3)} for w in cw if sty != "none"], ensure_ascii=False))
    except OSError:
        pass
    ass, emo, clip["captions_n"], clip["captions_overflow"] = None, [], 0, 0
    hook = (clip.get("hook_text") or clip.get("title")) if clip.get("headline") in (True, "auto") else clip.get("headline")
    if (sty != "none" and cw) or hook or clip.get("progress") or card:
        cw = cw if sty != "none" else []
        st = captions.style(sty if sty != "none" else "bold_pop", sfile)
        txt = captions.build(cw, s, st, cap.get("scale", 1.0) * (1.2 if layout == "window_cam" else 1.0), y_offset=int(cap.get("y", 0)) + (-70 if layout == "window_cam" else 0), safe=(platforms.get(opts.get("platform"))["safe"]), speaker_at=_speaker_lookup(spk), hook=hook, hook_dur=(dur if clip.get("headline_full") else 3.0), cue_dy=(-190 if layout == "window_cam" else -210), answer=_answer(clip, s, dur), no_dim=(layout == "window_cam"), hook_style=clip.get("hook_style"), cues=clip.get("cues"), seam_y=(int(layouts.band(layout, clip.get("pct")) * H) if layout in ("split", "basecam", "half", "game_ui", "mosaic", "duo_split") else int(H * (0.765 if layout == "window_cam" else 0.62))), hook_y=(540 if layout in ("small_facecam", "circle_facecam", "dual_facecam") else 150 if layout == "window_cam" else None), progress=dur if clip.get("progress") else None, cap=cap, card=card)
        if sty != "none":
            emo = [dict(x, y=captions.emoji_y(st, cap.get("scale", 1.0))) for x in captions.emoji_events(cw, s, st, cap, dur)]
        (out_dir / f"clip_{clip['id']:02d}.ass").write_text(txt, encoding="utf-8")
        captions.install_fonts(out_dir)
        ass = f"clip_{clip['id']:02d}.ass"
        clip["captions_n"], clip["captions_overflow"] = txt.count("\nDialogue:"), captions.overflow(cw, st, cap.get("scale", 1.0))
        if st.get("font_is_system"):
            note_skipped("caption font", f"{st['font']} is not bundled: libass uses whatever the system has")
    cr = shot_cuts(s, e, cuts)
    split = None
    if clip.get("focus_x") is not None:  # explicit user value wins; auto-detected framing is not part of the cache key
        fx = f"{clip['focus_x']:.3f}"
    else:
        with _FRAMING_LOCK:  # OpenCV/speaker models are shared state: plan one clip at a time, encode in parallel
            plan_framing(src, clip, cr, info, spk)
        fx = crop_expr(clip["focus_auto"], cr)
        if layout == "fill" and clip.get("split_auto") and layout_is_fill(clip, info):
            split = tuple(clip["split_auto"])
    pip = None
    if layout == "speaker_pip":  # needs both people seen + a horizontal source; otherwise the plain speaker-following crop
        if clip.get("pair_auto") and info["width"] / max(1, info["height"]) > 9 / 16 + 0.01:
            pip = tuple(clip["pair_auto"])
        else:
            note_skipped("layout speaker_pip", "fewer than two people seen (or a vertical source): used fill")
            layout = "fill"
    zooms = [z for z in clip.get("zooms") or [] if z["t"] >= 0 and z["t"] + z["dur"] <= dur and not any(z["t"] < c < z["t"] + z["dur"] for c in cr)]
    if split:
        zooms = []
    # --- source: original, or an AI-upscaled copy of just this segment
    up = (H / info["height"]) if layout_is_fill(clip, info) else (W / max(1, info["width"]))
    low = up >= LOW_RES_UP
    ss, inp, vinfo = s, os.path.abspath(src), info
    if low and not draft and clip.get("upscale", "auto") == "ai" and upscale.available():  # opt-in: see upscale.py
        inp = str(upscale.upscale_clip(src, s, e, out_dir, info["fps"]))
        ss, vinfo = 0.0, probe(inp)
        low = False
    if clip.get("interpolate") and not draft and upscale.rife_available():
        a0 = ss if inp == os.path.abspath(src) else 0.0
        inp = str(upscale.interpolate_clip(inp, a0, a0 + dur, out_dir, vinfo["fps"]))
        ss, vinfo = 0.0, probe(inp)
    clip["warn"] = (["low_res_source"] if low else []) + (["captions_withheld_unreliable_transcript"] if skip_caps else []) + \
                   ([f"cam_enlarged_{lay['cam_up']}x"] if lay and (lay.get("cam_up") or 0) > 1.8 and not lay.get("cam_idx") else [])
    enc = encoder()
    qual = {"preset": "veryfast", "crf": 28} if draft else (opts.get("quality") or {"preset": "medium", "crf": 20})
    extra, broll = [], [b for b in clip.get("broll") or [] if b["t"] + b["dur"] <= dur and os.path.exists(b["file"])]
    for b in broll:
        extra += (["-loop", "1"] if Path(b["file"]).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else []) + ["-i", b["file"]]
    logo = {"file": opts["logo"], "pos": opts.get("logo_pos", "tr")} if opts.get("logo") and Path(opts["logo"]).is_file() else None
    if logo:
        extra += ["-i", logo["file"]]
    if lay and layout in FILLER:
        lay["filler_idx"] = 1 + len(broll) + (1 if logo else 0)
        extra += ["-stream_loop", "-1", "-i", filler]
    if lay and layout == "window_cam":
        gbox = (clip.get("regions") or {}).get("game")
        lay["lift"] = dark_lift(inp, ss, dur, gbox)
        zs = [{"t": round(q["s"] - s - 0.15, 2), "dur": 2.0, "amt": 1.6, "ramp": 0.35} for q in clip.get("cues") or [] if q.get("cause") and 0.2 < q["s"] - s < dur - 1.0]
        zs += [{"t": round(float(z["t"]) - 0.1, 2), "dur": float(z.get("dur", 1.5)), "amt": min(float(z.get("amt", 1.2)), 1.3), "ramp": float(z.get("ramp", 0.2))} for z in clip.get("zooms") or [] if 0.2 < float(z["t"]) < dur - 1.0 and all(abs(float(z["t"]) - 0.1 - q["t"]) >= 3.0 for q in zs)]   # highlight-phrase punches (gta-clipper: max 2, >= 3 s apart) zoom the game window too
        zs.sort(key=lambda q: q["t"])
        if zs:  # editor rule: show the cause, then the reaction: a punch-in on the action at the cause second
            ar = (vinfo["width"] * (gbox[2] if gbox else 1)) / max(1.0, vinfo["height"] * (gbox[3] if gbox else 1))
            fw = min(W, layouts.WIN_H * H * ar)
            lay["zoom_ze"], lay["fit_wh"] = zoom_expr(1, zs), (fw, fw / ar)
            lay["fit_src"] = (vinfo["width"] * (gbox[2] if gbox else 1), vinfo["height"] * (gbox[3] if gbox else 1))
            lay["focus"] = action_center(inp, next((q["s"] for q in clip["cues"] if q.get("cause")), s + zs[0]["t"] + 0.1) - 0.15, 2.0, gbox, (clip.get("regions") or {}).get("cam"))
    cam_extra = 0
    if lay and (clip.get("regions") or {}).get("cam"):  # how much the webcam is enlarged: source pixels of the cam box vs the pixels it fills in the output
        slot = next((sl for sl in layouts.slots(layout, clip.get("pct"), bool(clip.get("swap"))) if sl[0] == "cam"), None)
        if slot:
            out_w = slot[1][2] * W
            lay["cam_up"] = round(out_w / max(1.0, vinfo["width"] * clip["regions"]["cam"][2]), 2)
    if clip.get("cam_sr") and not draft and lay and (clip.get("regions") or {}).get("cam"):  # opt-in: a super-resolved facecam crop replaces the soft Lanczos enlargement
        from . import sr
        if sr.available():
            try:
                cp = sr.cam_clip(inp, ss, dur, clip["regions"]["cam"], out_dir, ffmpeg(), float(vinfo["fps"]))
                lay["cam_idx"] = 1 + len(broll) + (1 if logo else 0) + (1 if layout in FILLER else 0)
                extra += ["-i", str(cp)]
                cam_extra = 1
            except RuntimeError as e:
                note_skipped("cam super-resolution", str(e)[:140] + " (normal crop used)")
        else:
            note_skipped("cam super-resolution", "onnxruntime or the model is missing (clipper models): normal crop used")
    first_emoji = 1 + len(broll) + (1 if logo else 0) + (1 if lay and layout in FILLER else 0) + cam_extra
    for x in emo:
        extra += ["-loop", "1", "-i", x["file"]]
    mus = clip.get("music") if clip.get("music") and os.path.exists(clip["music"]["file"]) else None
    if mus:
        extra += ["-stream_loop", "-1"] + (["-ss", f"{mus.get('start'):.2f}"] if mus.get("start") else []) + ["-i", mus["file"]]   # the bed enters on its first beat, not at the file's 0:00
    cap = fps_cap(draft, opts)
    capped = bool(cap and vinfo["fps"] > cap + 1)
    vinfo_in = vinfo
    if capped:
        vinfo = {**vinfo, "fps": cap}  # the layout canvases run at the capped rate too, or the overlay would duplicate frames back up to 60 fps
    vf = vfilter(vinfo, layout, fx, ass, clip.get("zoom"), *((540, 960) if draft else (W, H)),
                 zooms=zooms, sharp=low, split=split, broll=broll, logo=logo, fade=dur if opts.get("fade") else None, lay=lay, emojis=emo, first_emoji=first_emoji, pip=pip)
    if capped:  # drop frames at the very start of the graph: every per-frame cost (crop, scale, blur, captions, encode) halves for a 60 fps source
        vf = vf.replace("[0:v]", f"[0:v]fps={cap},", 1)
        vinfo = vinfo_in
    sfx = []
    if clip.get("sfx") and info["audio"] and not draft:  # opt-in, sparing: see extras.sfx_events
        base = first_emoji + len(emo) + (1 if mus else 0)
        for t, kind in extras.sfx_events(clip, hook):
            w = extras.sfx_wav(kind, out_dir)
            if w and t < dur - 0.3:
                extra += ["-i", w]
                sfx.append((base + len(sfx), t, extras.sfx_db(kind)))
    af = afilter(info["audio"], clip.get("audio") == "clean", first_emoji + len(emo) if mus else None, (mus or {}).get("db", -22), dur, sfx, float(clip.get("av_lag") or 0))

    def go(codec):
        cmd = [ffmpeg(), "-hide_banner", "-y", "-ss", f"{ss:.3f}", "-i", inp, *extra, "-t", f"{dur:.3f}",
               "-filter_complex", vf + (";" + af if af else ""), "-map", "[v]", *(["-map", "[a]"] if af else []),
               "-c:v", codec, *ENC_ARGS[codec](qual), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out.name]
        return run(cmd, cwd=out_dir, timeout=7200)
    r = go(enc)
    if r.returncode and enc != "libx264":  # a hardware encoder failed on this job (resolution/profile limits): fall back, once
        note_skipped(f"hardware encoder {enc}", "failed during render; used libx264")
        r = go("libx264")
    if r.returncode:
        out.unlink(missing_ok=True)
        (out_dir / f"clip_{clip['id']:02d}.ffmpeg.log").write_text(r.stderr, errors="ignore")  # the whole story; the message keeps the error lines, not the progress spam
        why = "\n".join(l for l in r.stderr.splitlines() if re.search(r"error|invalid|failed|no such|unable|cannot|killed|signal", l, re.I))[-600:] or r.stderr[-600:]
        raise RuntimeError(f"ffmpeg failed for clip {clip['id']} (exit {r.returncode}): {why}")
    if opts.get("intro") or opts.get("outro"):
        _wrap(out, opts.get("intro"), opts.get("outro"), out_dir, qual)
    return out


def _wrap(out, intro, outro, out_dir, qual):
    """Optional intro/outro: each is scaled/padded to 1080x1920@30 and given silent audio if it has none, then concatenated (re-encode)."""
    parts = [p for p in (intro, str(out), outro) if p and Path(p).is_file()]
    if len(parts) < 2:
        return
    ins, fl = [], []
    for i, p in enumerate(parts):
        ins += ["-i", p]
        fl.append(f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,format=yuv420p[v{i}]")
        fl.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}]" if probe(p)["audio"] else f"anullsrc=r=48000:cl=stereo,atrim=duration={max(probe(p)['duration'], 0.1):.2f}[a{i}]")
    n = len(parts)
    tmp = Path(out_dir) / ("wrap_" + Path(out).name)
    r = run([ffmpeg(), "-hide_banner", "-y", *ins, "-filter_complex", ";".join(fl) + ";" + "".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]",
             "-map", "[v]", "-map", "[a]", "-c:v", encoder(), *ENC_ARGS[encoder()](qual), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", tmp], timeout=3600)
    if r.returncode:
        note_skipped("intro/outro", r.stderr[-200:])
        tmp.unlink(missing_ok=True)
        return
    os.replace(tmp, out)


def qc(path, clip, draft=False, intro_outro=False, detail=None, platform=None):
    """Render-level checks -> (issues, info, warnings). Issues fail the clip; warnings are advisory (e.g. a frozen picture can be legitimate).
    Boundary/duplicate checks run earlier in boundaries.validate and the plan stage."""
    issues, warns, info = [], [], probe(path)
    w, h = (540, 960) if draft else (W, H)
    if (info["width"], info["height"]) != (w, h):
        issues.append(f"bad_size:{info['width']}x{info['height']}")
    if not info["audio"]:
        issues.append("no_audio")
    want = clip["final_end"] - clip["final_start"]
    co = clip.get("cold_open")
    if co:  # the cold-open teaser is ADDED in front of the clip (real run: 24.0 s file flagged against a 20.2 s span)
        want += co["b"] - co["a"]
    if not intro_outro and not clip.get("tighten") and not clip.get("skips") and abs(info["duration"] - want) > 0.6:  # tightened clips are shorter than their plan span by design
        issues.append(f"duration_off:{info['duration']:.1f}!={want:.1f}")
    r = run([ffmpeg(), "-hide_banner", "-v", "error", "-i", path, "-f", "null", "-"])
    if r.returncode or r.stderr.strip():
        issues.append("decode_error")
    bd = run([ffmpeg(), "-hide_banner", "-i", path, "-vf", "blackdetect=d=0.5:pix_th=0.05,freezedetect=n=-60dB:d=4", "-an", "-f", "null", "-"]).stderr
    if re.search(r"black_start", bd):
        issues.append("black_frames")
    if re.search(r"freeze_start", bd):
        warns.append("frozen_picture")
    sd = run([ffmpeg(), "-hide_banner", "-i", path, "-af", "silencedetect=n=-45dB:d=1.2", "-vn", "-f", "null", "-"]).stderr
    starts, ends = re.findall(r"silence_start: ([\d.]+)", sd), re.findall(r"silence_end: ([\d.]+)", sd)
    if starts and (len(ends) < len(starts) or float(ends[-1]) >= info["duration"] - 0.1):
        issues.append("silent_tail")
    if not draft and not intro_outro and info["audio"] and info["duration"] > 2:  # advisory: speech-level energy right at the first/last frame = a probable cut word
        from . import edges as _E
        x = _E.pcm(path, 0.0, info["duration"])
        if x is not None and len(x) > 16000:
            for side, t in (("start", 0.0), ("end", info["duration"])):
                if _E.speech_at_edge(x, 16000, t, side):
                    warns.append(f"edge_speech_{side}")
    mx = platforms.get(platform)["max_s"] if platform else None
    if mx and want > mx:
        warns.append(f"over_platform_limit:{want:.0f}s>{mx}s")
    if detail:  # picture detail of the SOURCE over this clip's window (signals.json): an ad-break slate, solid colour or blurred gradient is not a clip
        from . import signals as _S
        if _S.flat_share(detail, clip["final_start"], clip["final_end"]) >= _S.FLAT_SHARE:
            issues.append("flat_picture")
    if clip.get("captions_overflow"):
        issues.append("caption_overflow")
    if clip.get("captions_n") == 0 and clip.get("expect_captions"):
        issues.append("captions_missing")
    return issues, info, warns
