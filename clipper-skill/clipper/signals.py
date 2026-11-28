"""Local signals, all returning a per-second series (list of floats, index = second).
No GPU or paid API. PANNs / YOLO / TalkNet plug in later as extra series with the same shape."""
import json, math, re
from .util import ffmpeg, run, median, mad, note_skipped

LAUGH = re.compile(r"\b(ha(ha)+|lol|lmao|laugh\w*|oh my god|omg|no way|what the|insane|crazy|unbelievable|holy|"
                   r"ha(?:\s?ha)+|ja(ja)+|jeje+|kk+|rs(rs)+|hehe+|mdr|ptdr|hihi+|wahnsinn|krass|incre[ií]ble|loco|nossa|caramba|putain|dios m[ií]o|meu deus|mamma mia|madonna)\b", re.I)


def audio_rms(path, duration):
    """Per-second RMS level (dB) via ffmpeg astats. Fast: no Python sample loop."""
    r = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-vn", "-ac", "1",
             "-af", "aresample=8000,asetnsamples=n=8000:p=0,astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",  # resample FIRST: n counts samples at the INPUT rate, so otherwise a "second" is 1/6 s
             "-f", "null", "-"])
    vals = []
    for m in re.finditer(r"RMS_level=(-?[\d.]+|-inf)", r.stdout):
        vals.append(-90.0 if m[1] == "-inf" else max(-90.0, float(m[1])))
    return (vals + [-90.0] * int(duration + 1))[: int(duration) + 1]


def scene_density(path, duration, thr=0.3):
    """Scene-cut count per second at 2 fps / 160px (cheap proxy for visual action). Also returns cut times."""
    r = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-an",
             "-vf", f"fps=2,scale=160:-2,select='gt(scene,{thr})',showinfo", "-f", "null", "-"])
    cuts = [float(m[1]) for m in re.finditer(r"pts_time:([\d.]+)", r.stderr)]
    s = [0.0] * (int(duration) + 1)
    for t in cuts:
        if int(t) < len(s):
            s[int(t)] += 1
    return s, cuts


def word_score(w):
    """Excitement of one word: speech rate + exclamation/question + laughter/hype lexicon."""
    return 1.0 / 3 + 1.5 * bool(re.search(r"[!?]", w["w"])) + 2.0 * bool(LAUGH.search(w["w"]))


def text_series(words, duration):
    """Speech/context excitement per second."""
    s = [0.0] * (int(duration) + 1)
    for w in words:
        if int(w["s"]) < len(s):
            s[int(w["s"])] += word_score(w)
    toks, skip = [re.sub(r"[^\w']", "", w["w"]).lower() for w in words], -1
    for i in range(len(words)):  # multi-word hype/laughter ("oh my god", "no way", "ha ha") never matches ONE token: scan 2-3 word windows
        if i <= skip or int(words[i]["s"]) >= len(s):
            continue
        for n in (3, 2):
            m = LAUGH.search(" ".join(toks[i:i + n])) if i + n <= len(words) else None
            if m and " " in m[0]:
                s[int(words[i]["s"])] += 2.0
                skip = i + n - 1
                break
    return s


HYPE = re.compile(r"\b(kekw+|lul+w?|omegalul|pog+(ers|champ)?|poggers|let'?s ?go+|lets ?go+|holy|insane|no ?way|wtf|clutch|crazy|bruh|ez|gg|xd+|ja(ja)+|k{3,}|rs(rs)+|mdr|clip(ped)? (it|that|this)|clipa|clipea|clippe)\b|^\W*w+\W*$|[\U0001F480\U0001F602\U0001F923\U0001F525\U0001F631]", re.I)
CLIPREQ = re.compile(r"\bclip( it| that| this)?\b", re.I)  # viewers asking for a clip are the strongest explicit signal
SPAM = re.compile(r"(^\s*!|giveaway|\bgiv\w*away\b|https?://|\buse code\b|\bsub4sub\b|\bfollow (me|us)\b|\bfree (skins?|v-?bucks|nitro|robux)\b)", re.I)


def chat_series(chat, duration, with_info=False, per_user_cap=2, repeat_window=30):
    """chat: [{"t": pts_seconds, "u": user, "m": text}]. Messages per second + unique-user bonus, after removing what is not audience reaction:
    bot commands (!...), links, giveaway/promo text, more than `per_user_cap` messages from one user in a second, and the SAME user repeating
    the SAME text within `repeat_window` s. Identical text from many DIFFERENT users (KEKW, GG) is kept: that is the signal."""
    n = int(duration) + 1
    s, users = [0.0] * n, [set() for _ in range(n)]
    per_user, last_text = {}, {}
    kept = spam = 0
    for c in sorted(chat, key=lambda c: c["t"]):
        i, u, m = int(c["t"]), c.get("u"), str(c.get("m", ""))
        if not 0 <= i < n:
            continue
        if SPAM.search(m) or (u is not None and (per_user.get((i, u), 0) >= per_user_cap or (last_text.get(u) and last_text[u][0] == m and c["t"] - last_text[u][1] < repeat_window))):
            spam += 1
            continue
        if u is not None:
            per_user[(i, u)] = per_user.get((i, u), 0) + 1
            last_text[u] = (m, c["t"])
            if len(per_user) > 50000:  # bounded memory on very long chats
                per_user = {k: v for k, v in per_user.items() if k[0] >= i - 5}
        s[i] += 1 + 0.5 * bool(HYPE.search(m)) + 1.5 * bool(CLIPREQ.search(m))
        users[i].add(u)
        kept += 1
    out = [a + 0.5 * len(u) for a, u in zip(s, users)]
    return (out, {"messages": len(chat), "kept": kept, "spam_dropped": spam}) if with_info else out


def chat_series_covered(chat, duration, coverage, with_info=False, **kw):
    """chat_series for a chat that was only partly read (chat.sampled_fetch): seconds nobody read are interpolated from the nearest read seconds (up to
    180 s away, else the median of the read ones), so unread time is neutral instead of looking silent. coverage None = complete."""
    out = chat_series(chat, duration, with_info=with_info, **kw)
    s, info = (out if with_info else (out, None))
    if coverage:
        n = len(s)
        ok = [False] * n
        for a, b in coverage:
            for i in range(max(0, int(a)), min(n, int(b) + 1)):
                ok[i] = True
        read = sorted(s[i] for i in range(n) if ok[i])
        med = read[len(read) // 2] if read else 0.0
        last, nxt = [None] * n, [None] * n
        p = None
        for i in range(n):
            p = i if ok[i] else p
            last[i] = p
        p = None
        for i in range(n - 1, -1, -1):
            p = i if ok[i] else p
            nxt[i] = p
        for i in range(n):
            if ok[i]:
                continue
            lo, hi = last[i], nxt[i]
            if lo is not None and hi is not None and hi - lo <= 360:
                s[i] = s[lo] + (s[hi] - s[lo]) * (i - lo) / (hi - lo)
            else:
                s[i] = med
        if info is not None:
            info["covered_seconds"] = sum(ok)
    return (s, info) if with_info else s


def heat_series(heatmap, duration):
    """YouTube 'most replayed' heatmap segments [{start_time,end_time,value}] -> per-second series (empty if the source has none)."""
    if not heatmap:
        return []
    out = [0.0] * (int(duration) + 1)
    for h in heatmap:
        for t in range(int(h.get("start_time", 0)), min(len(out), int(h.get("end_time", 0)) + 1)):
            out[t] = max(out[t], float(h.get("value", 0)))
    return out


def box(series, w):
    """Windowed mean (centered), O(n)."""
    n, out, acc = len(series), [], 0.0
    pre = [0.0]
    for x in series:
        pre.append(pre[-1] + x)
    for i in range(n):
        a, b = max(0, i - w // 2), min(n, i + w // 2 + 1)
        out.append((pre[b] - pre[a]) / (b - a))
    return out


class SpikeDetector:
    """Adaptive baseline: median + k*MAD over a rolling window. Not a fixed threshold.
    A spike is a CANDIDATE, never proof of a good clip."""

    def __init__(self, window=60, k=6.0, min_abs=6.0, warmup=10):
        self.hist, self.window, self.k, self.min_abs, self.warmup = __import__('collections').deque(maxlen=window), window, k, min_abs, warmup  # bounded: hours of stream, constant memory

    def feed(self, x):
        h = list(self.hist)
        hit = False
        if len(h) >= self.warmup:
            thr = median(h) + self.k * max(1.4826 * mad(h), 1.0)
            hit = x >= thr and x >= self.min_abs
        self.hist.append(x)
        return hit


def spikes(series, **kw):
    d = SpikeDetector(**kw)
    return [i for i, x in enumerate(series) if d.feed(x)]


# ---- phase 2 signals ---------------------------------------------------------------------------------------------
import subprocess
from .util import percentile_rank

EVENT_LABELS = {"Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh", "Applause", "Cheering", "Crowd", "Screaming", "Shout", "Yell", "Whoop", "Explosion", "Gunshot, gunfire"}
OCR_WORDS = re.compile(r"\b(wasted|busted|mission passed|mission failed|you died|game over|wanted|level up|checkpoint|headshot|knocked|victory|defeat|win(ner)?|kill(s|ed)?|goal|score[sd]?|ace|clutch|gg|round|knockout|k\.?o\.?|final|eliminated|checkmate|epic|new record)\b", re.I)


def motion_series(path, duration):
    """Visual action: mean luma difference between consecutive frames at 2 fps (ffmpeg signalstats; no OpenCV needed)."""
    r = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-an", "-vf",
             "fps=2,scale=160:-2,signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=-", "-f", "null", "-"])
    v = [float(x) for x in re.findall(r"YDIF=([\d.]+)", r.stdout)]
    s = [0.0] * (int(duration) + 1)
    for k, x in enumerate(v):
        if k // 2 < len(s):
            s[k // 2] = max(s[k // 2], x)
    return s


# per-second picture detail below this = a flat/blurred slate. Measured on the SOURCE footage: Twitch "Commercial break" 1.7-2.1; real gameplay and talk 8-12.
# NOT validated on animation or very minimal art styles (smooth gradients can score low): CLIPPER_FLAT_T=0 turns the filter off, or lower it. Never apply it to
# a finished 9:16 render: a blurred-background layout alone scores ~1.8.
FLAT_T = float(__import__("os").environ.get("CLIPPER_FLAT_T", "2.5"))
FLAT_SHARE = 0.7  # a clip/candidate is "flat" when at least this share of its seconds is flat (one fade or one calm shot does not make it flat)


def flat_share(detail, a, b):
    """Share of seconds in [a, b) whose picture detail is below FLAT_T (0.0 when there is no data)."""
    seg = [x for x in detail[max(0, int(a)):int(b) + 1]] if detail else []
    return sum(1 for x in seg if x < FLAT_T) / len(seg) if seg else 0.0


def detail_series(path, duration):
    """Per-second picture detail: mean |frame - blurred frame| at 160 px. Slates (ad breaks, 'starting soon', solid colours, blurred gradients) are ~2; real footage
    is several times that. One cheap pass; visual_pass computes the same series inside its single decode."""
    r = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-an", "-vf", "fps=1,scale=160:-2,format=gray,split[a][b];[a]gblur=sigma=1.5[c];[b][c]blend=all_mode=difference,signalstats,"
             "metadata=print:key=lavfi.signalstats.YAVG:file=-", "-f", "null", "-"])
    v = [float(x) for x in re.findall(r"YAVG=([\d.]+)", r.stdout)]
    return (v + [0.0] * (int(duration) + 1))[: int(duration) + 1] if v else []


def visual_pass(path, duration, thr=0.3):
    """scene_density + motion_series + detail_series in ONE decode of the video (they use the same low-res frames). -> (cut_density, cuts, motion, detail)."""
    r = run([ffmpeg(), "-hide_banner", "-nostats", "-i", path, "-an", "-filter_complex",
             f"[0:v]fps=2,scale=160:-2,split=2[a][b];[a]select='gt(scene,{thr})',showinfo[o1];[b]signalstats,metadata=print:key=lavfi.signalstats.YDIF:file=-[o2];"
             "[0:v]fps=1,scale=160:-2,format=gray,split[d][e];[d]gblur=sigma=1.5[f];[e][f]blend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-[o3]",
             "-map", "[o1]", "-f", "null", "-", "-map", "[o2]", "-f", "null", "-", "-map", "[o3]", "-f", "null", "-"])
    cuts = [float(m[1]) for m in re.finditer(r"pts_time:([\d.]+)", r.stderr)]
    dens, motion = [0.0] * (int(duration) + 1), [0.0] * (int(duration) + 1)
    for t in cuts:
        if int(t) < len(dens):
            dens[int(t)] += 1
    for k, x in enumerate(float(v) for v in re.findall(r"YDIF=([\d.]+)", r.stdout)):
        if k // 2 < len(motion):
            motion[k // 2] = max(motion[k // 2], x)
    det = [float(v) for v in re.findall(r"YAVG=([\d.]+)", r.stdout)]
    return dens, cuts, motion, (det + [0.0] * (int(duration) + 1))[: int(duration) + 1] if det else []


def fuse_visual(motion, cuts):
    """Rank-normalise motion and cut density so neither scale dominates."""
    if not any(motion) and not any(cuts):
        return []
    return [a + b for a, b in zip(percentile_rank(motion), percentile_rank(cuts))]


SOUND_GROUPS = {  # AudioSet class names pooled into what a game/stream moment sounds like; judged against the video's own level, like every other signal
    "laughter": {"Laughter", "Giggle", "Snicker", "Chuckle, chortle", "Belly laugh"},
    "crowd": {"Applause", "Cheering", "Crowd", "Whoop", "Hubbub, speech noise, speech babble"},
    "shout": {"Screaming", "Shout", "Yell", "Whimper"},
    "impact": {"Explosion", "Boom", "Smash, crash", "Breaking", "Glass", "Shatter", "Thump, thud"},
    "gunfire": {"Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Cap gun"},
    "vehicle": {"Skidding", "Tire squeal", "Car passing by", "Siren", "Police car (siren)", "Ambulance (siren)", "Engine", "Accelerating, revving, vroom"},
}


def event_scores(rows, labels, wanted=EVENT_LABELS):
    """rows: per-window class probabilities; labels: class names. -> max probability over the 'exciting' classes."""
    idx = [i for i, l in enumerate(labels) if l in wanted]
    return [max((row[i] for i in idx), default=0.0) for row in rows]


def audio_events(path, duration, win=5, batch=48, groups=None):
    """Sound events (laughter, cheering, applause, screams...) with PANNs. Returns [] if panns-inference/numpy are missing.
    Verified on real audio (it tagged audience chuckling after a joke)."""
    try:
        import numpy as np
        from . import models
        ck, lb = models.try_ensure("panns_cnn14", "sound events (PANNs)"), models.try_ensure("panns_labels", "sound events (PANNs)")
        if not (ck and lb):
            return []
        with models.panns_home():  # panns-inference reads $HOME/panns_data at import time
            from panns_inference import AudioTagging, labels
            tagger = AudioTagging(checkpoint_path=str(ck), device="cuda" if __import__("shutil").which("nvidia-smi") else "cpu")
    except ImportError as e:
        note_skipped("sound events (PANNs)", f"not installed: {e}")
        return []
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "32000", "-f", "f32le", "-"], stdout=subprocess.PIPE)
    n, out, gout = win * 32000 * 4, [], {g: [] for g in SOUND_GROUPS} if groups is not None else {}
    while True:
        buf = p.stdout.read(n * batch)
        if len(buf) < n:
            break
        a = np.frombuffer(buf[: len(buf) // n * n], dtype=np.float32).reshape(-1, win * 32000)
        probs, _ = tagger.inference(a)
        out += event_scores(probs.tolist(), labels)
        for g, names in gout.items():
            gout[g] += event_scores(probs.tolist(), labels, names)
    p.wait()

    def spread(vals):
        s = [0.0] * (int(duration) + 1)
        for i, x in enumerate(vals):
            for k in range(win):
                if i * win + k < len(s):
                    s[i * win + k] = x
        return s
    if groups is not None:
        groups.update({g: spread(v) for g, v in gout.items()})  # per-group probability series: "what" happened, for the judge's events timeline
    return spread(out)


def ocr_series(path, duration, every=5, hits=None):
    """On-screen text events (scoreboards, 'VICTORY', kill feeds) via RapidOCR on 1 frame / `every` s.
    Score = keyword hits + a little for text that changed. Returns [] if rapidocr is missing. Verified: reads on-screen text from real frames."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as e:
        note_skipped("on-screen text (OCR)", f"not installed: {e}")
        return []
    import tempfile, glob
    ocr, s, prev = RapidOCR(), [0.0] * (int(duration) + 1), set()
    with tempfile.TemporaryDirectory() as d:
        run([ffmpeg(), "-v", "error", "-i", path, "-an", "-vf", f"fps=1/{every},scale=960:-2", f"{d}/f%06d.jpg"])
        for k, f in enumerate(sorted(glob.glob(f"{d}/f*.jpg"))):
            res, _ = ocr(f)
            txt = " ".join(r[1] for r in (res or []))
            toks = set(txt.lower().split())
            score = len(OCR_WORDS.findall(txt)) + 0.05 * len(toks - prev)
            if hits is not None and OCR_WORDS.search(txt):
                hits[k * every] = sorted({m.group(0).lower() for m in OCR_WORDS.finditer(txt)})  # WHICH words: the judge reads "ON SCREEN: wasted", not a number
            prev = toks
            for i in range(k * every, min(len(s), (k + 1) * every)):
                s[i] = score
    return s


def zscore_local(v, win=600):
    """Each sample against ITS OWN neighbourhood (rolling median +- MAD over `win` s), so one hot minute in a dull VOD stands out as dull-but-hottest, not 'top 1%'.
    Returns z-scores; ~0 is ordinary, >3 is a real spike. Used as evidence strength, not as a replacement for the rank fusion."""
    n = len(v)
    if not n:
        return []
    step = max(1, win // 20)
    pts = list(range(0, n, step))
    med, dev = {}, {}
    for i in pts:
        seg = sorted(v[max(0, i - win // 2):min(n, i + win // 2 + 1)])
        m = seg[len(seg) // 2]
        med[i], dev[i] = m, sorted(abs(x - m) for x in seg)[len(seg) // 2]
    out = []
    for i in range(n):
        k = pts[min(len(pts) - 1, round(i / step))]  # nearest sampled neighbourhood (pts are multiples of step)
        out.append(round((v[i] - med[k]) / (1.4826 * dev[k] + 1e-6 if dev[k] > 1e-9 else 1.0), 2))
    return out


def clips_series(clips, duration, floor_w=10.0):
    """Viewer-made clips of this VOD -> per-second series: each clip is a triangular bump over its own span (at least `floor_w` s wide) with height log(views+1).
    Viewers clip what they just watched: the clip's END is the moment, so the bump is centred on the second half of the clip."""
    s = [0.0] * (int(duration) + 1)
    for c in clips or []:
        w = max(c.get("dur", 30.0), floor_w)
        mid, h = c["t"] + c.get("dur", 30.0) * 0.6, math.log1p(max(0, c.get("views", 0))) + 1.0
        for i in range(max(0, int(mid - w / 2)), min(len(s), int(mid + w / 2) + 1)):
            s[i] = max(s[i], h * (1 - abs(i - mid) / (w / 2 + 1e-9)))
    return s
