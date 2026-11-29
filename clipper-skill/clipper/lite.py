"""Lite scan: choose the moments from what YouTube already knows (auto-captions, timestamped comments, the "most replayed" heatmap, [Laughter] tags) WITHOUT
downloading the video, then download only those sections and stitch them into one short "digest" file. Everything after that (Whisper for exact word times, audio and
motion signals, judging, rendering) runs on the digest: minutes instead of the whole VOD, and a few hundred MB instead of gigabytes.
Honest limits: YouTube's auto-captions are rougher than Whisper (names, Hindi/Hinglish) and have no word end times, so they only PICK windows; the real cut points
come from Whisper and the waveform on the downloaded sections. Comments and heatmap exist only on some videos; a live-chat replay exists only for streams."""
import json, math, os, re
import numpy as np
from pathlib import Path
from . import ingest, score, signals as S
from .util import ffmpeg, jload, jsave, note_skipped, probe, run

TS = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])")
TAG = re.compile(r"^\[(.+)\]$")
LAUGH_TAGS = re.compile(r"laugh|applause|cheer|hans|हँस|तालि|haha", re.I)
PAD, MIN_W, MAX_W = 6.0, 25.0, 150.0


def parse_json3(data):
    """YouTube json3 captions -> (words [{"w","s","e","p"}], tags [(t, "Laughter")]). ASR captions carry word starts only: end = next start (max 0.6 s)."""
    words, tags = [], []
    for ev in data.get("events") or []:
        for seg in ev.get("segs") or []:
            t = (seg.get("utf8") or "").strip()
            if not t:
                continue
            s = ((ev.get("tStartMs") or 0) + (seg.get("tOffsetMs") or 0)) / 1000.0
            m = TAG.match(t)
            if m:
                tags.append((s, m.group(1)))
            else:
                words.append({"w": t, "s": round(s, 2), "e": round(s + 0.4, 2), "p": 0.5})
    for a, b in zip(words, words[1:]):
        a["e"] = round(min(max(a["e"], a["s"] + 0.1), b["s"], a["s"] + 0.6) if b["s"] > a["s"] else a["s"] + 0.1, 2)
    return words, tags


def comment_moments(comments, duration):
    """Timestamps people wrote in comments ("12:34 this part") -> [(seconds, weight)]: weight = log(likes+1)+1. Replies count; 0:00-style chapter lists are ignored."""
    out = []
    for c in comments or []:
        for m in TS.finditer(c.get("text") or ""):
            h, mi, se = m.group(1), m.group(2), m.group(3)
            t = (int(h) * 3600 + int(mi) * 60 + int(se)) if se else int(h) * 60 + int(mi)
            if 5 < t < duration and int(mi) < 60:
                out.append((float(t), math.log1p(max(0, c.get("like_count") or 0)) + 1.0))
    return out


def moment_series(moments, duration, half=8.0):
    s = [0.0] * (int(duration) + 1)
    for t, w in moments:
        for i in range(max(0, int(t - half)), min(len(s), int(t + half) + 1)):
            s[i] = max(s[i], w * (1 - abs(i - t) / (half + 1)))
    return s


def tag_series(tags, duration):
    """[Laughter] / [Applause] / [Cheering] marks in the captions -> 1.0 for 4 s around them."""
    s = [0.0] * (int(duration) + 1)
    for t, name in tags:
        if LAUGH_TAGS.search(name):
            for i in range(max(0, int(t - 2)), min(len(s), int(t + 3))):
                s[i] = 1.0
    return s


def pick_windows(words, tags, comments, heat, duration, n, profile="gaming", chat=None):
    """-> [(start, end, why)] original-video windows, sorted by start: the strongest moments by captions + comments + heatmap, padded and merged."""
    series = {"speech": S.text_series(words, duration) if words else [], "events": tag_series(tags, duration), "comments": moment_series(comment_moments(comments, duration), duration),
              "heat": S.heat_series(heat, duration) if heat else [], "chat": chat_moment_series(chat, duration) if chat else []}
    series = {k: v for k, v in series.items() if any(v)}
    if not series:
        return []
    cands = score.candidates(words, duration, series, profile, n=n * 3)
    out = []
    for c in cands[:n * 2]:
        a, b = max(0.0, c["final_start"] - PAD), min(duration, c["final_end"] + PAD)
        if b - a < MIN_W:
            mid = (a + b) / 2
            a, b = max(0.0, mid - MIN_W / 2), min(duration, mid + MIN_W / 2)
        if b - a > MAX_W:
            b = a + MAX_W
        out.append([a, b, ",".join(k for k in ("chat", "comments", "events", "heat") if k in series and c.get("signals", {}).get(k, 0) > 0.6) or "captions"])
    out.sort()
    merged = []
    for w in out:
        if merged and w[0] <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], w[1])
            merged[-1][2] = merged[-1][2]
        else:
            merged.append(w)
    return [(round(a, 1), round(b, 1), why) for a, b, why in merged[:n * 2]]


def remap_words(words, sections):
    """YouTube caption words (original-video time) -> the digest's time, only inside the kept sections. Stream-copied sections start at the requested time (the MP4 edit
    list hides the pre-roll before it; measured within 30 ms), so the shift is exact: d_start + (t - o_start)."""
    out = []
    for sec in sections:
        for w in words:
            if sec["o_start"] <= w["s"] < sec["o_end"]:
                d = sec["d_start"] - sec["o_start"]
                out.append({**w, "s": round(w["s"] + d, 2), "e": round(min(w["e"] + d, sec["d_end"]), 2), "p": 0.7, "src": "yt"})
    return out


def remap_chat(chat, sections):
    """Live-chat rows (original-video time) -> the digest's clock, only inside the kept sections (same exact shift as remap_words)."""
    out = []
    for sec in sections:
        d = sec["d_start"] - sec["o_start"]
        out += [{**c, "t": round(c["t"] + d, 2)} for c in chat if sec["o_start"] <= c["t"] < sec["o_end"]]
    return out


def to_orig(sections, t):
    """Digest time -> original-video time (None if t falls outside every section)."""
    for s in sections:
        if s["d_start"] - 0.01 <= t <= s["d_end"] + 0.01:
            return round(s["o_start"] + (t - s["d_start"]), 2)
    return None


def clamp_to_sections(cands, sections):
    """A candidate must live inside ONE section: the join between two sections is a jump in the original video, not a sentence break. Moves the window into the
    section that holds its peak and trims it there; drops it if too little is left."""
    out = []
    for c in cands:
        mid = c.get("peak", (c["final_start"] + c["final_end"]) / 2)
        sec = next((s for s in sections if s["d_start"] <= mid <= s["d_end"]), None)
        if sec is None:
            continue
        a, b = max(c["final_start"], sec["d_start"]), min(c["final_end"], sec["d_end"])
        if b - a < 8:
            continue
        c = {**c, "final_start": round(a, 3), "final_end": round(b, 3), "section": sec["i"]}
        out.append(c)
    return out


def _yt(cookies, *args, timeout=900, env=None):
    exe = ingest.ytdlp()
    if exe is None:
        raise SystemExit("yt-dlp is not installed: pip install yt-dlp")
    args = list(args)
    if args and re.match(r"https?://", str(args[-1])) and "--" not in args:
        args.insert(len(args) - 1, "--")  # a URL that starts with '-' must never be read as an option
    from . import proxypool
    return proxypool.run_with_fallback([*exe, *ingest.YT, *ingest._cookies(cookies), *args], run, timeout=timeout, **({"env": env} if env else {}))


HYPE = re.compile(r"(\blol+\b|\blmao+\b|\bkekw+\b|\bpog+(?:gers|champ)?\b|\bomg+\b|\bwtf\b|\bno way\b|\bclip (?:it|that)\b|\bw\b|\bhaha+|\bgg\b|\binsane\b|\bcrazy\b|\bdead\b|\bbruh+\b|😂|🤣|💀|😭|🔥|😱|🤯|क्या बात|हाहा|अरे वाह|गजब|मस्त)", re.I)
CLIP_IT = re.compile(r"\bclip (?:it|that|this)\b", re.I)
CHAT_LAG = 6.0   # chat reacts a few seconds AFTER the moment: look this far ahead so the window starts before the reaction


def fetch_live_chat(url, cookies, work):
    """YouTube live-stream chat replay (yt-dlp subtitle 'live_chat', metadata only, no media) -> list of {"t","u","m"} or [] (never raises: chat is optional).
    A replay can be missing, trimmed or disabled on a VOD; the caller reports what it got."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    try:
        import time
        have = next((p for p in sorted(work.glob("chat*.live_chat.json")) if p.stat().st_size > 0), None)
        if have:  # a replay already on disk (earlier scan of this video) is reused: the endpoint rate-limits repeat fetches and a 6 h replay takes minutes
            return ingest.load_chat(have)
        for attempt in range(3):  # YouTube rate-limits the replay (HTTP 429) right after the metadata calls: wait and try again
            r = _yt(cookies, "--skip-download", "--write-subs", "--sub-langs", "live_chat", "-o", str(work / "chat"), url, timeout=3600)
            f = next(iter(sorted(work.glob("chat*.live_chat.json"))), None)
            if f or "429" not in (r.stderr or ""):
                break
            time.sleep(60)
        if not f:
            note_skipped("live chat", "no replay returned (" + ((r.stderr or "").strip().splitlines() or ["none"])[-1][:100] + "): windows are picked without chat")
        return ingest.load_chat(f) if f else []
    except SystemExit:
        raise
    except Exception as e:
        note_skipped("live chat", f"{type(e).__name__}: {str(e)[:120]}")
        return []


BIN, BASE_BINS, WARMUP_S, SPIKE_RATIO, SPIKE_Z, MIN_PEOPLE = 10, 30, 120, 2.5, 3.0, 5


def chat_spike_series(chat, duration):
    """Per-second 0..1 spikiness from DISTINCT chatters per 10 s bin against the previous 300 s (hubpost-clipper's formula, our code): a bin counts when its people are
    >= SPIKE_RATIO x the baseline, or >= SPIKE_Z robust z-scores above it when the chat is busy; at least MIN_PEOPLE people (3 when the baseline is under 3); the first 120 s
    are ignored; score = people * (1 + 2 x share of reaction words); a poll (>= 10 messages with one text over 40 %) counts x0.4. Bots (`!cmd`) are dropped."""
    nb = int(duration // BIN) + 1
    people, react, texts = [set() for _ in range(nb)], [0] * nb, [[] for _ in range(nb)]
    for c in chat:
        m = str(c.get("m") or "").strip()
        if not m or m.startswith("!"):
            continue
        b = int(c["t"] // BIN)
        if 0 <= b < nb:
            people[b].add(c.get("u") or id(c))
            react[b] += bool(HYPE.search(m))
            texts[b].append(m.lower())
    n_people = [len(p) for p in people]
    out = [0.0] * nb
    for b in range(nb):
        if b * BIN < WARMUP_S:
            continue
        base = n_people[max(0, b - BASE_BINS):b]
        med = float(np.median(base)) if base else 0.0
        mad = float(np.median([abs(x - med) for x in base])) if base else 0.0
        need = MIN_PEOPLE if med >= 3 else 3
        p = n_people[b]
        z = (p - med) / (1.4826 * mad + 1e-9) if mad > 0 else 0.0
        if p < need or not (p >= SPIKE_RATIO * max(med, 1.0) or (med >= 1.4 and z >= SPIKE_Z)):
            continue
        t = texts[b]
        share = react[b] / max(1, len(t))
        poll = len(t) >= 10 and max(t.count(x) for x in set(t)) / len(t) > 0.4 and not any(HYPE.search(x) for x in set(t) if t.count(x) / len(t) > 0.4)
        out[b] = p * (1 + 2 * share) * (0.4 if poll else 1.0)
    top = sorted(out)[int(len(out) * 0.99)] if any(out) else 0.0
    norm = [min(1.0, x / top) if top > 0 else 0.0 for x in out]
    s = [0.0] * (int(duration) + 1)
    for b, v in enumerate(norm):
        if v > 0:
            for i in range(max(0, b * BIN - 5), min(len(s), (b + 1) * BIN + 5)):
                s[i] = max(s[i], v)
    return s


def chat_moment_series(chat, duration, lag=CHAT_LAG):
    """Live-chat replay -> a 0..1 series per second. Base = unique chatters per second with spam, bots and one-user repeats removed (signals.chat_series); plus hype
    tokens (lol, KEKW, 💀, 'clip it'); the series is shifted EARLIER by `lag` s because viewers react after the moment. A replay with under 30 messages gives [] (no signal)."""
    if len(chat or []) < 30:
        return []
    base = chat_spike_series(chat, duration)
    n = len(base)
    hype = [0.0] * n
    for c in chat:
        m = str(c.get("m") or "")
        if m.startswith("!"):
            continue
        i = int(c["t"])
        if 0 <= i < n and HYPE.search(m):
            hype[i] += 2.0 if CLIP_IT.search(m) else 1.0

    def norm(v):
        top = sorted(v)[int(len(v) * 0.99)] if any(v) else 0.0
        return [min(1.0, x / top) if top > 0 else 0.0 for x in v]
    b, h = norm(base), norm(hype)
    comb = [0.7 * x + 0.3 * y for x, y in zip(b, h)]
    k = int(round(lag))
    return comb[k:] + [0.0] * k if k else comb


def fetch_scan_data(url, cookies, work, max_comments=300):  # -> (info, words, tags, comments, lang)
    """Metadata + comments + auto-captions of the ORIGINAL language, no media. -> (info, words, tags, comments)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    r = _yt(cookies, "--skip-download", "--write-comments", "--extractor-args", f"youtube:max_comments={max_comments},all,all,0;comment_sort=top", "-J", url)
    try:
        info = json.loads(r.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"could not read the video's metadata: {ingest.hint_for(r.stderr) if hasattr(ingest, 'hint_for') else (r.stderr or '')[-300:]}")
    caps = info.get("automatic_captions") or {}
    lang = next((k for k in caps if k.endswith("-orig")), None) or info.get("language") or ("en" if "en" in caps else next(iter(caps), None))
    words, tags = [], []
    if lang and (lang in caps or lang.replace("-orig", "") in caps):
        _yt(cookies, "--skip-download", "--write-auto-subs", "--sub-langs", lang, "--sub-format", "json3", "-o", str(work / "cap"), url)
        f = next(iter(sorted(work.glob("cap*.json3"))), None)
        if f:
            words, tags = parse_json3(json.loads(f.read_text(encoding="utf-8")))
    else:
        note_skipped("auto-captions", "this video has none: moments are picked from comments/heatmap only")
    return info, words, tags, info.get("comments") or [], (lang or "").replace("-orig", "")


def download_sections(url, windows, cookies, dest):
    """One yt-dlp run, one section download per window (no full video). -> [(window, file)] in window order; a window that failed is skipped and reported."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    args = []
    for a, b, _ in windows:
        args += ["--download-sections", f"*{a:.1f}-{b:.1f}"]
    env = {**os.environ, **({"http_proxy": os.environ["HTTPS_PROXY"]} if os.environ.get("HTTPS_PROXY") else {})}  # yt-dlp hands the URL to ffmpeg, which reads http_proxy, not HTTPS_PROXY
    r = _yt(cookies, "-f", ingest.H264_FIRST, "--merge-output-format", "mp4", "--force-keyframes-at-cuts", "--ffmpeg-location", ffmpeg(), "-N", "4",
            "-o", str(dest / "sec_%(section_start)s_%(section_end)s.%(ext)s"), *args, url, timeout=7200, env=env)
    out = []
    for w in windows:
        f = next(iter(sorted(dest.glob(f"sec_{w[0]:.1f}_{w[1]:.1f}.mp4"))), None) or next(iter(sorted(dest.glob(f"sec_{int(w[0])}*_{int(w[1])}*.mp4"))), None)
        if f:
            out.append((w, f))
        else:
            note_skipped("section download", f"{w[0]:.0f}-{w[1]:.0f}s failed: {(r.stderr or '').strip().splitlines()[-1][:120] if (r.stderr or '').strip() else 'no file'}")
    return out


def cut_local(src, windows, dest):
    """Cut the windows out of a file we already have (stream copy: seconds, no re-encode; each start lands on the previous keyframe, which the 6 s padding absorbs)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for a, b, why in windows:
        f = dest / f"sec_{a:.1f}_{b:.1f}.mp4"
        r = run([ffmpeg(), "-y", "-v", "error", "-ss", f"{a:.2f}", "-i", str(src), "-t", f"{b - a:.2f}", "-c", "copy", "-avoid_negative_ts", "make_zero", str(f)], timeout=600)
        if r.returncode == 0 and f.exists():
            out.append(((a, b, why), f))
        else:
            note_skipped("section cut", f"{a:.0f}-{b:.0f}s: {(r.stderr or '').strip()[-100:]}")
    return out


def stitch(parts, out):
    """Concatenate section files into one digest and return the section map [{i, o_start, o_end, d_start, d_end}]. Stream copy first (all sections share codec
    parameters); re-encode only if that fails."""
    out = Path(out)
    lst = out.parent / "digest.txt"
    secs, t = [], 0.0
    for i, (w, f) in enumerate(parts):
        d = probe(str(f))["duration"]
        secs.append({"i": i, "o_start": w[0], "o_end": w[0] + d, "d_start": round(t, 3), "d_end": round(t + d, 3), "why": w[2]})
        t += d
    lst.write_text("".join(f"file '{Path(f).resolve()}'\n" for _, f in parts))
    r = run([ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], timeout=3600)
    if r.returncode or not out.exists():
        r = run([ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-c:a", "aac", str(out)], timeout=7200)
        if r.returncode:
            raise SystemExit(f"could not stitch the sections: {(r.stderr or '')[-300:]}")
    return secs


WIN_NAME = re.compile(r"win_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)\.mp4$")


def window_files(folder):
    """Window files downloaded on the user's own machine (`win_<start>_<end>.mp4`, seconds of the ORIGINAL video) -> [((start, end, "user"), path)] sorted by start."""
    out = []
    for f in sorted(Path(folder).glob("win_*.mp4")):
        m = WIN_NAME.search(f.name)
        if m:
            out.append(((float(m.group(1)), float(m.group(2)), "user"), f))
    return sorted(out, key=lambda x: x[0][0])


FETCH_SCRIPT = """#!/usr/bin/env python3
# Run this on YOUR computer (home IP): it downloads ONLY the windows clipper picked, one mp4 per window, then you send the folder back.
# Needs: pip install -U yt-dlp   and ffmpeg on PATH. Use your browser's login for age-restricted videos: BROWSER=chrome (or firefox, edge, safari).
import os, subprocess, sys
URL = {url!r}
WINDOWS = {windows!r}
BROWSER = os.environ.get("BROWSER", "")
os.makedirs("windows", exist_ok=True)
for a, b in WINDOWS:
    out = f"windows/win_{{a:.0f}}_{{b:.0f}}.mp4"
    if os.path.exists(out):
        continue
    cmd = ["yt-dlp", "-f", "bv*[vcodec^=avc1][height<=1080]+ba/b", "--merge-output-format", "mp4", "--download-sections", f"*{{a:.0f}}-{{b:.0f}}", "--force-keyframes-at-cuts", "-N", "4", "-o", out]
    if BROWSER:
        cmd += ["--cookies-from-browser", BROWSER]
    r = subprocess.run(cmd + ["--", URL])
    print("OK" if r.returncode == 0 else f"FAILED {{a:.0f}}-{{b:.0f}} (retry later: a stream that just ended can 403 on sections)")
print("done: send the 'windows' folder back")
"""


def write_fetch_plan(url, windows, out_dir):
    """windows [(a, b, why)] -> out_dir/windows.json + fetch_windows.py for the user's machine. -> script path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsave(out / "windows.json", {"url": url, "windows": [{"start": a, "end": b, "why": w} for a, b, w in windows]})
    p = out / "fetch_windows.py"
    p.write_text(FETCH_SCRIPT.format(url=url, windows=[(a, b) for a, b, _ in windows]))
    return p


def build_digest(url, dest, cookies, clips, profile="gaming", windows_dir=None):
    """The whole lite ingest. -> {"path", "sections", "meta", "info"}; raises SystemExit with a reason when no signal exists to pick moments from."""
    Path(dest).mkdir(parents=True, exist_ok=True)
    info, words, tags, comments, lang = fetch_scan_data(url, cookies, Path(dest) / "scan")
    d = float(info.get("duration") or 0)
    if d <= 0:
        raise SystemExit("lite scan needs a recorded video with a known duration (live streams: clipper watch)")
    n = score.clip_count(d, clips)
    chat = fetch_live_chat(url, cookies, Path(dest) / "scan") if info.get("was_live") or info.get("live_status") in ("was_live", "is_live") else []
    wins = pick_windows(words, tags, comments, info.get("heatmap"), d, min(36, max(4, n * 3)), profile, chat=chat)
    if not wins and not windows_dir:
        raise SystemExit("lite scan found no captions, timestamped comments or heatmap for this video: use the full download (drop --lite)")
    if windows_dir:  # the user downloaded the windows on their own machine: use those files on their original timeline (captions, chat and comments still align)
        parts = window_files(windows_dir)
        if not parts:
            raise SystemExit(f"no win_<start>_<end>.mp4 files in {windows_dir}")
        wins = [w for w, _ in parts]
    elif os.environ.get("CLIPPER_LITE_DL", "full") == "sections":  # least bandwidth (needs a fast ffmpeg route to YouTube; slow through some proxies)
        parts = download_sections(url, wins, cookies, Path(dest) / "sections")
    else:  # one fast native download of the video, then cut the windows locally; nothing else is analysed
        src = ingest.download(url, dest, cookies, subs=False)  # chat was fetched (or skipped) in the scan step
        parts = cut_local(src, wins, Path(dest) / "sections")
    if not parts:
        raise SystemExit("no section could be downloaded")
    secs = stitch(parts, Path(dest) / "digest.mp4")
    capf = None
    if words:  # YouTube's own captions for the kept sections: on Hindi/Hinglish they were far better than Whisper small in the first real run (see job._transcribe_inner)
        capf = str(Path(dest) / "scan" / "yt_words_digest.json")
        jsave(capf, remap_words(words, secs))
    chatf = None
    if chat:  # the stream chat for the kept sections, on the digest's clock: the heavy signal pass uses it like a Twitch chat
        chatf = str(Path(dest) / "scan" / "chat_digest.jsonl")
        Path(chatf).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in remap_chat(chat, secs)))
    meta = {k: info.get(k) for k in ("title", "uploader", "channel", "duration", "view_count", "upload_date")}
    meta.update(kind="url", state="recorded", lite={"windows": len(wins), "captions_words": len(words), "comment_moments": len(comment_moments(comments, d)), "tags": len(tags), "heatmap": bool(info.get("heatmap")), "chat_messages": len(chat)})
    jsave(Path(dest) / "scan" / "windows.json", {"windows": wins, "sections": secs})
    return {"path": str(Path(dest) / "digest.mp4"), "sections": secs, "meta": meta, "captions_words": capf, "captions_lang": lang, "chat": chatf}
