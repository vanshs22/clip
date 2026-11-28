"""Niche music scout: WHICH sounds are working for competitors right now. Metadata only (yt-dlp --skip-download): no audio is ever downloaded here.
Reads the `track`/`artist` fields yt-dlp exposes (TikTok and some YouTube videos) and music credits written in descriptions (`Music: Artist - Title`, `♪ Title`),
keeps videos from the last N days, and ranks sounds by how many videos use them and their views. Honest limit: many Shorts/Reels use platform sounds that no
extractor exposes, and "original sound" is the creator's own voice, not music: both are counted and dropped, so a short list is a finding, not a bug."""
import json, re, time
from datetime import datetime, timezone
from . import ingest
from .util import jsave, run

ORIGINAL = re.compile(r"original (sound|audio)|sonido original|som original|suono originale|son original|originalton|オリジナル|原声|original ses", re.I)
CREDIT = re.compile(r"(?im)^[\W_]*(?:music|song|track|sound|audio|musica|música|musique)\b[^\n:\-–]{0,12}[:\-–]\s*(.+?)\s*$|^[\W_]*(?:♪|🎵|🎶)\s*(.+?)\s*$")
NORM = re.compile(r"[^\w]+", re.U)


def sound_of(info):
    """-> (artist, title) or None. A structured track beats a description credit; original sounds and empty values are not music."""
    t = (info.get("track") or "").strip()
    a = (info.get("artist") or "").strip()
    if t and not ORIGINAL.search(t) and not (a and ORIGINAL.search(a)):
        return (a if a and a.lower() != (info.get("uploader") or "").lower() else ""), t
    for m in CREDIT.finditer(info.get("description") or ""):
        c = (m.group(1) or m.group(2) or "").strip(" \"'")
        if 3 <= len(c) <= 120 and not ORIGINAL.search(c) and not re.search(r"https?://|@\w+$", c):
            if " - " in c or " – " in c:
                a2, t2 = re.split(r"\s+[-–]\s+", c, maxsplit=1)
                return a2.strip(), t2.strip()
            return "", c
    return None


def age_days(info, now=None):
    """Days since upload, or None when the extractor gave no date."""
    now = now or time.time()
    if info.get("timestamp"):
        return (now - float(info["timestamp"])) / 86400
    d = str(info.get("upload_date") or "")
    if re.fullmatch(r"\d{8}", d):
        return (now - datetime.strptime(d, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()) / 86400
    return None


def key(artist, title):
    return NORM.sub(" ", f"{artist} {title}".lower()).strip()


def aggregate(infos, days=30, now=None, niche=""):
    """infos: yt-dlp info dicts. -> the report that `trends scout` saves."""
    seen, sounds, dropped_old, dropped_original, dropped_empty, undated = set(), {}, 0, 0, 0, 0
    for i in infos:
        vid = (i.get("extractor_key") or "") + str(i.get("id") or i.get("webpage_url") or id(i))
        if vid in seen:
            continue
        seen.add(vid)
        age = age_days(i, now)
        if age is None:
            undated += 1
        elif age > days:
            dropped_old += 1
            continue
        s = sound_of(i)
        if s is None:
            if ORIGINAL.search(i.get("track") or ""):
                dropped_original += 1
            else:
                dropped_empty += 1
            continue
        k = key(*s)
        e = sounds.setdefault(k, {"artist": s[0], "title": s[1], "uses": 0, "views": 0, "platforms": set(), "samples": [], "tags": {}})
        e["uses"] += 1
        e["views"] += int(i.get("view_count") or 0)
        e["platforms"].add((i.get("extractor_key") or "?").lower())
        if len(e["samples"]) < 3 and i.get("webpage_url"):
            e["samples"].append(i["webpage_url"])
        for t in (i.get("tags") or [])[:12]:
            e["tags"][t.lower()] = e["tags"].get(t.lower(), 0) + 1
    ranked = sorted(sounds.values(), key=lambda e: (-e["uses"], -e["views"]))
    for e in ranked:
        e["platforms"] = sorted(e["platforms"])
        e["tags"] = [t for t, _ in sorted(e["tags"].items(), key=lambda x: -x[1])[:6]]
    return {"niche": niche, "days": days, "videos_scanned": len(seen), "videos_in_window": len(seen) - dropped_old, "dropped_old": dropped_old,
            "dropped_original_sound": dropped_original, "dropped_no_music_info": dropped_empty, "undated": undated, "sounds": ranked}


def _why(stderr):
    for pat, state, hint in ingest.HINTS:
        if re.search(pat, stderr or "", re.I):
            return f"{state}: {hint}"
    return (stderr or "unknown error").strip().splitlines()[-1][:160] if (stderr or "").strip() else "no output"


def fetch(sources, days=30, per_source=30, cookies=None, runner=None):
    """Full metadata for recent videos of every source (a channel/hashtag/playlist URL, a video URL, or `ytsearchdate` query). -> (infos, gaps {source: why})."""
    exe = ingest.ytdlp()
    if runner is None and exe is None:
        raise SystemExit("yt-dlp is not installed: pip install yt-dlp")
    infos, gaps = [], {}
    for s in sources:
        argv = [*(exe or ["yt-dlp"]), *ingest.YT, "--yes-playlist", "--skip-download", "--ignore-errors", "-j", "--playlist-end", str(per_source), "--dateafter", f"now-{days}days", *ingest._cookies(cookies), s]
        r = runner(argv) if runner else run(argv, timeout=900)
        rows = []
        for line in (r.stdout or "").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        if not rows:
            gaps[s] = _why(getattr(r, "stderr", ""))
        infos += rows
    return infos, gaps


def scout(niche="", urls=(), days=30, per_source=30, cookies=None, runner=None, out=None):
    """The whole scout: niche (YouTube search, newest first) + any URLs on any site yt-dlp reads. Saves and returns the report with per-source gaps."""
    sources = list(urls) + ([f"ytsearchdate{per_source}:{niche}"] if niche else [])
    if not sources:
        raise SystemExit("give --niche and/or --urls")
    infos, gaps = fetch(sources, days, per_source, cookies, runner)
    rep = {**aggregate(infos, days, niche=niche), "sources": sources, "gaps": gaps}
    if out:
        jsave(out, rep)
    return rep
