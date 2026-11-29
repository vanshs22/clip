"""Competitor intelligence from PUBLIC metadata (yt-dlp search / channel listings): which videos in a niche outperform their own channel, what titles, lengths and tags they share.
Analysis of patterns only: nothing is downloaded, copied or re-uploaded. Outliers are survivors: the report always shows n and never claims causation.
Search listings carry views, duration and channel but not the upload date (flat mode), so ranking uses views vs the channel's own median and views per minute of video."""
import json
import re
import statistics
import subprocess
from datetime import date
from pathlib import Path

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?[kKmM]?\b|\$\d")
FIRST = re.compile(r"\b(first time|for the first|vs\.?|versus|finale|ending|reacts?|reaction|caught|exposed|banned|insane|crazy)\b", re.I)
SHORT_MAX_S = 61


def _ytdlp():
    from . import ingest
    return ingest.ytdlp()


def search(query, n=40, timeout=180):
    """yt-dlp ytsearch listing -> normalised entries [{id,title,views,duration,channel,url}] (metadata only; never raises: returns [] and the reason via the second value)."""
    exe = _ytdlp()
    if not exe:
        return [], "yt-dlp not installed"
    r = subprocess.run([*exe, "-q", "--no-warnings", "--flat-playlist", "-J", f"ytsearch{int(n)}:{query}"], capture_output=True, text=True, timeout=timeout)
    return _norm(r.stdout, r.stderr)


def channel(url, n=40, timeout=180):
    exe = _ytdlp()
    if not exe:
        return [], "yt-dlp not installed"
    r = subprocess.run([*exe, "-q", "--no-warnings", "--flat-playlist", "--playlist-end", str(int(n)), "-J", "--", url], capture_output=True, text=True, timeout=timeout)
    rows, err = _norm(r.stdout, r.stderr)
    if "/shorts" in url:   # a channel's Shorts tab lists no durations in flat mode, but every entry IS a Short
        rows = [{**x, "shorts_tab": True} for x in rows]
    return rows, err


def _norm(stdout, stderr):
    try:
        d = json.loads(stdout)
    except ValueError:
        return [], (stderr or "no output").strip().splitlines()[-1][:160] if (stderr or "").strip() else "no output"
    out = []
    for e in d.get("entries") or []:
        if not e or not e.get("id"):
            continue
        out.append({"id": e["id"], "title": e.get("title") or "", "views": e.get("view_count"), "duration": e.get("duration"), "channel": e.get("channel") or e.get("uploader") or "",
                    "url": e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"})
    return out, None


def title_features(title):
    t = title or ""
    words = t.split()
    caps = sum(1 for w in words[1:] if w[:1].isupper() and len(w) > 2)
    return {"len": len(t), "emoji": bool(EMOJI.search(t)), "number": bool(NUMBER.search(t)), "named": caps >= 1, "angle": bool(FIRST.search(t)), "hashtags": t.count("#")}


def rank(entries):
    """Adds outlier = views / median views of the SAME channel (needs >= 3 videos from it, else vs the whole list) and vpm = views per minute of video. Sorted best outlier first."""
    by = {}
    for e in entries:
        if e.get("views"):
            by.setdefault(e["channel"], []).append(e["views"])
    allmed = statistics.median([e["views"] for e in entries if e.get("views")] or [1])
    out = []
    for e in entries:
        if not e.get("views"):
            continue
        base = statistics.median(by[e["channel"]]) if len(by.get(e["channel"], [])) >= 3 else allmed
        out.append({**e, "outlier": round(e["views"] / max(base, 1), 2), "vpm": round(e["views"] / max((e.get("duration") or 60) / 60.0, 0.1)), "short": bool(e.get("shorts_tab") or (e.get("duration") and e["duration"] <= SHORT_MAX_S)),
                    "feat": title_features(e["title"])})
    return sorted(out, key=lambda x: -x["outlier"])


def fingerprint(ranked, top=10):
    """What the top outliers share vs the rest: length quantiles, emoji / number / named / angle share. Every number carries n."""
    t = ranked[:top]
    if len(t) < 3:
        return {"n": len(t), "note": "too few videos for a pattern"}
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(len(xs) * p))]
    d = [x["duration"] for x in t if x.get("duration")]
    share = lambda k: round(sum(1 for x in t if x["feat"][k]) / len(t), 2)
    return {"n": len(t), "duration_median": q(d, 0.5) if d else None, "duration_p25_p75": [q(d, 0.25), q(d, 0.75)] if d else None, "shorts_share": round(sum(x["short"] for x in t) / len(t), 2),
            "emoji": share("emoji"), "number": share("number"), "named_subject": share("named"), "angle_words": share("angle"), "title_len_median": q([x["feat"]["len"] for x in t], 0.5)}


def scan(niche=None, channels=(), n=40, home=None, shorts_only=False):
    """Search the niche (+ listed channels), rank, fingerprint, save JSON under home/<slug>/<date>.json. -> report dict."""
    rows, errs = [], []
    if niche:
        e, err = search(niche, n)
        rows += e
        errs += [err] if err else []
    for c in channels:
        e, err = channel(c, n)
        rows += e
        errs += [err] if err else []
    ranked = rank(list({r["id"]: r for r in rows}.values()))   # the same video can come from a search and a channel list
    if shorts_only:
        ranked = [x for x in ranked if x["short"]]
    if rows and not ranked:
        errs.append("no view counts came back (the listing was throttled or filtered everything out): rerun, or raise --n")
    rep = {"niche": niche, "date": date.today().isoformat(), "n_videos": len(rows), "errors": errs, "fingerprint": fingerprint(ranked), "top": ranked[:20],
           "note": "outliers are survivors: patterns, not causes; metadata only"}
    if home:
        slug = re.sub(r"\W+", "_", (niche or "channels").lower()).strip("_")
        p = Path(home) / slug
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{rep['date']}.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    return rep
