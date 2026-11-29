"""Background-music library: files YOU add (licences recorded) + generated placeholder beds, picked per clip by mood.
Why a library you fill and not a downloader: popular/trending songs are copyrighted and platform licences do not travel between apps (TikTok's library is
for TikTok only, Shorts' for Shorts); free libraries (Pixabay Content License, YouTube Audio Library, Mixkit) are fine to use but must be downloaded under
their own terms, and some tracks need attribution. `add` records licence, source and attribution; export writes them to metadata.json.
For trending sounds: export a clean version (no music) and add the platform's own sound inside the app."""
import json, os, re, shutil
from pathlib import Path
from .util import digest, ffmpeg, jload, jsave, probe, run

MOODS = ("calm", "upbeat", "energetic", "tense", "emotional", "funny", "driven", "curious", "dark")
HOOK_MOODS = {"reaction": ["funny", "upbeat"], "action": ["energetic", "tense"], "story": ["emotional", "calm"], "statistic": ["driven", "upbeat"], "bold_claim": ["driven", "energetic"],
              "question": ["curious", "calm"], "contrast": ["driven", "curious"], "cliffhanger": ["tense", "dark"]}
PROFILE_MOODS = {"gaming": ["energetic", "upbeat"], "comedy": ["funny", "upbeat"], "sports": ["energetic"], "podcast": ["calm", "curious"], "interview": ["calm", "curious"], "irl": ["upbeat", "funny"]}
BEDS = {  # generated with ffmpeg: no licence question, no taste. Placeholders until you add real tracks.
    "bed_calm": ("calm", 70, "aevalsrc='0.16*sin(2*PI*110*t)+0.10*sin(2*PI*165*t)+0.07*sin(2*PI*220.7*t)*(0.6+0.4*sin(2*PI*0.2*t))':d=75:s=48000"),
    "bed_upbeat": ("upbeat", 120, "aevalsrc='0.8*sin(2*PI*(55+110*exp(-35*mod(t,0.5)))*mod(t,0.5))*exp(-8*mod(t,0.5))+0.10*sin(2*PI*220*t)*mod(floor(t*2),2)+0.06*sin(2*PI*330*t)*mod(floor(t*4),2)':d=75:s=48000"),
    "bed_tense": ("tense", 90, "aevalsrc='0.18*sin(2*PI*(70+0.05*t)*t)+0.12*sin(2*PI*72.5*t)+0.06*sin(2*PI*140*t)*(0.5+0.5*sin(2*PI*0.5*t))':d=75:s=48000"),
}


def home():
    return Path(os.environ.get("CLIPPER_MUSIC_DIR") or Path.home() / ".clipper" / "music")


def catalog(d=None):
    d = Path(d or home())
    return [e for e in (jload(d / "catalog.json", []) or []) if (d / e["file"]).is_file()]


def analyse(path, seconds=40):
    """BPM and the first real beat of a track (numpy only): the onset envelope of the first `seconds`, the first onset above half the strongest one (skips a silent or fading-in
    intro) and the tempo from the envelope's autocorrelation (60-200 BPM). -> {"bpm": float | None, "first_beat": seconds}. A bed that starts on a beat instead of at the file's
    0:00 sounds cut on purpose. Tempo is a good guess, not a measurement of the musician's intent: halve/double errors are possible."""
    from . import edges
    import numpy as np
    x = edges.pcm(path, 0, seconds, 16000)
    if x is None or len(x) < 16000:
        return {"bpm": None, "first_beat": 0.0}
    hop = 320   # 20 ms
    n = len(x) // hop
    rms = np.sqrt((np.asarray(x[:n * hop], dtype="float64").reshape(n, hop) ** 2).mean(1)) + 1e-9
    env = np.maximum(0.0, np.diff(20 * np.log10(rms)))                      # positive level jumps = onsets
    if not env.any():
        return {"bpm": None, "first_beat": 0.0}
    first = int(np.argmax(env > 0.5 * env.max()))
    ac = np.correlate(env - env.mean(), env - env.mean(), "full")[len(env) - 1:]
    lo, hi = int(0.3 / 0.02), int(1.0 / 0.02)                               # 60-200 BPM
    bpm = round(60.0 / ((lo + int(np.argmax(ac[lo:hi]))) * 0.02), 1) if hi < len(ac) else None
    return {"bpm": bpm, "first_beat": round(first * 0.02, 2)}


def add(path, mood, bpm=None, license="", source="", attribution="", title=None, d=None):
    """Copy a track into the library and record where it came from. `license` and `source` are required: an untracked track cannot be used safely."""
    d = Path(d or home())
    p = Path(path)
    bad = [m for m in mood if m not in MOODS]
    if not p.is_file() or bad or not license.strip() or not source.strip():
        raise SystemExit(f"need an existing audio file, moods from {MOODS}" + (f" (got {bad})" if bad else "") + ", and --license and --source (where you got it and under what terms)")
    d.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.-]+", "_", p.name)
    if (d / name).resolve() != p.resolve():
        shutil.copy(p, d / name)
    an = analyse(str(d / name)) if not bpm else {"bpm": bpm, "first_beat": analyse(str(d / name))["first_beat"]}
    entry = {"start": an["first_beat"], "file": name, "title": title or p.stem, "mood": list(mood), "bpm": an["bpm"], "license": license, "source": source, "attribution": attribution, "duration": round(probe(str(d / name))["duration"], 1)}
    cat = [e for e in (jload(d / "catalog.json", []) or []) if e["file"] != name] + [entry]
    jsave(d / "catalog.json", cat)
    return entry


def make_beds(d=None):
    """Write the generated placeholder beds into the library (idempotent). -> [entries]"""
    d = Path(d or home())
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (mood, bpm, expr) in BEDS.items():
        f = d / f"{name}.wav"
        if not f.exists():
            r = run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", expr, "-af", "lowpass=f=4000,loudnorm=I=-24:TP=-3", "-ac", "2", str(f)], timeout=120)
            if r.returncode:
                f.unlink(missing_ok=True)
                continue
        cat = [e for e in (jload(d / "catalog.json", []) or []) if e["file"] != f.name]
        e = {"file": f.name, "title": name, "mood": [mood], "bpm": bpm, "license": "generated by clipper (CC0)", "source": "ffmpeg lavfi", "attribution": "", "duration": 75.0, "placeholder": True}
        jsave(d / "catalog.json", cat + [e])
        out.append(e)
    return out


GENRES = {  # genre/mood word in a trending sound's title or tags -> (our mood tags, rough BPM range). A guess from words, not from audio: said so in the output.
    "phonk": (["energetic", "dark"], (130, 160)), "drift": (["energetic", "dark"], (130, 160)), "drill": (["dark", "energetic"], (135, 150)), "trap": (["energetic", "driven"], (130, 160)),
    "edm": (["upbeat", "energetic"], (120, 135)), "house": (["upbeat"], (118, 128)), "dubstep": (["energetic"], (140, 150)), "hype": (["energetic", "driven"], (120, 150)),
    "bass": (["energetic"], (120, 150)), "lofi": (["calm"], (65, 90)), "lo-fi": (["calm"], (65, 90)), "chill": (["calm"], (70, 100)), "ambient": (["calm", "curious"], (60, 90)),
    "piano": (["emotional", "calm"], (60, 90)), "sad": (["emotional"], (60, 85)), "emotional": (["emotional"], (60, 90)), "cinematic": (["driven", "emotional"], (70, 120)),
    "epic": (["driven", "energetic"], (90, 140)), "orchestral": (["driven", "emotional"], (80, 130)), "suspense": (["tense"], (70, 100)), "horror": (["tense", "dark"], (60, 100)),
    "dark": (["dark", "tense"], (70, 110)), "funk": (["upbeat", "funny"], (100, 120)), "funny": (["funny"], (90, 130)), "comedy": (["funny"], (90, 130)), "pop": (["upbeat"], (100, 128)),
    "acoustic": (["calm", "upbeat"], (80, 110)), "motivational": (["driven", "emotional"], (80, 120)), "rock": (["energetic", "driven"], (110, 150)), "jazz": (["calm", "funny"], (80, 130)),
}


def moods_from(text):
    """-> (moods ordered by how often a genre word hit, (bpm_lo, bpm_hi) or None) for free text such as 'phonk drift edit' or 'lofi hip hop chill'."""
    cnt, lo, hi = {}, [], []
    for w in re.findall(r"[a-z][a-z-]+", (text or "").lower()):
        if w in GENRES:
            ms, (a, b) = GENRES[w]
            for k, m in enumerate(ms):
                cnt[m] = cnt.get(m, 0) + len(ms) - k
            lo.append(a)
            hi.append(b)
    return [m for m, _ in sorted(cnt.items(), key=lambda x: -x[1])], ((min(lo), max(hi)) if lo else None)


def load_trends(path=None):
    """The scout's report (music_trends.json) or None. CLIPPER_TRENDS overrides the path."""
    return jload(Path(path or os.environ.get("CLIPPER_TRENDS") or "music_trends.json"), None)


def trend_moods(report, top=8):
    """Moods of the niche's top sounds, weighted by how many videos use each (a list, strongest first)."""
    cnt = {}
    for e in (report or {}).get("sounds", [])[:top]:
        ms, _ = moods_from(f"{e.get('title', '')} {e.get('artist', '')} {' '.join(e.get('tags', []))}")
        for k, m in enumerate(ms):
            cnt[m] = cnt.get(m, 0) + e.get("uses", 1) * (len(ms) - k)
    return [m for m, _ in sorted(cnt.items(), key=lambda x: -x[1])]


def search_queries(sound):
    """For one trending sound: what to search in licensed libraries to find a sounds-like track (free tools you download from under their own terms)."""
    ms, bpm = moods_from(f"{sound.get('title', '')} {' '.join(sound.get('tags', []))}")
    g = [w for w in re.findall(r"[a-z][a-z-]+", f"{sound.get('title', '')} {' '.join(sound.get('tags', []))}".lower()) if w in GENRES][:2]
    q = " ".join(g or ms[:1] or ["background"]) + " instrumental"
    return {"query": q, "bpm": bpm, "moods": ms, "links": [f"https://pixabay.com/music/search/{q.replace(' ', '%20')}/", "https://mixkit.co/free-stock-music/", "YouTube Studio > Audio library (filter by mood/genre)"]}


def wanted(clip, profile="", trend=()):
    j = clip.get("judge") or {}
    ms = list(HOOK_MOODS.get(j.get("hook_type"), [])) + list(PROFILE_MOODS.get(profile, []))
    if (j.get("emotion") or 0) >= 8 and "energetic" not in ms:
        ms.append("energetic")
    ms += [m for m in trend if m not in ms][:3]  # what is trending in the niche counts, after what THIS clip needs
    return ms or ["calm"]


def rank(clip, profile="", cat=None, trend=(), exclude=()):
    """Catalog entries best first: most mood overlap (earlier wanted moods weigh more), real tracks before placeholders, ties broken by a stable hash of the clip
    so two clips of one video do not always get the same song. `exclude`: titles never to use (a claimed track)."""
    cat = [e for e in (catalog() if cat is None else cat) if e["title"] not in exclude]
    want = wanted(clip, profile, trend)

    def key(e):
        s = sum(len(want) - want.index(m) for m in e["mood"] if m in want)
        return (-s, bool(e.get("placeholder")), digest([e["file"], clip.get("id")]))
    return sorted(cat, key=key)


def pick(clip, profile="", cat=None, trend=(), exclude=()):
    r = rank(clip, profile, cat, trend, exclude)
    return r[0] if r else None
