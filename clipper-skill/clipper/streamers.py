"""Per-streamer memory: the facecam box, layout, caption style and word fixes you approved once, applied to the next job from the same channel.
Stored in ~/.clipper/streamers.json (override: CLIPPER_STREAMERS). Keys are lower-cased channel names. Never stores cookies or tokens."""
import json
import os
import re
from pathlib import Path


def path():
    return Path(os.environ.get("CLIPPER_STREAMERS") or Path.home() / ".clipper" / "streamers.json")


def key(name):
    return re.sub(r"\s+", " ", str(name or "").strip().lower())


def load():
    try:
        return json.loads(path().read_text())
    except (OSError, ValueError):
        return {}


def get(name):
    return load().get(key(name))


def save(name, **fields):
    """Merge `fields` (cam box, layout, style, fixes {wrong: right}, hook_style) into the channel's profile. Unknown keys are refused."""
    allowed = {"cam", "game", "layout", "style", "fixes", "hook_style"}
    bad = set(fields) - allowed
    if bad:
        raise ValueError(f"unknown profile field(s): {sorted(bad)}")
    k = key(name)
    if not k:
        raise ValueError("no channel name")
    db = load()
    cur = db.get(k, {})
    for f, v in fields.items():
        cur[f] = {**cur.get(f, {}), **v} if f == "fixes" and isinstance(v, dict) else v
    db[k] = cur
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(db, indent=1, ensure_ascii=False))
    return cur


def apply_fixes(words, fixes):
    """Whole-word, case-insensitive corrections ('lucia' -> 'Lucia') on transcript words. Returns new words; times untouched."""
    if not fixes:
        return words
    fx = {key(k): v for k, v in fixes.items()}
    out = []
    for w in words:
        core = re.sub(r"^\W+|\W+$", "", w["w"])
        r = fx.get(key(core))
        out.append({**w, "w": w["w"].replace(core, r, 1)} if r and core else w)
    return out
