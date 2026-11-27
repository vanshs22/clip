"""Platform presets: caption/hook safe zone (px of 1080x1920 kept clear of the app's own UI), length guidance, tags.
Numbers are conservative community estimates of where each app draws buttons, captions and account text; apps change them. They are knobs, not facts:
check the platform's current guide and override with --platform none or by editing this table. Length limits move often: `ideal_s` is advice for retention,
`max_s` is only used to WARN (never to cut a complete thought)."""
SAFE_UNIVERSAL = {"top": 180, "bottom": 480, "side": 150}   # the union of the three below: safe on all of them
PLATFORMS = {
    "universal": {"safe": SAFE_UNIVERSAL, "ideal_s": 45, "max_s": 90, "tags": ["#shorts", "#reels", "#fyp"]},
    "tiktok":    {"safe": {"top": 150, "bottom": 460, "side": 140}, "ideal_s": 45, "max_s": 180, "tags": ["#fyp", "#tiktok"]},
    "shorts":    {"safe": {"top": 140, "bottom": 400, "side": 120}, "ideal_s": 40, "max_s": 180, "tags": ["#shorts"]},
    "reels":     {"safe": {"top": 180, "bottom": 420, "side": 110}, "ideal_s": 45, "max_s": 180, "tags": ["#reels"]},
    "none":      {"safe": None, "ideal_s": None, "max_s": None, "tags": []},
}
CHOICES = tuple(PLATFORMS)


def get(name):
    return PLATFORMS.get(name or "universal", PLATFORMS["universal"])


def hashtags(title, hook_type, platform, extra=()):
    """3-6 deterministic hashtags: platform tags + the strongest words of the title + the hook type. No model call."""
    import re
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9]{4,}", title or "")]
    seen, out = set(), []
    for t in [*get(platform)["tags"], *(f"#{w.lower()}" for w in words[:3]), *(f"#{e}" for e in extra)]:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:6]
