"""Caption-style contact sheet on the REAL clip: the user picks from what their own footage looks like, not from a sample gradient.
Renders the clip once without captions (draft size), then lays each style's captions over the same frame and tiles them with the style names."""
from pathlib import Path
from . import captions as CAP, platforms, render as R
from .util import ffmpeg, probe, run

DEFAULT = ["hormozi", "mrbeast", "bold_pop", "karaoke", "tiktok", "gaming_bold", "clean_lower", "cinematic"]


def _common_time(cw, names, start, dur, safe):
    """A frame time (clip-relative) at which EVERY style has a caption on screen, so the tiles compare like with like (styles break lines at different words and a
    pause between two lines would show a style with no caption at all). Falls back to the first word's time."""
    if not cw:
        return 1.0
    spans = {}
    for n in names:
        spans[n] = [(ch[0]["s"] - start, ch[-1]["e"] - start) for ch in CAP.chunks(cw, CAP.style(n), 1.0, safe)]
    t0 = cw[0]["s"] - start + 0.3
    k = 0
    while t0 + k * 0.1 < min(dur - 0.3, t0 + 12):
        t = t0 + k * 0.1
        if all(any(a + 0.2 <= t <= b - 0.1 for a, b in sp) for sp in spans.values()):
            return round(t, 2)
        k += 1
    return round(min(max(0.5, cw[0]["s"] - start + 0.8), max(0.5, dur - 0.5)), 2)


def sheet(j, c, words, out_png, names=None, cols=4):
    """-> (png path, [style names shown]). Raises RuntimeError when the base render or every frame fails."""
    from PIL import Image, ImageDraw
    src = (j.p("source.json").read_text() and __import__("json").loads(j.p("source.json").read_text()))
    d = Path(out_png).resolve().parent
    d.mkdir(parents=True, exist_ok=True)
    f0, f1 = c["final_words"]
    cw = [dict(words[i], i=i) for i in range(f0, f1 + 1)]
    auto = CAP.effective_style(c["caption"].get("style") or j.opts.get("style"), "", c, False)
    names = list(dict.fromkeys(([auto] if auto in CAP.PRESETS else []) + (names or DEFAULT)))[:8]
    clip2 = {**c, "caption": {"style": "none", "scale": 1.0}, "headline": None, "progress": None, "sfx": False, "tighten": False, "zooms": [], "music": None, "id": c["id"]}
    base = R.render_clip(src["path"], clip2, d / "_base", words, src["info"], draft=True, opts={"style": "none", "src_fp": src.get("fingerprint"), "platform": j.opts.get("platform"),
                                                                                              "quality": {"preset": "ultrafast", "crf": 30}})
    dur = probe(str(base))["duration"]
    safe = platforms.get(j.opts.get("platform"))["safe"]
    t = _common_time(cw, names, c["final_start"], dur, safe)
    CAP.install_fonts(d)
    tiles = []
    for n in names:
        (d / f"{n}.ass").write_text(CAP.build(cw, c["final_start"], n, safe=safe), encoding="utf-8")
        r = run([ffmpeg(), "-y", "-v", "error", "-i", str(base), "-vf", f"ass={n}.ass:fontsdir=fonts:shaping=complex", "-ss", f"{t:.2f}", "-frames:v", "1", f"{n}.png"], cwd=d)
        if r.returncode == 0 and (d / f"{n}.png").exists():
            tiles.append((n, d / f"{n}.png"))
    if not tiles:
        raise RuntimeError("no style frame could be rendered")
    w, h, lab = 270, 480, 34
    rows = (len(tiles) + cols - 1) // cols
    img = Image.new("RGB", (cols * w, rows * (h + lab)), (20, 20, 20))
    dr = ImageDraw.Draw(img)
    for k, (n, p) in enumerate(tiles):
        x, y = (k % cols) * w, (k // cols) * (h + lab)
        img.paste(Image.open(p).convert("RGB").resize((w, h)), (x, y + lab))
        dr.text((x + 8, y + 10), f"{k + 1}. {n}" + ("  (auto)" if n == auto else ""), fill=(255, 255, 255))
    img.save(out_png)
    return str(out_png), [n for n, _ in tiles]
