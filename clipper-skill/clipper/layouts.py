"""Multi-region 9:16 layouts (webcam + game/content, circles, UI panels, filler). Data-driven: LAYOUTS names the source regions each needs and the
destination rects (fractions of the 1080x1920 frame). Regions are fractions [x, y, w, h] of the SOURCE frame, set per clip with `clipper edit`.
`fill` and `fit` stay in render.vfilter. Shortcut: every slot is zoomed to fill its rect (no letterboxing), when you need "whole game" use `fit`."""
REGIONS = ("cam", "cam2", "game", "ui")
SQ = "sq"  # circle (square source crop, round mask)

# name: (default band share, needs, one-line description). band = height share of the top strip (cam/ui row); 0 = none
LAYOUTS = {
    "split":         (.38, ("cam",), "webcam band on top, game below"),
    "basecam":       (.38, ("cam",), "game on top, webcam band at the bottom"),
    "half":          (.50, ("cam",), "webcam and game 50/50"),
    "fullscreen":    (0, (), "the game region cropped to fill the frame, no webcam"),
    "small_facecam": (0, ("cam",), "game fills the frame, small rectangular webcam top-right"),
    "circle_facecam": (0, ("cam",), "game fills the frame, round webcam top-right"),
    "game_ui":       (.30, ("cam", "ui"), "webcam on top, game below, a UI panel (score/map) over the game"),
    "mosaic":        (.30, ("cam", "ui"), "webcam and UI panel side by side on top, game below"),
    "window_cam":    (0, ("cam",), "whole game as a 16:9 window in the middle over a blurred copy of itself, round webcam above it, captions in the band below"),
    "dual_facecam":  (0, ("cam", "cam2"), "game fills the frame, two round webcams on top (duo streams)"),
    "duo_split":     (.30, ("cam", "cam2"), "two webcams side by side on top, game below"),
    "filler":        (.50, (), "content on top, looping filler video (parkour/satisfying) below"),
    "story_card":    (.30, (), "text card on top (headline/title/--card TEXT), the content below"),
    "story_filler":  (.30, ("filler",), "text card on top, looping filler video below (story-time format)"),
    "speaker_pip":   (0, (), "follows whoever speaks full-frame, a small round window shows the other person (needs both visible: the speaker map decides)"),
}
WIN_Y, WIN_H = .335, .33   # window_cam: the game window spans .335-.665 of the height (a 16:9 picture at full width needs .316)
SWAPPABLE = {"split", "basecam", "half", "game_ui", "mosaic", "duo_split", "filler"}  # --swap puts the game on top
CARD = ("story_card", "story_filler")  # their top strip is a text card drawn in the caption file (captions.build card=...)
NO_REGION_NEEDS = {"story_filler": ()}


def parse_box(s):
    """'x,y,w,h' (fractions of the source frame) -> [x, y, w, h]; rejects anything outside the frame."""
    v = [float(x) for x in str(s).split(",")]
    if len(v) != 4 or min(v) < 0 or v[2] <= 0 or v[3] <= 0 or v[0] + v[2] > 1.0001 or v[1] + v[3] > 1.0001:
        raise ValueError(f"region must be x,y,w,h as fractions inside 0..1 (got {s!r})")
    return v


def missing(layout, regions, filler=None):
    """Names of what the layout still needs (regions, or 'filler'); empty = renderable."""
    need = [r for r in LAYOUTS[layout][1] if r not in (regions or {}) and r != "filler"]
    if layout in ("filler", "story_filler") and not filler:
        need.append("filler")
    return need


def recommend(profile, aspect, speakers=None):
    """Local starting point only (the model looks at the frame and decides; the user approves). -> [{"layout", "why", "needs"}]"""
    if aspect <= 9 / 16 + 0.01:
        return [{"layout": "fill", "why": "the source is already vertical", "needs": []}]
    if profile in ("gaming", "sports", "irl"):
        return [{"layout": "window_cam", "why": "DEFAULT: blurred backdrop top and bottom, whole game as a window in the middle, round streamer cam above it, captions in the band below the game (nothing cropped, nothing covered)", "needs": ["cam"]},
                {"layout": "split", "why": "streamer face big on top (about 40%), game below, captions on the seam: the layout of 10 of 13 winning GTA Shorts; the reaction is the content", "needs": ["cam"]},
                {"layout": "circle_facecam", "why": "keep the whole game visible with a small round webcam", "needs": ["cam"]},
                {"layout": "fit", "why": "no webcam: whole frame over a blurred backdrop", "needs": []}]
    if speakers and speakers >= 2:
        return [{"layout": "split", "why": "two people on screen: stack them", "needs": []}, {"layout": "fill", "why": "follow whoever speaks", "needs": []}]
    return [{"layout": "fill", "why": "one subject: 9:16 crop that follows them", "needs": []}, {"layout": "fit", "why": "wide scene or graphics that must stay visible", "needs": []}]


def band(layout, pct=None):
    return LAYOUTS[layout][0] if pct is None else min(max(float(pct), .15), .6)


def slots(layout, pct=None, swap=False):
    """-> [(region, (x, y, w, h), shape)] back to front. Rect w/h of 0 for h means 'derive from the region aspect' (overlays)."""
    b = band(layout, pct)
    if layout in ("small_facecam", "circle_facecam"):
        shape = SQ if layout == "circle_facecam" else "rect"
        return [("game", (0, 0, 1, 1), "rect"), ("cam", (.60, .06, .34, 0), shape)]
    if layout == "window_cam":
        # top band: headline + round cam; middle: the game picture at full width (nothing cropped); bottom band: captions (see render.caption_y)
        return [("game", (0, 0, 1, 1), "blur"), ("game", (0, WIN_Y, 1, WIN_H), "fit"), ("cam", (.345, .16, .31, 0), SQ)]
    if layout == "dual_facecam":
        return [("game", (0, 0, 1, 1), "rect"), ("cam", (.10, .06, .30, 0), SQ), ("cam2", (.60, .06, .30, 0), SQ)]
    if layout == "fullscreen":
        return [("game", (0, 0, 1, 1), "rect")]
    if layout in CARD:  # top strip = card (drawn by captions), main area = content or filler
        return [("filler" if layout == "story_filler" else "game", (0, b, 1, 1 - b), "rect"), ("card", (0, 0, 1, b), "rect")]
    if layout == "basecam":
        layout, swap = "split", True
    top = {"split": [("cam", (0, 0, 1, b), "rect")], "half": [("cam", (0, 0, 1, b), "rect")],
           "game_ui": [("cam", (0, 0, 1, b), "rect")], "mosaic": [("cam", (0, 0, .5, b), "rect"), ("ui", (.5, 0, .5, b), "rect")],
           "duo_split": [("cam", (0, 0, .5, b), "rect"), ("cam2", (.5, 0, .5, b), "rect")], "filler": [("game", (0, 0, 1, b), "rect")]}[layout]
    my, shift = (0, 1 - b) if swap else (b, 0)  # swap: the main area goes on top, the strip to the bottom
    out = [("filler" if layout == "filler" else "game", (0, my, 1, 1 - b), "rect")] + [(r, (x, y + shift, w, h), sh) for r, (x, y, w, h), sh in top]
    if layout == "game_ui":
        out.append(("ui", (.03, my + .02, .40, 0), "rect"))
    return out


def graph(layout, regions, w, h, fps, pct=None, swap=False, filler_idx=None, sc="flags=lanczos", cam_idx=None, cam_up=None, lift=None, zoom_ze=None, fit_wh=None, focus=(0.5, 0.5), fit_src=None):
    """filter_complex fragment: [0:v] (+ [filler_idx:v]) -> [base]."""
    even = lambda v: max(2, int(round(v / 2)) * 2)
    sl = slots(layout, pct, swap and layout in SWAPPABLE)
    src = [r for r, _, _ in sl if r not in ("filler", "card") and not (r == "cam" and cam_idx)]  # a cam fed by its own (super-resolved) input does not need a slice of [0:v]
    n = len(src)
    # setpts first: a source whose first frame is stamped after 0 (stream-copied cuts, seeks: 0.02 s is enough) made the black canvas below emit frame 0 alone = a black flash on every layout
    g = [f"[0:v]setpts=PTS-STARTPTS,split={n}" + "".join(f"[r{i}]" for i in range(n))] if n > 1 else (["[0:v]setpts=PTS-STARTPTS[r0]"] if n == 1 else [])
    g.append(f"color=c=black:s={w}x{h}:r={fps:.3f}[c0]")
    cur, k = "c0", 0
    for j, (r, (x, y, ww, hh), shape) in enumerate(sl):
        lab = f"s{j}"
        if r == "card":  # nothing to composite: the black canvas is the card's backdrop, the card itself is an ASS drawing
            if j == len(sl) - 1:
                g.append(f"[{cur}]null[base]")
            continue
        if r == "filler":
            g.append(f"[{filler_idx}:v]scale={even(ww * w)}:{even(hh * h)}:force_original_aspect_ratio=increase:{sc},crop={even(ww * w)}:{even(hh * h)},setsar=1,fps={fps:.3f}[{lab}]")
        else:
            box = (regions or {}).get(r) or [0, 0, 1, 1]
            cr = f"crop=iw*{box[2]:.4f}:ih*{box[3]:.4f}:iw*{box[0]:.4f}:ih*{box[1]:.4f}"
            own = bool(r == "cam" and cam_idx)
            il = "camsrc" if own else f"r{k}"   # the input label of this region: its own (super-resolved) input, or the next slice of [0:v]
            if own:  # the cam region already IS the whole input: no crop, frames repeated up to the output rate
                cr = "null"
                g.append(f"[{cam_idx}:v]setpts=PTS-STARTPTS,fps={fps:.3f}[camsrc]")
            if r == "cam" and cam_up and cam_up > 1.3 and not own:  # an enlarged webcam: denoise BEFORE the (single) Lanczos scale so blocking is not amplified, then a measured sharpen
                cr += ",hqdn3d=1.2:1.2:2:2"
                post = f",cas={min(0.8, 0.25 + 0.2 * cam_up):.2f}"
            else:
                post = ""
            if hh and shape == "blur":  # backdrop: the same picture, zoomed to fill, heavily blurred and slightly darkened
                g.append(f"[{il}]{cr},scale={even(ww * w)}:{even(hh * h)}:force_original_aspect_ratio=increase:flags=bilinear,crop={even(ww * w)}:{even(hh * h)},boxblur=36:4,eq=gamma=1.5:brightness=-0.02:saturation=1.35,setsar=1[{lab}]")
            elif hh and shape == "fit":
                lift_f = f",eq=gamma={lift:.2f}" if lift and lift > 1.02 else ""  # the whole region inside the rect, nothing cropped, centred in it (one Lanczos scale, light sharpen)
                zf = ""
                zpre = ""
                if zoom_ze and fit_src:  # sharp path: zoom the SOURCE-resolution crop (it is larger than the window), then ONE downscale to the window
                    sw, sh_ = even(fit_src[0]), even(fit_src[1])
                    zpre = (f",scale=w='trunc({sw}*({zoom_ze})/2)*2':h='trunc({sh_}*({zoom_ze})/2)*2':eval=frame:flags=bicubic,"
                            f"crop={sw}:{sh_}:x='(in_w-{sw})*{focus[0]:.3f}':y='(in_h-{sh_})*{focus[1]:.3f}'")
                elif zoom_ze and fit_wh:  # punch-in on the action: scale the fitted picture up over time, crop back to its own size around the focus point
                    fw, fh = even(fit_wh[0]), even(fit_wh[1])
                    zf = (f",scale=w='trunc({fw}*({zoom_ze})/2)*2':h='trunc({fh}*({zoom_ze})/2)*2':eval=frame,"
                          f"crop={fw}:{fh}:x='(in_w-{fw})*{focus[0]:.3f}':y='(in_h-{fh})*{focus[1]:.3f}'")
                g.append(f"[{il}]{cr}{zpre},scale={even(ww * w)}:{even(hh * h)}:force_original_aspect_ratio=decrease:{sc},unsharp=5:5:0.4:5:5:0.0{lift_f}{zf},setsar=1[{lab}]")
            elif hh:  # fixed rect: zoom to fill
                g.append(f"[{il}]{cr},scale={even(ww * w)}:{even(hh * h)}:force_original_aspect_ratio=increase:{sc},crop={even(ww * w)}:{even(hh * h)},setsar=1{post}[{lab}]")
            elif shape == SQ:  # round cut-out, diameter = ww of the frame
                d = even(ww * w)
                g.append(f"[{il}]{cr},crop='min(iw,ih)':'min(iw,ih)',scale={d}:{d}:{sc},setsar=1{post},format=yuva420p,"
                         f"geq=lum='p(X,Y)':cb='p(X,Y)':cr='p(X,Y)':a='if(lte(hypot(X-{d / 2},Y-{d / 2}),{d / 2}),255,0)'[{lab}]")
            else:  # overlay keeps the region's aspect
                g.append(f"[{il}]{cr},scale={even(ww * w)}:-2:{sc},setsar=1{post}[{lab}]")
            if not own:
                k += 1
        nxt = "base" if j == len(sl) - 1 else f"c{j + 1}"
        if shape == "fit":  # centre the (smaller) fitted picture inside its rect
            g.append(f"[{cur}][{lab}]overlay=(main_w-overlay_w)/2:{int(y * h)}+({int(hh * h)}-overlay_h)/2:format=auto[{nxt}]")
        else:
            g.append(f"[{cur}][{lab}]overlay={int(x * w)}:{int(y * h)}:format=auto[{nxt}]")
        cur = nxt
    return ";".join(g)
