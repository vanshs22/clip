"""Super-resolution for the FACECAM region only (opt-in: edit --cam-sr on). A 394 px webcam stretched to a full-width strip is soft; Lanczos+sharpen cannot add detail
(Laplacian variance 12-17 on the G63 cam vs 149 with this model; the native cam is 246). The cam crop is ~100x smaller than a full frame, so a general-purpose
Real-ESRGAN (realesr-general-x4v3, BSD-3, ONNX, onnxruntime on CPU ~0.7 s per 414x254 frame) is affordable: frames are upscaled at SR_FPS (the layout repeats frames to the
output rate) and joined into a short video that the layout uses instead of cropping the cam out of the source. The ANIME video model redraws faces as cartoons; this one
did not on real footage (looked at). Faces are always checked by eye before delivery."""
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

SR_FPS = 12
MODEL = "realesr-general-x4v3.onnx"
_SESSION = {}


def available():
    try:
        import onnxruntime  # noqa: F401
        from . import models
        models.ensure(MODEL, log=lambda *_: None)
        return True
    except Exception:
        return False


def _session():
    if "s" not in _SESSION:
        import onnxruntime as ort
        from . import models
        o = ort.SessionOptions()
        o.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        _SESSION["s"] = ort.InferenceSession(str(models.ensure(MODEL, log=lambda *_: None)), o, providers=["CPUExecutionProvider"])
    return _SESSION["s"]


def upscale_array(rgb, tile=256, pad=8):
    """rgb: HxWx3 uint8 -> (4H)x(4W)x3 uint8. Tiled with overlap when larger than `tile` so memory stays small and tile seams are cut away."""
    s = _session()
    name = s.get_inputs()[0].name
    h, w, _ = rgb.shape
    x = rgb.astype("float32") / 255.0
    if h <= tile and w <= tile:
        y = s.run(None, {name: x.transpose(2, 0, 1)[None]})[0][0]
        return (np.clip(y.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype("uint8")
    out = np.zeros((h * 4, w * 4, 3), dtype="uint8")
    for ty in range(0, h, tile):
        for tx in range(0, w, tile):
            y0, y1, x0, x1 = max(0, ty - pad), min(h, ty + tile + pad), max(0, tx - pad), min(w, tx + tile + pad)
            y = s.run(None, {name: x[y0:y1, x0:x1].transpose(2, 0, 1)[None]})[0][0]
            y = (np.clip(y.transpose(1, 2, 0), 0, 1) * 255 + 0.5).astype("uint8")
            oy, ox = (ty - y0) * 4, (tx - x0) * 4
            th, tw = min(tile, h - ty) * 4, min(tile, w - tx) * 4
            out[ty * 4:ty * 4 + th, tx * 4:tx * 4 + tw] = y[oy:oy + th, ox:ox + tw]
    return out


def cam_clip(src, ss, dur, box, work, ffmpeg_bin, src_fps=30.0, fps=SR_FPS):
    """Upscale the cam region box=(x,y,w,h as fractions of the frame) of src[ss, ss+dur) -> path of an mp4 (cam region only, 4x pixels, `fps` frames/s, starts at 0).
    Cached by content. Raises RuntimeError with the reason on failure (the caller falls back to the normal crop)."""
    from PIL import Image
    from .util import digest
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / f"camsr_{digest(str(src), round(ss, 3), round(dur, 3), [round(b, 4) for b in box], fps)}.mp4"
    if out.exists():
        return out
    tmp = work / f"_{out.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "in").mkdir(parents=True)
    (tmp / "out").mkdir()
    try:
        cr = f"crop=iw*{box[2]:.4f}:ih*{box[3]:.4f}:iw*{box[0]:.4f}:ih*{box[1]:.4f},fps={min(fps, src_fps):.3f}"
        r = subprocess.run([ffmpeg_bin, "-y", "-v", "error", "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", os.path.abspath(src), "-an", "-vf", cr, str(tmp / "in" / "%05d.png")],
                           capture_output=True, text=True, timeout=1800)
        frames = sorted((tmp / "in").glob("*.png"))
        if r.returncode or not frames:
            raise RuntimeError("cam frame extract failed: " + (r.stderr or "")[-200:])
        for f in frames:
            Image.fromarray(upscale_array(np.asarray(Image.open(f).convert("RGB")))).save(tmp / "out" / f.name)
        r = subprocess.run([ffmpeg_bin, "-y", "-v", "error", "-framerate", f"{min(fps, src_fps):.3f}", "-i", str(tmp / "out" / "%05d.png"), "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                            "-pix_fmt", "yuv420p", str(out)], capture_output=True, text=True, timeout=1800)
        if r.returncode or not out.exists():
            raise RuntimeError("cam video encode failed: " + (r.stderr or "")[-200:])
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
