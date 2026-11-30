"""Verify a FINISHED clip against its own audio (what the viewer actually gets).
1. caption_report: re-transcribe the render's audio and compare with the caption words it burned in -> median offset, share beyond 0.25 s.
2. av_lag: facecam mouth motion vs the voice envelope -> how far the picture trails the sound (positive = video lags audio).
Pure helpers take numbers so they are testable; the I/O wrappers call ffmpeg / faster-whisper. Honest limits: both say 'not assessable' instead of guessing
(no facecam, constant loud mix, too few matched words)."""
import subprocess
import numpy as np

FPS = 50
MIN_MATCH = 6        # matched words needed before the caption offset means anything
MIN_CORR = 0.25      # mouth/voice correlation below this: no claim


def caption_report(offsets, n_words):
    """offsets: per matched word (measured - caption) seconds. -> {"median", "late_share", "matched", "assessable"}. Positive median = captions appear EARLY."""
    if len(offsets) < MIN_MATCH:
        return {"assessable": False, "matched": len(offsets), "n": n_words, "median": None, "late_share": None}
    o = np.array(offsets)
    return {"assessable": True, "matched": len(o), "n": n_words, "median": round(float(np.median(o)), 3), "late_share": round(float((np.abs(o - np.median(o)) > 0.25).mean()), 3)}


def av_lag_from_series(mot, env, fps=FPS, max_lead=1.0, max_lag=3.0 / 50 * 50):
    """Best shift between mouth-motion samples `mot` and voice-envelope samples `env` (both at `fps`). -> (lag_s, corr) where positive lag means the picture
    (motion) comes AFTER the sound, or (None, corr) when the best correlation is under MIN_CORR."""
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    best = (-1.0, 0.0)
    for k in range(-int(max_lead * fps), int(max_lag * fps) + 1):
        m, e = (mot[k:], env) if k >= 0 else (mot, env[-k:])
        n = min(len(m), len(e)) - 1
        if n > 3 * fps:
            c = float(np.corrcoef(z(m[:n]), z(e[:n]))[0, 1])
            if c > best[0]:
                best = (c, k / fps)
    return (round(best[1], 3), round(best[0], 3)) if best[0] >= MIN_CORR else (None, round(best[0], 3))


def av_lag_mouth(path, t0, dur, box, fps=FPS):
    """box = (x, y, w, h) of the face in the file's pixels. -> (lag_s | None, corr). Mouth region = lower-middle of the face box."""
    from .util import ffmpeg
    x, y, w, h = box
    vf = f"fps={fps},crop={w}:{h}:{x}:{y},crop=iw*0.36:ih*0.30:iw*0.32:ih*0.52,scale=64:40,format=gray"
    v = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur + 3.5:.2f}", "-i", str(path), "-vf", vf, "-f", "rawvideo", "-"], capture_output=True, timeout=300).stdout
    s = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{dur:.2f}", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-af", "highpass=f=200,lowpass=f=3000", "-f", "s16le", "-"],
                       capture_output=True, timeout=300).stdout
    fr = np.frombuffer(v, np.uint8)
    if len(fr) < 64 * 40 * 20 or len(s) < 32000:
        return None, 0.0
    fr = fr[:len(fr) // (64 * 40) * 64 * 40].reshape(-1, 40, 64).astype(np.float32)
    mot = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
    a = np.frombuffer(s, np.int16).astype(np.float32)
    hop = 16000 // fps
    env = np.log(np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) for i in range(len(a) // hop)]) + 1)
    return av_lag_from_series(mot, env, fps)


def verify_caption_timing(clip_path, caption_words, model="small", language=None, cache="/tmp/verify_cache"):
    """Re-transcribe the finished file and align its words with the caption words. -> caption_report dict (+ "corrected" offsets list)."""
    from . import retime, transcribe as T
    from .util import probe
    dur = probe(str(clip_path))["duration"]
    import hashlib
    from pathlib import Path as _P
    st_ = _P(clip_path).stat()  # transcribe_ranges caches by whole-second range only: key the cache dir on THIS file, or an older cut of similar length serves its words (real run: bogus -1.02 s)
    cache = _P(cache) / hashlib.sha1(f"{_P(clip_path).name}|{st_.st_size}|{int(st_.st_mtime)}".encode()).hexdigest()[:12]
    heard = T.transcribe_ranges(str(clip_path), [(0.0, dur)], cache, model, language=language)
    _, st = retime.align_words(caption_words, heard)
    r = caption_report(st.get("offsets", []), len(caption_words))
    r["heard"] = len(heard)
    return r
