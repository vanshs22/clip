"""Audio-verified cut points. A word timestamp is a claim (Whisper is often 50-150 ms off); the waveform is the proof.
snap_start / snap_end move a cut OUT to the real onset/offset of the speech it lands in (never into the neighbouring word), then add a small pad.
If the cut sits inside continuous speech with no gap to cut in, it moves to the quietest frame nearby and says so ("cut_in_speech").
All functions take mono float samples `x` at `sr` and times in seconds relative to x[0]. numpy only."""
import subprocess
import numpy as np

FRAME = 0.010       # analysis hop (s)
MAX_MOVE = 0.25     # never move a cut further than this (s)
PAD_START, PAD_END = 0.06, 0.08
CHECK = 0.08        # window for the edge-energy check (s)


def _db(x, sr):
    n = max(1, int(FRAME * sr))
    m = len(x) // n
    if m == 0:
        return np.array([])
    f = np.asarray(x[:m * n], dtype="float64").reshape(m, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)


def _thr(db):
    """Speech threshold: 12 dB over the local noise floor (10th percentile), never below -50 dBFS."""
    return max((np.percentile(db, 10) if len(db) else -90.0) + 12.0, -50.0)


def snap_start(x, sr, t, lo=None):
    """-> (new_t, flag). lo: earliest time the cut may take (end of the previous word). Only ever moves EARLIER."""
    db = _db(x, sr)
    k = int(t / FRAME)
    if k >= len(db) or k < 0:
        return t, None
    thr = _thr(db)
    if db[k] < thr:
        return t, None  # already in silence: nothing to rescue
    floor = max(0, int(max(t - MAX_MOVE, lo if lo is not None else 0.0) / FRAME))
    j = k
    while j > floor and db[j - 1] >= thr:
        j -= 1
    if j > floor or db[max(floor - 1, 0)] < thr or floor == 0:
        return round(max(0.0, min(t, j * FRAME - PAD_START)), 3), None
    v = floor + int(np.argmin(db[floor:k + 1]))  # continuous speech all the way: cut at the quietest frame
    return round(v * FRAME, 3), "cut_in_speech"


def snap_end(x, sr, t, hi=None):
    """-> (new_t, flag). hi: latest time the cut may take (start of the next word). Only ever moves LATER."""
    db = _db(x, sr)
    k = int(t / FRAME)
    if k >= len(db) or k < 0:
        return t, None
    thr = _thr(db)
    if db[k] < thr:
        return t, None
    ceil = min(len(db) - 1, int(min(t + MAX_MOVE, hi if hi is not None else 1e9) / FRAME))
    j = k
    while j < ceil and db[j + 1] >= thr:
        j += 1
    if j < ceil or ceil >= len(db) - 1 or db[min(ceil + 1, len(db) - 1)] < thr:
        end = (j + 1) * FRAME + PAD_END
        return round(max(t, min(end, hi if hi is not None else end)), 3), None
    v = k + int(np.argmin(db[k:ceil + 1]))
    return round(max(t, v * FRAME), 3), "cut_in_speech"


def speech_at_edge(x, sr, t, side):
    """True if there is speech-level energy in the CHECK window just inside the clip at this edge (side 'start' or 'end'): a cut word."""
    db = _db(x, sr)
    if not len(db):
        return False
    a, b = (t, t + CHECK) if side == "start" else (t - CHECK - 0.04, t - 0.04)  # skip the last 40 ms: the render fades out there
    seg = db[max(0, int(a / FRAME)):max(1, int(b / FRAME))]
    return bool(len(seg) and seg.mean() >= _thr(db))


def pcm(path, t0, dur, sr=16000):
    """Mono float32 samples of [t0, t0+dur) from any media file, or None if ffmpeg cannot read audio there."""
    from .util import ffmpeg
    r = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{dur:.3f}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, timeout=60)
    if r.returncode or not r.stdout:
        return None
    return np.frombuffer(r.stdout, dtype="float32")


def snap_clip(src, clip, words, sr=16000, ctx=1.5):
    """Verify both cuts of a planned clip against the audio of the source; update final_start/final_end in place, record clip['edge_flags'].
    Never crosses into the neighbouring words. Returns the clip. Silent no-op when the audio cannot be read."""
    f0, f1 = clip["final_words"]
    flags = []
    s, e = clip["final_start"], clip["final_end"]
    t0 = max(0.0, s - ctx)
    x = pcm(src, t0, (s - t0) + ctx, sr)
    if x is not None:
        lo = (words[f0 - 1]["e"] - t0) if f0 > 0 else None
        ns, fl = snap_start(x, sr, s - t0, lo)
        clip["final_start"] = round(t0 + ns, 3)
        flags += [f"start:{fl}"] if fl else []
    t1 = max(0.0, e - ctx)
    x = pcm(src, t1, 2 * ctx, sr)
    if x is not None:
        hi = (words[f1 + 1]["s"] - t1) if f1 + 1 < len(words) else None
        ne, fl = snap_end(x, sr, e - t1, hi)
        clip["final_end"] = round(t1 + ne, 3)
        flags += [f"end:{fl}"] if fl else []
    clip["edge_flags"] = flags
    return clip
