"""Caption timing from the audio. YouTube auto-captions carry decent TEXT but interpolated TIMES (8-10 words crammed into one second, "रहे हैं" as one token,
words before or after they are spoken). Whisper hears the audio and gives measured word times but often worse Hindi spelling.
align_words(): keep the caption text, take the times from Whisper (Needleman-Wunsch on normalised tokens). sync_report()/shift(): measure the remaining lag
against the speech envelope of the real audio. Pure numpy/stdlib: no model needed for the maths."""
import difflib
import re
import numpy as np

GAP = -0.45          # cost of leaving a word unmatched
MIN_SIM = 0.6        # two tokens count as the same word at this similarity


def norm(w):
    """Comparison form: lowercase, no punctuation, nukta and chandrabindu variants folded."""
    w = re.sub(r"[^\wऀ-ॿ]+", "", str(w).lower())
    return w.replace("़", "").replace("ँ", "ं")


def split_tokens(words):
    """One token per whitespace piece: a caption 'word' of two words becomes two, sharing the span evenly."""
    out = []
    for w in words:
        parts = str(w["w"]).split()
        if len(parts) <= 1:
            out.append(dict(w))
            continue
        d = max(w["e"] - w["s"], 0.01 * len(parts)) / len(parts)
        out += [{**w, "w": p, "s": round(w["s"] + k * d, 3), "e": round(w["s"] + (k + 1) * d, 3)} for k, p in enumerate(parts)]
    return out


def align_words(text_words, timed_words):
    """text_words: [{"w","s","e",...}] with the spelling to keep (YouTube). timed_words: Whisper words with measured times.
    -> (words, stats): text_words' text with timed_words' start/end where they match, the rest spread between the nearest matched neighbours.
    stats = {"matched": share of text words matched, "n": len}."""
    a, b = split_tokens(text_words), list(timed_words)
    if not a or not b:
        return a, {"matched": 0.0, "n": len(a)}
    na, nb = [norm(x["w"]) for x in a], [norm(x["w"]) for x in b]
    n, m = len(a), len(b)
    sim = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            sim[i, j] = difflib.SequenceMatcher(None, na[i], nb[j]).ratio() if na[i] and nb[j] else 0.0
    S = np.zeros((n + 1, m + 1))
    S[:, 0] = np.arange(n + 1) * GAP
    S[0, :] = np.arange(m + 1) * GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            ms = sim[i - 1, j - 1] if sim[i - 1, j - 1] >= MIN_SIM else -1.0
            S[i, j] = max(S[i - 1, j - 1] + ms, S[i - 1, j] + GAP, S[i, j - 1] + GAP)
    pair = {}
    i, j = n, m
    while i > 0 and j > 0:
        ms = sim[i - 1, j - 1] if sim[i - 1, j - 1] >= MIN_SIM else -1.0
        if abs(S[i, j] - (S[i - 1, j - 1] + ms)) < 1e-9 and ms > 0:
            pair[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif abs(S[i, j] - (S[i - 1, j] + GAP)) < 1e-9:
            i -= 1
        else:
            j -= 1
    offsets = [round(b[j]["s"] - a[i]["s"], 3) for i, j in pair.items()]  # measured time minus caption time, before the caption times are replaced
    out = [dict(x) for x in a]
    for i, j in pair.items():
        out[i]["s"], out[i]["e"], out[i]["p"] = round(b[j]["s"], 3), round(b[j]["e"], 3), max(out[i].get("p", 0.5), b[j].get("p", 0.7))
    keys = sorted(pair)
    for gi, gj in zip([-1] + keys, keys + [n]):          # unmatched run between two matched anchors: spread evenly inside the gap
        run = list(range(gi + 1, gj))
        if not run:
            continue
        lo = out[gi]["e"] if gi >= 0 else (out[run[0]]["s"] if gj >= n else min(out[run[0]]["s"], out[gj]["s"] - 0.3 * len(run)))
        hi = out[gj]["s"] if gj < n else lo + 0.3 * len(run)
        hi = max(hi, lo + 0.12 * len(run))
        step = (hi - lo) / len(run)
        for k, r in enumerate(run):
            out[r]["s"], out[r]["e"] = round(lo + k * step, 3), round(lo + (k + 1) * step - 0.02, 3)
    for k in range(len(out) - 1):                         # monotone, no overlap
        out[k + 1]["s"] = max(out[k + 1]["s"], out[k]["s"])
        if out[k]["e"] > out[k + 1]["s"]:
            out[k]["e"] = max(out[k]["s"] + 0.05, out[k + 1]["s"])
    return out, {"matched": round(len(pair) / n, 3), "n": n, "offsets": offsets}


def _envelope(x, sr, hop=0.01):
    k = int(hop * sr)
    m = len(x) // k
    f = np.asarray(x[:m * k], dtype="float64").reshape(m, k)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    return db, hop


def sync_report(words, x, sr, t0=0.0, max_lag=0.8):
    """How well do the word times sit on the speech in the audio x (samples starting at source time t0)? Tries shifts -max_lag..+max_lag (10 ms steps) and
    scores the share of word STARTS that fall on speech energy. -> {"lag": best shift (s) to ADD to word times, "gain": improvement in start-on-speech share,
    "silent_starts": share of word starts in silence at lag 0, "silent_after": same after the shift}."""
    db, hop = _envelope(x, sr)
    if not len(db) or not words:
        return {"lag": 0.0, "gain": 0.0, "silent_starts": None, "silent_after": None, "assessable": False}
    thr = max(np.percentile(db, 10) + 12.0, -50.0)
    speech = db >= thr
    if np.percentile(db, 90) - np.percentile(db, 10) < 12.0:  # loud constant background (game/music mix): the envelope cannot tell speech from noise, so do not pretend to measure
        return {"lag": 0.0, "gain": 0.0, "silent_starts": None, "silent_after": None, "assessable": False}

    def on_speech(shift):
        hits = tot = 0
        for w in words:
            k = int((w["s"] + shift - t0) / hop)
            if 0 <= k < len(speech) - 3:
                tot += 1
                hits += bool(speech[k:k + 4].any())     # onset: speech within 40 ms after the word start
        return hits / tot if tot else 0.0
    base = on_speech(0.0)
    best, lag = base, 0.0
    for sh in np.arange(-max_lag, max_lag + 1e-9, 0.01):
        sc = on_speech(float(sh))
        if sc > best + 1e-9 or (abs(sc - best) < 1e-9 and abs(sh) < abs(lag)):
            best, lag = sc, float(sh)
    return {"lag": round(lag, 2), "gain": round(best - base, 3), "silent_starts": round(1 - base, 3), "silent_after": round(1 - best, 3), "assessable": True}


def shift(words, lag):
    return [{**w, "s": round(w["s"] + lag, 3), "e": round(w["e"] + lag, 3)} for w in words]


def respace(words, x, sr, t0=0.0, group_gap=0.5, merge=0.2, min_run=0.12):
    """No-ASR fallback for caption words with synthetic spacing (YouTube Hindi auto-captions space words evenly, ~160 ms apart). Words are grouped where their
    times jump (> group_gap), each group may use the voiced audio between its own start (-0.4 s) and the next group's start, and its words are placed along
    that voiced time (silences skipped) in proportion to their letter count. -> new word list (src 'yt+env'). Words in a window with no speech keep their times.
    Honest limit: any loud voice counts as speech (game NPCs, the streamer's own game audio), so use it when Whisper cannot hear the speech either."""
    if not words:
        return []
    db, hop = _envelope(x, sr)
    if not len(db):
        return [dict(w) for w in words]
    thr = max(np.percentile(db, 10) + 12.0, -50.0)
    sp = db >= thr
    runs, a = [], None
    for k, v in enumerate(list(sp) + [False]):
        if v and a is None:
            a = k
        elif not v and a is not None:
            runs.append([a * hop + t0, k * hop + t0])
            a = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < merge:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if r[1] - r[0] >= min_run]
    toks = split_tokens(words)
    groups, cur = [], [toks[0]]
    for p, q in zip(toks, toks[1:]):
        if q["s"] - p["s"] > group_gap and q["s"] - p["e"] > 0.2:
            groups.append(cur)
            cur = []
        cur.append(q)
    groups.append(cur)
    out = []
    for gi, g in enumerate(groups):
        lo = g[0]["s"] - 0.4
        hi = groups[gi + 1][0]["s"] - 0.05 if gi + 1 < len(groups) else g[-1]["e"] + 2.0
        voiced = [[max(r[0], lo), min(r[1], hi)] for r in merged if r[1] > lo and r[0] < hi]
        voiced = [r for r in voiced if r[1] - r[0] >= min_run]
        total = sum(r[1] - r[0] for r in voiced)
        if not voiced or total < 0.15 * len(g):
            out += [dict(w) for w in g]
            continue
        wt = np.array([max(2, len(norm(w["w"]))) for w in g], dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(wt) / wt.sum()]) * total

        def at(u):            # position u (s of voiced time) -> source time
            for r in voiced:
                d = r[1] - r[0]
                if u <= d + 1e-9:
                    return r[0] + u
                u -= d
            return voiced[-1][1]
        for k, w in enumerate(g):
            out.append({**w, "s": round(at(cum[k]), 3), "e": round(max(at(cum[k + 1]) - 0.02, at(cum[k]) + 0.05), 3), "src": "yt+env"})
    return out
