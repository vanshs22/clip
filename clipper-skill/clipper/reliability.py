"""Is this stretch of transcript text worth judging, captioning or cutting on? Real finding: Whisper `small` on noisy Hindi gameplay printed "ये ये ये ये ..." and
"GAMEPLAY GAMEPLAY ..." for whole minutes; every score built on that text was noise. This module says so, per window, with reasons; the judge then goes frames-first
and automatic captions are withheld until the words are trusted (or the user fixes them). Pure functions, no models."""
import re

NORM = re.compile(r"[^\w]+", re.U)
MAX_WPS = 5.5          # sustained speech above this is not a person (fast speakers peak near 4-5 words/s)
MIN_MEAN_P = 0.45      # mean word probability below this: the recogniser was guessing
MAX_REPEAT = 0.25      # share of words equal to the word before them
MAX_BROKEN = 0.04      # share of words containing U+FFFD
MIN_DISTINCT = 0.35    # distinct words / words, on windows of 20+ words
DEVA = re.compile(r"[ऀ-ॿ]")


def _n(w):
    return NORM.sub("", w["w"].lower())


def window_reliability(words, t0, t1):
    """-> {"unreliable": bool, "reasons": [str], "words": n, "metrics": {...}} for words that START in [t0, t1). No words = nothing to distrust (reliable=True, words=0)."""
    ws = [w for w in words if t0 <= w["s"] < t1]
    n = len(ws)
    if n == 0:
        return {"unreliable": False, "reasons": [], "words": 0, "metrics": {}}
    toks = [_n(w) for w in ws]
    rep = sum(1 for i in range(1, n) if toks[i] and toks[i] == toks[i - 1]) / n
    distinct = len(set(toks)) / n
    mean_p = sum(w.get("p", 1.0) for w in ws) / n
    wps = n / max(1.0, t1 - t0)
    loops = sum(1 for w in ws if w.get("lc"))
    broken = sum(1 for w in ws if "\ufffd" in w["w"]) / n            # byte-level tokens cut in half by the decoder print as U+FFFD: the recogniser lost the word
    bigrams = [(toks[i], toks[i + 1]) for i in range(n - 1)]
    bigram_rep = max((bigrams.count(b) for b in set(bigrams)), default=0)  # "पुलिस समने पुलिस समने पुलिस समने": a two-word loop the single-word check misses
    run = best = 0                                                       # back-to-back repeats of one two-word phrase ("पुलिस समने पुलिस समने ..."): a loop. The same phrase spread over a quarrel is speech
    for i in range(n - 3):
        run = run + 1 if toks[i] and (toks[i], toks[i + 1]) == (toks[i + 2], toks[i + 3]) else 0
        best = max(best, run)
    why = []
    if loops:
        why.append(f"{loops} recogniser loop(s) were cut from this stretch")
    if broken > MAX_BROKEN:
        why.append(f"{broken:.0%} of the words are broken characters (U+FFFD)")
    if n >= 12 and (best >= 2 or (bigram_rep >= 4 and mean_p < 0.6)):
        why.append(f"a two-word phrase repeats {max(bigram_rep, best + 1)} times")
    if rep > MAX_REPEAT:
        why.append(f"{rep:.0%} of words repeat the word before them")
    if n >= 20 and distinct < MIN_DISTINCT:
        why.append(f"only {distinct:.0%} of the words are distinct")
    if mean_p < MIN_MEAN_P:
        why.append(f"mean word confidence {mean_p:.2f} < {MIN_MEAN_P}")
    if n >= 15 and wps > MAX_WPS:
        why.append(f"{wps:.1f} words/s is not human speech")
    deva = sum(1 for w in ws if DEVA.search(w["w"])) / n
    return {"unreliable": bool(why), "reasons": why, "words": n, "metrics": {"broken": round(broken, 2), "bigram_repeat": bigram_rep, "repeat": round(rep, 2), "distinct": round(distinct, 2), "mean_p": round(mean_p, 2), "wps": round(wps, 2), "devanagari": round(deva, 2)}}
