"""Multimodal fusion -> ranked, boundary-refined, de-duplicated candidates."""
import re
from . import boundaries as B
from .signals import box, zscore_local
from .util import percentile_rank

# speech, visual, audio, chat, events (PANNs), ocr; hook is added after boundaries. Renormalised over the signals that exist.
PROFILES = {  # "heat" = YouTube most-replayed heatmap. Weights are configurable starting points, benchmarked in golden/, NOT proven constants
    "podcast":   {"speech": .40, "visual": .05, "audio": .15, "chat": .20, "events": .15, "ocr": .00, "heat": .05, "clips": 0.05, "comments": 0.05, "layout": "fill"},
    "interview": {"speech": .40, "visual": .05, "audio": .20, "chat": .15, "events": .10, "ocr": .00, "heat": .05, "clips": 0.05, "comments": 0.05, "layout": "fill"},
    "gaming":    {"speech": .15, "visual": .25, "audio": .20, "chat": .20, "events": .10, "ocr": .10, "heat": .05, "clips": 0.15, "comments": 0.20, "layout": "fit"},
    "irl":       {"speech": .25, "visual": .20, "audio": .15, "chat": .20, "events": .15, "ocr": .05, "heat": .05, "clips": 0.15, "comments": 0.15, "layout": "fill"},
    "comedy":    {"speech": .30, "visual": .05, "audio": .20, "chat": .15, "events": .30, "ocr": .00, "heat": .05, "clips": .15, "comments": 0.15, "layout": "fill"},
    "sports":    {"speech": .15, "visual": .20, "audio": .25, "chat": .15, "events": .10, "ocr": .15, "heat": .05, "clips": 0.15, "comments": 0.15, "layout": "fit"},
    "auto":      {"speech": .25, "visual": .15, "audio": .15, "chat": .20, "events": .15, "ocr": .10, "heat": .05, "clips": 0.15, "comments": 0.15, "layout": "fill"},
}
def _load_weights(path=None):
    """CLIPPER_WEIGHTS=weights.json ({profile: {signal: w}}, written by scripts/fit_weights.py) overrides the hand-set weights profile by profile.
    Unknown profiles/signals and non-numbers are ignored; the hand-set numbers stay the fallback."""
    import json, os
    path = path or os.environ.get("CLIPPER_WEIGHTS")
    try:
        w = json.load(open(path)) if path else {}
    except (OSError, ValueError):
        return
    for prof, ws in (w.items() if isinstance(w, dict) else ()):
        if prof in PROFILES and isinstance(ws, dict):
            PROFILES[prof].update({k: float(v) for k, v in ws.items() if k in PROFILES[prof] and k != "layout" and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0})


_load_weights()
# Tighter 'dense' core windows: +2/3 stories on the synthetic set (exact boundaries) but MIXED on 4 real scenes (panel2 and bk recall fell, ch rose).
# Off by default until it is measured on more human-labelled real video; enable with CLIPPER_DENSE_CORE=1.
DENSE_CORE = __import__('os').environ.get('CLIPPER_DENSE_CORE', '').lower() in ('1', 'true', 'yes')
HOOK_W = 0.10
WEAK_Z = 3.0   # below this the best signal is within ordinary variation of its own baseline: say so to the judge instead of ranking it as a highlight
# Hook openers / curiosity words in English, Spanish, Portuguese, French, German and Italian (no language detection needed: a lexical match in any of them counts).
# Language-independent cues (digits, ?, !) are scored separately. Other languages fall back to those cues + the judge's hook score.
HOOK = re.compile(r"^(\W*[¿¡]?)(why|how|what|who|when|nobody|never|everyone|everybody|stop|don'?t|the (best|worst|biggest|only|first|last|real|one)|i (can'?t|never|thought|was|just)|you (won'?t|have to|need|should|are|can'?t|never)|"
                  r"this (is|was|changed)|here'?s|imagine|listen|look|wait|guess|if you|watch|\d|"
                  r"por ?qu[eé]|c[oó]mo|qu[eé]|qui[eé]n|nadie|nunca|todos|todo el mundo|para|mira|escucha|imagina|espera|esto es|el (mejor|peor|[uú]nico)|"
                  r"por ?que|como|quem|ningu[eé]m|nunca|todo mundo|olha|escuta|imagina|espera|isso [eé]|o (melhor|pior|[uú]nico)|"
                  r"pourquoi|comment|qui|personne|jamais|tout le monde|regarde|[eé]coute|imagine|attends|voici|le (meilleur|pire|seul)|"
                  r"warum|wie|was|wer|niemand|nie|jeder|schau|h[oö]r|stell dir vor|warte|das ist|der (beste|schlechteste|einzige)|"
                  r"perch[eé]|come|chi|nessuno|mai|tutti|guarda|ascolta|immagina|aspetta|questo [eè]|il (migliore|peggiore|solo))\b", re.I)
GAP = re.compile(r"\b(secret|truth|mistake|wrong|reason|turns out|nobody (knows|tells|talks)|you won'?t believe|changed everything|the (only|real) (way|reason)|what happened|never (seen|heard|told)|"
                 r"biggest|worst|best|insane|crazy|unbelievable|shocking|illegal|banned|fired|died|lost|won|"
                 r"secreto|verdad|error|incre[ií]ble|loco|locura|ilegal|prohibido|mejor|peor|segredo|verdade|erro|inacredit[aá]vel|maluco|loucura|"
                 r"secret|v[eé]rit[eé]|erreur|incroyable|fou|dingue|interdit|meilleur|pire|geheimnis|wahrheit|fehler|unglaublich|verr[uü]ckt|verboten|beste|schlimmste|"
                 r"segreto|verit[aà]|errore|incredibile|pazzo|vietato|migliore|peggiore)\b", re.I)
OPEN_WEAK = re.compile(r"^(\W*)(um+|uh+|eh+|so|and|but|well|okay|yeah|like|anyway|then|because|"
                       r"pues|bueno|entonces|y|pero|porque|o sea|vale|ent[aã]o|e|mas|tipo|[eé]|alors|et|mais|donc|bon|ben|euh|also|und|aber|dann|weil|naja|[aä]h+|allora|e|ma|quindi|cio[eè]|boh)\b", re.I)


def clip_count(duration, pinned=0):
    """How many clips a source deserves. A pinned number (`--clips N`) is always respected. Otherwise it follows the length (more video, more moments): one clip per
    ~5 minutes plus 2, between 3 and 40. A 108-minute stream gets 23; a 10-minute talk 4; a 3-minute clip 3."""
    if pinned and int(pinned) > 0:
        return int(pinned)
    return max(3, min(40, int(duration // 300) + 2))


def hook_score(text):
    """Local estimate of the first-3-seconds hook (the model's judgment replaces it in the final score): a direct question/claim/number/curiosity
    gap in the first sentence, a first sentence of a speakable length; penalised if the clip opens on a filler or a dangling conjunction.
    English-only lexicon: for other languages this is near-neutral and the judge's hook score matters more."""
    first = re.split(r"(?<=[.?!])\s", text.strip(), maxsplit=1)[0]
    n = len(first.split())
    s = (0.35 * bool(HOOK.search(first)) + 0.25 * bool(GAP.search(first)) + 0.15 * ("?" in first or "!" in first) + 0.15 * bool(re.search(r"\d", first))
         + 0.1 * (4 <= n <= 20))
    if OPEN_WEAK.search(first):
        s *= 0.5
    return round(min(1.0, s), 3)


def auto_profile(words, duration, sig):
    """Pick a scoring profile from the content: little speech + lots of visual activity -> gaming; talk-dominated -> podcast."""
    spoken = len({int(w["s"]) for w in words}) / max(1.0, duration)
    vis = sig.get("visual") or []
    active = (sum(1 for x in vis if x > 1.0) / max(1, len(vis))) if vis else 0
    if spoken < 0.25:
        return "gaming" if active > 0.2 else "auto"
    return "podcast" if spoken > 0.5 else "irl"


def _dense_core(words, sents, ws, comb, t):
    """The fused window is ~20 s wide but the moment is usually 6-15 s of it. Keep the contiguous run of sentences around the peak whose
    mean fused score is above the window's median (sentences carrying the evidence); fall back to the whole window if that leaves too little."""
    ks = sorted({B._sent_of(sents, i) for i in ws})
    per = {}
    for k in ks:
        a, b = sents[k]
        lo, hi = int(words[a]["s"]), int(words[b]["e"]) + 1
        seg = comb[max(0, lo):min(len(comb), hi + 1)]
        per[k] = sum(seg) / len(seg) if seg else 0.0
    if len(ks) < 3:
        return ws
    med = sorted(per.values())[len(per) // 2]
    peak_k = min(ks, key=lambda k: abs((words[sents[k][0]]["s"] + words[sents[k][1]]["e"]) / 2 - t))
    lo = hi = peak_k
    while lo - 1 in per and per[lo - 1] >= med:
        lo -= 1
    while hi + 1 in per and per[hi + 1] >= med:
        hi += 1
    core = [i for i in ws if lo <= B._sent_of(sents, i) <= hi]
    return core if len(core) >= 8 else ws


def _refine_peak(t, series, radius=10):
    """The fused score is smoothed over ~20 s, so its maximum can sit several seconds off the real event. Move to the strongest RAW sample
    (rank-normalised across the available series) within `radius` s."""
    best, bt = -1.0, t
    ranks = [percentile_rank(v) for v in series.values() if v and any(v)]
    for k in range(max(0, int(t) - radius), min(len(ranks[0]) if ranks else 0, int(t) + radius + 1)):
        sc = sum(r[k] for r in ranks)
        if sc > best:
            best, bt = sc, k
    return bt


SETUP_S, SETTLE_DB, SETTLE_S, REACT_CAP_S, BREATHE_S = 3.0, 3.0, 1, 8.0, 2.5   # reaction-span rules (hubpost-clipper's numbers): setup before the peak, level back within 3 dB, cap 8 s, breathe 2.5 s


def reaction_window(audio, t, duration, cuts=None):
    """Start/end of a loud moment at second t (audio = per-second level in dB): start SETUP_S before the peak (or at a scene cut 2-4 s before it), end when the level has
    settled within SETTLE_DB of its own baseline (median of the 60 s before) for SETTLE_S s, at most REACT_CAP_S after the peak, plus BREATHE_S so the reaction is never cut on
    its tail. -> (start, end). Pure: no media."""
    audio = audio or []
    before = [c for c in (cuts or []) if t - 4 <= c <= t - 2]
    s = max(0.0, before[-1] if before else t - SETUP_S)
    base = 0.0
    if audio:
        lo = audio[max(0, int(t) - 60):max(1, int(t) - 3)] or audio
        base = sorted(lo)[len(lo) // 2]
    end = t + REACT_CAP_S
    for k in range(int(t) + 1, min(len(audio) - SETTLE_S, int(t + REACT_CAP_S) + 1)):
        if all(audio[k + i] <= base + SETTLE_DB for i in range(SETTLE_S)):
            end = k
            break
    return round(s, 2), round(min(end + BREATHE_S, duration), 2)


def _event_clip(t, duration, cuts, audio, win=20):
    """A candidate for a moment WITHOUT usable speech: start at the nearest scene cut before the peak (or 8 s before), end when the audio falls
    back toward its median (or 12 s after). Boundaries are time-based, so these carry no sentence checks."""
    s, e = reaction_window(audio, t, duration, cuts)
    return {"kind": "event", "core_words": [0, 0], "final_words": [0, 0], "core_start": t - 2, "core_end": t + 2, "final_start": round(s, 2),
            "final_end": round(max(e, s + 6), 2), "text": "", "issues": [], "boundary_quality": 1.0}


def candidates(words, duration, series, profile="auto", n=40, win=20, min_sep=25, cuts=None, reaction=None):
    """series: {"speech": [...], "audio": [...], "visual": [...], "chat": [...], "events": [...], "ocr": [...], "heat": [...]} (missing keys are skipped).
    Windows with words become speech clips (sentence-snapped); windows without words become event clips, so a silent highlight is still found."""
    prof = PROFILES.get(profile, PROFILES["auto"])
    n_sec = int(duration) + 1
    fit = lambda v: (list(v) + [0.0] * n_sec)[:n_sec]  # series from different tools differ by a sample or two: pad/trim, never crash
    series = {k: fit(v) for k, v in series.items() if v}
    sig = {k: percentile_rank(box(v, win)) for k, v in series.items() if any(v) and k in prof}
    if not sig:
        return []
    wsum = sum(prof[k] for k in sig)
    comb = [sum(prof[k] * sig[k][i] for k in sig) / wsum for i in range(int(duration) + 1)]
    zloc = {k: zscore_local(v) for k, v in series.items() if any(v) and k in prof and prof[k] > 0}  # how far above its OWN baseline (a dull VOD still has a "top 1%")
    picks, taken = [], []
    for t in sorted(range(len(comb)), key=lambda i: -comb[i]):
        if all(abs(t - u) >= min_sep for u in taken):
            taken.append(t)
            picks.append(t)
        if len(picks) >= n * 2:
            break
    sents, out = (B.sentences(words) if words else []), []
    for t in picks:
        ws = [i for i, w in enumerate(words) if t - win / 2 <= w["s"] <= t + win / 2]
        ws = _dense_core(words, sents, ws, comb, t) if (DENSE_CORE and len(ws) >= 8) else ws
        if len(ws) >= 8:
            c = B.refine_checked(words, ws[0], ws[-1], sents, reaction=reaction)
            h = hook_score(c["text"])
        else:  # (almost) no speech here: an audio/visual/chat/event highlight
            c, h = _event_clip(_refine_peak(t, {k: v for k, v in series.items() if k in prof and prof[k] > 0}), duration, cuts, series.get("audio")), 0.5
            if words:  # a few spoken words ("NO WAY!") must not be cut in half by a time-based window
                s0, e0, iss = B.snap_event(words, c["final_start"], c["final_end"], duration, sents)
                c.update(final_start=s0, final_end=e0, issues=iss, boundary_quality=B.quality(iss))
        zs = {k: z[min(len(z) - 1, t)] for k, z in zloc.items()}
        ev = round(max(zs.values()), 2) if zs else 0.0
        c.update(score=round((1 - HOOK_W) * comb[t] + HOOK_W * h, 4), hook=round(h, 2), peak=t, signals={k: round(sig[k][t], 2) for k in sig},
                 evidence=ev, evidence_z=zs, weak_evidence=ev < WEAK_Z)
        out.append(c)
    return dedupe(sorted(out, key=lambda c: -c["score"]))[:n]


def live_candidates(words, duration, events, cuts=None, win=20):
    """Moments flagged while the stream was running (events.json windows). They get the same boundary refinement as VOD candidates."""
    sents, out = (B.sentences(words) if words else []), []
    for ev in events:
        mid = ev["start"] + (ev["end"] - ev["start"]) * 2 / 3 if ev.get("peak_t") is None else ev["peak_t"]  # no peak: pre-roll is 2/3 of the window
        # the evidence is the moment (about win s around the peak), NOT the whole pre/post window: refine() grows it to a complete thought, bounded
        ws = [i for i, w in enumerate(words) if max(ev["start"], mid - win / 2) <= w["s"] <= min(ev["end"], mid + win / 2)]
        c = B.refine_checked(words, ws[0], ws[-1], sents) if len(ws) >= 8 else _event_clip(mid, duration, cuts, [])
        c.update(score=round(0.55 + 0.25 * ev.get("confidence", 0.5), 4), hook=round(hook_score(c["text"]), 2), peak=int(mid), signals={"live": ev.get("kinds", [])}, live=True)
        out.append(c)
    return out
def iou(a, b):
    i = min(a["final_end"], b["final_end"]) - max(a["final_start"], b["final_start"])
    u = max(a["final_end"], b["final_end"]) - min(a["final_start"], b["final_start"])
    return max(0.0, i) / u if u > 0 else 0.0


def dedupe(cs, thr=0.3):
    """Best-first: drop a clip if it overlaps an already-kept one by IoU >= thr, or shares more than 2 s of footage with it (the viewer would
    hear/see the same seconds twice). Seconds shared are measured on the final windows."""
    keep = []
    for c in cs:
        if all(iou(c, k) < thr and min(c["final_end"], k["final_end"]) - max(c["final_start"], k["final_start"]) <= 2.0 for k in keep):
            keep.append(c)
    return keep
