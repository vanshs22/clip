"""Regression tests for cut quality and moment finding (plan phase 0/1). Pure logic: no ffmpeg, no models, no network.
Each test pins one bug found by reading the code; they failed before the fix."""
import numpy as np
from clipper import boundaries as B, edges, live, score, signals as S
from tests.synth import words


def _punchline():
    ws = words(["So I asked the barista for the secret ingredient.", ("Honestly just more sugar.", 6.0), "Anyway moving on to something else completely different today."])
    end = ws[[w["w"] for w in ws].index("sugar.")]["e"]
    return ws, end


def test_low_float_reaction_noise_does_not_extend_the_tail():
    """PANNs gives probabilities. Background 0.03 is not laughter; it used to count as truthy and add ~6 s of dead tail to every clip."""
    ws, end = _punchline()
    base = B.refine(ws, 0, 7, min_s=0)["final_end"]
    noisy = B.refine(ws, 0, 7, min_s=0, reaction=[0.03] * 200)["final_end"]
    assert noisy == base, (noisy, base)


def test_real_float_laughter_still_extends_the_tail():
    ws, end = _punchline()
    laugh = [0.03] * 200
    for t in range(int(end), int(end) + 4):
        laugh[t] = 0.9
    c = B.refine(ws, 0, 7, min_s=0, reaction=laugh)
    assert c["final_end"] >= int(end) + 3 and c["final_end"] < ws[-9]["s"]


def test_multiword_hype_phrases_and_split_laughs_score():
    for phrase in ("oh my god that was it.", "no way that happened.", "ha ha ha that was funny."):
        control = " ".join(["the"] * len(phrase.split())) + "."
        got, base = sum(S.text_series(words([phrase]), 10)), sum(S.text_series(words([control]), 10))
        assert got > base + 1.5, (phrase, got, base)


def test_merge_events_keeps_the_time_of_the_strongest_event():
    m = live.merge_events([{"pts": 100, "kind": "chat", "x": 5}, {"pts": 130, "kind": "audio", "x": 9}])
    assert len(m) == 1 and m[0]["peak_t"] == 130


def test_live_candidate_is_one_moment_not_the_whole_180s_window():
    sents = [f"This is sentence number {i} about the game." for i in range(60)]
    ws = words(sents, pause=0.2)
    dur = ws[-1]["e"] + 1
    ev = live.merge_events([{"pts": 120, "kind": "chat", "x": 9}])
    c = score.live_candidates(ws, dur, ev)[0]
    assert c["final_end"] - c["final_start"] <= B.MAX_S + 1, c["final_end"] - c["final_start"]
    assert c["final_start"] <= 120 <= c["final_end"], "the clip must contain the moment that was flagged"


# ------------------------------------------------------------ audio-verified edges (the word-timestamp is a claim; the waveform is the proof)
SR = 16000


def _burst(total=4.0, a=1.0, b=2.0, noise=0.002):
    rng = np.random.default_rng(1)
    x = rng.normal(0, noise, int(total * SR)).astype("float32")
    n = int((b - a) * SR)
    x[int(a * SR):int(a * SR) + n] += (0.2 * np.sin(2 * np.pi * 180 * np.arange(n) / SR) * rng.uniform(0.6, 1, n)).astype("float32")
    return x


def test_start_edge_moves_back_to_the_real_onset():
    x = _burst()
    t, flag = edges.snap_start(x, SR, 1.12)  # Whisper stamped the word 120 ms late
    assert 0.9 <= t <= 1.0, t
    assert flag is None


def test_end_edge_moves_out_to_the_real_offset():
    x = _burst()
    t, flag = edges.snap_end(x, SR, 1.88)  # Whisper stamped the end 120 ms early: the last syllable would be cut
    assert 2.0 <= t <= 2.2, t
    assert flag is None


def test_edges_in_silence_do_not_move():
    x = _burst()
    assert edges.snap_start(x, SR, 0.6)[0] == 0.6
    assert edges.snap_end(x, SR, 3.0)[0] == 3.0


def test_edge_that_stays_inside_continuous_speech_is_flagged():
    x = _burst(total=5.0, a=1.0, b=4.5)
    t, flag = edges.snap_end(x, SR, 2.0)
    assert flag == "cut_in_speech" and t <= 2.0 + edges.MAX_MOVE + 1e-6


def test_edge_energy_metric_flags_a_cut_word():
    x = _burst()
    assert edges.speech_at_edge(x, SR, 1.5, "end")      # clip ends in the middle of speech
    assert not edges.speech_at_edge(x, SR, 3.0, "end")  # clip ends in silence


# ------------------------------------------------------------ chat edits: sentence-based extend / complete, locked bounds, multilingual ends
def test_sentence_edits_extend_complete_and_shorten():
    from clipper import job as J
    ws = words(["First idea is here now.", "Second part follows right after.", "Why did that happen?", ("Because nobody planned for it at all.", 0.5), "Next topic is unrelated."])
    c = {"final_words": [0, 4], "final_start": 0.0, "final_end": 3.0}
    J._by_sentence(c, ws, {"end_sentences": 1})
    assert ws[c["final_words"][1]]["w"] == "right" or ws[c["final_words"][1]]["w"].endswith("after.")
    c2 = {"final_words": [0, 9]}  # ends on the question "Why did that happen?"
    J._by_sentence(c2, ws, {"complete": True})
    assert ws[c2["final_words"][1]]["w"] == "all."  # the answer is included
    J._by_sentence(c2, ws, {"end_sentences": -1, "start_sentences": 1})
    assert ws[c2["final_words"][0]]["w"] == "Second" and ws[c2["final_words"][1]]["w"] == "happen?"


def test_cjk_and_arabic_sentence_ends_are_recognised():
    for end in ("这是什么。", "你好吗？", "ما هذا؟", "यह क्या है।"):
        assert B.END.search(end), end
    assert B.QUESTION.search("你好吗？") and B.QUESTION.search("ما هذا؟") and not B.QUESTION.search("done.")


def test_vocab_prompt_and_chat_tokens():
    from clipper import transcribe as T
    chat = [{"m": "KEKW so funny"}] * 4 + [{"m": "ok lol"}]
    assert T.chat_tokens(chat) == ["KEKW"]
    p = T.vocab_prompt("Elden Ring boss run", "xQc", ["KEKW"])
    assert "xQc" in p and "Elden" in p and "KEKW" in p and len(p) <= 220


# ------------------------------------------------------------ finder: local evidence, judge edge checks, ranking, event discount
def test_zscore_local_separates_a_real_spike_from_a_dull_hour():
    flat = [10.0 + (i % 3) * 0.1 for i in range(1200)]
    spike = list(flat)
    spike[600] = 40.0
    assert max(S.zscore_local(flat)) < 3.0
    assert S.zscore_local(spike)[600] > 10


def test_candidates_report_evidence_and_weak_evidence():
    ws = words([f"This is plain sentence number {i} about nothing special." for i in range(40)], pause=0.3)
    d = int(ws[-1]["e"]) + 1
    audio = [60.0 + (i % 3) * 0.1 for i in range(d + 1)]  # nothing happens
    cs = score.candidates(ws, d, {"audio": audio, "speech": S.text_series(ws, d)}, "podcast")
    assert cs and all("evidence" in c and "weak_evidence" in c for c in cs)
    assert all(c["weak_evidence"] for c in cs), [c["evidence"] for c in cs][:5]


def test_judge_end_ok_false_adds_the_finishing_sentence_and_unjudged_events_are_not_discounted():
    from clipper import judge as JG
    ws = words(["Setup sentence right here.", "Here is the claim being made.", ("And here is the payoff it needed.", 0.4), "Unrelated closing remark."])
    a, b = 0, 11  # clip currently ends after the claim
    cut = B.refine(ws, a, b - 5)
    c = {**cut, "kind": "speech", "score": 0.5, "peak": 3, "hook": 0.3}
    ev = {"kind": "event", "core_words": [0, 0], "final_words": [0, 0], "core_start": 50, "core_end": 54, "final_start": 50, "final_end": 62, "text": "", "issues": [], "boundary_quality": 1.0,
          "score": 0.5, "peak": 52, "hook": 0.5}
    j = {"hook": 7, "payoff": 7, "emotion": 7, "value": 7, "shareability": 7, "end_ok": False}
    before = c["final_end"]
    top, rep = JG.select(ws, [c, ev], 2, {JG.key(c): j})
    clip = next(x for x in top if x.get("kind") != "event")
    assert clip["final_end"] > before and clip.get("judge_fixed_edges")
    assert next(x for x in top if x.get("kind") == "event")["final_score"] == 0.5


def test_judge_order_validation_and_blend():
    from clipper import judge as JG
    pk = {"candidates": [{"key": "a"}, {"key": "b"}, {"key": "c"}]}
    assert JG.validate_order({"order": ["b", "a"]}, pk) == (["b", "a"], [])
    assert JG.validate_order({"order": ["b", "zzz"]}, pk)[1] and JG.validate_order({"order": ["a", "a"]}, pk)[1] and JG.validate_order({"order": ["a"]}, pk)[1]
    out = JG.apply_order({"a": 0.60, "b": 0.58, "c": 0.9}, ["b", "a"])
    assert out["b"] > out["a"] and out["c"] == 0.9  # ranking breaks the near-tie; unranked keys are untouched


def test_event_window_never_cuts_a_spoken_word_or_sentence():
    ws = words(["Watch this now.", ("No way he actually did that!", 3.0), "Okay moving on."], t=10.0)
    s_, e_, issues = B.snap_event(ws, ws[4]["s"] + 0.1, ws[6]["e"] - 0.1, 60.0)  # both cuts land inside spoken words
    assert s_ <= ws[3]["s"] + 1e-6 and e_ >= ws[8]["e"], (s_, e_)
    assert "truncates_word" not in issues


# ------------------------------------------------------------ look: real text measurement, karaoke sync, hook wrap, safe zones, platform
def _cap_words(text, wd=0.3, gap=0.1):
    return words([text], wd=wd, gap=gap)


def test_captions_are_measured_in_the_real_font_and_never_overflow():
    from clipper import captions as C
    p = C.style("bold_pop")
    ws = _cap_words("WHICH ENTERTAINMENT COMPANIES ANNOUNCED INTERNATIONAL PARTNERSHIPS YESTERDAY MORNING")
    assert C.overflow(ws, p) == 0
    for ch in C.chunks(ws, p):
        assert C.text_width(" ".join(x["w"] for x in ch), p, p["size"]) <= C.W - 160
    assert C.overflow(_cap_words("SUPERCALIFRAGILISTICEXPIALIDOCIOUSSUPERCALIFRAGILISTIC"), p) == 1  # one unbreakable word: reported, not hidden


def test_karaoke_sweep_covers_the_pauses_so_it_stays_in_sync():
    from clipper import captions as C
    ws = words(["one two three four."], wd=0.3, gap=0.5)  # long gaps between words
    ass = C.build(ws, 0.0, "karaoke")
    ks = [int(x) for x in __import__("re").findall(r"\\kf(\d+)", ass)]
    span = ws[-1]["e"] - ws[0]["s"]
    assert abs(sum(ks) / 100 - span) < 0.06, (ks, span)


def test_hook_wraps_and_shrinks_instead_of_truncating():
    from clipper import captions as C
    ls, fs = C.hook_lines("He quit his job to build this and nobody believed him until the very last day")
    assert "BELIEVED" in " ".join(ls) and "DAY" in " ".join(ls) and fs < 84
    ls, fs = C.hook_lines("short hook")
    assert ls == ["SHORT HOOK"] and fs == 84
    ls, _ = C.hook_lines("word " * 80)
    assert ls[-1].endswith("…")


def test_safe_zone_lifts_low_presets_and_platform_limits():
    from clipper import captions as C, platforms as P
    ws = _cap_words("This sits low in the frame today.")
    low = C.build(ws, 0.0, "cinematic")
    safe = C.build(ws, 0.0, "cinematic", safe=P.get("universal")["safe"])
    mv = lambda a: int(__import__("re").search(r"Style: Default,.*?,(\d+),1\n", a).group(1))
    assert mv(low) == 250 and mv(safe) >= 480
    assert P.get("nonsense") == P.PLATFORMS["universal"] and P.get("none")["safe"] is None
    assert P.hashtags("The biggest comeback ever", "story", "shorts")[0] == "#shorts"


def test_low_res_warning_only_when_really_stretched():
    from clipper import render as R_
    assert 1920 / 1080 < R_.LOW_RES_UP < 1920 / 720
