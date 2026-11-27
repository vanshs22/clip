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
