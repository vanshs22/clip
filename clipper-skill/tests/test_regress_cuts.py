"""Regression tests for cut quality and moment finding (plan phase 0/1). Pure logic: no ffmpeg, no models, no network.
Each test pins one bug found by reading the code; they failed before the fix."""
import json
import numpy as np
import pytest
from pathlib import Path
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
    assert "xQc" in p and "KEKW" in p and "Elden" not in p and len(p) <= 220          # title words are opt-in (CLIPPER_PROMPT_TITLE=1): they got echoed back as loops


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


# ------------------------------------------------------------ scorecard
def _job_dir(tmp_path, critics, clip_extra=None, qc=None):
    import json
    from clipper import job as J
    d = tmp_path / "job1"
    (d / "review" / "critics").mkdir(parents=True)
    (d / "scorecards").mkdir()
    clip = {"id": 1, "final_score": 0.7, "judge": {"hook": 8, "payoff": 8, "emotion": 8, "value": 8, "shareability": 8}, **(clip_extra or {})}
    (d / "plan.json").write_text(json.dumps({"clips": [clip]}))
    (d / "report.json").write_text(json.dumps({"clips": [{"id": 1, **(qc or {"issues": [], "warnings": []})}]}))
    for name, crit, sc, sev in critics:
        fl = [{"severity": sev, "code": "x", "problem": "p"}] if sev else []
        (d / "review" / "critics" / f"{name}.json").write_text(json.dumps({"critic": name, "criterion": crit, "assessment": "automatic", "clips": {"1": {"score": sc, "findings": fl}}}))
    j = type("J", (), {"p": lambda self, *a: d.joinpath(*a)})()
    return j


def test_scorecard_renormalises_over_assessed_groups_and_lists_the_rest(tmp_path):
    from clipper import scorecard as SC
    j = _job_dir(tmp_path, [("cut", "rhythm", 100, None), ("audio", "craft", 80, None)])
    k = SC.compute(j)[0]
    assert k["groups"]["cut_ending"] == 100 and k["groups"]["audio"] == 80 and "retention" in k["not_assessed"]
    assert k["groups"]["moment"] == 80  # judge total of straight 8s
    assert k["composite"] == round((.25 * 100 + .15 * 80 + .15 * 80) / .55) and k["gate"] == "pass"


def test_scorecard_edge_speech_and_blockers_fail_the_gate(tmp_path):
    from clipper import scorecard as SC
    j = _job_dir(tmp_path, [("cut", "rhythm", 100, None)], qc={"issues": [], "warnings": ["edge_speech_end"]})
    k = SC.compute(j)[0]
    assert k["groups"]["cut_ending"] == 80 and "edge_speech_end" in k["warnings"]
    j = _job_dir(tmp_path / "b", [("cut", "rhythm", 75, "blocker")])
    assert SC.compute(j)[0]["gate"] == "fail"


# ------------------------------------------------------------ live: transcription never blocks the monitor loop
def test_async_transcriber_returns_immediately_and_keeps_order():
    import threading, time
    gate = threading.Event()

    class Slow:
        n = 0

        def poll(self, names):
            gate.wait(5)
            Slow.n += 1
            return [{"w": f"w{Slow.n}", "s": float(Slow.n), "e": Slow.n + .5}]

    a = live.AsyncTranscriber(Slow())
    t0 = time.time()
    assert a.poll(["seg_000000.ts"]) == [] and a.poll(["seg_000000.ts"]) == []  # second call while busy: no second pass, no wait
    assert time.time() - t0 < 0.5
    gate.set()
    got = []
    for _ in range(100):
        got += a.poll(["seg_000001.ts"])
        if len(got) >= 2:
            break
        time.sleep(0.05)
    assert [w["w"] for w in got][:2] == ["w1", "w2"] and len({w["w"] for w in got}) == len(got)


# ------------------------------------------------------------ viewer-made clips as a signal
def test_twitch_clips_keeps_only_clips_of_this_vod_with_an_offset():
    from clipper import chat
    calls = []

    def fake(url, body=None, headers=None, timeout=25):
        q = __import__("json").loads(body)["query"]
        calls.append(q)
        if "video(id" in q:
            return {"data": {"video": {"owner": {"login": "somestreamer"}}}}
        return {"data": {"user": {"clips": {"edges": [
            {"node": {"viewCount": 900, "durationSeconds": 28, "videoOffsetSeconds": 1200, "video": {"id": "555"}}},
            {"node": {"viewCount": 50, "durationSeconds": 20, "videoOffsetSeconds": 300, "video": {"id": "999"}}},   # another VOD
            {"node": {"viewCount": 70, "durationSeconds": 20, "videoOffsetSeconds": None, "video": None}}]}}}}   # VOD deleted: no offset

    got = chat.twitch_clips("555", fake)
    assert got == [{"t": 1200.0, "dur": 28.0, "views": 900}] and 'login:"somestreamer"' in calls[1]
    assert chat.twitch_clips("555", lambda *a, **k: {"data": {"video": None}}) == []


def test_clip_series_peaks_at_the_end_of_the_clip_and_scales_with_views():
    s = S.clips_series([{"t": 100, "dur": 30, "views": 10000}, {"t": 400, "dur": 30, "views": 3}], 600)
    assert max(range(len(s)), key=s.__getitem__) in range(112, 124) and s[100 + 18] > 4 * s[400 + 18] > 0 and s[300] == 0


def test_a_clipped_moment_outranks_an_equal_one_nobody_clipped():
    ws = words([f"This is plain sentence number {i} about the game." for i in range(80)], pause=0.3)
    d = int(ws[-1]["e"]) + 1
    flat = [60.0 + (i % 3) * 0.1 for i in range(d + 1)]
    cs = score.candidates(ws, d, {"audio": flat, "speech": S.text_series(ws, d), "clips": S.clips_series([{"t": 150, "dur": 30, "views": 5000}], d)}, "gaming")
    assert abs(cs[0]["peak"] - 160) <= 25, cs[0]["peak"]


# ------------------------------------------------------------ jump-cut tightening: pure time maths
def test_tighten_removes_the_middle_of_long_pauses_only():
    from clipper import extras as X
    ws = [{"w": "a", "s": 1.0, "e": 1.4}, {"w": "b", "s": 1.6, "e": 2.0}, {"w": "c", "s": 5.0, "e": 5.4}, {"w": "d", "s": 5.5, "e": 5.9}]
    rem = X.tighten_plan(ws, 0.5, 6.5)
    assert len(rem) == 1 and 2.0 < rem[0][0] < rem[0][1] < 5.0           # only the 3 s pause; the 0.2 s and 0.1 s gaps stay
    assert abs((5.0 - 2.0) - (rem[0][1] - rem[0][0]) - X.TIGHT_KEEP) < 0.01  # exactly TIGHT_KEEP of the silence is left
    f = X.time_map(rem, 0.5)
    assert f(1.0) == 0.5 and abs(f(5.0) - (f(2.0) + X.TIGHT_KEEP)) < 0.02    # words after the pause move earlier by what was removed
    assert all(f(a) <= f(b) for a, b in zip([1.0, 2.0, 3.0, 5.0, 6.0], [2.0, 3.0, 5.0, 6.0, 6.5]))  # monotone
    assert X.kept_expr(rem, 0.5, 6.5).count("between") == 2
    assert X.tighten_plan(ws[:2] + ws[3:], 0.5, 6.5) == X.tighten_plan(ws[:2] + ws[3:], 0.5, 6.5) and X.tighten_plan(ws[:2], 0.5, 3.0) == []


def test_low_confidence_edge_word_is_reported_to_the_judge_and_the_critic():
    from clipper import judge as JG
    ws = words(["Setup is right here.", "And the payoff arrives now."])
    ws[-1]["p"], ws[0]["p"] = 0.2, 0.9
    c = {**B.refine(ws, 0, len(ws) - 1, min_s=0), "kind": "speech", "score": .5, "peak": 3, "hook": .3}
    item = JG.packet(ws, [c], 1)["candidates"][0]
    assert item["edge_word_confidence"] == [0.9, 0.2]


# ------------------------------------------------------------ benchmark machinery: edge metrics, weight fitting, weight override
def test_bench_edge_metrics_flag_a_cut_word_and_an_unfinished_ending(tmp_path):
    import numpy as np, subprocess
    from clipper import bench
    from clipper.util import ffmpeg
    x = _burst(total=6.0, a=1.0, b=4.0)
    raw = tmp_path / "a.f32"
    raw.write_bytes(x.tobytes())
    wav = tmp_path / "a.wav"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", str(raw), str(wav)], check=True)
    ws = [{"w": "so", "s": 1.0, "e": 1.5, "p": 1}, {"w": "done.", "s": 3.0, "e": 4.0, "p": 1}, {"w": "and", "s": 4.2, "e": 4.4, "p": 1}]
    good = {"final_words": [0, 1], "final_start": 0.9, "final_end": 4.1}    # starts and ends in silence, ends on a full stop
    bad = {"final_words": [0, 2], "final_start": 1.5, "final_end": 3.5}     # both cuts inside the speech burst, last word "and"
    assert bench.edge_metrics(str(wav), [good], ws) == {"word_cut_rate": 0.0, "ending_complete_rate": 1.0, "tail_seconds": 0.1}
    m = bench.edge_metrics(str(wav), [bad], ws)
    assert m["word_cut_rate"] == 1.0 and m["ending_complete_rate"] == 0.0


def test_fit_weights_finds_the_predictive_signal_and_skips_thin_data():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("fw", pathlib.Path(__file__).parents[1] / "scripts" / "fit_weights.py")
    fw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fw)
    import random
    rnd = random.Random(0)
    rows = []
    for _ in range(150):
        lab = rnd.random() < 0.4
        rows.append({"features": {"chat": (0.7 if lab else 0.3) + rnd.uniform(-.2, .2), "audio": rnd.random(), "visual": rnd.random()}, "label": int(lab)})
    w, acc = fw.fit(rows)
    assert w["chat"] > 0.6 and abs(sum(w.values()) - 1) < 0.02 and acc > 0.75
    assert fw.fit(rows[:10]) is None and fw.fit([{**r, "label": 1} for r in rows]) is None


def test_weights_override_changes_only_known_profiles_and_signals(tmp_path):
    import json
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"gaming": {"chat": 0.5, "nonsense": 1, "layout": "x"}, "nope": {"chat": 1}, "irl": {"audio": "bad"}}))
    old = {k: dict(v) for k, v in score.PROFILES.items()}
    try:
        score._load_weights(str(f))
        assert score.PROFILES["gaming"]["chat"] == 0.5 and "nonsense" not in score.PROFILES["gaming"] and score.PROFILES["gaming"]["layout"] == "fit"
        assert score.PROFILES["irl"] == old["irl"] and "nope" not in score.PROFILES
    finally:
        score.PROFILES.update(old)


# ------------------------------------------------------------ review workflow: virality, approvals, design, music
def test_virality_ranks_judged_strong_clips_and_blocks_weak_or_unjudged():
    from clipper import virality as V
    strong = {"id": 1, "final_start": 0, "final_end": 30, "judge": {"hook": 9, "payoff": 9, "emotion": 8, "value": 7, "shareability": 8, "end_ok": True}, "story": {"hook": "h", "payoff": "p", "wow": "a specific retellable wow", "payoff_t": 20.0}, "evidence": 6, "boundary_quality": 1.0, "signals": {"chat": .9}}
    weak_hook = {**strong, "id": 2, "judge": {**strong["judge"], "hook": 3}}
    unjudged = {"id": 3, "final_start": 0, "final_end": 30, "score": 0.95, "evidence": 8, "boundary_quality": 1.0}
    cut_off = {**strong, "id": 4, "issues": ["ends_mid_sentence"]}
    rows = {r["id"]: r for r in V.rank([strong, weak_hook, unjudged, cut_off])}
    assert rows[1]["virality"] >= 80 and rows[1]["advance"]
    assert rows[2]["virality"] < rows[1]["virality"] and any("weak hook" in w for w in rows[2]["why"])
    assert rows[3]["virality"] <= 60 and not rows[3]["advance"]            # the local score alone never advances a clip
    assert not rows[4]["advance"] and rows[4]["blocked_by"] == ["ends_mid_sentence"]


def _review_job(tmp_path, clips):
    import json
    d = tmp_path / "rj"
    d.mkdir()
    (d / "plan.json").write_text(json.dumps({"clips": clips}))
    return type("J", (), {"id": "rj", "p": lambda self, *a: d.joinpath(*a), "opts": {"review": True}})()


def test_approvals_must_go_in_order_and_go_stale_when_the_plan_changes(tmp_path):
    import json
    from clipper import stages as ST
    clips = [{"id": 1, "final_start": 0, "final_end": 30}, {"id": 2, "final_start": 40, "final_end": 70}]
    j = _review_job(tmp_path, clips)
    assert ST.status(j)["stage"] == "clips"
    with pytest.raises(SystemExit, match="next step to approve is 'clips'"):
        ST.approve(j, "captions")
    ST.approve(j, "clips")
    with pytest.raises(SystemExit, match="self-check has not passed"):
        ST.approve(j, "design")
    plan = json.loads(j.p("plan.json").read_text())
    from clipper.util import digest
    j.p("checks.json").write_text(json.dumps({"passed": True, "plan_sig": digest(plan["clips"])}))
    st = ST.approve(j, "design")
    assert st["approved"] == ["clips", "design"] and st["stage"] == "captions"
    plan["clips"][0]["final_end"] = 33.0                                   # the clips changed after the user approved them
    j.p("plan.json").write_text(json.dumps(plan))
    st = ST.status(j)
    assert st["approved"] == [] and st["stage"] == "clips" and "clips" in st["stale"]
    with pytest.raises(SystemExit, match="not approved"):
        ST.require(j, "done")


def test_design_places_a_push_on_the_payoff_zooms_on_new_thoughts_and_stays_sparing():
    from clipper import design as D
    ws = words(["Here is the setup of the whole story.", ("Then a second thought arrives after a pause.", 0.9), ("And a third one follows later on.", 0.8), "So that is the payoff nobody expected."], pause=0.7)
    s, e = ws[0]["s"], ws[-1]["e"] + 0.3
    out = D.propose({"id": 1, "final_start": s, "final_end": e}, ws, "gaming", cat=[])
    kinds = [z["kind"] for z in out["zooms"]]
    assert kinds.count("push") == 1 and out["zooms"][-1]["kind"] == "push" and len(out["zooms"]) <= D.MAX_EVENTS
    assert all(z["t"] >= D.FIRST_FREE for z in out["zooms"]) and out["music"] is None
    clean, errs = D.validate({"zooms": [{"kind": "push", "t": 0.2}, {"kind": "spin", "t": 5}, {"kind": "zoom", "t": 12}]}, 20)
    assert len(errs) == 2 and [z["t"] for z in clean["zooms"]] == [12.0]


def test_music_library_requires_licence_and_picks_by_mood(tmp_path):
    from clipper import music as MU
    d = tmp_path / "lib"
    beds = MU.make_beds(d)
    assert {b["title"] for b in beds} == {"bed_calm", "bed_upbeat", "bed_tense"}
    src = d / "bed_calm.wav"
    with pytest.raises(SystemExit):
        MU.add(src, ["calm"], license="", source="x", d=d)                 # untracked tracks are refused
    with pytest.raises(SystemExit):
        MU.add(src, ["not-a-mood"], license="L", source="x", d=d)
    real = MU.add(src, ["energetic"], 128, "Pixabay Content License", "https://pixabay.com/music/", d=tmp_path / "lib2", title="real")
    assert real["duration"] > 30
    cat = MU.catalog(d) + MU.catalog(tmp_path / "lib2")
    tense = MU.pick({"id": 1, "judge": {"hook_type": "cliffhanger", "emotion": 5}}, "", MU.catalog(d))
    assert tense["title"] == "bed_tense"
    gaming = MU.pick({"id": 2, "judge": {"hook_type": "action", "emotion": 9}}, "gaming", [{**e, "placeholder": False} if e["title"] == "real" else e for e in cat])
    assert gaming["title"] == "real"                                      # a real track beats a placeholder with the same mood match


# ------------------------------------------------------------ niche music scout (metadata only)
NOW = 1_780_000_000.0


def _info(id_, track=None, artist=None, desc="", views=1000, days=3, plat="TikTok", tags=None, uploader="creator"):
    return {"id": id_, "extractor_key": plat, "track": track, "artist": artist, "description": desc, "view_count": views, "timestamp": NOW - days * 86400,
            "webpage_url": f"https://x/{id_}", "tags": tags or [], "uploader": uploader}


def test_scout_reads_tracks_and_credits_filters_old_and_original_sounds():
    from clipper import trends as T
    infos = [_info("a", "Sahara", "Hensonn", views=900_000, tags=["phonk", "gaming"]), _info("b", "Sahara", "Hensonn", views=100_000, plat="YouTube"),
             _info("c", None, None, desc="great clip\nMusic: Kevin MacLeod - Cipher\nfollow me", views=50_000, plat="YouTube"),
             _info("d", "original sound - somecreator", "somecreator"), _info("e", "Old Hit", "Someone", days=60), _info("f", None, None, desc="no credits here"),
             _info("a", "Sahara", "Hensonn", views=900_000)]                                                  # same video twice: counted once
    r = T.aggregate(infos, 30, now=NOW, niche="gaming")
    assert r["videos_scanned"] == 6 and r["dropped_old"] == 1 and r["dropped_original_sound"] == 1 and r["dropped_no_music_info"] == 1
    top, second = r["sounds"][0], r["sounds"][1]
    assert (top["artist"], top["title"], top["uses"], top["views"]) == ("Hensonn", "Sahara", 2, 1_000_000) and top["platforms"] == ["tiktok", "youtube"] and "phonk" in top["tags"]
    assert (second["artist"], second["title"]) == ("Kevin MacLeod", "Cipher")


def test_scout_reports_gaps_per_source_and_never_downloads_audio():
    from clipper import trends as T
    calls = []

    def runner(argv):
        calls.append(argv)
        if "blocked" in argv[-1]:
            return type("R", (), {"stdout": "", "stderr": "ERROR: Sign in to confirm you're not a bot"})()
        return type("R", (), {"stdout": __import__("json").dumps(_info("z", "Song", "Art", days=1)) + "\n", "stderr": ""})()

    import time as _t
    old = _t.time
    _t.time = lambda: NOW
    try:
        rep = T.scout("gaming clips", ["https://tiktok.com/@a", "https://blocked.example/c"], 30, 5, runner=runner)
    finally:
        _t.time = old
    assert "auth_required" in rep["gaps"]["https://blocked.example/c"] and rep["sounds"][0]["title"] == "Song"
    assert all("--skip-download" in c and "-x" not in c and "--extract-audio" not in c for c in calls)
    assert any(c[-1].startswith("ytsearchdate5:") for c in calls)


def test_genre_words_map_to_moods_and_lookalike_queries():
    from clipper import music as MU
    ms, bpm = MU.moods_from("Phonk drift edit, bass boosted")
    assert ms[:2] == ["energetic", "dark"] and bpm[0] >= 120
    assert MU.moods_from("lofi hip hop chill")[0][0] == "calm" and MU.moods_from("no genre words here") == ([], None)
    q = MU.search_queries({"title": "Sahara", "tags": ["phonk", "gaming"]})
    assert q["query"] == "phonk instrumental" and q["links"][0].startswith("https://pixabay.com/music/search/")
    trend = MU.trend_moods({"sounds": [{"title": "x", "tags": ["phonk"], "uses": 9}, {"title": "y", "tags": ["lofi"], "uses": 1}]})
    assert trend[0] == "energetic"
    cat = [{"file": "a", "title": "calm_one", "mood": ["calm"], "license": "L"}, {"file": "b", "title": "hype_one", "mood": ["energetic"], "license": "L"}]
    assert MU.pick({"id": 1}, "", cat, trend)["title"] == "hype_one"                                  # the niche's trend breaks the tie for a clip with no mood of its own
    assert MU.pick({"id": 1}, "", cat, trend, exclude={"hype_one"})["title"] == "calm_one"


# ------------------------------------------------------------ lite scan: pick moments without downloading the video
def test_json3_captions_parse_into_words_and_tags():
    from clipper import lite
    data = {"events": [{"tStartMs": 1000, "segs": [{"utf8": "this"}, {"utf8": " is", "tOffsetMs": 400}, {"utf8": " wild", "tOffsetMs": 900}]},
                       {"tStartMs": 5000, "segs": [{"utf8": "[Laughter]"}]}, {"tStartMs": 6000, "segs": [{"utf8": "\n"}]}]}
    ws, tags = lite.parse_json3(data)
    assert [w["w"] for w in ws] == ["this", "is", "wild"] and ws[0]["s"] == 1.0 and ws[1]["s"] == 1.4 and ws[0]["e"] <= ws[1]["s"]
    assert tags == [(5.0, "Laughter")]


def test_comment_timestamps_become_weighted_moments():
    from clipper import lite
    cm = [{"text": "12:34 this part is insane", "like_count": 900}, {"text": "1:02:03 and here", "like_count": 3}, {"text": "chapter 0:01 intro", "like_count": 5}, {"text": "at 99:99 no", "like_count": 1},
          {"text": "great video", "like_count": 50}]
    ms = dict(lite.comment_moments(cm, 6000))
    assert 754.0 in ms and 3723.0 in ms and ms[754.0] > ms[3723.0] and 1.0 not in ms and len(ms) == 2


def test_windows_follow_comments_and_laughter_and_merge():
    from clipper import lite
    ws = words([f"filler sentence number {i} goes here." for i in range(400)], pause=0.2)
    d = int(ws[-1]["e"]) + 5
    cm = [{"text": f"{int(d * .3) // 60}:{int(d * .3) % 60:02d} lol", "like_count": 5000}] * 3
    wins = lite.pick_windows(ws, [(d * .7, "Laughter")], cm, None, d, 4, "gaming")
    assert wins and all(lite.MIN_W <= b - a <= lite.MAX_W + 0.1 for a, b, _ in wins)
    assert any(a <= d * .3 <= b for a, b, _ in wins), (d * .3, wins)
    assert all(wins[i][1] < wins[i + 1][0] + 2.01 for i in range(len(wins) - 1)) and wins == sorted(wins)


def test_candidates_are_clamped_into_one_section_and_times_map_back():
    from clipper import lite
    secs = [{"i": 0, "o_start": 1000.0, "o_end": 1060.0, "d_start": 0.0, "d_end": 60.0}, {"i": 1, "o_start": 5000.0, "o_end": 5050.0, "d_start": 60.0, "d_end": 110.0}]
    c = {"final_start": 50.0, "final_end": 80.0, "peak": 55}                      # straddles the join; its peak is in section 0
    out = lite.clamp_to_sections([c, {"final_start": 61, "final_end": 64, "peak": 62}], secs)
    assert len(out) == 1 and out[0]["final_end"] == 60.0 and out[0]["section"] == 0  # trimmed to the section; the 3 s sliver is dropped
    assert lite.to_orig(secs, 10.0) == 1010.0 and lite.to_orig(secs, 70.0) == 5010.0 and lite.to_orig(secs, 200.0) is None


def test_recogniser_loops_are_collapsed_and_titles_do_not_prime_whisper():
    from clipper import transcribe as T
    ws = [{"w": w, "s": float(i), "e": i + .5} for i, w in enumerate("ये ये ये ये ये ये no no no GAMEPLAY GAMEPLAY GAMEPLAY GAMEPLAY ok".split())]
    assert [w["w"] for w in T.dedupe_repeats(ws)] == ["ये", "ये", "ये", "no", "no", "no", "GAMEPLAY", "GAMEPLAY", "GAMEPLAY", "ok"]   # a loop is cut to 3, "no no no" survives
    assert T.vocab_prompt("MY FIRST MISSION GAMEPLAY", "Techno Gamerz", ["KEKW"]) == "Techno Gamerz, KEKW"


# ------------------------------------------------------------ transcript reliability (found on real Hindi gameplay: Whisper looped on game audio)
def _looped_words():
    ws = [{"w": "ये", "s": i * 0.3, "e": i * 0.3 + .25, "p": 0.4} for i in range(60)]
    from clipper import transcribe as T
    return T.dedupe_repeats(ws, 3)


def test_reliability_flags_loops_low_confidence_and_inhuman_speed_but_not_normal_speech():
    from clipper import reliability as RL
    bad = _looped_words()
    r = RL.window_reliability(bad, 0, 20)
    assert r["unreliable"] and any("loop" in x or "repeat" in x for x in r["reasons"]), r
    ok = words(["Honestly I did not expect that to work at all.", "Then the whole car just exploded in front of us."], pause=0.4)
    assert not RL.window_reliability(ok, 0, 20)["unreliable"]
    guess = [{**w, "p": 0.2} for w in ok]
    assert RL.window_reliability(guess, 0, 20)["unreliable"]
    fast = [{"w": f"w{i}", "s": i * 0.1, "e": i * 0.1 + .08, "p": 0.9} for i in range(100)]
    assert any("words/s" in x for x in RL.window_reliability(fast, 0, 10)["reasons"])
    assert RL.window_reliability([], 0, 10)["words"] == 0 and not RL.window_reliability([], 0, 10)["unreliable"]


def test_judge_packet_sends_unreliable_text_frames_first():
    from clipper import judge as JG
    bad = _looped_words()
    c = {**B.refine(bad, 0, len(bad) - 1, min_s=0), "kind": "speech", "score": .5, "peak": 5, "hook": .3}
    item = JG.packet(bad, [c], 1)["candidates"][0]
    assert item["frames_first"] is True and item["transcript"]["unreliable"]


def test_devanagari_captions_use_the_bundled_noto_face_and_measure_with_it():
    from clipper import captions as C
    ws = [{"w": w, "s": i * .4, "e": i * .4 + .35} for i, w in enumerate("मैंने देखा कि GTA में गाड़ी उड़ गई".split())]
    ass = C.build(ws, 0.0, "bold_pop")
    assert "Noto Sans Devanagari" in ass and "Poppins" not in ass.split("[Events]")[0].split("Style: Default,")[1].split(",")[0]
    p = {**C.style("bold_pop"), "font": "Noto Sans Devanagari", "upper": False}
    assert C.font_file("Noto Sans Devanagari") and C.text_width("मैंने देखा", p, 80) > 100
    assert "Noto Sans Devanagari" not in C.build([{"w": "plain", "s": 0, "e": .3}], 0.0, "bold_pop")


# ------------------------------------------------------------ judge sees a readable events timeline
def test_events_timeline_reports_unusual_peaks_sounds_and_on_screen_words():
    from clipper import judge as JG
    n = 200
    audio = [10.0 + (i % 5) * 0.2 for i in range(n)]
    audio[120] = 80.0                                   # one real spike
    sig = {"audio": audio, "event_groups": {"gunfire": [0.0] * 100 + [0.0] * 20 + [0.7] + [0.0] * 79, "laughter": [0.1] * n}, "ocr_hits": {"125": ["wasted"], "30": ["victory"]}}
    c = {"final_start": 100.0, "final_end": 140.0}
    ev = JG.events_timeline(c, sig)
    assert any("AUDIO spike" in e and e.startswith("[+20.0s]") for e in ev), ev
    assert any("SOUND: gunfire" in e and "p=0.70" in e for e in ev) and any("ON SCREEN: wasted" in e and e.startswith("[+25.0s]") for e in ev)
    assert not any("victory" in e or "laughter" in e for e in ev)       # outside the window / below threshold
    assert ev == sorted(ev, key=lambda x: float(x[3:x.index("s]")]))
    pk = JG.packet(words(["Some words here to carry the packet."]), [{**B.refine(words(["Some words here to carry the packet."]), 0, 6, min_s=0), "kind": "speech", "score": .5, "peak": 120, "hook": .3, "final_start": 100.0, "final_end": 140.0}], 1, sig=sig)
    assert pk["candidates"][0]["events"]


def test_sound_groups_use_audioset_names():
    assert "Explosion" in S.SOUND_GROUPS["impact"] and "Machine gun" in S.SOUND_GROUPS["gunfire"] and "Tire squeal" in S.SOUND_GROUPS["vehicle"]
    assert S.OCR_WORDS.search("MISSION PASSED") and S.OCR_WORDS.search("you got WASTED")


def test_retranscribe_replaces_only_the_clip_window_and_rechecks_reliability(tmp_path, monkeypatch):
    import json
    from clipper import job as J, transcribe as T
    d = tmp_path / "j"
    d.mkdir()
    bad = [{"w": "ये", "s": 10 + i * .3, "e": 10.25 + i * .3, "p": .3, "lc": 1 if i == 3 else 0} for i in range(40)]
    before, after = [{"w": "intro", "s": 1.0, "e": 1.4, "p": .9}], [{"w": "outro", "s": 40.0, "e": 40.4, "p": .9}]
    (d / "transcript.json").write_text(json.dumps({"words": before + bad + after}))
    (d / "source.json").write_text(json.dumps({"path": "x.mp4"}))
    clip = {"id": 1, "final_start": 9.9, "final_end": 23.0, "final_words": [1, 40], "caption": {"style": None, "edits": {"text": {"2": "x"}}}, "text": "ये " * 40}
    (d / "plan.json").write_text(json.dumps({"clips": [clip]}))
    j = type("J", (), {"p": lambda self, *a: d.joinpath(*a), "invalidate": lambda self, s: None})()
    good = [{"w": w, "s": 10 + i, "e": 10.8 + i, "p": .9} for i, w in enumerate("this is the real sentence that was said here today.".split())]
    monkeypatch.setattr(T, "transcribe_ranges", lambda src, ranges, cache, model, **k: good)
    c = J.retranscribe_clip(j, 1, "medium")
    tr = json.loads((d / "transcript.json").read_text())["words"]
    assert [w["w"] for w in tr if w["s"] < 5] == ["intro"] and [w["w"] for w in tr if w["s"] > 30] == ["outro"]      # outside the window: untouched
    assert c["text"].startswith("this is the real") and not c["transcript"]["unreliable"] and "edits" not in c["caption"]


# ------------------------------------------------------------ more outputs per video: count from length, variants, Part 1/2
def test_clip_count_follows_length_and_respects_a_pinned_number():
    assert [score.clip_count(d) for d in (120, 600, 1800, 6500, 90000)] == [3, 4, 8, 23, 40] and score.clip_count(6500, 5) == 5 and score.clip_count(6500, 0) == 23


def _plan_job(tmp_path, clip, ws):
    import json
    d = tmp_path / "pj"
    d.mkdir(parents=True)
    (d / "transcript.json").write_text(json.dumps({"words": ws}))
    (d / "plan.json").write_text(json.dumps({"clips": [clip]}))
    return d, type("J", (), {"p": lambda self, *a: d.joinpath(*a), "invalidate": lambda self, s: None})()


def test_split_makes_two_parts_at_a_sentence_end_and_variants_get_new_hook_and_style(tmp_path):
    import json
    from clipper import job as J
    ws = words([f"This is sentence number {i} of the long story being told here." for i in range(12)], pause=0.7)
    clip = {"id": 1, "key": "k1", "final_start": ws[0]["s"], "final_end": ws[-1]["e"] + .4, "final_words": [0, len(ws) - 1], "caption": {"style": "hormozi"}, "title": "Story", "zooms": [{"t": 3}]}
    assert clip["final_end"] - clip["final_start"] >= 40
    d, j = _plan_job(tmp_path, clip, ws)
    p1, p2 = J.split_clip(j, 1)
    plan = json.loads((d / "plan.json").read_text())["clips"]
    assert plan[0]["dropped"] and p1["id"] == 2 and p2["id"] == 3 and p1["title"] == "Story (1/2)" and p2["headline"] == "PART 2"
    assert p1["text"].rstrip().endswith("here.") and p2["text"].lstrip().startswith("This is sentence") and p1["final_end"] <= p2["final_start"] + 0.01
    assert abs((p1["final_end"] - p1["final_start"]) - (p2["final_end"] - p2["final_start"])) < 12            # roughly halves
    v = J.add_variant(j, 2, "WAIT FOR THE END")
    assert v["variant_of"] == 2 and v["headline"] == "WAIT FOR THE END" and v["caption"]["style"] not in (None, "hormozi") and v["id"] == 4 and v["key"] != p1["key"]
    short = {"id": 9, "key": "k9", "final_start": 0.0, "final_end": 20.0, "final_words": [0, 5], "caption": {}}
    d2, j2 = _plan_job(tmp_path / "s", short, ws)
    with pytest.raises(SystemExit, match="under 40 s"):
        J.split_clip(j2, 9)


def test_reliability_catches_broken_characters_and_two_word_loops():
    from clipper import reliability as RL
    broken = [{"w": "आप" if i % 6 else "आ�", "s": i * .5, "e": i * .5 + .4, "p": .8} for i in range(30)]
    assert any("broken" in r for r in RL.window_reliability(broken, 0, 15)["reasons"])
    loop = [{"w": w, "s": i * .5, "e": i * .5 + .4, "p": .8} for i, w in enumerate(("पुलिस समने " * 5 + "अब आगे चलते हैं यहाँ से").split())]
    assert any("two-word" in r for r in RL.window_reliability(loop, 0, 12)["reasons"])


def test_reliability_accepts_a_quarrel_that_repeats_a_phrase_between_other_words():
    """Real finding (Lacy IRL stream): 'what do you mean you can't? ... you can't drive you can't tell me' repeats 'you can't' 5x with words between: speech, not a loop."""
    from clipper import reliability as RL
    t = ("convertible because that's a car it's street legal yeah so is a bike you can't drive you can't tell me I can't drive I can't ride my bike while smoking "
         "no what do you mean you can't what do you mean you can't how does my sick can I ride a bike while smoking but like come on game").split()
    ws = [{"w": w, "s": i * .4, "e": i * .4 + .3, "p": .82} for i, w in enumerate(t)]
    assert not RL.window_reliability(ws, 0, 24)["unreliable"]


def test_caption_words_are_remapped_into_the_digest_clock():
    from clipper import lite
    secs = [{"i": 0, "o_start": 100.0, "o_end": 130.0, "d_start": 0.0, "d_end": 30.0}, {"i": 1, "o_start": 500.0, "o_end": 520.0, "d_start": 30.0, "d_end": 50.0}]
    ws = [{"w": "a", "s": 99.0, "e": 99.4}, {"w": "b", "s": 105.0, "e": 105.5}, {"w": "c", "s": 510.0, "e": 510.4}, {"w": "d", "s": 300.0, "e": 300.4}]
    out = lite.remap_words(ws, secs)
    assert [(w["w"], w["s"]) for w in out] == [("b", 5.0), ("c", 40.0)] and all(w["src"] == "yt" for w in out)


def cli_parser():
    """The real argparse parser the CLI builds (main() is interrupted at parse time and hands it over)."""
    import argparse
    from clipper import cli
    captured = {}
    real = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        captured["p"] = self
        raise KeyboardInterrupt
    argparse.ArgumentParser.parse_args = grab
    try:
        cli.main()
    except KeyboardInterrupt:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return captured["p"]


def test_every_review_subcommand_parses_its_job_argument():
    """Found with the real CLI: `stage` and `check` were built by a tuple assignment, so they had no `job` argument and `report` had two."""
    parser = cli_parser()
    for cmd, extra in (("stage", []), ("check", []), ("report", []), ("approve", ["clips"]), ("design", []), ("score", []), ("variants", ["1", "--headline", "x"]), ("split", ["1"]),
                       ("reel", []), ("retranscribe", ["1"]), ("music-swap", ["--claimed", "t"])):
        assert parser.parse_args([cmd, "JOBID", *extra]).job == "JOBID", cmd


def test_model_download_falls_back_to_a_mirror_with_the_same_checksum(tmp_path, monkeypatch):
    import hashlib
    from clipper import models as M
    data = b"onnx-bytes" * 10
    entry = {"url": "https://blocked.example/m.onnx", "mirrors": ["https://mirror.example/m.onnx"], "sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "license": "MIT", "dest": "m.onnx"}
    monkeypatch.setitem(M.MANIFEST, "m.onnx", entry)
    monkeypatch.setattr(M, "dest", lambda n: tmp_path / n)
    monkeypatch.setattr(M, "offline", lambda: False)
    calls = []

    def fake(url, part, e, tries=4, log=print):
        calls.append(url)
        if "blocked" in url:
            raise M.ModelUnavailable("download failed after 4 tries: HTTP Error 403: Forbidden")
        part.write_bytes(data)
    monkeypatch.setattr(M, "_download", fake)
    assert M.ensure("m.onnx", log=lambda *_: None).read_bytes() == data and calls == [entry["url"], entry["mirrors"][0]]
    bad = {**entry, "sha256": "0" * 64}
    monkeypatch.setitem(M.MANIFEST, "m2.onnx", bad)
    (tmp_path / "m2.onnx").unlink(missing_ok=True)
    with pytest.raises(M.ModelUnavailable):
        M.ensure("m2.onnx", log=lambda *_: None)                       # a mirror serving different bytes is refused


def test_webcam_advice_warns_when_a_strip_would_be_soft():
    from clipper import webcam
    a = webcam.advice([0.78, 0.13, 0.205, 0.235], 1920)
    assert a["cam_source_px"] == 394 and a["split_upscale"] == 2.7 and "circle_facecam" in a["advice"]
    assert "acceptable" in webcam.advice([0.0, 0.0, 0.8, 0.5], 1920)["advice"]


def test_dead_air_is_not_blocked_when_jump_cuts_remove_the_pause():
    """--tighten cuts pauses over 0.8 s out of the render, so a 4 s source gap must not stay a blocker."""
    ws = words([("Hello there my friend.", 4.0), "Now the point comes."])
    clip = B.refine(ws, 0, len(ws) - 1, min_s=0)
    assert "dead_air" in B.validate(ws, dict(clip), min_s=0)
    assert "dead_air" not in B.validate(ws, {**clip, "tighten": True}, min_s=0)


def test_headline_clears_the_round_webcam_overlay():
    """The overlay webcam sits top-right down to ~y=480 of 1920; the default headline margin (260) put the red box over the face."""
    from clipper import captions
    st = captions.style("bold_pop", None) if False else None
    ass = captions.build([], 0.0, captions.style("bold_pop", None), hook="G63 stolen", hook_y=540)
    line = [l for l in ass.splitlines() if ",Hook," in l][0]
    assert line.split(",Hook,,")[1].startswith("0,0,540,")


def test_devanagari_headline_uses_a_font_that_shapes_it():
    from clipper import captions
    ass = captions.build([], 0.0, captions.style("bold_pop", None), hook="पुलिस को पता")
    assert "\\b1\\fnNoto Sans Devanagari" in [l for l in ass.splitlines() if ",Hook," in l][0]


def test_subtitle_filters_use_complex_shaping():
    """ffmpeg's default (simple) shaper puts the Devanagari vowel sign i on the wrong side ("पुलिस" -> "पुलसि"); every ASS burn-in must ask for complex shaping."""
    import pathlib
    for f in ("render.py", "cli.py", "stylepreview.py"):
        src = (pathlib.Path(__file__).resolve().parents[1] / "clipper" / f).read_text()
        assert "subtitles=" not in src.replace("'subtitles'", ""), f
        assert "shaping=complex" in src, f


def test_opening_critic_flags_slow_open_missing_headline_static_open_and_length():
    from clipper import critics
    c = {"final_start": 10.0, "final_end": 70.0, "id": 1, "zooms": []}
    codes = {f[1] for f in critics.opening_findings(c, [{"w": "so", "s": 12.0, "e": 12.3}], cuts=[])}
    assert {"slow_open", "no_headline", "static_open", "long_for_format"} <= codes
    good = {"final_start": 10.0, "final_end": 30.0, "id": 1, "headline": "auto", "hook_text": "X", "zooms": [{"t": 1.5}]}
    assert critics.opening_findings(good, [{"w": "now", "s": 10.1, "e": 10.4}], cuts=[]) == []


def test_headline_can_stay_for_the_whole_clip():
    from clipper import captions
    ass = captions.build([], 0.0, captions.style("bold_pop", None), hook="X", hook_dur=20.0)
    assert "0:00:20.00,Hook" in ass


def test_designed_caption_styles_are_distinct_and_build_valid_ass():
    from clipper import captions as C
    ws = [{"w": w, "s": i * .4, "e": i * .4 + .35, "p": 1} for i, w in enumerate("he really did it wow what a day".split())]
    looks = set()
    for n in ("seam", "kinetic", "highlighter", "comic", "chat", "cleanpro", "stagedir"):
        ass = C.build(ws, 0, n, speaker_at=lambda t: int(t > 1.5))
        assert ass.count("Dialogue:") >= 2 and "Style: Default," in ass, n
        looks.add(tuple(sorted((k, str(v)) for k, v in C.style(n).items() if k in ("font", "size", "mode", "pos", "rot", "dim", "hi_outline", "border", "bounce"))))
    assert len(looks) == 7  # no two designed styles share the same look


def test_seam_style_sits_on_the_seam_and_stage_directions_render():
    from clipper import captions as C
    ws = [{"w": "wow", "s": 1.0, "e": 1.3, "p": 1}]
    ass = C.build(ws, 0, "seam", seam_y=800, cues=[{"s": 0.5, "e": 1.5, "text": "*CAUGHT*"}])
    assert "\\an5\\pos(540,800)" in ass and "*CAUGHT*" in ass and "pos(540,590)" in ass  # cue 210 px above the seam


def test_chat_style_alternates_sides_by_speaker():
    from clipper import captions as C
    ws = [{"w": "hi", "s": 0.0, "e": 0.3, "p": 1}, {"w": "there", "s": 3.0, "e": 3.3, "p": 1}]
    ass = C.build(ws, 0, "chat", speaker_at=lambda t: 0 if t < 1 else 1)
    assert "\\an1" in ass and "\\an3" in ass


def test_every_sfx_kind_the_placer_can_emit_exists_and_is_spaced():
    """sfx_events used to ask for a 'hit' that extras.SFX did not define (KeyError on any push zoom)."""
    from clipper import extras
    clip = {"final_start": 100.0, "zooms": [{"t": 5.0, "kind": "push"}, {"t": 5.3, "kind": "zoom"}], "cold_flip": 2.0, "cues": [{"s": 110.0, "e": 111.0}]}
    ev = extras.sfx_events(clip, hook=True)
    assert {k for _, k in ev} <= set(extras.SFX) and {"pop", "riser", "hit", "whoosh"} <= {k for _, k in ev}
    assert all(b[0] - a[0] >= extras.MIN_SFX_GAP for a, b in zip(ev, ev[1:]))
    assert len(extras.SFX) >= 12


def test_all_sfx_synthesise(tmp_path):
    from clipper import extras
    for k in extras.SFX:
        w = extras.sfx_wav(k, tmp_path)
        assert w and __import__("os").path.getsize(w) > 500, k


def test_attention_flags_dead_open_and_stalls_and_passes_a_lively_clip():
    import numpy as np
    from clipper import attention as AT
    dead = AT.analyse(10, np.zeros(40), loud=np.full(10, -80.0), ev=np.zeros(10))
    codes = {f[1] for f in dead["findings"]}
    assert "dead_open" in codes and "stall" in codes
    mot = np.full(40, 8.0)
    ok = AT.analyse(10, mot, loud=np.full(10, -20.0), ev=np.array([2, 1, 1, 1, 0, 1, 1, 1, 1, 1]))
    assert not [f for f in ok["findings"] if f[0] in ("blocker", "major")], ok["findings"]


def test_attention_review_on_a_real_render_writes_a_strip(tmp_path):
    from clipper import attention as AT
    from tests.synth import make_video
    v = tmp_path / "v.mp4"
    make_video(v, dur=6, size="320x568", a_windows=[(0, 6)], cuts=[2.0, 4.0])
    r = AT.review(v, 6.0, out_png=tmp_path / "s.png")
    assert r["strip"] and (tmp_path / "s.png").stat().st_size > 2000 and r["stats"]["dur"] == 6.0


def test_cold_open_range_picks_the_peak_sentence_and_refuses_an_opening_peak():
    from clipper import design
    ws = words(["Setting up the whole thing here.", "I was just walking down the road.", ("Then the car exploded right in front of me.", 1.0), "Anyway that was my day."])
    s, e = ws[0]["s"], ws[-1]["e"] + .4
    peak = next(w for w in ws if w["w"] == "exploded")["s"]
    clip = {"final_start": s, "final_end": e, "peak": peak}
    r = design.cold_open_range(clip, ws)
    assert r and design.COLD_MIN <= r["b"] - r["a"] <= design.COLD_MAX + 1e-6 and r["a"] <= peak <= r["b"]
    assert design.cold_open_range({**clip, "peak": s + 1.0}, ws) is None


def test_cold_open_render_prepends_the_payoff_and_shifts_words(tmp_path):
    from clipper import render as R
    from tests.synth import make_video
    v = tmp_path / "v.mp4"
    make_video(v, dur=14, size="320x568", a_windows=[(0, 14)])
    ws = words(["one two three four five six seven eight nine ten eleven twelve."])
    clip = {"id": 1, "final_start": 1.0, "final_end": 11.0, "cold_open": {"a": 6.0, "b": 8.0}, "zooms": [{"t": 3.0, "kind": "zoom"}], "cues": []}
    t = R._cold_opened(str(v), clip, tmp_path, ws, [])
    assert t, "intermediate not built"
    path, c2, w2, _ = t
    assert abs(c2["final_end"] - 12.0) < 1e-6 and c2["cold_flip"] == 2.0 and c2["final_start"] == 0.0
    assert any(abs(z["t"] - 5.0) < 1e-6 for z in c2["zooms"])  # the old zoom at 3.0 moved by the 2 s teaser
    from clipper.util import probe
    assert abs(probe(path)["duration"] - 12.0) < 0.3


def test_cold_open_uses_a_surprise_word_when_auto_captions_have_no_sentence_breaks():
    from clipper import design
    ws = words(["so we were driving along the road for a long time and talking about nothing much at all really", "oh wait what happened to the car over there it is stuck", "ok pushing now"])
    ws = [w for w in ws]
    s, e = ws[0]["s"], ws[-1]["e"] + .3
    r = design.cold_open_range({"final_start": s, "final_end": e}, ws)
    assert r and ws[next(i for i, w in enumerate(ws) if w["w"] == "wait")]["s"] - 0.01 <= r["a"] <= ws[next(i for i, w in enumerate(ws) if w["w"] == "wait")]["s"] + 0.01


def test_tightening_keeps_the_cold_open_on_the_new_clock():
    from clipper import render as R, extras
    from tests.synth import make_video
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    v = d / "v.mp4"
    make_video(v, dur=20, size="320x568", a_windows=[(0, 20)])
    ws = words([("one two three four.", 3.0), "five six seven eight nine ten."])
    s, e = 0.5, 18.0
    t = R._tightened(str(v), {"id": 1, "final_start": s, "final_end": e, "cold_open": {"a": 12.0, "b": 14.0}, "zooms": []}, d, ws, [])
    if t:  # a 3 s pause is removed, so the teaser moves earlier by about that much
        assert t[1]["cold_open"] and t[1]["cold_open"]["a"] < 12.0 - 0.5


def test_skip_span_snaps_between_words_and_protects_the_opening():
    from clipper import extras
    ws = words(["one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen."])
    s, e = ws[0]["s"], ws[-1]["e"] + .3
    sp = extras.skip_span(ws, s, e, 3.0, 6.0)
    assert sp and sp[1] - sp[0] >= 1.0
    assert not any(w["s"] < sp[0] < w["e"] or w["s"] < sp[1] < w["e"] for w in ws)  # no cut inside a word
    assert extras.skip_span(ws, s, e, 0.5, 1.3) is None
    assert extras.merge_spans([(5, 6), (1, 2), (1.5, 3)]) == [(1, 3), (5, 6)]


def test_skip_shortens_the_render_and_drops_the_words(tmp_path):
    from clipper import render as R
    from tests.synth import make_video
    v = tmp_path / "v.mp4"
    make_video(v, dur=14, size="320x568", a_windows=[(0, 14)])
    ws = words(["one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen."])
    from clipper import extras
    sp = extras.skip_span(ws, 0.0, 13.0, 2.5, 5.0)
    t = R._tightened(str(v), {"id": 1, "final_start": 0.0, "final_end": 13.0, "skips": [{"a": sp[0], "b": sp[1]}], "zooms": []}, tmp_path, ws, [])
    assert t, "skip should build an intermediate"
    assert abs(t[1]["final_end"] - (13.0 - (sp[1] - sp[0]))) < 0.05 and len(t[2]) < len(ws)


def test_lull_range_finds_the_long_stretch_with_nothing_to_react_to():
    from clipper import design
    ws = words(["Wait what is that over there?", ("we just drive along and talk about the road for a while and keep on driving along it", 0.5), "and the road goes on for a long while with nothing at all", "Oh no it exploded!"])
    s, e = ws[0]["s"], ws[-1]["e"] + .3
    r = design.lull_range({"final_start": s, "final_end": e, "zooms": []}, ws)
    assert r and r[1] - r[0] >= design.LULL_MIN - 1 and r[0] >= 4.0
    assert design.lull_range({"final_start": s, "final_end": e, "zooms": [{"t": t} for t in range(4, int(e - s) - 4, 3)]}, ws) is None


def test_cold_open_slides_onto_the_busiest_picture_after_the_surprise_words():
    from clipper import design
    ws = words(["so we drive along the road for a long time", "oh wait what is that there", "it is just standing around there doing nothing at all really", "and then the whole thing crashes into the wall loudly", "okay that was all for today folks see you later bye now"])
    s, e = ws[0]["s"], ws[-1]["e"] + .3
    wait = next(w for w in ws if w["w"] == "wait")["s"]
    m = [1.0] * int((e - s) / 0.25)
    crash = next(w for w in ws if w["w"] == "crashes")["s"]
    for i in range(int((crash - s) / 0.25), min(len(m), int((crash - s) / 0.25) + 16)):
        m[i] = 30.0
    flat = design.cold_open_range({"final_start": s, "final_end": e}, ws)
    seen = design.cold_open_range({"final_start": s, "final_end": e}, ws, motion=(s, m))
    assert seen and seen["a"] - 0.3 <= crash <= seen["b"] + 0.3, (seen, crash)  # the teaser holds the busy picture, wherever the words alone would have pointed


def test_align_keeps_caption_text_and_takes_whisper_times():
    """YouTube auto-captions: right text, interpolated times (crammed at the start). Whisper: measured times, slightly different spelling."""
    from clipper import retime
    yt = [{"w": w, "s": 0.0 + 0.1 * i, "e": 0.1 * i + 0.4, "p": 0.5} for i, w in enumerate(["उन्होंने", "मुझे", "नहीं", "देखा", "रहे हैं", "ना"])]
    wh = [{"w": "उन्होने", "s": 3.2, "e": 3.5, "p": .9}, {"w": "मुझे", "s": 3.5, "e": 3.8, "p": .9}, {"w": "नहीं", "s": 3.8, "e": 3.95, "p": .9}, {"w": "देखा", "s": 3.95, "e": 4.4, "p": .9},
          {"w": "रहे", "s": 6.0, "e": 6.2, "p": .9}, {"w": "हैं", "s": 6.2, "e": 6.4, "p": .9}, {"w": "ना", "s": 6.5, "e": 6.7, "p": .9}]
    out, st = retime.align_words(yt, wh)
    assert [w["w"] for w in out] == ["उन्होंने", "मुझे", "नहीं", "देखा", "रहे", "हैं", "ना"]  # caption spelling kept, two-word token split
    assert abs(out[0]["s"] - 3.2) < 1e-6 and abs(out[3]["s"] - 3.95) < 1e-6 and abs(out[6]["s"] - 6.5) < 1e-6 and st["matched"] == 1.0
    assert all(a["s"] <= b["s"] for a, b in zip(out, out[1:]))


def test_align_spreads_unmatched_words_between_matched_neighbours():
    from clipper import retime
    yt = [{"w": w, "s": 0.0, "e": 0.1} for w in ["alpha", "beta", "gamma", "delta", "epsilon"]]
    wh = [{"w": "alpha", "s": 1.0, "e": 1.3, "p": .9}, {"w": "epsilon", "s": 5.0, "e": 5.4, "p": .9}]
    out, st = retime.align_words(yt, wh)
    assert 1.2 <= out[1]["s"] < out[2]["s"] < out[3]["s"] < 5.0 and st["matched"] == 0.4


def test_sync_report_finds_a_known_caption_lag():
    """Speech tones at known times; word times 0.4 s early must be reported as needing +0.4."""
    from clipper import retime
    sr = 16000
    x = np.zeros(sr * 12, dtype="float32")
    starts = [1.0, 2.5, 4.0, 5.6, 7.1, 8.8]
    rng = np.random.default_rng(1)
    for t in starts:
        a = int(t * sr)
        x[a:a + int(0.5 * sr)] = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(0.5 * sr)) / sr)).astype("float32")
    x += (rng.standard_normal(len(x)) * 0.002).astype("float32")
    ws = [{"w": "w", "s": t - 0.4, "e": t - 0.1} for t in starts]
    r = retime.sync_report(ws, x, sr)
    assert abs(r["lag"] - 0.4) <= 0.04 and r["gain"] > 0.5, r
    assert retime.sync_report(retime.shift(ws, r["lag"]), x, sr)["silent_starts"] < 0.2


def _chat_fixture(duration=900):
    """900 s stream chat: a quiet background, a real reaction burst at 300 s (many users, hype tokens), a spam flood from ONE user at 600 s, a bot-command flood at 750 s."""
    rows = [{"t": float(t), "u": f"u{t % 7}", "m": "ok"} for t in range(0, duration, 3)]
    rows += [{"t": 300.0 + k * 0.15, "u": f"viewer{k}", "m": "KEKW" if k % 3 else "LOL clip it"} for k in range(70)]
    rows += [{"t": 600.0 + k * 0.1, "u": "spambot", "m": "buy followers now"} for k in range(80)]
    rows += [{"t": 750.0 + k * 0.1, "u": f"c{k}", "m": "!points"} for k in range(60)]
    return rows


def test_chat_moment_series_ranks_the_real_burst_and_ignores_spam_and_bot_commands():
    from clipper import lite
    s = lite.chat_moment_series(_chat_fixture(), 900)
    assert s and max(range(len(s)), key=s.__getitem__) in range(285, 305)      # burst at 300 s, shifted earlier by the chat lag
    assert max(s[595:615]) < 0.35 * max(s) and max(s[745:765]) < 0.35 * max(s)  # one-user spam and !commands are not a crowd reaction
    assert lite.chat_moment_series(_chat_fixture()[:10], 900) == []            # too little chat: no signal


def test_pick_windows_uses_chat_and_remap_chat_follows_the_digest_clock():
    from clipper import lite
    wins = lite.pick_windows([], [], [], None, 900, 3, "gaming", chat=_chat_fixture())
    assert wins and any(a <= 300 <= b for a, b, _ in wins) and "chat" in wins[0][2] + "".join(w[2] for w in wins)
    secs = [{"i": 0, "o_start": 280.0, "o_end": 340.0, "d_start": 0.0, "d_end": 60.0}]
    r = lite.remap_chat([{"t": 300.0, "u": "a", "m": "x"}, {"t": 500.0, "u": "b", "m": "y"}], secs)
    assert r == [{"t": 20.0, "u": "a", "m": "x"}]


def test_respace_puts_evenly_spaced_caption_words_on_the_real_voiced_time():
    """Caption words crammed 0.16 s apart from t=1.0; the voice actually runs 1.2-2.4 s, pauses, then 3.6-4.8 s. Words must follow the voiced time, not the cram."""
    from clipper import retime
    sr = 16000
    x = np.zeros(sr * 7, dtype="float32")
    rng = np.random.default_rng(2)
    for a, b in ((1.2, 2.4), (3.6, 4.8)):
        n = int((b - a) * sr)
        x[int(a * sr):int(a * sr) + n] = (0.3 * np.sin(2 * np.pi * 180 * np.arange(n) / sr)).astype("float32")
    x += (rng.standard_normal(len(x)) * 0.002).astype("float32")
    ws = [{"w": w, "s": 1.0 + 0.16 * i, "e": 1.16 + 0.16 * i, "p": .5} for i, w in enumerate(["abcd", "abcd", "abcd", "abcd"])]
    ws += [{"w": w, "s": 3.5 + 0.16 * i, "e": 3.66 + 0.16 * i, "p": .5} for i, w in enumerate(["abcd", "abcd", "abcd", "abcd"])]
    out = retime.respace(ws, x, sr)
    first, second = out[:4], out[4:]
    assert abs(first[0]["s"] - 1.2) < 0.15 and first[-1]["e"] <= 2.45 and abs(second[0]["s"] - 3.6) < 0.15 and second[-1]["e"] <= 4.85
    assert retime.sync_report(out, x, sr)["silent_starts"] < 0.15


def test_sync_report_refuses_to_measure_a_constant_loud_mix():
    from clipper import retime
    rng = np.random.default_rng(3)
    x = (0.2 * rng.standard_normal(16000 * 8)).astype("float32")  # steady noise: no speech envelope to align to
    r = retime.sync_report([{"w": "a", "s": 1.0, "e": 1.2}, {"w": "b", "s": 2.0, "e": 2.2}], x, 16000)
    assert r["assessable"] is False and r["lag"] == 0.0


def test_download_retries_without_subs_when_the_chat_replay_is_rate_limited(tmp_path, monkeypatch):
    """HTTP 429 on the live_chat subtitle used to abort the whole video download."""
    from clipper import ingest
    calls = []

    class R:
        def __init__(self, rc, err=""):
            self.returncode, self.stderr = rc, err

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "--write-subs" in cmd:
            return R(1, "ERROR: Unable to download video subtitles for 'live_chat': HTTP Error 429: Too Many Requests")
        (tmp_path / "source.mp4").write_bytes(b"x" * 10)
        return R(0)
    monkeypatch.setattr(ingest, "run", fake_run)
    monkeypatch.setattr(ingest, "_merged", lambda d: next(iter(d.glob("source.mp4")), None))
    out = ingest.download("https://youtu.be/x", tmp_path, None)
    assert out and len(calls) == 2 and "--write-subs" in calls[0] and "--write-subs" not in calls[1]


def test_load_chat_reads_youtube_replay_messages_users_and_emoji(tmp_path):
    """The parser used to emit one anonymous empty row per action: no unique-chatter count, no hype words."""
    import json
    from clipper import ingest
    def act(ms, who, runs, kind="liveChatTextMessageRenderer"):
        return json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": str(ms), "actions": [{"addChatItemAction": {"item": {kind: {"message": {"runs": runs}, "authorExternalChannelId": who, "authorName": {"simpleText": "@" + who}}}}}]}})
    banner = json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "0", "actions": [{"addChatItemAction": {"item": {"liveChatViewerEngagementMessageRenderer": {"message": {"runs": [{"text": "replay is on"}]}}}}}]}})
    f = tmp_path / "c.live_chat.json"
    f.write_text("\n".join([banner, act(1500, "u1", [{"text": "KEKW "}, {"emoji": {"shortcuts": [":skull:"]}}]), act(2000, "u2", [{"text": "clip it"}])]))
    rows = ingest.load_chat(f)
    assert [(r["t"], r["u"], r["m"]) for r in rows] == [(1.5, "u1", "KEKW :skull:"), (2.0, "u2", "clip it")]


def test_caption_report_flags_a_constant_offset_and_refuses_few_matches():
    from clipper import verify
    r = verify.caption_report([0.4, 0.42, 0.38, 0.41, 0.39, 0.4, 0.43], 9)
    assert r["assessable"] and abs(r["median"] - 0.4) < 0.03 and r["late_share"] == 0.0
    assert not verify.caption_report([0.4, 0.4], 9)["assessable"]


def test_av_lag_series_finds_a_known_picture_delay_and_refuses_noise():
    from clipper import verify
    rng = np.random.default_rng(5)
    F = 50
    env = np.abs(np.convolve(rng.standard_normal(F * 20), np.ones(8) / 8, mode="same"))  # voice envelope
    delay = 6  # picture trails the sound by 0.12 s
    mot = np.concatenate([np.zeros(delay), env])[:len(env) + 5] + rng.standard_normal(len(env) + 5) * 0.02
    lag, corr = verify.av_lag_from_series(mot, env)
    assert lag is not None and abs(lag - delay / F) <= 0.03 and corr > 0.8, (lag, corr)
    lag2, corr2 = verify.av_lag_from_series(rng.standard_normal(F * 20), env)
    assert lag2 is None


def test_align_reports_per_word_offsets():
    from clipper import retime
    cap = [{"w": w, "s": 1.0 + i * 0.3, "e": 1.2 + i * 0.3} for i, w in enumerate(["alpha", "beta", "gamma"])]
    heard = [{"w": w, "s": 1.5 + i * 0.3, "e": 1.7 + i * 0.3, "p": .9} for i, w in enumerate(["alpha", "beta", "gamma"])]
    _, st = retime.align_words(cap, heard)
    assert st["offsets"] == [0.5, 0.5, 0.5]


def test_blind_submission_rules_and_round_verdicts(tmp_path):
    from clipper import blind
    ok = {"A": "a man pushes a van", "B": "the van frees at 20 s", "C": "nothing", "match": True, "fix": "none"}
    assert blind.validate_submission(ok) == []
    assert blind.validate_submission({**ok, "match": False, "fix": "none"})            # a failed retelling needs a fix
    assert blind.validate_submission({**ok, "A": ""}) and blind.validate_submission({**ok, "fix": "rewrite"})
    p = tmp_path / "clip_01.json"
    bad = {**ok, "match": False, "fix": "start_earlier", "C": "who is he"}
    assert blind.record(p, bad)["verdict"] == "retry"
    assert blind.record(p, bad)["verdict"] == "not_understood"       # two failed rounds
    assert blind.record(tmp_path / "z.json", ok)["verdict"] == "passed"


def test_blind_brief_carries_no_context_fields():
    from clipper import blind
    assert "stranger" in blind.BRIEF and "title" not in blind.BRIEF.lower().replace("do not grade", "")


def test_streamer_profile_roundtrip_and_word_fixes(tmp_path, monkeypatch):
    from clipper import streamers
    monkeypatch.setenv("CLIPPER_STREAMERS", str(tmp_path / "s.json"))
    assert streamers.get("Lacy ") is None
    streamers.save("Lacy", cam=[0.78, 0.1, 0.2, 0.24], fixes={"lucia": "Lucia"})
    streamers.save("lacy", style="seam", fixes={"leo nida": "Leonida"})
    p = streamers.get("LACY")
    assert p["cam"] == [0.78, 0.1, 0.2, 0.24] and p["style"] == "seam" and p["fixes"] == {"lucia": "Lucia", "leo nida": "Leonida"}
    with pytest.raises(ValueError):
        streamers.save("x", password="no")
    ws = [{"w": "lucia,", "s": 0, "e": 1}, {"w": "went", "s": 1, "e": 2}]
    out = streamers.apply_fixes(ws, p["fixes"])
    assert out[0]["w"] == "Lucia," and out[1]["w"] == "went" and out[0]["s"] == 0


def test_hook_card_is_white_rounded_black_text_without_emoji_and_at_most_nine_words():
    from clipper import captions as C
    ass = C.build([], 0.0, C.style("kinetic", None), hook="He stole a G63 🚗🔥 and the police never saw him at all today ok", hook_style="card", hook_y=300)
    d = [l for l in ass.splitlines() if l.startswith("Dialogue") and ",Card," in l]
    assert len(d) == 2 and "\\p1" in d[0] and "&H00FFFFFF&" in d[0]           # the rounded white box
    assert "&H00141414&" in d[1] and "🚗" not in d[1] and "🔥" not in d[1]      # black text, emoji stripped
    shown = d[1].split("}", 2)[-1].replace("\\N", " ").split()
    assert len(shown) <= 9


def test_nocaps_span_keeps_the_words_for_timing_but_draws_no_caption(tmp_path):
    from clipper import render as R
    from tests.synth import make_video
    v = tmp_path / "v.mp4"
    make_video(v, dur=10, size="320x568", a_windows=[(0, 10)])
    ws = words(["one two three four five six seven eight nine ten eleven twelve."])
    info = __import__("clipper.util", fromlist=["probe"]).probe(str(v))
    clip = {"id": 1, "final_start": 0.0, "final_end": 8.0, "caption": {"style": "kinetic"}, "nocaps": [{"a": 1.5, "b": 3.2}], "zooms": []}
    q = {"preset": "ultrafast", "crf": 30}
    R.render_clip(str(v), clip, tmp_path, ws, info, draft=True, opts={"quality": q, "src_fp": "x"})
    shown = json.loads((tmp_path / "clip_01.words.json").read_text())
    hidden = [w["w"] for w in ws if 1.5 <= w["s"] < 3.2]
    assert hidden and not any(w["w"] in hidden for w in shown) and len(shown) == len(ws) - len(hidden)


def test_reaction_window_starts_three_seconds_early_and_ends_when_the_level_settles():
    from clipper import score
    audio = [-40.0] * 100
    for k in range(50, 56):
        audio[k] = -15.0                      # a 6 s loud reaction peaking at 50
    s, e = score.reaction_window(audio, 50, 100)
    assert s == 47.0 and 58.0 <= e <= 59.0, (s, e)   # settles at 56, + 2.5 s breathe
    audio2 = [-40.0] * 100
    for k in range(50, 80):
        audio2[k] = -15.0                      # never settles: capped at 8 s + breathe
    s2, e2 = score.reaction_window(audio2, 50, 100)
    assert e2 == 60.5
    assert score.reaction_window(None, 10, 100)[0] == 7.0
    assert score.reaction_window(audio, 50, 100, cuts=[47.5])[0] == 47.5   # a scene cut 2-4 s before the peak wins as the start


def test_yt_calls_put_double_dash_before_the_url_and_titles_are_length_checked(monkeypatch):
    from clipper import lite, critics
    seen = {}
    monkeypatch.setattr(lite.ingest, "ytdlp", lambda: ["yt-dlp"])
    monkeypatch.setattr(lite, "run", lambda cmd, **kw: seen.setdefault("cmd", cmd))
    lite._yt(None, "--skip-download", "https://youtu.be/x")
    assert seen["cmd"][-2:] == ["--", "https://youtu.be/x"]
    c = {"final_start": 0.0, "final_end": 20.0, "id": 1, "title": "x" * 70, "headline": "auto", "hook_text": "H", "zooms": [{"t": 1.0}]}
    assert "title_too_long" in {f[1] for f in critics.opening_findings(c, [{"w": "a", "s": 0.1, "e": 0.3}], cuts=[])}


def test_layout_graph_feeds_the_cam_from_its_own_input_without_a_dangling_split():
    from clipper import layouts
    g = layouts.graph("split", {"cam": [0.7, 0.1, 0.2, 0.2], "game": [0.0, 0.0, 0.7, 1.0]}, 1080, 1920, 30.0, cam_idx=2)
    assert "[2:v]setpts=PTS-STARTPTS,fps=30.000[camsrc]" in g and "[camsrc]null," in g
    assert "split=" not in g and g.count("[r0]") == 2          # only the game is sliced from [0:v]: no unconnected split output
    g0 = layouts.graph("split", {"cam": [0.7, 0.1, 0.2, 0.2], "game": [0.0, 0.0, 0.7, 1.0]}, 1080, 1920, 30.0)
    assert "split=2" in g0 and "camsrc" not in g0


def test_cam_super_resolution_renders_and_is_much_sharper_than_lanczos(tmp_path):
    from clipper import render as R, sr
    if not sr.available():
        pytest.skip("realesr-general-x4v3 model not downloadable here")
    from tests.synth import make_video
    from clipper.util import probe
    v = tmp_path / "v.mp4"
    make_video(v, dur=3, size="640x360", a_windows=[(0, 3)])
    info = probe(str(v))
    clip = {"id": 1, "final_start": 0.0, "final_end": 2.0, "layout": "split", "regions": {"cam": [0.6, 0.05, 0.35, 0.4], "game": [0.0, 0.0, 0.6, 1.0]}, "caption": {"style": "none"}, "zooms": [], "cam_sr": True}
    q = {"preset": "ultrafast", "crf": 28}
    out = R.render_clip(str(v), clip, tmp_path, [], info, draft=False, opts={"quality": q, "src_fp": "x"})
    assert Path(out).exists() and abs(probe(str(out))["duration"] - 2.0) < 0.3
    assert list(tmp_path.glob("camsr_*.mp4")), "the super-resolved cam clip should have been built"


def test_viral_decision_needs_a_separate_critic_and_respects_vetoes():
    from clipper import viralcard as VC
    v = {"virality": 72}
    ok_critic = {"veto": False, "top_risk": "none", "hook_2s": True, "would_share": True, "score": 8}
    assert VC.decide(v, [], {"passed": True}, None)[0] == "needs_critic"
    assert VC.decide(v, [], {"passed": True}, ok_critic)[0] == "ship"
    assert VC.decide({"virality": 50}, [], {"passed": True}, ok_critic)[0] == "revise"
    d, why = VC.decide(v, [], {"passed": True}, {**ok_critic, "veto": True, "top_risk": "no context"})
    assert d == "revise" and any("no context" in w for w in why)
    assert VC.decide({"virality": 40}, [], None, {**ok_critic, "veto": True})[0] == "drop"
    assert VC.decide(v, [("major", "slow_open")], {"passed": True}, ok_critic)[0] == "revise"
    assert VC.decide(v, [], {"passed": False, "verdict": "retry", "next": "start earlier"}, ok_critic)[0] == "revise"


def test_viral_critic_validation_and_pairwise_tournament():
    from clipper import viralcard as VC
    assert VC.validate_critic({"veto": False, "top_risk": "x", "hook_2s": True, "would_share": True, "score": 7}) == []
    assert VC.validate_critic({"veto": "no", "score": 11}) and VC.validate_critic({})
    assert VC.tournament([{"a": 1, "b": 2, "winner": 2}, {"a": 2, "b": 3, "winner": 2}, {"a": 1, "b": 3, "winner": 3}]) == [2, 3, 1]


def test_competitor_ranking_uses_the_channels_own_baseline_and_fingerprints_with_counts():
    from clipper import competitors as C
    rows = [{"id": str(i), "title": t, "views": v, "duration": d, "channel": ch} for i, (t, v, d, ch) in enumerate([
        ("Agent00 Is ALREADY Using Cheat Codes 😭", 3_500_000, 8, "Small"), ("a clip", 3_000, 20, "Small"), ("another", 2_500, 18, "Small"), ("third", 2_800, 15, "Small"),
        ("Big channel video", 900_000, 600, "Big"), ("Big two", 1_000_000, 500, "Big"), ("Big three", 950_000, 700, "Big")])]
    r = C.rank(rows)
    assert r[0]["id"] == "0" and r[0]["outlier"] > 100 and r[0]["short"] and r[0]["feat"]["emoji"]      # a small channel's breakout beats the big channel's normal video
    assert C.rank([{"id": "x", "title": "t", "views": None, "duration": 1, "channel": "c"}]) == []
    fp = C.fingerprint(r, top=4)
    assert fp["n"] == 4 and "emoji" in fp and C.fingerprint(r[:2])["n"] == 2 and "note" in C.fingerprint(r[:2])
    f = C.title_features("IShowSpeed Plays GTA 6 for the First Time 😭")
    assert f["emoji"] and f["named"] and f["angle"]


def test_learning_priors_need_five_samples_and_replace_a_jobs_old_records(tmp_path, monkeypatch):
    from clipper import learn
    monkeypatch.setenv("CLIPPER_MEMORY", str(tmp_path / "m.json"))
    mk = lambda i, style, ok: {"id": i, "final_start": 0, "final_end": 20, "caption": {"style": style}, "layout": "split", "judge": {"hook_type": "reaction"}}
    clips = [mk(i, "seam", True) for i in range(1, 7)] + [mk(7, "comic", False), mk(8, "comic", False)]
    learn.record("j1", "gaming", clips, approved_ids=range(1, 7), edits={1: ["captions"], 2: ["captions"], 3: ["captions"], 4: ["captions"], 5: ["captions"]})
    p = learn.priors("gaming")
    assert p["style"]["seam"]["rate"] == 1.0 and "comic" not in p["style"]         # n=2 is not learned from
    assert p["edits_asked"] == {"captions": 5} and p["n_clips"] == 8
    learn.record("j1", "gaming", clips[:1], approved_ids=[1])
    assert learn.priors("gaming")["n_clips"] == 1


def test_window_files_follow_the_original_timeline_and_the_fetch_script_is_valid_python(tmp_path):
    from clipper import lite
    for name in ("win_5000_5090.mp4", "win_300_380.mp4", "notes.txt", "win_x_y.mp4"):
        (tmp_path / name).write_bytes(b"x")
    wf = lite.window_files(tmp_path)
    assert [(a, b) for (a, b, _), _ in wf] == [(300.0, 380.0), (5000.0, 5090.0)]
    p = lite.write_fetch_plan("https://youtu.be/abc", [(300.0, 380.0, "chat"), (5000.0, 5090.0, "heat")], tmp_path / "plan")
    src = p.read_text()
    compile(src, "fetch_windows.py", "exec")
    assert "--download-sections" in src and '"--", URL' in src and "win_{a:.0f}_{b:.0f}.mp4" in src
    assert json.loads((tmp_path / "plan" / "windows.json").read_text())["windows"][0] == {"start": 300.0, "end": 380.0, "why": "chat"}


def test_build_digest_uses_user_downloaded_windows_on_their_original_clock(tmp_path, monkeypatch):
    from clipper import lite
    from tests.synth import make_video
    wd = tmp_path / "windows"
    wd.mkdir()
    make_video(wd / "win_300_306.mp4", dur=6, size="320x568", a_windows=[(0, 6)])
    make_video(wd / "win_900_905.mp4", dur=5, size="320x568", a_windows=[(0, 5)])
    words = [{"w": "hello", "s": 301.0, "e": 301.4, "p": .5}, {"w": "again", "s": 901.0, "e": 901.4, "p": .5}, {"w": "gone", "s": 500.0, "e": 500.4, "p": .5}]
    monkeypatch.setattr(lite, "fetch_scan_data", lambda *a, **k: ({"duration": 1200, "was_live": False}, words, [], [], "en"))
    dg = lite.build_digest("https://youtu.be/x", tmp_path / "out", None, 3, windows_dir=wd)
    secs = dg["sections"]
    assert [(s["o_start"], s["o_end"]) for s in secs] == [(300.0, 306.0), (900.0, 905.0)]
    kept = json.loads(Path(dg["captions_words"]).read_text())
    assert [w["w"] for w in kept] == ["hello", "again"] and kept[0]["s"] == 1.0 and 6.9 < kept[1]["s"] < 7.2   # 'gone' (500 s) is outside every window


def test_cookie_health_reads_names_and_expiry_without_values(tmp_path):
    import time
    from clipper import ingest
    now = time.time()
    f = tmp_path / "c.txt"
    f.write_text("# Netscape HTTP Cookie File\n"
                 f".youtube.com\tTRUE\t/\tTRUE\t{int(now + 86400 * 30)}\t__Secure-3PSID\tSECRETVALUE\n"
                 f".youtube.com\tTRUE\t/\tFALSE\t{int(now - 100)}\tSID\tOTHERSECRET\n"
                 f".youtube.com\tTRUE\t/\tTRUE\t0\tYSC\tx\n")
    h = ingest.cookie_health(f, now)
    assert "__Secure-3PSID" in h["present"] and "SAPISID" in h["missing"] and 29 < h["expires_in_days"]["__Secure-3PSID"] < 31
    assert any("SID already expired" in p for p in h["problems"]) and not h["ok"]
    assert "SECRETVALUE" not in str(h) and "OTHERSECRET" not in str(h)
    g = tmp_path / "out.txt"
    g.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tYSC\tx\n")
    assert any("signed-out" in p for p in ingest.cookie_health(g, now)["problems"])


def test_proxy_list_parsing_scoring_and_two_stage_build():
    from clipper import proxypool as PP
    txt = "# comment\n1.2.3.4:8080\nhttp://5.6.7.8:3128\n999.1.1.1:80\n1.2.3.4:99999\nnot a proxy\n9.9.9.9:80 extra\n"
    assert PP.parse_list(txt) == {"1.2.3.4:8080", "5.6.7.8:3128", "9.9.9.9:80"}
    assert PP.score_basic(300, {}, "1.1.1.1") == ("Elite", 110)
    assert PP.score_basic(300, {"Via": "x"}, "1.1.1.1") == ("Transparent", 55)
    assert PP.score_basic(5000, {}, "1.1.1.1,2.2.2.2") == ("Transparent", 15)
    basic = lambda p: {"proxy": p, "latency": 200, "anonymity": "Elite", "score": 110} if p != "5.6.7.8:3128" else None
    yt = lambda p: p == "1.2.3.4:8080"
    out = PP.build({"1.2.3.4:8080", "5.6.7.8:3128", "9.9.9.9:80"}, workers=4, basic=basic, yt=yt, log=lambda *_: None)
    assert [e["proxy"] for e in out] == ["1.2.3.4:8080"] and out[0]["yt_ok"]      # one failed the cheap test, one failed the YouTube media test


def test_fallback_retries_through_the_pool_without_cookies_and_only_on_refusals(monkeypatch):
    from clipper import proxypool as PP
    class R:
        def __init__(self, rc, err=""):
            self.returncode, self.stderr = rc, err
    calls = []
    def fake_run(cmd, **kw):
        calls.append(cmd)
        return R(0) if "--proxy" in cmd and "http://2.2.2.2:80" in cmd else R(1, "ERROR: unable to download video data: HTTP Error 403: Forbidden")
    pool = [{"proxy": "1.1.1.1:80"}, {"proxy": "2.2.2.2:80"}]
    monkeypatch.delenv("CLIPPER_COOKIES_VIA_PROXY", raising=False)
    r = PP.run_with_fallback(["yt-dlp", "-f", "b", "--cookies", "c.txt", "--", "URL"], fake_run, pool=pool)
    assert r.returncode == 0 and len(calls) == 3
    assert "--cookies" in calls[0] and all("--cookies" not in c and "c.txt" not in c for c in calls[1:])   # the login never rides a free proxy
    assert calls[1][1:3] == ["--proxy", "http://1.1.1.1:80"] and calls[2][-2:] == ["--", "URL"]
    calls.clear()
    other = lambda cmd, **kw: (calls.append(cmd), R(1, "ERROR: Video unavailable"))[1]
    assert PP.run_with_fallback(["yt-dlp", "--", "U"], other, pool=pool).returncode == 1 and len(calls) == 1   # not a block: no proxy retries
    assert PP.strip_cookies(["yt-dlp", "--cookies-from-browser", "chrome", "-f", "b"]) == ["yt-dlp", "-f", "b"]


def test_po_token_args_and_status_without_a_provider(monkeypatch):
    from clipper import potoken
    assert potoken.extractor_args({}) == []
    a = potoken.extractor_args({"CLIPPER_PO_TOKEN": "web.gvs+TOK", "CLIPPER_VISITOR_DATA": "VD"})
    assert a == ["--extractor-args", "youtube:po_token=web.gvs+TOK;visitor_data=VD"]
    monkeypatch.setattr(potoken, "provider_up", lambda *a, **k: False)
    monkeypatch.setattr(potoken, "plugin_installed", lambda: False)
    monkeypatch.delenv("CLIPPER_PO_TOKEN", raising=False)
    st = potoken.status()
    assert not st["ready"] and any("bgutil" in s for s in st["next"])


def test_proxy_check_runs_the_four_steps_in_order_and_stops_at_the_first_failure():
    from clipper import proxypool as PP
    class R:
        def __init__(self, out="", rc=0, err=""):
            self.stdout, self.returncode, self.stderr = out, rc, err
    def make(home_ip="203.0.113.7", org="Vodafone Home Broadband", media_ok=True, tunnel_up=True):
        def run(cmd, **k):
            j = " ".join(cmd)
            if cmd[0] == "curl":
                if "generate_204" in j:
                    return R("204") if tunnel_up else R("", 7, "curl: (7) Failed to connect to proxy")
                if "api.ipify.org" in j:
                    return R(home_ip if "-x" in cmd else "198.51.100.9")
                if "ipinfo.io" in j:
                    return R(org)
                if "-r" in cmd:
                    return R("206 1024") if media_ok else R("403 0")
            return R("https://rr1.googlevideo.com/videoplayback?x=1")      # yt-dlp --get-url
        return run
    ok = PP.check_proxy_url("socks5h://127.0.0.1:1080", runner=make())
    assert [s["ok"] for s in ok] == [True, True, True, True] and "residential" in ok[1]["detail"]
    down = PP.check_proxy_url("socks5h://127.0.0.1:1080", runner=make(tunnel_up=False))
    assert len(down) == 1 and not down[0]["ok"] and "proxy" in down[0]["detail"]          # a dead tunnel fails at step 1 with the curl reason
    dc = PP.check_proxy_url("http://p:1", runner=make(org="DigitalOcean, LLC"))
    assert dc[1]["ok"] and "hosting company" in dc[1]["detail"]
    same = PP.check_proxy_url("http://p:1", runner=make(home_ip="198.51.100.9"))
    assert not same[1]["ok"] and "not being used" in same[1]["detail"] and len(same) == 2
    blocked = PP.check_proxy_url("http://p:1", runner=make(media_ok=False))
    assert not blocked[-1]["ok"] and "403" in blocked[-1]["detail"]


def test_tunnel_help_has_the_exact_commands_and_binds_to_localhost():
    from clipper import proxypool as PP
    t = PP.tunnel_help("me@vps.example", 1090)
    assert "ssh -N -R 127.0.0.1:1090" in t and "ExitOnForwardFailure=yes" in t and "me@vps.example" in t
    assert "CLIPPER_PROXY=socks5h://127.0.0.1:1090" in t and "0.0.0.0" in t       # the warning names the dangerous bind


def test_auto_cues_from_laughter_sound_groups_and_banners_are_spaced_and_bounded():
    from clipper import design
    ws = words(["well that was something", ("hahaha", 0.5), "no way", "aaaah", "ok moving on to the next thing now", "lol"])
    s, e = ws[0]["s"], ws[-1]["e"] + 0.5
    clip = {"final_start": s, "final_end": e}
    cues = design.auto_cues(clip, ws)
    assert [c["text"] for c in cues] == ["*LAUGHS*"] and cues[0]["s"] >= s + 1     # the scream 2.3 s later is too close, the closing lol is inside the last second
    sig = {"event_groups": {"crash": [s + 2.0], "music": [s + 3.0]}, "ocr_hits": {str(s + 5.0): ["WASTED"], str(s + 5.5): ["nothing"]}}
    c2 = design.auto_cues(clip, [], sig)
    assert [c["text"] for c in c2] == ["*CRASH*", "*WASTED*"]                       # 'music' has no cue text; unknown banner words are ignored
    assert all(b["s"] - a["s"] >= design.CUE_MIN_GAP for a, b in zip(cues, cues[1:])) and len(design.auto_cues(clip, ws, sig)) <= design.CUE_MAX
    clean, errs = design.validate({"cues": [{"s": 10.0, "text": "*BOOM*"}, {"s": "x", "text": "bad"}]}, 30)
    assert clean["cues"] == [{"s": 10.0, "e": 11.4, "text": "*BOOM*"}] and errs


def test_tightening_moves_stage_directions_with_the_picture():
    from clipper import render as R
    from tests.synth import make_video
    import tempfile, pathlib
    d = pathlib.Path(tempfile.mkdtemp())
    v = d / "v.mp4"
    make_video(v, dur=20, size="320x568", a_windows=[(0, 20)])
    ws = words([("one two three four.", 3.0), "five six seven eight nine ten."])
    clip = {"id": 1, "final_start": 0.5, "final_end": 18.0, "zooms": [], "cues": [{"s": 12.0, "e": 13.4, "text": "*BOOM*"}], "tighten": True}
    t = R._tightened(str(v), clip, d, ws, [])
    if t:   # a 3 s pause was removed before the cue, so it moves earlier on the new clock
        assert t[1]["cues"] and t[1]["cues"][0]["s"] < 12.0 - 0.5 - 1.0


def test_music_analyse_finds_tempo_and_skips_a_silent_intro(tmp_path):
    from clipper import music
    import subprocess
    from clipper.util import ffmpeg
    sr = 16000
    x = np.zeros(sr * 20, dtype="float32")
    for k in range(int((20 - 0.7) / 0.5)):          # clicks every 0.5 s = 120 BPM, first at 0.7 s
        a = int((0.7 + 0.5 * k) * sr)
        x[a:a + 800] = (0.8 * np.sin(2 * np.pi * 1000 * np.arange(800) / sr) * np.hanning(800)).astype("float32")
    raw = tmp_path / "c.f32"
    raw.write_bytes(x.tobytes())
    wav = tmp_path / "c.wav"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(raw), str(wav)], check=True)
    r = music.analyse(str(wav))
    assert abs(r["first_beat"] - 0.7) <= 0.06 and r["bpm"] and abs(r["bpm"] - 120) <= 6, r


def test_design_turns_the_judge_hook_text_into_a_headline_and_hook_off_disables_it(tmp_path):
    """Real finding: hook_text was written by the judge but never rendered (clip['headline'] stayed None), so the first 3 s had no headline."""
    from clipper import job as J
    src = open(J.__file__).read()
    assert 'False if ops["hook"] in ("off", "none")' in src
    cli = open(J.__file__.replace("job.py", "cli.py")).read()
    assert 'ops["hook"] = "auto"' in cli


def test_two_people_unknown_speaker_crop_does_not_split_them_at_the_centre(monkeypatch):
    """Real finding (Lacy IRL two-shot): speaker unknown + two faces kept x=0.5, the gap between them, so the speaker was cut at the frame edge."""
    from clipper import render as R, speaker
    t = [i / 6 for i in range(30)]

    def an(xa, xb):
        return {"t": t, "tracks": [{"x": [xa] * 30, "size": [0.2] * 30}, {"x": [xb] * 30, "size": [0.1] * 30}]}
    monkeypatch.setattr(speaker, "analyze", lambda *a, **k: an(0.65, 0.30))     # too far apart for one 9:16 crop: follow the larger face
    kf, _ = R.shot_framing("x.mp4", 0, 5, 0)
    assert abs(kf[0][1] - 0.65) < 0.05
    monkeypatch.setattr(speaker, "analyze", lambda *a, **k: an(0.55, 0.40))     # they fit together: aim at the midpoint
    kf, _ = R.shot_framing("x.mp4", 0, 5, 0)
    assert abs(kf[0][1] - 0.475) < 0.01


def test_critic_packet_names_the_real_headline_text():
    """Real finding: headline 'auto' was printed as the headline, so the critic judged a hook it could not read."""
    from clipper import viralcard as VC
    t = VC.critic_packet({"headline": "auto", "hook_text": "CAN'T RIDE A BIKE?", "final_start": 0, "final_end": 20, "title": "x"}, "x.png", "words")
    assert "CAN'T RIDE A BIKE?" in t and "on screen: auto" not in t


def test_critic_packet_uses_the_rendered_length():
    from clipper import viralcard as VC
    t = VC.critic_packet({"final_start": 0, "final_end": 34, "title": "x"}, "x.png", "w", dur=23.6)
    assert "Clip length 24s" in t


def test_caption_mask_hides_profanity_in_text_only():
    from clipper import captions as C
    assert C.mask("fucking") == "f******" and C.mask("Shit,") == "S***," and C.mask("hello") == "hello"


def test_live_chat_replay_on_disk_is_reused(tmp_path, monkeypatch):
    """Real finding: a second scan of the same VOD hit YouTube's 429 and ran with 'chat 0 msgs' although the replay was already on disk."""
    from clipper import lite
    (tmp_path / "chat.live_chat.json").write_text('{"replayChatItemAction":{"actions":[],"videoOffsetTimeMsec":"1000"}}\n')
    monkeypatch.setattr(lite, "_yt", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call yt-dlp")))
    lite.fetch_live_chat("u", None, tmp_path)


def test_potoken_start_reuses_a_running_provider_and_reports_missing_node(monkeypatch):
    from clipper import potoken
    monkeypatch.setattr(potoken, "provider_up", lambda url=None, timeout=3: True)
    assert potoken.start(4416)[0] is True
    monkeypatch.setattr(potoken, "provider_up", lambda url=None, timeout=3: False)
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: None)
    ok, msg = potoken.start(4416)
    assert not ok and "node" in msg


def test_judge_end_fix_cannot_balloon_a_clip_through_a_runaway_sentence():
    """Real finding: end_ok=false added 'one sentence' that was 125 s long (no punctuation in stream speech): a 20 s clip became 145 s."""
    from clipper import judge
    assert judge.JUDGE_FIX_MAX_GROW_S <= 30
    src = open(judge.__file__).read()
    assert "old_len + JUDGE_FIX_MAX_GROW_S" in src


def test_mask_leaves_mild_words_and_caption_shift_is_carried():
    from clipper import captions as C, job as J, render as R
    assert C.mask("damn") == "damn" and C.mask("shit") == "s***"
    assert "cap_shift" in J.CARRY
    assert "cap_shift" in open(R.__file__).read()


def test_auto_style_does_not_give_thin_cleanpro_to_loud_stream_stories():
    from clipper import captions as C
    assert C.auto_style("irl", {"judge": {"hook_type": "story", "emotion": 5}}) == "kinetic"
    assert C.auto_style("podcast", {"judge": {"hook_type": "story"}}) == "cleanpro"


def test_complete_edit_refuses_a_runaway_sentence():
    from clipper import job as J
    words = [{"w": f"w{i}", "s": i * .4, "e": i * .4 + .3, "p": .9} for i in range(300)]  # 120 s with no sentence end at all
    c = {"final_words": [10, 60], "final_start": 4.0, "final_end": 24.0, "issues": []}
    J._by_sentence(c, words, {"complete": True})
    assert c["final_end"] == 24.0 and "no_sentence_end_nearby" in c["issues"]


def test_qc_duration_expects_the_cold_open_teaser_on_top():
    import inspect
    from clipper import render as R
    src = inspect.getsource(R.qc)
    assert 'co["b"] - co["a"]' in src and 'not clip.get("skips")' in src


def test_window_cam_layout_graph_and_caption_band():
    from clipper import layouts as L
    g = L.graph("window_cam", {"cam": [0, 0, .29, .29], "game": [0, .056, 1, .888]}, 1080, 1920, 30)
    assert "boxblur" in g and "force_original_aspect_ratio=decrease" in g and "(main_w-overlay_w)/2" in g and g.count("overlay=") == 3
    assert L.recommend("irl", 16 / 9)[0]["layout"] == "window_cam" and L.recommend("irl", 16 / 9)[1]["layout"] == "split"
    assert "window_cam" in open(__import__("clipper.render", fromlist=["x"]).__file__).read()


def test_judge_end_ok_true_clears_the_punctuation_only_mid_sentence_flag():
    """Real finding: 'I'll keep my foot on the gas' (no full stop in the Whisper text) stayed 'ends_mid_sentence' although the judge read the edge and said it is complete."""
    import inspect
    from clipper import judge
    src = inspect.getsource(judge)
    assert 'j.get("end_ok")' in src and "judge_waived" in src and "B.quality(c[\"issues\"])" in src


def test_waive_edges_clears_only_what_the_judge_vouched_for():
    from clipper import judge
    c = {"issues": ["ends_mid_sentence", "dead_air"], "judge": {"end_ok": True}}
    judge.waive_edges(c)
    assert c["issues"] == ["dead_air"] and c["judge_waived"] == ["ends_mid_sentence"]
    c2 = {"issues": ["ends_mid_sentence"], "judge": {"end_ok": False}}
    judge.waive_edges(c2)
    assert c2["issues"] == ["ends_mid_sentence"]
    c3 = {"issues": ["ends_mid_sentence"], "kind": "event", "judge": {"end_ok": True}}
    assert judge.waive_edges(c3)["issues"] == ["ends_mid_sentence"]


def test_cold_open_range_never_ends_after_the_clip():
    from clipper import design as D
    words = [{"w": f"w{i}!" if i % 6 == 5 else f"w{i}", "s": i * .4, "e": i * .4 + .3, "p": .9} for i in range(70)]
    clip = {"final_start": 0.0, "final_end": 20.0, "peak": 15.0}
    r = D.cold_open_range(clip, words)
    assert r is None or r["b"] <= clip["final_end"]


def test_judge_validate_keeps_a_well_formed_cause_and_rejects_a_broken_one():
    from clipper import judge
    pk = {"candidates": [{"key": "k1", "window": [0, 50]}]}
    base = {"key": "k1", "hook": 7, "payoff": 7, "emotion": 7, "value": 7, "shareability": 7}
    items, errs = judge.validate({"results": [{**base, "cause": {"what": "helicopter blows up the car", "t": 3.5}}]}, pk)
    assert items and items[0]["cause"] == {"what": "helicopter blows up the car", "t": 3.5} and not errs
    items, errs = judge.validate({"results": [{**base, "cause": "explosion"}]}, pk)
    assert items and "cause" not in items[0] and any("cause" in e for e in errs)


def test_cause_edits_open_on_the_cause_cut_the_silence_and_name_the_event():
    from clipper import design as D
    words = [{"w": "oh", "s": 9.0, "e": 9.2}, {"w": "no", "s": 9.3, "e": 9.5}, {"w": "way", "s": 9.6, "e": 9.9}, {"w": "wow", "s": 12.0, "e": 12.3}]
    clip = {"final_start": 0.0, "final_end": 20.0, "hook_text": "STOP THE CAR!!", "cause": {"what": "helicopter blows up the car", "t": 5.0}}
    r = D.cause_edits(clip, words)
    assert r["ops"]["start_shift"] == 4.7                       # silent lead-in trimmed: opens 0.3 s before the cause
    assert r["ops"]["skip"].split("-")[0] == "0.8" and float(r["ops"]["skip"].split("-")[1]) > 3.0   # cause at 0.3 s into the new clip, +0.5 s kept = 0.8; first word 9.0 - 0.4 - 4.7 = 3.9
    assert "HELICOPTER" in r["ops"]["hook"] and r["cue"]["text"].startswith("*HELICOPTER")
    spoken_early = [{"w": w_, "s": 0.5 + k * 0.5, "e": 0.8 + k * 0.5} for k, w_ in enumerate("wait this is the part".split())] + words   # real speech before the cause: never trimmed
    assert "start_shift" not in D.cause_edits(clip, spoken_early)["ops"]
    assert D.cause_edits({"final_start": 0.0, "final_end": 20.0}, words)["ops"] == {}


def test_dark_footage_gets_a_bounded_lift_and_bright_footage_none(tmp_path):
    import subprocess
    from clipper import layouts as L, render as R
    from clipper.util import ffmpeg
    dark, bright = tmp_path / "dark.mp4", tmp_path / "bright.mp4"
    for f, col in ((dark, "0x202020"), (bright, "0xC0C0C0")):
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={col}:s=320x180:d=3:r=10", str(f)], check=True)
    g = R.dark_lift(dark, 0, 3)
    assert g is not None and 1.0 < g <= 1.7
    assert R.dark_lift(bright, 0, 3) is None
    assert "eq=gamma=1.40" in L.graph("window_cam", {"cam": [0, 0, .3, .3]}, 1080, 1920, 30, lift=1.4)
    assert "eq=gamma=1.40" not in L.graph("window_cam", {"cam": [0, 0, .3, .3]}, 1080, 1920, 30)


def test_action_center_finds_motion_and_ignores_the_cam_corner(tmp_path):
    import subprocess
    from clipper import render as R
    from clipper.util import ffmpeg
    f = tmp_path / "m.mp4"   # a bright box sweeping on the RIGHT, plus constant flicker in the top-left (the stream's own webcam)
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x180:d=4:r=10",
                    "-vf", "drawbox=x=220:y=100:w=40:h=40:color=white:t=fill:enable='lt(mod(t*10,2),1)',drawbox=x=0:y=0:w=60:h=40:color=white@0.9:t=fill:enable='gt(mod(t*10,2),1)'", str(f)], check=True)
    cx, cy = R.action_center(f, 0.0, 3.0, None, (0, 0, 0.2, 0.25))
    assert cx > 0.6 and cy > 0.5
    zs = [{"t": 1.0, "dur": 2.0, "amt": 1.6, "ramp": 0.35}]
    from clipper import layouts as L
    g = L.graph("window_cam", {"cam": [0, 0, .3, .3]}, 1080, 1920, 30, zoom_ze=R.zoom_expr(1, zs), fit_wh=(1080, 540), focus=(cx, cy))
    assert "eval=frame" in g and "in_w-1080" in g


def test_reaction_without_a_visible_cause_is_flagged_and_a_cause_marker_clears_it():
    from clipper import attention as A
    words = [{"w": w, "s": 5.0 + i * 0.4, "e": 5.3 + i * 0.4} for i, w in enumerate(["Oh", "my", "god", "no", "f******", "way"])]
    b = A.reaction_bursts(words)
    assert b == [5.0]
    still = [0.5] * 12                                   # nothing changes before the reaction
    assert [f[1] for f in A.cause_findings(b, still)] == ["reaction_without_cause"]
    assert A.cause_findings(b, still, cues_rel=[3.5]) == []                    # a cause label 1.5 s before: fine
    busy = [0.5] * 3 + [9.0] + [0.5] * 8                  # something explodes at second 3
    assert A.cause_findings(b, busy) == []
    assert [f[1] for f in A.cause_findings(b, busy, luma=30.0)] == ["cause_too_dark"]   # it moves but the footage is too dark to read (the real complaint)
    assert A.cause_findings(b, busy, cues_rel=[3.5], luma=30.0) == []                  # a cause label rescues it


def test_streamer_memory_does_not_overwrite_the_content_profile_in_plan_json():
    import inspect
    from clipper import job as J
    src = inspect.getsource(J)
    blk = src[src.index("sprof = streamers.get"):src.index('jsave(j.p("plan.json"), {"clips": clips, "judging": cost, "profile": prof})')]
    assert "\n        prof = streamers.get" not in blk and "sprof = streamers.get" in blk


def test_design_validate_keeps_the_cause_flag_on_a_cue():
    from clipper import design as D
    clean, errs = D.validate({"cues": [{"s": 3.0, "e": 4.8, "text": "*WALL EXPLODES*", "cause": True}, {"s": 9.0, "text": "*LAUGHS*"}]}, 20.0)
    assert clean["cues"][0].get("cause") is True and "cause" not in clean["cues"][1]


def test_cue_pill_offset_is_a_parameter_so_window_cam_keeps_it_in_the_clear_band():
    import inspect
    from clipper import captions as C
    assert "cue_dy" in inspect.signature(C.build).parameters
    assert "{seam - y_offset + cue_dy}" in inspect.getsource(C.build)


def test_window_zoom_runs_on_the_source_crop_before_the_single_downscale():
    from clipper import layouts as L, render as R
    zs = [{"t": 1.0, "dur": 2.0, "amt": 1.6, "ramp": 0.35}]
    g = L.graph("window_cam", {"cam": [0, 0, .3, .3], "game": [0, .056, 1, .888]}, 1080, 1920, 30, zoom_ze=R.zoom_expr(1, zs), fit_wh=(1080, 540), focus=(.7, .5), fit_src=(1920, 959))
    seg = [x for x in g.split(";") if "eval=frame" in x][0]
    assert seg.index("eval=frame") < seg.index("force_original_aspect_ratio=decrease")   # zoom first at source size, then the one fit scale


def test_verify_cache_is_keyed_on_the_file_not_only_the_second_range(tmp_path, monkeypatch):
    """Real finding: range_0_13.json from an older cut served stale words for a new render of similar length."""
    import subprocess
    from clipper import transcribe as T, verify as V
    from clipper.util import ffmpeg
    seen = []
    monkeypatch.setattr(T, "transcribe_ranges", lambda src, ranges, cache, *a, **k: seen.append(str(cache)) or [])
    for name, d in (("a.mp4", 3), ("b.mp4", 3)):
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s=64x64:d={d}:r=5", "-f", "lavfi", "-i", "sine=d=3", "-shortest", str(tmp_path / name)], check=True)
    V.verify_caption_timing(tmp_path / "a.mp4", [{"w": "x", "s": 0, "e": 1}], cache=str(tmp_path / "c"))
    V.verify_caption_timing(tmp_path / "b.mp4", [{"w": "x", "s": 0, "e": 1}], cache=str(tmp_path / "c"))
    assert len(set(seen)) == 2


def test_caption_word_ends_are_clamped_so_a_pause_is_not_captioned():
    """Real finding: Whisper stretched "I'll" over a 2.3 s pause, so it stayed on screen the whole time and the line never broke."""
    from clipper import captions as C
    ws = [{"w": "that's", "s": 8.0, "e": 8.4}, {"w": "I'll", "s": 10.49, "e": 12.81}, {"w": "keep", "s": 12.94, "e": 13.04}]
    t = C.tight_ends(ws)
    assert t[1]["e"] - t[1]["s"] <= 0.5 and t[0]["e"] == 8.4 and t[2]["e"] == 13.04
    p = {**C.BASE, **C.PRESETS["kinetic"]}
    ch = C.chunks(C.prepare(t, p, {}), p)
    assert len(ch) == 3                     # both silences (2.1 s and 1.9 s) now break the line instead of holding the word through them


def test_verify_defaults_to_a_stronger_model_than_the_one_that_timed_the_captions():
    import subprocess, sys
    out = subprocess.run([sys.executable, "-m", "clipper", "verify", "--help"], capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent)).stdout
    assert "large-v3" in out


def test_judge_story_field_is_validated_and_generic_wow_is_rejected():
    from clipper import judge
    pk = {"candidates": [{"key": "k1", "window": [0, 50]}]}
    base = {"key": "k1", "hook": 7, "payoff": 7, "emotion": 7, "value": 7, "shareability": 7}
    good = {"hook": "Did you catch GTA 6's Fast & Furious ending?", "payoff_t": 18.5, "payoff": "beach scene mirrors Brian's goodbye", "wow": "GTA 6 copies the Fast & Furious ending"}
    items, errs = judge.validate({"results": [{**base, "story": good}]}, pk)
    assert items[0]["story"]["payoff_t"] == 18.5 and not errs
    items, errs = judge.validate({"results": [{**base, "story": {**good, "wow": "no way"}}]}, pk)
    assert "story" not in items[0] and any("generic" in e for e in errs)


def test_story_edits_hook_headline_payoff_label_and_button():
    from clipper import design as D
    clip = {"final_start": 100.0, "final_end": 140.0, "story": {"hook": "Did you catch GTA 6's secret ending?", "payoff": "beach scene", "wow": "copies Fast & Furious", "payoff_t": 120.0}}
    r = D.story_edits(clip, [])
    assert r["ops"]["hook"].startswith("Did you catch") and r["ops"]["end_shift"] < -10      # 20 s of tail after the payoff is cut down to the button
    assert r["cue"]["cause"] is True and r["cue"]["text"].startswith("*COPIES")
    assert D.story_edits({"final_start": 0.0, "final_end": 20.0}, [])["ops"] == {}
    assert D.story_edits({**clip, "story": {**clip["story"], "payoff_t": 500.0}}, [])["ops"] == {}   # payoff outside the clip: ignored


def test_virality_penalises_a_judged_clip_with_no_story():
    from clipper import virality as V
    base = {"judge": {"hook": 8, "payoff": 8, "emotion": 8, "value": 8, "shareability": 8, "end_ok": True, "standalone": True}, "evidence": 4.0, "boundary_quality": 1.0}
    with_story = V.score({**base, "story": {"hook": "h", "payoff": "p", "wow": "specific wow here", "payoff_t": 5.0}})["virality"]
    assert V.score(base)["virality"] < with_story and any("no story" in w for w in V.score(base)["why"])


def test_story_findings_flag_no_story_dead_tail_and_front_loaded_payoff():
    from clipper import attention as A
    base = {"final_start": 100.0, "final_end": 130.0}
    assert [f[1] for f in A.story_findings(base)] == ["no_story"]
    st = {"hook": "h", "payoff": "p", "wow": "a specific wow", "payoff_t": 118.0}
    assert A.story_findings({**base, "story": st}) == [] or [f[1] for f in A.story_findings({**base, "story": st})] == ["dead_tail_after_payoff"]
    assert [f[1] for f in A.story_findings({**base, "story": {**st, "payoff_t": 120.0}})] == ["dead_tail_after_payoff"]
    assert [f[1] for f in A.story_findings({**base, "story": {**st, "payoff_t": 103.0}})] == ["dead_tail_after_payoff", "payoff_front_loaded"]
    assert A.story_findings({**base, "story": {**st, "payoff_t": 127.0}}) == []
    assert A.story_findings({"final_start": 0.0, "final_end": 9.0, "kind": "event"}) == []


def test_story_edits_start_at_the_setup_and_end_on_a_pause_not_mid_phrase():
    from clipper import design as D
    ws = [{"w": w, "s": 100.0 + i * 0.3, "e": 100.25 + i * 0.3} for i, w in enumerate("fast and furious reference right there if you know you know".split())]
    ws += [{"w": "Everything", "s": 106.0, "e": 106.5}]            # 1.2 s pause, then a new phrase
    clip = {"final_start": 80.0, "final_end": 110.0, "story": {"hook": "h", "payoff": "p", "wow": "a specific wow here", "payoff_t": 100.0, "setup_t": 95.0}}
    r = D.story_edits(clip, ws)
    end = 110.0 + r["ops"]["end_shift"]
    assert abs(end - 103.6) < 0.4                                             # the end of "know you know", not mid-phrase
    assert end - (80.0 + r["ops"]["start_shift"]) >= D.STORY_MIN_S - 0.5      # references: never trimmed below ~15 s


def test_button_end_never_cuts_inside_continuous_speech():
    from clipper import design as D
    ws = [{"w": f"w{i}", "s": 100.0 + i * 0.3, "e": 100.3 + i * 0.3} for i in range(30)]   # no pauses at all
    assert D._button_end(ws, 100.0, 109.0) == 109.0
    ws2 = ws[:9] + [{"w": "stop", "s": 102.7, "e": 103.0}, {"w": "go", "s": 104.0, "e": 104.3}]
    assert 103.0 <= D._button_end(ws2, 100.0, 109.0) <= 103.3


def test_short_clips_can_auto_correct_a_tight_caption_offset():
    import inspect
    from clipper import cli
    src = inspect.getsource(cli.cmd_verify)
    assert 'cr["matched"] >= 8 and cr["late_share"] <= 0.15' in src


def test_headline_flips_from_question_to_answer_at_the_payoff():
    from clipper import captions as C, render as R
    ass = C.build([{"w": "hello", "s": 0.5, "e": 0.9, "i": 0}], 0.0, "kinetic", hook="Did GTA 6 copy Fast & Furious?", hook_dur=3.0, answer=("YES: SAME BEACH ENDING", 4.0, 7.0))
    hooks = [l for l in ass.splitlines() if ",Hook," in l and l.startswith("Dialogue")]
    assert len(hooks) == 2 and "DID GTA 6" in hooks[0] and "SAME BEACH" in hooks[1]
    assert hooks[0].split(",")[2] == "0:00:04.00"                                  # the question stays up until the answer replaces it
    clip = {"story": {"answer": "YES", "payoff": "p"}, "cues": [{"s": 2.0, "cause": True}, {"s": 5.0, "cause": True}]}
    assert R._answer(clip, 0.0, 9.0) == ("YES", 5.0, 9.0) and R._answer({"story": {}, "cues": []}, 0.0, 9.0) is None


def test_render_cache_key_includes_the_story():
    """The headline flip text comes from clip['story']; a changed answer must not reuse a stale render."""
    import inspect
    from clipper import render as R
    assert '"cap_shift", "story"' in inspect.getsource(R.render_clip)


def test_dead_frame_detects_a_blank_card_not_a_busy_picture():
    import numpy as np
    from clipper import attention as A
    rng = np.random.default_rng(1)
    busy = rng.integers(0, 255, (128, 72)).astype("uint8")
    card = np.full((128, 72), 40, dtype="uint8")
    assert A.dead_frame(card) and not A.dead_frame(busy)


def test_a_claimed_only_payoff_scores_below_a_visible_one():
    from clipper import virality as V
    base = {"judge": {"hook": 8, "payoff": 8, "emotion": 8, "value": 8, "shareability": 8, "end_ok": True, "standalone": True}, "evidence": 4.0, "boundary_quality": 1.0}
    st = {"hook": "h", "payoff": "p", "wow": "a specific wow here", "payoff_t": 5.0}
    vis = V.score({**base, "story": {**st, "proof": "visible"}})["virality"]
    cla = V.score({**base, "story": {**st, "proof": "claimed"}})
    assert cla["virality"] < vis and any("only claimed" in w for w in cla["why"])


def test_story_keeps_reference_min_length_and_short_is_major():
    from clipper import design as D
    words = [{"w": f"w{i}", "s": i * .5, "e": i * .5 + .4} for i in range(60)]
    clip = {"final_start": 0.0, "final_end": 30.0, "story": {"hook": "Q?", "payoff": "x", "wow": "big reveal here now", "payoff_t": 20.0, "setup_t": 17.0}}
    ops = D.story_edits(clip, words)["ops"]
    start = clip["final_start"] + ops.get("start_shift", 0)
    end = clip["final_end"] + ops.get("end_shift", 0)
    assert end - start >= D.STORY_MIN_S - 0.5


def test_highlight_punches_hook_rules_and_trial():
    from clipper import design as D, job as J
    ws = [{"w": w, "s": 100 + i * .5, "e": 100.4 + i * .5} for i, w in enumerate("so we go in and wait what no way bro wait what is that bro".split())]
    clip = {"final_start": 100.0, "final_end": 112.0, "story": {"payoff_t": 108.0}}
    ps = D.highlight_punches(clip, ws)
    assert 1 <= len(ps) <= D.PUNCH_MAX and all(b["t"] - a["t"] >= D.PUNCH_GAP for a, b in zip(ps, ps[1:])) and all(p["amt"] == 1.2 for p in ps)
    assert D.hook_issues("so we go in and now", ws)[0].startswith("hook repeats")
    assert any("words" in i for i in D.hook_issues("one two three four five six seven eight nine", ws))
    hs = J.trial_headlines({"hook_text": "Did she escape?", "story": {"hook": "Did she get away from the cops", "answer": "YES she escaped"}})
    assert len(hs) == 3 and len(set(hs)) == 3
