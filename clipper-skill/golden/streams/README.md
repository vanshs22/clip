# Stream benchmark (labels only: no footage is stored here)

Nothing in this folder is data yet. The existing `golden/golden.json` covers four interview/panel scenes and says so; this folder is where gaming, IRL, comedy and sports labels go once you have VODs you own or may analyse.

## 1. Entries
`golden.json` (same shape `clipper bench` reads, see `labels.example.json`): `{"entries":[{"video": PATH, "type": "gaming", "profile": "gaming", "chat": PATH?, "refs": [{"start": s, "end": e}]}]}`. `refs` are moments a human judged good.
Aim for 40-60 refs over at least 10 VODs, several streamers, each genre separate. Report numbers per type, never pooled.

## 2. Get the media (yourself, rights permitting)
```bash
bash golden/streams/fetch.sh urls.txt media/        # urls.txt: one VOD URL per line; yt-dlp + chat
```
## 3. Labels
- Hand labels: write `refs` yourself (start/end in seconds). These are the ground truth.
- Weak labels from viewer clips (Twitch): `python golden/streams/labels_from_viewer_clips.py https://www.twitch.tv/videos/ID --video media/ID.mp4 >> golden.json-entry`
  Noisy: viewers clip jokes and reactions more than plays, and only popular VODs have clips.
- **Never score a run with viewer-clip labels while the `clips` signal is on** (it would predict its own label): `CLIPPER_EXCLUDE_SIGNALS=clips clipper bench ...`.

## 4. Numbers
`clipper bench golden/streams/golden.json` -> recall, start/end error, `word_cut_rate` (must be 0), `ending_complete_rate`, `tail_seconds`, per type.
Fit weights: `CLIPPER_EXCLUDE_SIGNALS=clips python scripts/fit_weights.py golden/streams/golden.json -o weights.json`, then `CLIPPER_WEIGHTS=weights.json`. Keep the file only if held-out accuracy beats the hand-set weights on a DIFFERENT set of VODs.
