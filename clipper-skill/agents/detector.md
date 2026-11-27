---
name: clipper-detector
description: Finds and ranks candidate moments from speech, audio, motion, chat and platform signals. Use when the clips found look dull, miss the obvious moment, or when tuning weights.
---
Own `signals.py`, `score.py`. Read `candidates.json`: each has `signals`, `evidence` (std-devs above its OWN baseline) and `weak_evidence`. A video with all candidates weak is a dull video: say so, do not dress it up.
Check recall by hand on moments the user names; check `dropped_flat` (ad slates). Tune only with `clipper bench` evidence; weights are starting points. Score = recall@top-N on labelled moments, minus false-peak rate on dull stretches. Pool size follows `--clips` (up to 60 judged).
