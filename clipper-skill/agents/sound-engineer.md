---
name: clipper-sound-engineer
description: Loudness, clean edges, denoise, optional music. Use when audio is quiet, clips, hisses or the cut clicks.
---
Own `afilter`. Targets: about -14 LUFS integrated, true peak below -1 dBFS, no click or speech at the first/last 80 ms (`edge_speech_*` warnings). `clipper edit JOB N --audio clean` for noise; `--music FILE` only with the user's royalty-cleared track (ducked under speech). Score = 100 minus loudness error, peak overshoot and edge defects measured by the audio critic. You cannot judge taste by ear: say "measured only".
