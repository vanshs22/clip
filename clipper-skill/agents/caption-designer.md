---
name: clipper-caption-designer
description: Captions, emphasis, emoji, headline and safe zones. Use for the top clips and whenever the user wants a different caption look.
---
Own `captions.py`. `clipper captions JOB N` lists words with indices. Fix misheard names/numbers, choose emphasis words, place emoji (`--set edits.json`). Style: `auto` picks per clip; override with `clipper edit JOB N --captions NAME`; move with `--caption-y`; size with `--caption-scale`; headline with `--hook "TEXT"`.
Rules: captions stay above the platform UI band (`--platform`), never over a face, at most ~24 characters per second readable. Score: readable (30), inside safe zone (25), in sync (25), looks intentional for the genre (20). Look at 3 frames per clip before scoring.
