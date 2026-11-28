# 13 working GTA 6 Shorts: what they do (looked at frames, 8 per clip; not a benchmark)

Source: 13 of 14 distinct Shorts the user supplied (one failed with HTTP 403). Views 28k-3.57M. Downloaded at 480x854.

| measured | value |
|---|---|
| duration | 8-31 s for 12 clips (median ~16 s), one 58 s top-5 list |
| layout | streamer face on top (about 40% of frame) + game below in 10 of 13; two game-only with a small overlay |
| first frame (t=0.05 s) | already mid-action or a face mid-reaction in every clip; no intro |
| headline / context line | on screen for the WHOLE clip in 8 of 13 ("W streamer moment", "GTA 6 PHYSICS ARE NOT REAL", "Speed picked up and threw a Chameleon at an NPC in GTA 6") |
| captions | big, word-by-word, centred on the seam between face and game, keyword colour (LUCIA pink, $250,000 green) |
| stage-direction captions | "*USING CHEAT CODE*", "*CAUGHT*", "*SHOOTS*", "*LAUGHS*" in the 3.57M-view clip |
| peak effects | colour tint flashes (purple, green) and glitch on the punchline in 3 clips |
| open loop | top-5 list that fills in as it goes; "Wait Lucia stay there.." |
| ending | cuts right after the payoff or the reaction face; no outro |

Ours at the time: 35-45 s clips, headline for 3 s, captions at the bottom over the game, no stage directions, no peak effect.
Built from this: `critics.opening` (slow open, no headline, static first 3 s, length), `edit --headline-full on`.
Not built yet: seam captions, stage-direction captions, colour keywords, peak tint, cold open, loop ending.
Limit: 13 winners, no losers, so none of this shows what predicts views.
