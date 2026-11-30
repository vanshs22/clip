# Reference skills: what they teach (re-read 2026-11, from SKILL.md/README pages; scripts not read) and our status

| rule | source | status |
|---|---|---|
| clip 15-55 s, peak 25-40 s; TikTok 21-34 s | claude-shorts | FIXED round 24 (min 12, target 15-35) |
| clip 20-60 s (stream default 15-45) | hubpost-clipper | same |
| clip 20-60 s | gta-clipper | same |
| 13 winning Shorts: 8-31 s, median ~16 s | reference-shorts.md | same |
| score hook .30 standalone .25 emotion .20 value .15 payoff .10, min 60; boosters +5-10 (number, name, experience); red flags ("as I mentioned", unclear pronoun, cut-off end); clips >=2 min apart | claude-shorts | partial (judge rubric; no boosters) |
| hook text: line1 4-8 words, line2 3-6, never repeats first spoken words; top 200 px, 3.5 s | claude-shorts | MISSING |
| hook <=6 words caps, 2 s box, cliffhanger not summary, *word* colour | gta-clipper | partial |
| facecam TOP 40%, game 60%, captions on the seam, face_zoom 1.15 | gta-clipper, hubpost, 10/13 winners | FIXED: `face_top` layout |
| game dialogue gets no captions; only streamer | gta-clipper | done (mask/nocaps) |
| punch-in both panes 1.5 s, max 2/clip, game zoom 1.2 | gta-clipper | MISSING (we have cause punch) |
| hubpost: steady framing, no zoom by default | hubpost | note: conflict, keep punch <=2 |
| start on setup few s before peak, breathe 2-3 s after, never cut on the peak | hubpost | we cut 2.6 s button: raise to >=2 s |
| stranger test; stands_alone >=6; keep 2-3x candidates, deliver fewer | hubpost | done (blind) |
| boring = inside jokes, greetings, housekeeping, waiting; moments = story/claim/confession/reaction to something visible/turn | hubpost | rubric |
| caption timing within 0.25 s (re-transcribe) | hubpost | done (verify) |
| skip dead air, menus, loading; GTA moments: reactions, chases, crashes, fails, NPC/police run-ins, wins | gta-clipper | agency test added |
| safe zones top 220, bottom 420, sides 100; nothing appears before it is said; punches >=1.5 s apart | claude-editing-skills | partial |
| trial reels: 3 promises of one clip (claim / post-headline / number+line), keep best 3-s hold | claude-editing-skills | MISSING (variants exist) |
| loudnorm -14, TP -1 | claude-shorts | done |
| winners: named streamer + NOVEL PLAYER ACTION + visible reaction; headline whole clip; seam captions; keyword colour; stage directions; peak tint | 13 Shorts | partial |

Not covered by these sources: cuts/s, SFX, music. free-claude-video-skills: no usable rules (zip only).
Lesson: every source says 15-60 s, a face/reaction, a visible subject action, stranger-clear. A 6 s claim-only cutscene clip breaks all of them.
