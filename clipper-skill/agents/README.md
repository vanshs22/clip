# clipper agent team

One specialist per job. Producers make things, critics grade them, the improver fixes what critics found. A critic never grades its own producer's work.
Agents are plain files: Claude Code loads them as subagents (`agents/*.md`); in other IDEs read the file and follow it as a role. They call the `clipper` CLI for every measurement and add judgment on top. No API key.

| agent | kind | owns | pass |
|---|---|---|---|
| orchestrator | lead | the run, the loop, the honest report | all gates |
| scout | producer | ingest, chat, transcript | 90 |
| detector | producer | candidates and ranking | benchmark gate |
| judge | producer | scores and the finalists' ranking | agreement with labels |
| boundary-surgeon | producer | exact in/out, complete endings | cuts 100, endings 95 |
| framing-editor | producer | crop, zoom, layout | 90 |
| caption-designer | producer | captions, hook, safe zones | 90 |
| sound-engineer | producer | loudness, edges, music | 90 |
| retention-critic | critic | first 3 s, pace, payoff | 80 |
| qc-critic | critic | files, specs, edges, limits | 0 blockers |
| improver | fixer | one smallest fix per finding | finding gone, none new |
| benchmarker | referee | `golden/`, `clipper bench`, critic calibration | no regression |

## Scorecard (what every agent writes: `JOB/scorecards/<agent>.json`, and `clipper score JOB` computes the composite from the plan, the QC report and the critic reports into `scorecards/clip_NN.json`)
```json
{"agent": "boundary-surgeon", "clip": 3, "score": 92, "gate": "pass|fail|not_assessed",
 "metrics": {"edge_speech_start": false, "edge_speech_end": false, "ending_complete": true},
 "findings": [{"severity": "blocker|major|minor", "code": "ends_mid_sentence", "evidence": "measured value or the frame/time you opened",
               "expected": "...", "fix": "clipper edit JOB 3 --complete", "fix_target": "boundaries|framing|audio|source|transcript|selection"}]}
```
Severity points: blocker 25, major 10, minor 2 (subtracted from 100). Evidence is mandatory; a finding without it is rejected. "not_assessed" is a legal score when the agent cannot see or hear: never a guess.

## Loop (every clip)
1. Producers run and write scorecards. 2. Critics grade from the real files (measure first, then look). 3. Improver applies ONE structural fix per clip per round (`clipper edit`), only that clip re-renders. 4. Critics grade again.
Stop when every gate passes. Stop on plateau (gain under 2 points for 2 rounds) or after 5 rounds: re-select the moment (`fix_target: selection`) or drop it and say why. `source` and `transcript` findings are reported, never "fixed".
Composite = 0.30 retention + 0.25 cut/ending + 0.15 captions/framing + 0.15 audio + 0.15 moment strength. Export needs zero blockers and composite >= 80.

## Never
Loosen a gate to get a pass. Write "looks good" about frames you did not open. Apply a layout the user did not approve. Publish anything.

## Review mode (what the user sees)
`clipper run ... --review`: four approvals in order (`clips`, `design`, `captions`, `final`), each tied to the plan it was given for (change the clips and later approvals go stale). `design` and `final` need `clipper check` to have passed for the current plan: automatic critics clean, composite >= 80 per clip, and the vision step either performed (contact sheets opened) or recorded as unavailable. `clipper stage JOB` says what is next. The orchestrator asks; only the user's yes is recorded.
