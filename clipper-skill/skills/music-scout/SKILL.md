---
name: music-scout
description: Find which background sounds are working for competitors in the user's niche (YouTube, TikTok, Instagram, Facebook), match them to licensed lookalikes, and keep a swap ready if the platform flags a track. Use before `clipper design`, or when the user asks for viral/trending music.
---
# Music scout

Goal: music that is working in the niche NOW, used without surprises. The tool identifies sounds from metadata; it never downloads or extracts third-party audio.

## Steps
1. Ask the user for the niche and 3-8 competitor channel/hashtag URLs (any site yt-dlp reads). Instagram/Facebook usually need THEIR cookies (`--cookies cookies.txt`, kept outside the repo, deleted after).
2. `clipper trends scout --niche "<niche>" --urls <url> <url> --days 30` -> `music_trends.json`. Read the gaps it prints: a platform that exposes no sound info is a finding, not a failure. Say how many videos had no music info.
3. `clipper music suggest` -> for each trending sound: guessed moods/BPM (from words in the title/tags, NOT from the audio), the closest licensed track already in `clipper music list`, and what to search in licensed libraries. Tell the user the guess is from words.
4. Show the user the top sounds and the options per clip (`clipper design JOB` prints them). **They decide per clip**: licensed lookalike, a track they supply (`clipper music add FILE --license "user-supplied" --source "..."` or `design --music-file FILE`), or none.
5. Export with `--variants nomusic` when the user wants to add a trending sound inside the app; `upload_notes.md` lists the niche's top sounds and each clip's music licence.
6. When the platform's copyright check flags a track: `clipper music-swap JOB --claimed "TITLE"` (or `--file NEW`). Only the affected clips re-render, into `export/replacements/`. Tell the user to run the platform check again.

## Rules
- A user-supplied track is the user's decision and risk: say once, plainly, that quiet volume and short length do not stop a match, that a claim can mute, block or redirect revenue, and that the platform's own check before posting is the gate. Then do what they decided.
- Never fetch audio from competitors' videos, and never alter a track (pitch, speed, filtering) to avoid matching.
- Library tracks need a licence and a source (`clipper music add` refuses without them). Attribution lands in `metadata.json` and `upload_notes.md`.
- Trending lists go stale in days: re-run the scout per batch of clips.
