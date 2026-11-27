# Running clipper on Kaggle (free GPU) or CPU

The same code runs on both. `CLIPPER_DEVICE=cuda|cpu` forces the device; otherwise a GPU is used when `nvidia-smi` exists.

| stage | CPU | Kaggle GPU |
|---|---|---|
| transcription | `small` int8 | `large-v3-turbo` float16, batched |
| signals, sound events | ok | faster |
| render | libx264 | NVENC if ffmpeg has it, else libx264 |
| judging | in your IDE | in your IDE (never on Kaggle: no key, no model there) |

## Flow
1. Notebook `clipper_kaggle.ipynb`: run to the judge packet, download `packet.zip`.
2. In your IDE: judge the packet (`clipper judge JOB --submit submission.json` format), save the scores file.
3. Upload the scores, run the last cell, download `clips.zip`.

## Limits to know (not verified from here)
- Kaggle needs a phone-verified account to turn Internet on. Without it nothing can be downloaded: upload the video as a Dataset.
- YouTube commonly blocks datacenter IPs ("confirm you're not a bot"). Download locally and upload the file instead; cookies on a shared machine are a risk.
- Sessions are time-limited and the disk is wiped: download `out/` before it ends.
- The notebook was written from the CLI's help, not run on Kaggle. Expect to adjust paths on the first run; the job id is printed by `clipper process` (`job <id> next=...`).
