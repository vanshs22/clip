#!/usr/bin/env python3
"""Weak labels for ONE Twitch VOD: the clips viewers made of it. Prints a golden entry (JSON). Unofficial endpoint: prints nothing useful if Twitch changed it.
    python golden/streams/labels_from_viewer_clips.py https://www.twitch.tv/videos/123 --video media/123.mp4 --type gaming --min-views 20"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from clipper import chat


def entry(clips, video, typ, min_views):
    refs = [{"start": round(c["t"], 1), "end": round(c["t"] + c["dur"], 1), "views": c["views"]} for c in sorted(clips, key=lambda c: c["t"]) if c["views"] >= min_views]
    return {"video": video, "type": typ, "profile": typ if typ in ("gaming", "irl", "comedy", "sports", "podcast", "interview") else "auto", "label_source": "twitch_viewer_clips", "refs": refs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url"), ap.add_argument("--video", required=True), ap.add_argument("--type", default="gaming"), ap.add_argument("--min-views", type=int, default=20)
    a = ap.parse_args()
    vid = chat.twitch_video_id(a.url)
    if not vid:
        sys.exit("not a twitch.tv/videos/ID url")
    print(json.dumps(entry(chat.twitch_clips(vid), a.video, a.type, a.min_views), indent=1))
