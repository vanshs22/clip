#!/usr/bin/env bash
# Download the VODs you listed (one URL per line) and their chat. You are responsible for the right to analyse them. Needs yt-dlp (+ node for YouTube).
set -eu
urls="${1:?urls.txt}"; out="${2:-media}"
mkdir -p "$out"
while read -r u; do
  [ -z "$u" ] && continue
  yt-dlp --no-playlist -N 4 -f "bv*[height<=720]+ba/b[height<=720]" -o "$out/%(id)s.%(ext)s" "$u"
done < "$urls"
echo "media in $out; chat is fetched by 'clipper process' (twitch/kick VODs) or pass --chat FILE"
