#!/usr/bin/env bash
# Opt-in: fetch two community research skills at the commits that were audited (see skills/research-optional/README.md). Installs nothing else.
set -eu
cd "$(dirname "$0")/.."
dest=skills/third_party
mkdir -p "$dest"
fetch() {  # name url sha
  [ -d "$dest/$1/.git" ] && { echo "$1 already present"; return; }
  mkdir -p "$dest/$1" && cd "$dest/$1"
  git init -q && git remote add origin "$2"
  GIT_LFS_SKIP_SMUDGE=1 git fetch -q --depth 1 origin "$3" && git checkout -q FETCH_HEAD
  echo "$1 at $(git rev-parse --short HEAD)"
  cd - >/dev/null
}
fetch last30days-skill https://github.com/mvanhorn/last30days-skill 63e337378d3b32022110d0d2b3b7b72650a1afd4
fetch agent-reach https://github.com/Panniantong/Agent-Reach 8d9ecc1f5521fe7d223cde782aaa4005695e2671
echo "Read skills/research-optional/README.md before enabling either. No hooks, keys or cookies were set up."
