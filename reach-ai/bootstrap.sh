#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest="${1:-engine}"
if [[ -e "$dest" ]]; then
  printf '%s\n' "Target already exists; choose an unused directory: $dest" >&2
  exit 2
fi
git clone --no-checkout https://github.com/hzyhhzy/KataGomo.git "$dest"
git -C "$dest" checkout --detach 9af5383a55ceafb926c15d7a79f5ee5cc3b33cd3
cp -a overlay/. "$dest/"
mkdir -p "$dest/models"
cp models/Reach-R194.bin.gz "$dest/models/"
sha256sum -c <(printf '%s  %s\n' '7d73b2a740e312ae1c0ef6b8fcf4339725566ff0ec0c46dd0756e4451eeb0a45' "$dest/models/Reach-R194.bin.gz")
printf '%s\n' "Source ready: $dest"
