#!/usr/bin/env bash
set -euo pipefail

wt_root="$(git rev-parse --show-toplevel)"
common_dir="$(cd "$(git rev-parse --git-common-dir)" && pwd)"
main_root="$(dirname "$common_dir")"
main_data="$main_root/data"
target="$wt_root/data"

if [[ ! -d "$main_data" ]]; then
  echo "ERROR: main worktree data dir not found: $main_data" >&2
  exit 1
fi

if [[ -L "$target" ]]; then
  resolved="$(cd "$target" && pwd -P || true)"
  main_resolved="$(cd "$main_data" && pwd -P)"
  if [[ "$resolved" == "$main_resolved" ]]; then
    echo "data symlink already correct: $target -> $(readlink "$target")"
    exit 0
  fi
  echo "ERROR: $target is a symlink to $resolved, expected $main_resolved" >&2
  exit 1
fi

if [[ -e "$target" ]]; then
  echo "ERROR: $target already exists and is not a symlink; refusing to overwrite" >&2
  exit 1
fi

ln -s "$main_data" "$target"
echo "created symlink: $target -> $main_data"
