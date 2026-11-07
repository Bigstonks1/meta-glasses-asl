#!/usr/bin/env bash
# Create sibling git worktrees for parallel backend and mobile work.
# Safe to re-run: skips worktrees/branches that already exist.
#
#   meta-glasses-asl/           main          (contracts, docs, integration)
#   meta-glasses-asl-backend/   feat/backend  (backend/**)
#   meta-glasses-asl-mobile/    feat/mobile   (mobile/**)
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
repo_name="$(basename "$repo_root")"
parent="$(dirname "$repo_root")"
cd "$repo_root"

make_worktree() {
  local suffix="$1" branch="$2"
  local path="$parent/$repo_name-$suffix"

  # Match on the path suffix: Git for Windows prints C:/... while bash uses /c/...
  if git worktree list --porcelain | grep -q "^worktree .*/$repo_name-$suffix\$"; then
    echo "exists: $path ($branch)"
    return
  fi

  if git show-ref --verify --quiet "refs/heads/$branch"; then
    git worktree add "$path" "$branch"
  else
    git worktree add -b "$branch" "$path" main
  fi
  echo "created: $path ($branch)"
}

make_worktree backend feat/backend
make_worktree mobile  feat/mobile

echo
git worktree list
