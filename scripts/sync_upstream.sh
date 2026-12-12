#!/usr/bin/env bash
set -euo pipefail

# Sync this soft-fork cleanly with upstream ViceVerse-cz/Serein.
# Usage:
#   ./scripts/sync_upstream.sh          # rebase 'fork' onto upstream/main (default)
#   ./scripts/sync_upstream.sh --merge  # merge upstream/main into 'fork' instead of rebase
#   ./scripts/sync_upstream.sh --check  # dry-run fetch & show incoming upstream commits

MODE="rebase"
if [[ "${1:-}" == "--merge" ]]; then
  MODE="merge"
elif [[ "${1:-}" == "--check" ]]; then
  MODE="check"
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--merge|--check]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! git diff-index --quiet HEAD --; then
  echo "ERROR: Working tree has uncommitted changes. Commit or stash them first." >&2
  exit 1
fi

if ! git remote get-url upstream >/dev/null 2>&1; then
  echo "Adding missing 'upstream' remote -> https://github.com/ViceVerse-cz/Serein.git"
  git remote add upstream https://github.com/ViceVerse-cz/Serein.git
fi

echo "==> Fetching upstream/main..."
git fetch upstream main --tags

BEHIND_COUNT="$(git rev-list --count HEAD..upstream/main)"
echo "==> Upstream has $BEHIND_COUNT new commit(s) ahead of HEAD."

if [[ "$MODE" == "check" ]]; then
  if [[ "$BEHIND_COUNT" -gt 0 ]]; then
    git log --oneline HEAD..upstream/main | head -n 40
  fi
  exit 0
fi

CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$CURRENT_BRANCH" == "main" ]]; then
  echo "ERROR: You are on 'main'. Switch to 'fork' first (git checkout fork)." >&2
  exit 1
fi

echo "==> Fast-forwarding local 'main' mirror to upstream/main..."
git fetch upstream main:main

if [[ "$BEHIND_COUNT" -eq 0 ]]; then
  echo "==> Branch '$CURRENT_BRANCH' is already up to date with upstream/main."
  exit 0
fi

if [[ "$MODE" == "rebase" ]]; then
  echo "==> Rebasing '$CURRENT_BRANCH' onto upstream/main..."
  git rebase upstream/main
else
  echo "==> Merging upstream/main into '$CURRENT_BRANCH'..."
  git merge --no-edit upstream/main
fi

if command -v cargo >/dev/null 2>&1; then
  echo "==> Running cargo check on workspace..."
  cargo check --locked
else
  echo "==> Note: 'cargo' not found in PATH; skipping Rust build check."
fi

echo "==> Sync complete! Push with:"
if [[ "$MODE" == "rebase" ]]; then
  echo "    git push origin main && git push --force-with-lease origin $CURRENT_BRANCH"
else
  echo "    git push origin main && git push origin $CURRENT_BRANCH"
fi
