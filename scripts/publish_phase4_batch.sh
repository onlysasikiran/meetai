#!/usr/bin/env bash
set -euo pipefail
branch=phase-4-delivery
folder="results/phase4/checkpoints/$MEETAI_BATCH"
test "$GITHUB_REF_NAME" = "$branch"
test -f "$folder/done.json"
dest="$RUNNER_TEMP/meetai-result-publish"
git config user.name 'github-actions[bot]'
git config user.email '41898282+github-actions[bot]@users.noreply.github.com'
for attempt in {1..10}; do
    git fetch --no-tags origin "refs/heads/$branch:refs/remotes/origin/$branch"
    ref="refs/remotes/origin/$branch"
    if python - "$ref" "$folder" <<'PYTHON'
import hashlib
import json
import pathlib
import subprocess
import sys

ref, folder = sys.argv[1:]
try:
    remote = json.loads(subprocess.check_output(
        ["git", "show", f"{ref}:{folder}/done.json"], stderr=subprocess.DEVNULL
    ))
    local = json.loads(pathlib.Path(folder, "done.json").read_text())
    assert remote["protocol"] == local["protocol"] and remote["batch"] == local["batch"]
    assert set(remote["files"]) == set(local["files"])
    for name, expected in remote["files"].items():
        data = subprocess.check_output(["git","show",f"{ref}:{folder}/{name}"],stderr=subprocess.DEVNULL)
        assert hashlib.sha256(data).hexdigest() == expected
except (AssertionError, KeyError, OSError, ValueError, subprocess.CalledProcessError):
    sys.exit(1)
PYTHON
    then
        echo "The completed batch is already on GitHub."
        exit 0
    fi
    git worktree add --quiet --detach "$dest" "$ref"
    mkdir -p "$dest/$folder"
    cp -a "$folder/." "$dest/$folder/"
    git -C "$dest" add -- "$folder"
    git -C "$dest" commit --quiet -m "Checkpoint Phase 4 batch $MEETAI_BATCH"
    if git -C "$dest" push origin "HEAD:refs/heads/$branch"; then exit 0; fi
    git worktree remove --force "$dest"
    sleep $((attempt + RANDOM % 5))
done
exit 1
