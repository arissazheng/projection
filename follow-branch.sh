#!/usr/bin/env bash
# Run Room Explorer and keep it on the latest commit of the current branch.
# Every 20 s this pulls (fast-forward only). Web code changes apply on the next page reload;
# a change to the server's Python code restarts the server, once no capture import is running.
# Ctrl+C stops both.
#
#   bash follow-branch.sh            # default port 8181
#   bash follow-branch.sh --port 8182
set -euo pipefail
cd "$(dirname "$0")"

python=.room-explorer/venv/bin/python
[[ -x "$python" ]] || python=python3
interval=${FOLLOW_INTERVAL:-20}

start() {
    "$python" -m room_explorer.server "$@" &
    server=$!
}
stop() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap 'stop; exit 0' INT TERM

# True while a capture import is being processed. Restarting then would kill the reconstruction.
busy() {
    grep -lqsE '"state": *"(queued|preparing|features|matching|alignment|training)"' \
        .room-explorer/scenes/*/status.json 2>/dev/null
}
pending=false

start "$@"
while sleep "$interval"; do
    if $pending && ! busy; then
        echo 'follow-branch: import finished, restarting with the new server code'
        stop
        start "$@"
        pending=false
    fi
    before=$(git rev-parse HEAD)
    if ! git pull --ff-only -q 2>/dev/null; then
        echo "follow-branch: pull failed (local changes or no network); still serving $(git rev-parse --short HEAD)" >&2
        continue
    fi
    after=$(git rev-parse HEAD)
    [[ "$before" == "$after" ]] && continue
    echo "follow-branch: updated to $(git log --oneline -1)"
    if ! git diff --quiet "$before" "$after" -- room_explorer requirements.txt; then
        if busy; then
            echo 'follow-branch: server code changed; restarting after the current import finishes'
            pending=true
        else
            echo 'follow-branch: server code changed, restarting'
            stop
            start "$@"
        fi
    else
        echo 'follow-branch: reload the page to use the new version'
    fi
    if ! git diff --quiet "$before" "$after" -- setup.sh requirements.txt; then
        echo 'follow-branch: setup.sh or requirements changed; run bash setup.sh when convenient' >&2
    fi
done
