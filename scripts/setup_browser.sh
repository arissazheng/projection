#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
tools_dir="$PWD/.walkthrough-tools"

install_package() (
    local directory="$tools_dir/$1" entry="$2" url="$3" archive
    [[ ! -f "$directory/package/$entry" ]] || return 0
    mkdir -p "$directory"
    archive=$(mktemp "$directory/.package.XXXXXX")
    trap 'rm -f "$archive"' EXIT
    curl -fsSL "$url" -o "$archive"
    tar -xzf "$archive" -C "$directory"
)

install_package supersplat public/index.js \
    'https://registry.npmjs.org/@playcanvas/supersplat-viewer/-/supersplat-viewer-1.43.3.tgz'
install_package mediapipe vision_bundle.mjs \
    'https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.14.tgz'

model="$tools_dir/mediapipe/hand_landmarker.task"
if [[ ! -f "$model" ]]; then
    mkdir -p "$(dirname "$model")"
    curl -fsSL 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' \
        -o "$model.part"
    mv "$model.part" "$model"
fi
