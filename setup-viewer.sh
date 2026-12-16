#!/usr/bin/env bash
set -euo pipefail

tools_dir="$1"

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

install_model() {
    local model="$tools_dir/mediapipe/$1.task"
    [[ -f "$model" ]] && return 0
    curl -fsSL "https://storage.googleapis.com/mediapipe-models/$2/$1/float16/1/$1.task" -o "$model.part"
    mv "$model.part" "$model"
}

install_model hand_landmarker hand_landmarker
install_model pose_landmarker_lite pose_landmarker
