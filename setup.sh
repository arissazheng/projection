#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
workspace="$PWD/.room-explorer"
tools_dir="$workspace/tools"

case "${1:-}" in
    ''|--cuda) ;;
    *) echo 'Usage: bash setup.sh [--cuda]' >&2; exit 2 ;;
esac

migrated=false
for previous_workspace in .room-walkthrough .room-window; do
    if [[ -d "$previous_workspace" && ! -e "$workspace" ]]; then
        mv "$previous_workspace" "$workspace"
        migrated=true
    fi
done
mkdir -p "$workspace"
if [[ -d .walkthrough-data && ! -e "$workspace/scenes" ]]; then
    mv .walkthrough-data "$workspace/scenes"
fi
if [[ -d .walkthrough-tools && ! -e "$tools_dir" ]]; then
    mv .walkthrough-tools "$tools_dir"
fi

if [[ ${1:-} == --cuda ]]; then
    python=python3
    "$python" -m pip install -r requirements.txt ninja gsplat==1.5.3 scipy 'transformers>=5.24,<6' accelerate
    # Same pycolmap version, built with CUDA, so feature matching runs on the GPU.
    pycolmap_version=$(sed -n 's/^pycolmap==//p' requirements.txt)
    "$python" -m pip uninstall -y pycolmap
    "$python" -m pip install "pycolmap-cuda12==$pycolmap_version"
else
    command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 1; }
    python=.room-explorer/venv/bin/python
    export UV_PYTHON_INSTALL_DIR="$tools_dir/python"
    export UV_CACHE_DIR="$tools_dir/uv-cache"
    if [[ "$migrated" == true || ! -x "$python" ]]; then
        uv venv --clear --python 3.12 "$workspace/venv"
    fi
    uv -q pip install --python "$python" -r requirements.txt

    brush_dir="$tools_dir/brush"
    brush_package=brush-app-aarch64-apple-darwin
    if [[ -z ${BRUSH_BIN:-} && ! -x "$brush_dir/$brush_package/brush_app" ]]; then
        if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
            echo 'Set BRUSH_BIN to a Brush 0.3.0 executable for this platform, or use --cuda.' >&2
            exit 1
        fi
        mkdir -p "$brush_dir"
        curl -fsSL "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/$brush_package.tar.xz" \
            -o "$brush_dir/brush.tar.xz"
        printf '%s  %s\n' '65b2631398c839be3c1d4d7160fe2326389dec87830aac0710985e6690a1048c' \
            "$brush_dir/brush.tar.xz" | shasum -a 256 -c -
        tar -xJf "$brush_dir/brush.tar.xz" -C "$brush_dir"
        rm "$brush_dir/brush.tar.xz"
    fi
fi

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

printf 'Run %s -m room_explorer.server and open http://127.0.0.1:8181/\n' "$python"
