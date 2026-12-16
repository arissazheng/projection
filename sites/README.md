# Room Explorer sites

GitHub Pages serves the project report at the repository's site root. The landing page embeds the player under `play/`. The combined reconstruction also opens directly at `play/?room=kitchen-living-room`.

## Build and preview

From the repository root, run the same build used by GitHub Actions.

```sh
bash setup-viewer.sh .room-explorer/tools
python3 -m room_explorer.pages --fetch-lfs _site
python3 -m http.server 8080 --bind 127.0.0.1 --directory _site
```

The report is at [localhost:8080](http://127.0.0.1:8080/) and the player is at [localhost:8080/play/](http://127.0.0.1:8080/play/). To generate the player for standalone hosting, use `python3 -m room_explorer.pages --fetch-lfs --player-only sites/room-explorer-play/dist`. Choose a fresh output directory for a new build.
