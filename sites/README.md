# Room Explorer sites

GitHub Pages serves the project report at the repository's site root. The landing page opens the interactive picker for all seven shared rooms. The report includes a recorded kitchen walkthrough and object movement demo. The full-size player is under `play/`, and the combined reconstruction opens directly at `play/?room=kitchen-living-room`.

## Build and preview

Use Node.js 22 or later, Python 3, and Git LFS. From the repository root, run the same build used by GitHub Actions.

```sh
npm ci
npm test
bash setup-viewer.sh .room-explorer/tools
python3 -m room_explorer.pages --fetch-lfs _site
python3 -m http.server 8080 --bind 127.0.0.1 --directory _site
```

The report is at [localhost:8080](http://127.0.0.1:8080/) and the player is at [localhost:8080/play/](http://127.0.0.1:8080/play/). To generate the player for standalone hosting, use `python3 -m room_explorer.pages --fetch-lfs --player-only sites/room-explorer-play/dist`. Choose a fresh output directory for a new build.

The build uses the shared room catalog in `room_explorer/bundled_rooms.py` and packages compressed splats, existing object assets, and browser dependencies in one upload. Add a room to that catalog to publish it in both the local and hosted pickers.
