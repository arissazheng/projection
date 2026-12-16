# Room Explorer sites

- [Project report](https://room-explorer-cs180.rubymica256.chatgpt.site/) includes the recorded pot and computer demo, how we built the rooms, and the reconstruction experiments.
- [Playable demo](https://room-explorer-play.rubymica256.chatgpt.site/) opens the saved rooms in a browser. Choose a room, use WASD to walk, and drag the scene to look around. Drag an object marker to move the object.
- [Combined kitchen and living room](https://room-explorer-play.rubymica256.chatgpt.site/room/kitchen-living-room) opens the stitched reconstruction directly.

## Preview the report locally

From the repository root, run `python -m http.server 8080 --bind 127.0.0.1 --directory sites/room-explorer-report/dist` and open [localhost:8080](http://127.0.0.1:8080).

## Build the playable site locally

The player build uses Node.js, Git LFS, and the browser dependencies installed in `.room-explorer/tools` by the repository setup. See the [project setup](../README.md) for supported environments. Run these commands from the repository root.

```sh
git lfs pull --include="examples/andys_kitchen_interactive/objects/object_*.ply,examples/arissa_kitchen_6_interactive/objects/object_*.ply"
node sites/room-explorer-play/build.mjs
python -m http.server 8081 --bind 127.0.0.1 --directory sites/room-explorer-play/dist
```

Open [localhost:8081](http://127.0.0.1:8081). The large background models stream from the public Git LFS assets used in the published demo.
