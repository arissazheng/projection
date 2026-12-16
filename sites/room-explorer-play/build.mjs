import { execFileSync } from 'node:child_process';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = dirname(fileURLToPath(import.meta.url));
const repo = resolve(process.argv[2] ?? join(site, '../..'));
const output = join(site, 'dist');
// Keep the hosted model URLs tied to the room assets used in the published demo.
const revision = '723107e7fd3f6f4a3435358dfeef673ca2d6d665';
const modelOrigin = `https://media.githubusercontent.com/media/arissazheng/projection/${revision}`;
const tools = join(repo, '.room-explorer/tools');

const scenes = [
  { id: 'kitchen-interactive', source: 'andys_kitchen_interactive', title: "Andy's Kitchen",
    model: 'objects/scene_without_objects_filled.ply', objects: true },
  { id: 'kitchen-living-room', source: 'andys_kitchen_living_room', title: "Andy's Kitchen + Living Room",
    model: 'scene.ply', objects: false },
  { id: 'arissa-kitchen-6-interactive', source: 'arissa_kitchen_6_interactive', title: "Arissa's Kitchen",
    model: 'objects/scene_without_objects.ply', objects: true },
];

async function copy(source, relative) {
  const path = join(output, relative);
  await mkdir(dirname(path), { recursive: true });
  await copyFile(source, path);
}

async function write(relative, contents) {
  const path = join(output, relative);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, contents, 'utf8');
}

function replace(source, before, after) {
  if (!source.includes(before)) throw new Error(`Update the browser build adapter for ${before}`);
  return source.replace(before, after);
}

const web = join(repo, 'web');
let html = await readFile(join(web, 'index.html'), 'utf8');
const landing = await readFile(join(site, 'landing.html'), 'utf8');
const landingStart = html.indexOf('    <section id="landing"');
const viewerStart = html.indexOf('    <section id="stage"');
if (landingStart === -1 || viewerStart <= landingStart) throw new Error('Update the hosted landing page adapter');
html = html.slice(0, landingStart) + landing.trimEnd() + '\n\n' + html.slice(viewerStart);
html = replace(html, 'id="record-button"', 'id="record-button" hidden');
html = replace(html, '#1f7f80', '#151614');
html = replace(html, 'family=DotGothic16&family=Pixelify+Sans:wght@500;700',
  'family=Geist:wght@400;500;600;650;700&family=Instrument+Serif');
html = replace(html, '<title>Room Explorer</title>', '<title>Room Explorer · Playable Demo</title>');
await write('index.html', html);

let app = await readFile(join(web, 'app.js'), 'utf8');
app = replace(app, "const DEFAULT_MODE = 'gestures';", "const DEFAULT_MODE = 'keyboard';");
app = replace(app, "if (localStorage.getItem(MODE_KEY) === 'keyboard') lastEntryMode = 'keyboard';",
  "if (localStorage.getItem(MODE_KEY) === 'gestures') lastEntryMode = 'gestures';");
app = replace(app, "const mode = requested === 'keyboard' || requested === 'projector' ? 'keyboard' : DEFAULT_MODE;",
  "const mode = requested === 'gestures' ? 'gestures' : DEFAULT_MODE;");
app = replace(app, 'contentUrl: `${scene.url}/${model}`,', 'contentUrl: scene.modelUrl ?? `${scene.url}/${model}`,\n      contentFilename: model.split(\'/\').pop(),');
app = replace(app, "fetch('/api/scenes', { cache: 'no-store' })", "fetch('/rooms.json')");
app = replace(app, "roomMeta.textContent = room.objects ? 'Has movable objects. Drag their dots, or grab them with your hand.' : 'Walk around and take a look.';",
  "roomMeta.textContent = room.objects ? 'Walk through the room and move objects.' : 'Explore the connected kitchen and living room.';");
app = replace(app, "enterButton.disabled = false;",
  "if (room.modelSize) roomMeta.textContent += ` Scene download: ${room.modelSize} MB.`;\n  enterButton.disabled = false;");
await write('viewer/app.js', app);

await copy(join(site, 'player.css'), 'viewer/styles.css');
for (const file of ['gesture-controls.js', 'movable-objects.js', 'navigation.js', 'session-recorder.js']) {
  await copy(join(web, file), `viewer/${file}`);
}

const supersplat = join(tools, 'supersplat/package');
for (const name of ['index.css', 'index.js', 'gsaf-decoder.wasm', 'zstd-decoder.wasm']) {
  await copy(join(supersplat, 'public', name), `splat-viewer/${name}`);
}
await copy(join(supersplat, 'LICENSE'), 'splat-viewer/LICENSE.txt');

const mediapipe = join(tools, 'mediapipe');
await copy(join(mediapipe, 'hand_landmarker.task'), 'hand-tracker/hand_landmarker.task');
await copy(join(mediapipe, 'package/vision_bundle.mjs'), 'hand-tracker/vision_bundle.mjs');
for (const engine of ['vision_wasm_internal', 'vision_wasm_nosimd_internal']) {
  for (const extension of ['js', 'wasm']) {
    const name = `${engine}.${extension}`;
    await copy(join(mediapipe, 'package/wasm', name), `hand-tracker/wasm/${name}`);
  }
}

const rooms = [];
for (const scene of scenes) {
  const { id, source, title, model, objects } = scene;
  const room = `room/${id}`;
  const modelPath = `examples/${source}/${model}`;
  const pointer = execFileSync('git', ['show', `${revision}:${modelPath}`], { cwd: repo, encoding: 'utf8' });
  const size = Number(pointer.match(/^size (\d+)$/m)?.[1]);
  if (!size) throw new Error(`Missing Git LFS model metadata for ${title}`);
  await copy(join(repo, 'examples', source, 'preview.webp'), `${room}/preview.webp`);
  await copy(join(repo, 'examples', source, 'settings.json'), `${room}/settings.json`);
  await write(`${room}/index.html`, html);
  if (objects) {
    const folder = join(repo, 'examples', source, 'objects');
    const manifest = join(folder, 'objects.json');
    const items = JSON.parse(await readFile(manifest, 'utf8')).objects;
    await copy(manifest, `${room}/objects/objects.json`);
    for (const { ply } of items) await copy(join(folder, ply), `${room}/objects/${ply}`);
  }
  rooms.push({
    id, title, url: `/${room}`, preview: `/${room}/preview.webp`, state: 'ready', objects,
    modelUrl: `${modelOrigin}/${modelPath}`, modelSize: Math.round(size / 1e6),
  });
}
await write('rooms.json', `${JSON.stringify(rooms, null, 2)}\n`);
console.log(`Built ${rooms.length} rooms from ${revision.slice(0, 7)}.`);
