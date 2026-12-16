import { startGestures } from './gesture-controls.js';
import { startRecording } from './session-recorder.js';
import { attachObjects } from './movable-objects.js';
import { bindNavigation, cameraControls } from './navigation.js';

const appRoot = new URL('../', import.meta.url);
const isStatic = document.querySelector('base[data-static]') !== null;
const DEFAULT_MODE = isStatic ? 'keyboard' : 'gestures';
const ROOM_ORDER = ["Andy's Kitchen", "Arissa's Kitchen"];
const SENSITIVITY_KEY = 'room-explorer.palmSensitivity';
const MODE_KEY = 'room-explorer.mode';

const landing = document.querySelector('#landing');
const landingStatus = document.querySelector('#landing-status');
const buildList = document.querySelector('#builds');
const roomList = document.querySelector('#room-list');
const roomTitle = document.querySelector('#room-title');
const roomPreview = document.querySelector('#room-preview');
const roomMeta = document.querySelector('#room-meta');
const enterButton = document.querySelector('#enter-room');
const modeToggle = [...document.querySelectorAll('#mode-toggle button')];
const stage = document.querySelector('#stage');
const viewport = document.querySelector('#viewport');
const surface = document.querySelector('#render-surface');
const viewStatus = document.querySelector('#view-status');
const viewerNotice = document.querySelector('#viewer-notice');
const viewerRoomName = document.querySelector('#viewer-room-name');
const keyboardGuide = document.querySelector('#keyboard-guide');
const dotGuide = document.querySelector('#dot-guide');
const fullscreenButton = document.querySelector('#fullscreen-button');
const recordButton = document.querySelector('#record-button');
const importButton = document.querySelector('#import-button');
const fullscreenLabel = document.querySelector('#fullscreen-label');
const cameraInset = document.querySelector('#camera-inset');
const gestureVideo = document.querySelector('#gesture-video');
const gestureStatus = document.querySelector('#gesture-status');
const gestureHelp = document.querySelector('#gesture-help');
const gestureRetry = document.querySelector('#gesture-retry');
const palmSensitivity = document.querySelector('#palm-sensitivity');
const sensitivityValue = document.querySelector('#palm-sensitivity-value');
const grabHelp = document.querySelector('#grab-help');
const grabReticle = document.querySelector('#grab-reticle');

const importDialog = document.querySelector('#import-dialog');
const importForm = document.querySelector('#import-form');
const buildButton = document.querySelector('#build-button');
const cancelImport = document.querySelector('#close-import');
const importStatus = document.querySelector('#import-status');
const addTo = document.querySelector('#add-to');
const addToHint = document.querySelector('#add-to-hint');
const filesInput = document.querySelector('#files');
const filesLabel = document.querySelector('#files-label');
const captureHint = document.querySelector('#capture-hint');
const sourceField = document.querySelector('#source-field');
const sourceInput = document.querySelector('#source');
const titleInput = document.querySelector('#title');
const CAPTURE_TYPES = filesInput.accept;
const VIDEO_TYPES = '.mov,.mp4,.m4v,.avi,.mkv,.webm';

if (isStatic) {
  importButton.hidden = true;
  recordButton.hidden = true;
}

let rooms = [];
let roomsLoaded = false;
let readySnapshot = '';
let buildSnapshot = '';
let refreshTimer;
let refreshVersion = 0;
let selectedRoom;
let currentRoom;
let lastEntryMode = DEFAULT_MODE;
try {
  const saved = localStorage.getItem(MODE_KEY);
  if (saved === 'keyboard' || saved === 'gestures') lastEntryMode = saved;
} catch {
  // Start in the default mode.
}
let pendingViewer = Promise.resolve();
let viewMode = DEFAULT_MODE;
let viewer;
let navigation;
let camera;
let gestureSession;
let sceneSession;
let movableObjects;
let movingObject = false;
let recording = null;

function logEvent(type, data) {
  recording?.log(type, data);
}

function showSensitivity() {
  const label = `${palmSensitivity.value}%`;
  sensitivityValue.textContent = label;
  palmSensitivity.setAttribute('aria-valuetext', label);
}

try {
  const saved = localStorage.getItem(SENSITIVITY_KEY);
  if (saved !== null && Number.isFinite(Number(saved))) palmSensitivity.value = saved;
} catch {
  // The control also works in sessions where storage is unavailable.
}
showSensitivity();
palmSensitivity.addEventListener('input', showSensitivity);
palmSensitivity.addEventListener('change', () => {
  try {
    localStorage.setItem(SENSITIVITY_KEY, palmSensitivity.value);
  } catch {
    // Keep the current value for this visit.
  }
});

function updateViewerControls() {
  const ready = Boolean(navigation);
  const gesturing = Boolean(gestureSession);
  const keyboard = viewMode === 'keyboard';
  stage.dataset.mode = viewMode;
  for (const button of modeToggle) button.setAttribute('aria-pressed', String(button.dataset.mode === viewMode));
  keyboardGuide.hidden = !ready || !keyboard;
  dotGuide.hidden = !movableObjects;
  gestureVideo.hidden = gestureHelp.hidden = !gesturing;
  gestureRetry.hidden = !ready || gesturing;
  grabHelp.hidden = !movableObjects;
  grabReticle.hidden = !gesturing || !movableObjects;
  fullscreenButton.disabled = !ready && !document.fullscreenElement;
  cameraInset.hidden = !ready || keyboard;
}

function updateViewerInput() {
  if (!viewer) return;
  viewer.state.inputEnabled = !movingObject;
  if (movingObject && navigation) {
    navigation.clear();
    viewer.events.fire('navigateCancel');
  }
}

function setViewerNotice(message = '', error = false) {
  viewerNotice.textContent = message;
  viewerNotice.classList.toggle('error', error);
}

function stopGestures() {
  if (gestureSession) logEvent('gestures', { enabled: false });
  gestureSession?.abort();
  gestureSession = undefined;
}

function closeViewer() {
  logEvent('scene', { scene: null, mode: viewMode });
  stopGestures();
  sceneSession?.abort();
  sceneSession = undefined;
  movableObjects = undefined;
  movingObject = false;
  navigation = camera = undefined;
  viewer?.destroy();
  viewer = undefined;
  currentRoom = undefined;
  setViewerNotice();
}

function openViewer(room, mode) {
  currentRoom = room;
  viewMode = mode;
  logEvent('scene', { scene: room.title, mode });
  viewerRoomName.textContent = room.title;
  const session = new AbortController();
  sceneSession = session;
  updateViewerControls();
  viewStatus.hidden = false;
  viewStatus.textContent = `Opening ${room.title}…`;
  pendingViewer = pendingViewer.then(() => mountScene(room, session.signal));
}

async function mountScene(scene, signal) {
  if (signal.aborted) return;

  function showError(error) {
    if (signal.aborted) return;
    stopGestures();
    sceneSession.abort();
    navigation = camera = undefined;
    viewer?.destroy();
    viewer = undefined;
    setViewerNotice();
    updateViewerControls();
    surface.replaceChildren();
    viewStatus.hidden = false;
    viewStatus.textContent = `${scene.title} could not be opened.`;
    console.error(error);
  }

  try {
    const { createViewer } = await import(new URL('splat-viewer/index.js', appRoot).href);
    if (signal.aborted) return;
    const model = scene.objects ? 'objects/scene_without_objects.ply' : 'scene.ply';
    const handle = await createViewer({
      container: surface,
      contentUrl: `${scene.url}/${model}`,
      settings: `${scene.url}/settings.json`,
      ui: false,
      noanim: true,
      exposeGlobals: true,
    });
    if (signal.aborted) {
      handle.destroy();
      return;
    }

    viewer = handle;
    const onReady = () => {
      if (signal.aborted) return;
      try {
        handle.state.cameraMode = 'walk';
        handle.state.gamingControls = false;
        camera = cameraControls();
        const startingView = camera.get();
        camera.set(startingView);
        navigation = bindNavigation(handle, surface, signal, () => {
          navigation.clear();
          movableObjects?.release();
          handle.events.fire('navigateCancel');
          camera.set(startingView);
          viewport.focus({ preventScroll: true });
        });
        viewStatus.hidden = true;
        updateViewerControls();
        if (scene.objects) showObjects(handle, scene.url, signal);
        startCameraMode();
      } catch (error) {
        showError(error);
      }
    };
    if (handle.state.loaded) {
      onReady();
    } else {
      handle.events.once('loaded:changed', onReady);
      handle.app.assets.find(model.split('/').pop(), 'gsplat')?.once('error', showError);
    }
  } catch (error) {
    showError(error);
  }
}

async function showObjects(handle, url, signal) {
  const loadingMessage = 'Loading movable objects…';
  setViewerNotice(loadingMessage);
  try {
    const objects = await attachObjects(handle, url, signal, (selected) => {
      movingObject = selected;
      updateViewerInput();
      updateViewerControls();
    });
    if (signal.aborted) return;
    movableObjects = objects;
    updateViewerControls();
    if (viewerNotice.textContent === loadingMessage) setViewerNotice();
  } catch (error) {
    if (signal.aborted) return;
    console.error(error);
    setViewerNotice('Could not load movable objects.', true);
  }
}

roomPreview.addEventListener('load', () => { roomPreview.hidden = false; });
roomPreview.addEventListener('error', () => { roomPreview.hidden = true; });

function selectRoom(room) {
  selectedRoom = room;
  roomTitle.textContent = room.title;
  roomMeta.textContent = room.objects ? 'Has movable objects. Drag their dots, or grab them with your hand.' : 'Walk around and take a look.';
  if (room.modelSize) roomMeta.textContent += ` Scene download is about ${room.modelSize} MB.`;
  for (const button of roomList.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.room === room.url));
  }
  if (roomPreview.getAttribute('src') !== (room.preview ?? null)) {
    roomPreview.hidden = true;
    if (room.preview) roomPreview.src = room.preview;
    else roomPreview.removeAttribute('src');
  }
  enterButton.disabled = false;
}

function applyRoute() {
  const url = new URL(location.href);
  const route = isStatic ? url.searchParams.get('room') : url.pathname.replace(/\/$/, '');
  if (route && !roomsLoaded) {
    landing.hidden = true;
    stage.hidden = false;
    return;
  }
  const room = rooms.find(room => (isStatic ? room.id : room.url) === route);
  if (!room) {
    const returning = Boolean(sceneSession);
    if (returning) closeViewer();
    landing.hidden = false;
    stage.hidden = true;
    document.title = 'Room Explorer';
    if (route) history.replaceState(null, '', appRoot);
    if (returning) {
      if (document.fullscreenElement) document.exitFullscreen().catch(console.error);
      enterButton.focus({ preventScroll: true });
    }
    return;
  }

  if (importDialog.open) importDialog.close();
  landing.hidden = true;
  stage.hidden = false;
  selectRoom(room);
  document.title = `${room.title} · Room Explorer`;
  const requested = url.searchParams.get('view');
  const mode = requested === 'gestures' ? 'gestures'
    : requested === 'keyboard' || requested === 'projector' ? 'keyboard' : DEFAULT_MODE;
  const nextUrl = roomUrl(room, mode, url);
  if (nextUrl.href !== url.href) history.replaceState(history.state, '', nextUrl);
  if (room.url === currentRoom?.url && mode !== viewMode) {
    setViewMode(mode);
  } else if (room.url !== currentRoom?.url) {
    if (sceneSession) closeViewer();
    openViewer(room, mode);
    viewport.focus({ preventScroll: true });
  }
}

function roomUrl(room, mode, url = new URL(location.href)) {
  const target = new URL(url);
  if (isStatic) target.searchParams.set('room', room.id);
  else target.pathname = room.url;
  if (mode === DEFAULT_MODE) target.searchParams.delete('view');
  else target.searchParams.set('view', mode);
  return target;
}

function renderScenes(scenes) {
  const ready = scenes.filter(({ state }) => state === 'ready');
  rooms = ROOM_ORDER.flatMap(title => ready.filter(room => room.title === title));
  rooms.push(...ready.filter(({ title }) => !ROOM_ORDER.includes(title)));
  roomsLoaded = true;
  const snapshot = JSON.stringify(rooms.map(({ title, url, preview }) => [title, url, preview]));
  if (snapshot !== readySnapshot) {
    const focusedRoom = document.activeElement?.dataset.room;
    roomList.replaceChildren(...rooms.map(room => {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.room = room.url;
      const thumbnail = document.createElement('span');
      thumbnail.className = 'room-thumbnail';
      thumbnail.setAttribute('aria-hidden', 'true');
      if (room.preview) {
        const image = new Image();
        image.alt = '';
        image.decoding = 'async';
        image.addEventListener('error', () => image.remove(), { once: true });
        image.src = room.preview;
        thumbnail.append(image);
      }
      const label = document.createElement('span');
      label.textContent = room.title;
      button.append(thumbnail, label);
      if (room.url === focusedRoom) queueMicrotask(() => button.focus({ preventScroll: true }));
      item.append(button);
      return item;
    }));
    readySnapshot = snapshot;
  }

  const selection = rooms.find(({ url }) => url === selectedRoom?.url) ?? rooms[0];
  if (selection) {
    selectRoom(selection);
  } else {
    selectedRoom = undefined;
    roomTitle.textContent = 'Select a room';
    roomMeta.textContent = '';
    roomPreview.removeAttribute('src');
    enterButton.disabled = true;
  }

  const builds = scenes.filter(({ state }) => state !== 'ready');
  const buildChanges = JSON.stringify(builds);
  if (buildChanges !== buildSnapshot) {
    buildList.hidden = !builds.length;
    buildList.replaceChildren(...builds.map(({ title, state, message }) => {
      const row = document.createElement('li');
      const name = document.createElement('strong');
      name.textContent = title;
      const status = document.createElement('small');
      status.className = state === 'failed' ? 'error' : 'hint';
      status.textContent = message;
      row.append(name, status);
      return row;
    }));
    buildSnapshot = buildChanges;
  }

  const building = builds.some(({ state }) => state !== 'failed');
  landingStatus.textContent = rooms.length ? '' : building ? 'Building your first room…' : 'No saved rooms.';
  applyRoute();
  return building;
}

async function refreshScenes() {
  const version = ++refreshVersion;
  clearTimeout(refreshTimer);
  let retry = true;
  try {
    const response = await fetch(new URL(isStatic ? 'rooms.json' : 'api/scenes', appRoot), { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const scenes = await response.json();
    if (isStatic) {
      for (const scene of scenes) {
        scene.url = new URL(scene.url, appRoot).pathname;
        if (scene.preview) scene.preview = new URL(scene.preview, appRoot).pathname;
      }
    }
    if (version === refreshVersion) retry = renderScenes(scenes);
  } catch {
    if (version === refreshVersion && !currentRoom) {
      (stage.hidden ? landingStatus : viewStatus).textContent = 'Could not load rooms. Reconnecting…';
    }
  } finally {
    if (version === refreshVersion && retry) refreshTimer = setTimeout(refreshScenes, 1500);
  }
}

roomList.addEventListener('click', (event) => {
  const button = event.target.closest('button[data-room]');
  if (!button) return;
  const room = rooms.find(({ url }) => url === button.dataset.room);
  if (room) selectRoom(room);
});

enterButton.addEventListener('click', () => {
  if (!selectedRoom) return;
  history.pushState({ fromHome: true }, '', roomUrl(selectedRoom, lastEntryMode, appRoot));
  applyRoute();
});

// Switch between gestures and keyboard & mouse inside a room, without reloading it.
function setViewMode(mode) {
  lastEntryMode = mode;
  try {
    localStorage.setItem(MODE_KEY, mode);
  } catch {
    // Remember the mode for this visit only.
  }
  if (!currentRoom || mode === viewMode) return;
  viewMode = mode;
  logEvent('mode', { mode });
  history.replaceState(history.state, '', roomUrl(currentRoom, mode));
  if (mode === 'keyboard') {
    stopGestures();
    movableObjects?.release();
  }
  updateViewerControls();
  if (mode === 'gestures') startCameraMode();
  viewport.focus({ preventScroll: true });
}

for (const button of modeToggle) button.addEventListener('click', () => setViewMode(button.dataset.mode));

document.querySelector('#home-button').addEventListener('click', () => {
  if (history.state?.fromHome) {
    history.back();
  } else {
    history.replaceState(null, '', appRoot);
    applyRoute();
  }
});
window.addEventListener('popstate', applyRoute);

// Rooms that clips can be added to, by id.
function clipTargets() {
  return new Map(rooms.filter(({ canAddClips }) => canAddClips).map((scene) => [scene.id, scene]));
}

function updateImportMode() {
  const target = clipTargets().get(addTo.value);
  addToHint.hidden = !target;
  filesLabel.textContent = target ? 'Clips to add' : 'Video or photos';
  filesInput.accept = target ? VIDEO_TYPES : CAPTURE_TYPES;
  captureHint.textContent = target
    ? 'Short videos of the areas to sharpen. Start each clip on a view the original capture also saw, then move in slowly.'
    : 'Choose one video or 12–500 overlapping photos of the same room.';
  const needsSource = Boolean(target && !target.hasFrames);
  sourceField.hidden = !needsSource;
  sourceInput.disabled = !needsSource;
  sourceInput.required = needsSource;
  titleInput.placeholder = target ? `${target.title} + clips` : 'Living room';
}

addTo.addEventListener('change', updateImportMode);

importButton.addEventListener('click', () => {
  const targets = [...clipTargets().values()];
  addTo.replaceChildren(new Option('A new room', ''),
    ...targets.map(({ id, title }) => new Option(`Add clips to ${title}`, id)));
  addTo.value = '';
  updateImportMode();
  importDialog.showModal();
});
cancelImport.addEventListener('click', () => importDialog.close());
importDialog.addEventListener('cancel', (event) => {
  if (buildButton.disabled) event.preventDefault();
});
importDialog.addEventListener('close', () => {
  importStatus.textContent = '';
});


importForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  buildButton.disabled = true;
  cancelImport.disabled = true;
  importStatus.className = 'hint';
  importStatus.textContent = 'Uploading capture…';
  try {
    const url = addTo.value ? `/api/scenes/${encodeURIComponent(addTo.value)}/clips` : '/api/scenes';
    const response = await fetch(url, { method: 'POST', body: new FormData(importForm) });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `The upload failed (HTTP ${response.status}).`);
    }
    importForm.reset();
    updateImportMode();
    importDialog.close();
    await refreshScenes();
  } catch (error) {
    importStatus.className = 'error';
    importStatus.textContent = error.message;
  } finally {
    cancelImport.disabled = false;
    buildButton.disabled = false;
  }
});

async function startCameraMode() {
  if (!navigation || gestureSession || viewMode !== 'gestures') return;
  const session = new AbortController();
  gestureSession = session;
  logEvent('gestures', { enabled: true });
  gestureStatus.textContent = 'Starting camera…';
  updateViewerControls();
  function showCameraError(message) {
    if (session.signal.aborted) return;
    stopGestures();
    gestureStatus.textContent = message;
    updateViewerControls();
  }
  try {
    await startGestures({
      camera,
      video: gestureVideo,
      status: gestureStatus,
      signal: session.signal,
      onError: showCameraError,
      getObjects: () => movableObjects,
      getLookSensitivity: () => palmSensitivity.valueAsNumber / 100,
      setForward: navigation.setGestureForward,
      shouldPause: () => !viewer.state.inputEnabled || navigation.manualInput,
      onSample: (sample) => logEvent('hand', sample),
    });
  } catch (error) {
    showCameraError(error.message);
  }
}

gestureRetry.addEventListener('click', () => {
  viewport.focus({ preventScroll: true });
  startCameraMode();
});

fullscreenButton.addEventListener('click', async () => {
  viewport.focus({ preventScroll: true });
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    setViewerNotice('Fullscreen is unavailable in this browser.');
  }
});
document.addEventListener('fullscreenchange', () => {
  fullscreenLabel.textContent = document.fullscreenElement ? 'Exit fullscreen' : 'Fullscreen';
  fullscreenButton.title = fullscreenLabel.textContent;
  updateViewerControls();
});

function recordingStopped(id, error) {
  recording = null;
  recordButton.disabled = false;
  recordButton.textContent = 'Record';
  recordButton.setAttribute('aria-pressed', 'false');
  setViewerNotice(error
    ? `Recording could not be saved: ${error.message}`
    : `Recording saved to .room-explorer/recordings/${id}`, Boolean(error));
}

recordButton.addEventListener('click', async () => {
  recordButton.disabled = true;
  if (recording) {
    recordButton.textContent = 'Saving…';
    try {
      const id = await recording.stop();
      if (id) recordingStopped(id);
    } catch (error) {
      recordingStopped(null, error);
    }
    return;
  }
  try {
    recording = await startRecording({
      webcam: () => gestureVideo.srcObject,
      describe: () => ({ scene: currentRoom?.title ?? null, mode: viewMode, gestures: Boolean(gestureSession) }),
      onStop: (id, error) => recording && recordingStopped(id, error),
    });
    recordButton.textContent = 'Stop recording';
    recordButton.setAttribute('aria-pressed', 'true');
    setViewerNotice();
  } catch (error) {
    recording = null;
    setViewerNotice(error.name === 'NotAllowedError'
      ? 'Recording needs permission to share the screen.'
      : `Recording could not start: ${error.message}`, true);
  } finally {
    recordButton.disabled = false;
  }
});

window.addEventListener('beforeunload', (event) => {
  if (recording) event.preventDefault();
});
window.addEventListener('pagehide', stopGestures);
window.addEventListener('pageshow', (event) => {
  if (event.persisted) startCameraMode();
});

applyRoute();
refreshScenes();

// Taskbar clock on the home page.
const clock = document.querySelector('#clock');
function tick() {
  if (clock) clock.textContent = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}
tick();
setInterval(tick, 15000);
