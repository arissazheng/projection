import { startGestures } from './gesture-controls.js';
import { startRecording } from './session-recorder.js';
import { attachObjects } from './movable-objects.js';
import { bindNavigation, cameraControls } from './navigation.js';
import { projectorMode } from './projector-mode.js';

const library = document.querySelector('#library');
const roomList = document.querySelector('#room-list');
const libraryStatus = document.querySelector('#library-status');
const modeRoom = document.querySelector('#mode-room');
const modeButtons = [...document.querySelectorAll('#view-modes button')];
const buildList = document.querySelector('#builds');
const stage = document.querySelector('#stage');
const viewport = document.querySelector('#viewport');
const surface = document.querySelector('#render-surface');
const viewStatus = document.querySelector('#view-status');
const viewerNotice = document.querySelector('#viewer-notice');
const viewerBar = document.querySelector('#viewer-bar');
const desktopTools = document.querySelector('#desktop-tools');
const doneMoving = document.querySelector('#done-moving');
const fullscreenButton = document.querySelector('#fullscreen-button');
const recordButton = document.querySelector('#record-button');
const cameraInset = document.querySelector('#camera-inset');
const gestureVideo = document.querySelector('#gesture-video');
const gestureStatus = document.querySelector('#gesture-status');
const gestureHelp = document.querySelector('#gesture-help');
const gestureRetry = document.querySelector('#gesture-retry');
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

let readyScenes = [];
let readySnapshot = '';
let buildSnapshot = '';
let libraryLoaded = false;
let selectedRoom;
let refreshTimer;
let refreshVersion = 0;
let pendingViewer = Promise.resolve();
let currentScene = null;
let viewMode = 'keyboard';
let viewer;
let navigation;
let camera;
let gestureSession;
let projectorSession;
let sceneSession;
let movableObjects;
let movingObject = false;
let recording = null;

function logEvent(type, data) {
  recording?.log(type, data);
}

function updateViewerControls() {
  const ready = Boolean(navigation);
  const gesturing = Boolean(gestureSession);
  const projecting = Boolean(projectorSession);
  stage.dataset.mode = viewMode;
  viewerBar.hidden = projecting;
  desktopTools.hidden = viewMode !== 'keyboard';
  doneMoving.hidden = !movingObject;
  gestureVideo.hidden = gestureHelp.hidden = !gesturing;
  gestureRetry.hidden = !ready || gesturing;
  grabHelp.hidden = !movableObjects;
  grabReticle.hidden = !(gesturing || projecting) || !movableObjects;
  fullscreenButton.disabled = !ready && !document.fullscreenElement;
  cameraInset.hidden = !ready || viewMode !== 'gestures';
}

function updateViewerInput() {
  if (!viewer) return;
  const enabled = !movingObject && viewMode !== 'projector';
  viewer.state.inputEnabled = enabled;
  if (!enabled && navigation) {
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

function stopProjector() {
  projectorSession?.controller.abort();
  projectorSession = undefined;
}

function showScene(scene, mode = 'keyboard') {
  currentScene = scene;
  viewMode = mode;
  logEvent('scene', { scene: scene?.title ?? null, mode });
  stopProjector();
  stopGestures();
  sceneSession?.abort();
  movableObjects = undefined;
  movingObject = false;
  navigation = camera = undefined;
  viewer?.destroy();
  viewer = undefined;
  setViewerNotice();
  updateViewerControls();
  viewStatus.hidden = false;
  if (!scene) return;

  viewStatus.textContent = `Opening ${scene.title}…`;
  const session = new AbortController();
  sceneSession = session;
  pendingViewer = pendingViewer.then(() => mountScene(scene, session.signal));
}

async function mountScene(scene, signal) {
  if (signal.aborted) return;

  function showError(error) {
    if (signal.aborted) return;
    stopProjector();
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
    const { createViewer } = await import('/splat-viewer/index.js');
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
        // Connect before projector mode locks the viewer's keyboard input.
        handle.state.cameraMode = 'walk';
        handle.state.gamingControls = false;
        camera = cameraControls();
        const startingView = camera.get();
        camera.set(startingView);
        navigation = bindNavigation(handle, surface, signal, () => {
          if (movingObject) movableObjects?.endSelection();
          navigation.clear();
          movableObjects?.release();
          handle.events.fire('navigateCancel');
          camera.set(startingView);
          projectorSession?.controls.recenter();
          viewport.focus({ preventScroll: true });
        });
        viewStatus.hidden = true;
        updateViewerControls();
        if (scene.objects) showObjects(handle, scene.url, signal);
        startViewMode();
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

function updateRoomSelection() {
  if (!readyScenes.some(({ url }) => url === selectedRoom)) selectedRoom = undefined;
  const scene = readyScenes.find(({ url }) => url === selectedRoom);
  const title = scene?.title ?? 'Select a room';
  if (modeRoom.textContent !== title) modeRoom.textContent = title;
  for (const button of roomList.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.room === selectedRoom));
  }
  for (const button of modeButtons) button.disabled = !scene;
}

function applyRoute() {
  const path = location.pathname.replace(/\/$/, '');
  if (path && !libraryLoaded) {
    library.hidden = true;
    stage.hidden = false;
    return;
  }
  const scene = readyScenes.find(({ url }) => url === path);
  library.hidden = Boolean(scene);
  stage.hidden = !scene;
  if (scene) {
    if (importDialog.open) importDialog.close();
    selectedRoom = scene.url;
    const requested = new URLSearchParams(location.search).get('view');
    const mode = requested === 'gestures' || requested === 'projector' ? requested : 'keyboard';
    if (scene.url !== currentScene?.url || mode !== viewMode) {
      showScene(scene, mode);
      viewport.focus({ preventScroll: true });
    }
  } else if (currentScene) {
    showScene(null);
    if (document.fullscreenElement) document.exitFullscreen().catch(console.error);
    roomList.querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
  }
  updateRoomSelection();
  if (path && !scene) libraryStatus.textContent = 'This room is unavailable.';
}

function renderScenes(scenes) {
  libraryLoaded = true;
  readyScenes = scenes.filter(({ state }) => state === 'ready');
  const snapshot = JSON.stringify(readyScenes.map(({ title, url }) => [title, url]));
  if (snapshot !== readySnapshot) {
    const focusedRoom = document.activeElement?.dataset.room;
    roomList.replaceChildren(...readyScenes.map(({ title, url }) => {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.room = url;
      button.textContent = title;
      item.append(button);
      if (url === focusedRoom) queueMicrotask(() => button.focus({ preventScroll: true }));
      return item;
    }));
    readySnapshot = snapshot;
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
  libraryStatus.textContent = readyScenes.length ? '' : building ? 'Building your first room…' : 'No rooms yet.';
  applyRoute();
  return building;
}

async function refreshScenes() {
  const version = ++refreshVersion;
  clearTimeout(refreshTimer);
  let retry = true;
  try {
    const response = await fetch('/api/scenes', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const scenes = await response.json();
    if (version === refreshVersion) retry = renderScenes(scenes);
  } catch {
    if (version === refreshVersion && !currentScene) {
      (stage.hidden ? libraryStatus : viewStatus).textContent = 'Could not load rooms. Reconnecting…';
    }
  } finally {
    if (version === refreshVersion && retry) refreshTimer = setTimeout(refreshScenes, 1500);
  }
}

roomList.addEventListener('click', (event) => {
  const button = event.target.closest('button[data-room]');
  if (!button) return;
  selectedRoom = button.dataset.room;
  updateRoomSelection();
});
for (const button of modeButtons) {
  button.addEventListener('click', () => {
    if (!selectedRoom) return;
    const mode = button.dataset.view;
    history.pushState({ fromLibrary: true }, '', mode === 'keyboard' ? selectedRoom : `${selectedRoom}?view=${mode}`);
    applyRoute();
  });
}

function backToLibrary() {
  if (history.state?.fromLibrary) {
    history.back();
  } else {
    history.replaceState(null, '', '/');
    applyRoute();
  }
}

window.addEventListener('popstate', applyRoute);
document.querySelector('#rooms-button').addEventListener('click', backToLibrary);
document.querySelector('#projector-exit').addEventListener('click', backToLibrary);

// Rooms that clips can be added to, by id.
function clipTargets() {
  return new Map(readyScenes.filter(({ canAddClips }) => canAddClips).map((scene) => [scene.id, scene]));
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

document.querySelector('#import-button').addEventListener('click', () => {
  const targets = [...clipTargets().values()];
  addTo.replaceChildren(new Option('A new room', ''),
    ...targets.map(({ id, title }) => new Option(`Add clips to ${title}`, id)));
  // Offer the room being viewed first.
  const viewed = targets.find(({ url }) => url === currentScene?.url);
  addTo.value = '';
  if (viewed) addTo.options[targets.indexOf(viewed) + 1].text += ' (open now)';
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

doneMoving.addEventListener('click', () => {
  movableObjects?.endSelection();
  viewport.focus();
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

async function enterFullscreen() {
  if (document.fullscreenElement) return;
  try {
    await document.documentElement.requestFullscreen();
  } catch {
    if (!projectorSession) setViewerNotice('Fullscreen is unavailable in this browser.');
  }
}

fullscreenButton.addEventListener('click', async () => {
  viewport.focus({ preventScroll: true });
  if (document.fullscreenElement) await document.exitFullscreen();
  else await enterFullscreen();
});
document.addEventListener('fullscreenchange', () => {
  fullscreenButton.textContent = document.fullscreenElement ? 'Exit fullscreen' : 'Fullscreen';
  if (!document.fullscreenElement) projectorSession?.controls.showControls();
  updateViewerControls();
});

function startViewMode() {
  if (!navigation) return;
  if (viewMode === 'gestures') {
    startCameraMode();
    return;
  }
  if (viewMode !== 'projector' || projectorSession) return;
  const controller = new AbortController();
  const controls = projectorMode({
    camera,
    signal: controller.signal,
    hasObjects: currentScene.objects,
    getObjects: () => movableObjects,
    present: enterFullscreen,
    viewport,
  });
  projectorSession = { controller, controls };
  updateViewerInput();
  updateViewerControls();
}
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
      describe: () => ({ scene: currentScene?.title ?? null, mode: viewMode, gestures: Boolean(gestureSession) }),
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
window.addEventListener('pagehide', () => {
  stopGestures();
  stopProjector();
});
window.addEventListener('pageshow', (event) => {
  if (event.persisted) startViewMode();
});

applyRoute();
refreshScenes();
