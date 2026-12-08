import { startGestures } from './gesture-controls.js';
import { attachObjects } from './movable-objects.js';
import { startRecording } from './session-recorder.js';

const sceneSelect = document.querySelector('#scene-select');
const buildList = document.querySelector('#builds');
const stage = document.querySelector('#stage');
const surface = document.querySelector('#render-surface');
const viewStatus = document.querySelector('#view-status');
const viewerActions = document.querySelector('#viewer-actions');
const viewerNotice = document.querySelector('#viewer-notice');
const mouseHelp = document.querySelector('#mouse-help');
const gestureButton = document.querySelector('#gesture-button');
const fullscreenButton = document.querySelector('#fullscreen-button');
const cameraInset = document.querySelector('#camera-inset');
const gestureVideo = document.querySelector('#gesture-video');
const gestureStatus = document.querySelector('#gesture-status');
const gestureHelp = document.querySelector('#gesture-help');
const handModeButton = document.querySelector('#hand-mode-button');
const handCursor = document.querySelector('#hand-cursor');
const recordButton = document.querySelector('#record-button');
const importDialog = document.querySelector('#import-dialog');
const importForm = document.querySelector('#import-form');
const buildButton = document.querySelector('#build-button');
const cancelImport = document.querySelector('#close-import');
const importStatus = document.querySelector('#import-status');

let readyScenes = [];
let readySnapshot = '';
let buildSnapshot = '';
let refreshTimer;
let refreshVersion = 0;
let pendingViewer = Promise.resolve();
let currentScene = null;
let viewer;
let gestureSession;
let sceneSession;
let objectHands = null;
let handMode = 'walk';
let recording = null;

const HELP = {
  walk: 'Open palm to look <span>·</span> Index finger to move',
  move: 'Point to aim <span>·</span> Pinch to pick up <span>·</span> Open fingers to drop <span>·</span> Open palm to look',
};

function logEvent(type, data) {
  recording?.log(type, data);
}

function setHandMode(mode) {
  handMode = mode;
  handModeButton.setAttribute('aria-pressed', String(mode === 'move'));
  gestureHelp.innerHTML = HELP[mode];
  logEvent('hand-mode', { mode });
}

function updateHandModeButton() {
  handModeButton.hidden = !(gestureSession && objectHands);
  if (handModeButton.hidden && handMode === 'move') setHandMode('walk');
}

function stopGestures(notice = '') {
  if (gestureSession) logEvent('gestures', { enabled: false });
  gestureSession?.abort();
  gestureSession = undefined;
  gestureButton.textContent = 'Enable gestures';
  gestureButton.setAttribute('aria-expanded', 'false');
  cameraInset.hidden = true;
  handCursor.hidden = true;
  viewerNotice.textContent = notice;
  updateHandModeButton();
}

function showScene(scene) {
  currentScene = scene;
  objectHands = null;
  stopGestures();
  logEvent('scene', { scene: scene?.title ?? null });
  sceneSession?.abort();
  viewer?.destroy();
  viewer = undefined;
  viewerActions.hidden = true;
  mouseHelp.hidden = true;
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
    viewer?.destroy();
    viewer = undefined;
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
    handle.state.inputEnabled = !importDialog.open;
    const onReady = () => {
      if (signal.aborted) return;
      // Walk mode keeps movement level at the starting camera height.
      handle.state.cameraMode = 'walk';
      handle.state.gamingControls = false;
      viewStatus.hidden = true;
      viewerActions.hidden = false;
      mouseHelp.hidden = false;
      if (scene.objects) showObjects(handle, scene.url, signal);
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
  viewerNotice.textContent = loadingMessage;
  try {
    const hands = await attachObjects(handle, url, signal, (selected) => {
      if (selected) stopGestures();
      gestureButton.disabled = selected;
    });
    if (!signal.aborted && hands) {
      objectHands = hands;
      updateHandModeButton();
    }
    if (!signal.aborted && viewerNotice.textContent === loadingMessage) viewerNotice.textContent = '';
  } catch (error) {
    if (signal.aborted) return;
    console.error(error);
    viewerNotice.textContent = 'Could not load movable objects.';
  }
}

function selectScene() {
  const path = location.pathname.replace(/\/$/, '');
  const scene = path ? readyScenes.find(({ url }) => url === path) : readyScenes[0];
  if (!path && scene) history.replaceState(null, '', scene.url);
  sceneSelect.value = scene?.url ?? '';
  if (scene?.url !== currentScene?.url) showScene(scene ?? null);
  return scene;
}

function renderScenes(scenes) {
  readyScenes = scenes.filter(({ state }) => state === 'ready');
  const snapshot = JSON.stringify(readyScenes.map(({ title, url }) => [title, url]));
  if (snapshot !== readySnapshot) {
    sceneSelect.replaceChildren(...readyScenes.map(({ title, url }) => new Option(title, url)));
    readySnapshot = snapshot;
  }
  sceneSelect.hidden = !readyScenes.length;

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
  if (!selectScene()) {
    viewStatus.textContent = building
      ? 'Building your walkthrough…'
      : 'Import a video or a set of overlapping photos to get started.';
  }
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
      viewStatus.textContent = 'Could not load scenes. Reconnecting…';
    }
  } finally {
    if (version === refreshVersion && retry) refreshTimer = setTimeout(refreshScenes, 1500);
  }
}

sceneSelect.addEventListener('change', () => {
  if (location.pathname === sceneSelect.value) return;
  history.pushState(null, '', sceneSelect.value);
  selectScene();
});
window.addEventListener('popstate', selectScene);

document.querySelector('#import-button').addEventListener('click', () => {
  importDialog.showModal();
  if (viewer) viewer.state.inputEnabled = false;
});
cancelImport.addEventListener('click', () => importDialog.close());
importDialog.addEventListener('cancel', (event) => {
  if (buildButton.disabled) event.preventDefault();
});
importDialog.addEventListener('close', () => {
  importStatus.textContent = '';
  if (viewer) viewer.state.inputEnabled = true;
});

importForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  buildButton.disabled = true;
  cancelImport.disabled = true;
  importStatus.className = 'hint';
  importStatus.textContent = 'Uploading capture…';
  try {
    const response = await fetch('/api/scenes', { method: 'POST', body: new FormData(importForm) });
    if (!response.ok) {
      const result = await response.json().catch(() => ({}));
      throw new Error(result.error || `The upload failed (HTTP ${response.status}).`);
    }
    importForm.reset();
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

gestureButton.addEventListener('click', async () => {
  if (gestureSession) {
    stopGestures();
    return;
  }
  const session = new AbortController();
  gestureSession = session;
  viewerNotice.textContent = '';
  gestureButton.textContent = 'Disable gestures';
  gestureStatus.textContent = 'Starting camera…';
  cameraInset.hidden = false;
  gestureButton.setAttribute('aria-expanded', 'true');
  updateHandModeButton();
  logEvent('gestures', { enabled: true });
  try {
    await startGestures({
      viewer,
      video: gestureVideo,
      status: gestureStatus,
      signal: session.signal,
      onError: stopGestures,
      hands: { mode: () => handMode, objects: () => objectHands, cursor: handCursor, stage },
      onSample: (sample) => logEvent('hand', sample),
    });
  } catch (error) {
    if (!session.signal.aborted) stopGestures(error.message);
  }
});

handModeButton.addEventListener('click', () => setHandMode(handMode === 'move' ? 'walk' : 'move'));

function recordingStopped(id, error) {
  recording = null;
  recordButton.disabled = false;
  recordButton.textContent = 'Record';
  recordButton.setAttribute('aria-pressed', 'false');
  viewerNotice.textContent = error
    ? `Recording could not be saved: ${error.message}`
    : `Recording saved to .room-explorer/recordings/${id}`;
}

recordButton.addEventListener('click', async () => {
  recordButton.disabled = true;
  if (recording) {
    recordButton.textContent = 'Saving…';
    const active = recording;
    try {
      const id = await active.stop();
      if (id) recordingStopped(id);
    } catch (error) {
      recordingStopped(null, error);
    }
    return;
  }
  try {
    recording = await startRecording({
      webcam: () => gestureVideo.srcObject,
      describe: () => ({ scene: currentScene?.title ?? null, handMode, gestures: Boolean(gestureSession) }),
      onStop: (id, error) => recording && recordingStopped(id, error),
    });
    recordButton.textContent = 'Stop recording';
    recordButton.setAttribute('aria-pressed', 'true');
    viewerNotice.textContent = '';
  } catch (error) {
    recording = null;
    viewerNotice.textContent = error.name === 'NotAllowedError'
      ? 'Recording needs permission to share the screen.'
      : `Recording could not start: ${error.message}`;
  } finally {
    recordButton.disabled = false;
  }
});

function updateFullscreenButton() {
  const expanded = document.fullscreenElement === stage || stage.classList.contains('expanded');
  fullscreenButton.textContent = expanded ? 'Exit fullscreen' : 'Fullscreen';
}

fullscreenButton.addEventListener('click', async () => {
  if (stage.classList.contains('expanded')) {
    stage.classList.remove('expanded');
    updateFullscreenButton();
    return;
  }
  if (document.fullscreenElement === stage) {
    await document.exitFullscreen();
    return;
  }
  try {
    await stage.requestFullscreen();
  } catch {
    stage.classList.add('expanded');
    updateFullscreenButton();
  }
});
document.addEventListener('fullscreenchange', updateFullscreenButton);
window.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && stage.classList.contains('expanded')) {
    stage.classList.remove('expanded');
    updateFullscreenButton();
  }
});
window.addEventListener('pagehide', () => stopGestures());
window.addEventListener('beforeunload', (event) => {
  if (recording) event.preventDefault();
});

refreshScenes();
