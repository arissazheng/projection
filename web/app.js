import { keepNearCapture, loadCapture } from './capture-bounds.js';
import { startGestures } from './gesture-controls.js';
import { attachObjects } from './movable-objects.js';

const sceneSelect = document.querySelector('#scene-select');
const buildList = document.querySelector('#builds');
const stage = document.querySelector('#stage');
const surface = document.querySelector('#render-surface');
const viewStatus = document.querySelector('#view-status');
const viewerActions = document.querySelector('#viewer-actions');
const viewerNotice = document.querySelector('#viewer-notice');
const captureNote = document.querySelector('#capture-note');
const mouseHelp = document.querySelector('#mouse-help');
const gestureButton = document.querySelector('#gesture-button');
const fullscreenButton = document.querySelector('#fullscreen-button');
const cameraInset = document.querySelector('#camera-inset');
const gestureVideo = document.querySelector('#gesture-video');
const gestureStatus = document.querySelector('#gesture-status');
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

function stopGestures(notice = '') {
  gestureSession?.abort();
  gestureSession = undefined;
  gestureButton.textContent = 'Enable gestures';
  gestureButton.setAttribute('aria-expanded', 'false');
  cameraInset.hidden = true;
  viewerNotice.textContent = notice;
}

function showScene(scene) {
  currentScene = scene;
  stopGestures();
  sceneSession?.abort();
  viewer?.destroy();
  viewer = undefined;
  viewerActions.hidden = true;
  mouseHelp.hidden = true;
  captureNote.hidden = true;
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
      showCapture(handle, scene, signal);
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

const CAPTURE_HINT = {
  good: 'Walking should hold together',
  fair: 'Some areas may smear up close',
  poor: 'Surfaces break apart away from the filmed path',
};

// Capture check (room_explorer/capture_quality.py): show the grade and keep walking near
// where the capture was filmed. Rooms built before the check have neither.
async function showCapture(handle, scene, signal) {
  const capture = await loadCapture(scene.url, signal);
  if (signal.aborted) return;
  const quality = capture ?? scene.quality;
  if (!quality?.grade) return;
  const limited = keepNearCapture(handle, capture, signal);
  const label = `${quality.grade[0].toUpperCase()}${quality.grade.slice(1)} capture`;
  const detail = document.createElement('small');
  detail.textContent = [CAPTURE_HINT[quality.grade], limited && 'walking stays near the filmed path']
    .filter(Boolean).join(' · ');
  captureNote.dataset.grade = quality.grade;
  captureNote.replaceChildren(label, detail);
  captureNote.title = quality.advice ?? '';
  captureNote.hidden = false;
}

async function showObjects(handle, url, signal) {
  const loadingMessage = 'Loading movable objects…';
  viewerNotice.textContent = loadingMessage;
  try {
    await attachObjects(handle, url, signal, (selected) => {
      if (selected) stopGestures();
      gestureButton.disabled = selected;
    });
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
    buildList.replaceChildren(...builds.map(({ title, state, message, quality }) => {
      const row = document.createElement('li');
      const name = document.createElement('strong');
      name.textContent = title;
      const status = document.createElement('small');
      status.className = state === 'failed' ? 'error' : 'hint';
      status.textContent = message;
      row.append(name, status);
      // The capture check arrives right after alignment, before the long training step,
      // so a weak capture can be re-filmed without waiting for the build to finish.
      if (quality && state !== 'failed') {
        const check = document.createElement('small');
        check.className = quality.grade === 'good' ? 'hint' : 'capture-warning';
        check.textContent = quality.grade === 'good' ? quality.summary : quality.advice;
        row.append(check);
      }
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
  try {
    await startGestures({
      viewer,
      video: gestureVideo,
      status: gestureStatus,
      signal: session.signal,
      onError: stopGestures,
    });
  } catch (error) {
    if (!session.signal.aborted) stopGestures(error.message);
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

refreshScenes();
