import { startGestures } from './gesture-controls.js';
import { attachObjects } from './movable-objects.js';
import { bindNavigation, cameraControls } from './navigation.js';

const DEFAULT_MODE = 'gestures';
const ROOM_ORDER = ["Andy's Kitchen", 'Jimmy segmentation test', 'Test 1', 'Test 2'];
const SENSITIVITY_KEY = 'room-explorer.palmSensitivity';

const landing = document.querySelector('#landing');
const landingStatus = document.querySelector('#landing-status');
const roomList = document.querySelector('#room-list');
const roomTitle = document.querySelector('#room-title');
const previewFrame = document.querySelector('#preview-frame');
const roomPreview = document.querySelector('#room-preview');
const modeButtons = [...document.querySelectorAll('#view-modes button')];
const stage = document.querySelector('#stage');
const viewport = document.querySelector('#viewport');
const surface = document.querySelector('#render-surface');
const viewStatus = document.querySelector('#view-status');
const viewerNotice = document.querySelector('#viewer-notice');
const viewerRoomName = document.querySelector('#viewer-room-name');
const viewerModeName = document.querySelector('#viewer-mode-name');
const desktopTools = document.querySelector('#desktop-tools');
const doneMoving = document.querySelector('#done-moving');
const keyboardGuide = document.querySelector('#keyboard-guide');
const movingGuide = document.querySelector('#moving-guide');
const fullscreenButton = document.querySelector('#fullscreen-button');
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

let rooms = [];
let roomsLoaded = false;
let selectedRoom;
let currentRoom;
let lastEntryMode = DEFAULT_MODE;
let pendingViewer = Promise.resolve();
let viewMode = DEFAULT_MODE;
let viewer;
let navigation;
let camera;
let gestureSession;
let sceneSession;
let movableObjects;
let movingObject = false;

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
  viewerModeName.textContent = keyboard ? 'Keyboard & mouse' : 'Camera gestures';
  desktopTools.hidden = !keyboard || !ready;
  doneMoving.hidden = !movingObject;
  keyboardGuide.hidden = !ready || !keyboard || movingObject;
  movingGuide.hidden = !ready || !keyboard || !movingObject;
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
  gestureSession?.abort();
  gestureSession = undefined;
}

function closeViewer() {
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
roomPreview.addEventListener('error', () => { previewFrame.hidden = true; });

function selectRoom(room) {
  selectedRoom = room;
  roomTitle.textContent = room.title;
  for (const button of roomList.querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.room === room.url));
  }
  if (roomPreview.getAttribute('src') !== (room.preview ?? null)) {
    roomPreview.hidden = true;
    previewFrame.hidden = !room.preview;
    if (room.preview) roomPreview.src = room.preview;
    else roomPreview.removeAttribute('src');
  }
  for (const button of modeButtons) button.disabled = false;
}

function applyRoute() {
  const url = new URL(location.href);
  const path = url.pathname.replace(/\/$/, '');
  if (path && !roomsLoaded) {
    landing.hidden = true;
    stage.hidden = false;
    return;
  }
  const room = rooms.find(({ url }) => url === path);
  if (!room) {
    const returning = Boolean(sceneSession);
    if (returning) closeViewer();
    landing.hidden = false;
    stage.hidden = true;
    document.title = 'Room Explorer';
    if (path) history.replaceState(null, '', '/');
    if (returning) {
      if (document.fullscreenElement) document.exitFullscreen().catch(console.error);
      modeButtons.find(({ dataset }) => dataset.view === lastEntryMode)?.focus({ preventScroll: true });
    }
    return;
  }

  landing.hidden = true;
  stage.hidden = false;
  selectRoom(room);
  document.title = `${room.title} · Room Explorer`;
  const requested = url.searchParams.get('view');
  const mode = requested === 'keyboard' || requested === 'projector' ? 'keyboard' : DEFAULT_MODE;
  const nextUrl = roomUrl(room, mode, url);
  if (nextUrl.href !== url.href) history.replaceState(history.state, '', nextUrl);
  if (room !== currentRoom || mode !== viewMode) {
    if (sceneSession) closeViewer();
    openViewer(room, mode);
    viewport.focus({ preventScroll: true });
  }
}

function roomUrl(room, mode, url = new URL(location.href)) {
  const target = new URL(url);
  target.pathname = room.url;
  if (mode === DEFAULT_MODE) target.searchParams.delete('view');
  else target.searchParams.set('view', mode);
  return target;
}

async function loadRooms() {
  try {
    const response = await fetch('/api/scenes', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const scenes = await response.json();
    const ready = scenes.filter(({ state }) => state === 'ready');
    rooms = ROOM_ORDER.flatMap(title => ready.filter(room => room.title === title));
    rooms.push(...ready.filter(({ title }) => !ROOM_ORDER.includes(title)));
    roomsLoaded = true;
    landingStatus.textContent = rooms.length ? '' : 'No saved rooms.';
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
      button.addEventListener('click', () => selectRoom(room));
      item.append(button);
      return item;
    }));
    if (rooms.length) selectRoom(rooms[0]);
    applyRoute();
  } catch {
    (stage.hidden ? landingStatus : viewStatus).textContent = 'Could not load the rooms. Reconnecting…';
    setTimeout(loadRooms, 1500);
  }
}

for (const button of modeButtons) {
  button.addEventListener('click', () => {
    lastEntryMode = button.dataset.view;
    history.pushState({ fromHome: true }, '', roomUrl(selectedRoom, lastEntryMode, new URL('/', location.origin)));
    applyRoute();
  });
}

document.querySelector('#home-button').addEventListener('click', () => {
  if (history.state?.fromHome) {
    history.back();
  } else {
    history.replaceState(null, '', '/');
    applyRoute();
  }
});
window.addEventListener('popstate', applyRoute);

doneMoving.addEventListener('click', () => {
  movableObjects?.endSelection();
  viewport.focus();
});

async function startCameraMode() {
  if (!navigation || gestureSession || viewMode !== 'gestures') return;
  const session = new AbortController();
  gestureSession = session;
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
  updateViewerControls();
});

window.addEventListener('pagehide', stopGestures);
window.addEventListener('pageshow', (event) => {
  if (event.persisted) startCameraMode();
});

applyRoute();
loadRooms();
