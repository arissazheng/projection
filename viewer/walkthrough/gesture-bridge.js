// Drive the SuperSplat walkthrough viewer with hand gestures from `python -m gestures.server`.
//
// Hand movement maps directly to camera movement: how far you move is how far the
// camera goes, and how fast you move is how fast it goes.
//
//   palm   (four fingers up)       turn and zoom: moving your hand left/right/up/down
//                                  from where you opened it turns the view by a matching
//                                  angle; holding it near the edge of the camera frame
//                                  keeps turning. Turning stops where the captured data
//                                  ends, judged from the current position. Moving the
//                                  hand toward the camera moves forward, away moves back.
//   point  (index up)              glide forward slowly; moving the hand toward the
//                                  camera speeds it up, faster for a faster push
//   peace  (index + middle up)     glide back slowly; moving the hand away from the
//                                  camera speeds it up, faster for a faster pull
//   three  (index + middle + ring) return to the starting position and direction
//   fist / no hand                 hold, so you can reposition your hand
//
// The viewer has no public camera API. Its debug panel (Ctrl+Shift+D) puts
// getCameraState / setCameraState on window while it is open, so the bridge opens it
// once, keeps the two functions, and closes it again.
//
// Movement stops MAX_DISTANCE from the start so the camera stays inside the captured
// room. Add ?nogestures to the viewer URL to disable the bridge, or
// ?gestures=ws://host:port to use another gesture stream.

import { GestureClient } from '../js/gestures.js';

const params = new URL(location.href).searchParams;
const TURN_PER_HAND = 55; // degrees of turn per half-frame of hand movement
// Beyond this share of the way to the frame edge, the hand also turns continuously, so
// big turns never need the hand to leave the camera's view.
const EDGE_ZONE = 0.55;
const EDGE_TURN_SPEED = 70; // degrees per second with the hand at the frame edge
const MIN_VIEW_FILLED = 0.4; // turning stops when less of the view would show scene data
const BIN = 5; // degrees per coverage bin
const PUSH_PER_DOUBLING = 3; // scene units moved when the hand's apparent size doubles
// Depth edge zone: once the hand looks this much bigger (or smaller) than when the
// gesture started, the camera keeps gliding that way, so zooming never needs the hand
// right against the lens, where the tracker can no longer see it.
const DEPTH_EDGE = Math.log(1.3);
const DEPTH_FULL = Math.log(1.9); // full glide speed at this size ratio
const DEPTH_SPEED = 1.5; // scene units per second at full glide
// Point / peace: a slow constant glide forward / back, sped up by how fast the hand
// moves toward (point) or away from (peace) the camera.
const GLIDE_BASE = 0.35; // scene units per second while the gesture is held
const GLIDE_PER_RATE = 2.0; // extra units/s per unit of hand-size change per second (log)
const GLIDE_MAX = 3; // scene units per second
const RATE_SMOOTHING = 6; // 1/s; how quickly a burst of speed fades once the hand stops
// If the hand vanishes right after looking this much bigger, it most likely got too
// close for the tracker, so keep gliding forward for a moment instead of stopping.
const TOO_CLOSE = Math.log(1.25);
const TOO_CLOSE_GRACE = 1.5; // s
// The tracker can run at under 10 updates/s on a busy laptop. Smoothing the hand and
// letting the camera follow gently makes it glide between updates instead of jumping.
const HAND_SMOOTHING = 7; // 1/s; filters the hand position
const SIZE_SMOOTHING = 5; // 1/s; filters the hand size
const FOLLOW = 6; // 1/s; how quickly the camera catches up with the hand
const ZOOM_DEAD_ZONE = 0.3; // palm zoom ignores slower size changes (log units/s)
const ZOOM_MAX_SIDE_SPEED = 1.2; // no zooming while the hand moves sideways faster (units/s)
const DROPOUT_GRACE = 0.5; // s; a hand lost this briefly (motion blur) keeps its anchor
const MAX_DISTANCE = 4; // scene units (the importer scales the camera path to about 3)
const DEFAULT_COVERAGE = { yaw: [-30, 30], pitch: [-20, 20] }; // if the scene has none
const LABELS = {
  palm: '✋ Turn & zoom', point: '☝️ Forward', peace: '✌️ Back',
  three: '🤟 Reset', fist: '✊ Hold', none: 'No hand',
};

const client = new GestureClient(params.get('gestures') ?? 'ws://localhost:8765');
let canvas = null;
let camera = null; // { get, set } from the viewer's debug panel hook
let startView = null; // camera state at load, restored by the reset gesture
let coverage = DEFAULT_COVERAGE; // allowed turn.yaw / turn.pitch ranges
let points = null; // Float32Array of x, y, z, weight: a sample of the scene
let coverageAge = Infinity; // s since coverage was computed from the current position
let lastTime = performance.now();
let edge = ''; // why movement stopped, for the badge

// Palm turning: angles relative to the start view (yaw + = right, pitch + = up).
let turn = { yaw: 0, pitch: 0 };
let turnTarget = { yaw: 0, pitch: 0 };
let turnAnchor = null; // { x, y, yaw, pitch } when the palm opened
let hand = null; // smoothed { x, y } palm position
let handSpeed = 0; // smoothed sideways speed of the hand (units/s)
let activeGesture = 'none'; // gesture being acted on, kept through brief dropouts
let lostFor = 0; // s since the hand was last seen during palm, point or peace

// Zoom: smoothed log of the hand's apparent size, and its value when the gesture began.
let logSize = null;
let logSizeStart = null;
let logSizeRaw = null; // latest unsmoothed value, for spotting a hand that got too close
let pushPending = 0; // scene units still to move toward the hand's target
let glide = 0; // steady forward (+) / backward (-) speed this frame, scene units/s
let lastGlide = 0; // glide while the hand was last seen, kept through brief dropouts
let sizeRate = 0; // smoothed change of the log hand size per second (+ = coming closer)

// ---------------------------------------------------------------- viewer input

function tapKey(code, extra = {}) {
  const key = code.startsWith('Key') ? code.slice(3) : code.replace('Digit', '');
  for (const type of ['keydown', 'keyup']) {
    canvas.dispatchEvent(new KeyboardEvent(type, { code, key, bubbles: true, cancelable: true, ...extra }));
  }
}

/** Open the debug panel just long enough to keep its camera get/set functions. */
function captureCameraHook() {
  const toggle = () => tapKey('KeyD', { ctrlKey: true, shiftKey: true });
  if (!window.getCameraState) toggle();
  const get = window.getCameraState, set = window.setCameraState;
  toggle(); // close the panel; the kept functions stay valid
  if (typeof get !== 'function' || typeof set !== 'function') {
    console.warn('gesture bridge: camera hook unavailable; gestures disabled');
    return;
  }
  camera = { get, set };
  startView = get();
}

// ---------------------------------------------------------------- camera math

const RAD = Math.PI / 180;
const clamp = (v, [lo, hi]) => Math.max(lo, Math.min(hi, v));
const ease = (rate, dt) => 1 - Math.exp(-rate * dt);

/** Unit view direction for viewer angles (degrees): x = pitch, y = yaw. */
function direction(angles) {
  const pitch = angles[0] * RAD, yaw = angles[1] * RAD;
  return [-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
}

function distanceFromStart(position) {
  const s = startView.position;
  return Math.hypot(position[0] - s[0], position[1] - s[1], position[2] - s[2]);
}

/** Turn: ease toward the target angles, which are clamped to the covered range. */
function applyTurn(state, dt) {
  const k = ease(FOLLOW, dt);
  turn.yaw += (turnTarget.yaw - turn.yaw) * k;
  turn.pitch += (turnTarget.pitch - turn.pitch) * k;
  state.angles[1] = startView.angles[1] - turn.yaw; // viewer yaw grows to the left
  state.angles[0] = startView.angles[0] + turn.pitch;
}

/** Push: move along the view direction, but not past MAX_DISTANCE from the start. */
function applyPush(state, dt) {
  if (Math.abs(pushPending) < 1e-4 && !glide) return;
  const eased = pushPending * ease(FOLLOW, dt);
  pushPending -= eased;
  const step = eased + glide * dt;
  const d = direction(state.angles);
  const next = state.position.map((p, i) => p + d[i] * step);
  const outward = distanceFromStart(next) > distanceFromStart(state.position);
  if (outward && distanceFromStart(next) > MAX_DISTANCE) {
    pushPending = 0;
    edge = 'edge of room';
    return;
  }
  state.position = next;
}

// ---------------------------------------------------------------- gestures

function onGestureStart(g) {
  edge = '';
  turnAnchor = null;
  coverageAge = Infinity;
  hand = null;
  handSpeed = 0;
  logSize = null;
  logSizeStart = null;
  logSizeRaw = null;
  sizeRate = 0;
  lastGlide = 0;
  pushPending = 0;
  if (g.gesture === 'three' && startView) {
    camera.set(structuredClone(startView));
    turn = { yaw: 0, pitch: 0 };
    turnTarget = { yaw: 0, pitch: 0 };
  }
}

/** Smooth the palm position and track how fast it moves sideways. */
function trackHand(g, dt) {
  if (!hand) {
    hand = { x: g.x, y: g.y };
    return;
  }
  const k = ease(HAND_SMOOTHING, dt);
  const nx = hand.x + (g.x - hand.x) * k, ny = hand.y + (g.y - hand.y) * k;
  const speed = Math.hypot(nx - hand.x, ny - hand.y) / Math.max(dt, 1e-3);
  handSpeed += (speed - handSpeed) * ease(HAND_SMOOTHING, dt);
  hand = { x: nx, y: ny };
}

const wrap180 = (a) => ((a + 180) % 360 + 360) % 360 - 180;

/** Run of angle bins around `center` (degrees) whose view window is mostly filled. */
function allowedRun(angles, weights, center, span, halfView) {
  const n = Math.round((2 * span) / BIN);
  const counts = new Float64Array(n);
  for (let i = 0; i < angles.length; i++) {
    const b = Math.floor((angles[i] + span) / BIN);
    if (b >= 0 && b < n) counts[b] += weights[i];
  }
  const nonzero = [...counts].filter((c) => c > 0).sort((a, b) => a - b);
  if (!nonzero.length) return null;
  const typical = nonzero[Math.floor(nonzero.length / 2)];
  const filled = counts.map((c) => (c >= 0.1 * typical ? 1 : 0));
  const w = Math.max(1, Math.round(halfView / BIN));
  const ok = filled.map((_, i) => {
    let sum = 0;
    for (let j = i - w; j <= i + w; j++) sum += span === 180 ? filled[(j + n) % n] : (filled[j] ?? 0);
    return sum / (2 * w + 1) >= MIN_VIEW_FILLED;
  });
  const start = Math.min(n - 1, Math.max(0, Math.floor((center + span) / BIN)));
  if (!ok[start]) return [center, center];
  if (span === 180 && ok.every(Boolean)) return [-Infinity, Infinity]; // data all around
  let lo = start, hi = start;
  while ((span === 180 || lo > 0) && ok[(lo - 1 + n) % n] && start - lo < n) lo--;
  while ((span === 180 || hi < n - 1) && ok[(hi + 1) % n] && hi - start < n) hi++;
  return [lo * BIN - span, (hi + 1) * BIN - span];
}

/** Allowed turn.yaw / turn.pitch ranges, judged from the camera's current position. */
function coverageHere(state) {
  if (!points) return coverage;
  const [px, py, pz] = state.position;
  const halfView = (state.fov ?? 35) / 2;
  const count = points.length / 4;
  const yaw = new Float64Array(count), pitch = new Float64Array(count), w = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const vx = points[4 * i] - px, vy = points[4 * i + 1] - py, vz = points[4 * i + 2] - pz;
    // The turn.yaw that would point straight at this point (see direction()).
    const heading = Math.atan2(-vx, -vz) / RAD;
    yaw[i] = wrap180(startView.angles[1] - heading - turn.yaw); // relative to now
    pitch[i] = Math.atan2(vy, Math.hypot(vx, vz)) / RAD - startView.angles[0];
    w[i] = points[4 * i + 3];
  }
  const yawRun = allowedRun(yaw, w, 0, 180, halfView) ?? [0, 0];
  // Pitch from the points within the current view's horizontal window.
  const near = [...yaw.keys()].filter((i) => Math.abs(yaw[i]) < 2 * halfView);
  const pitchRun = allowedRun(near.map((i) => pitch[i]), near.map((i) => w[i]), turn.pitch, 90, halfView)
    ?? [turn.pitch, turn.pitch];
  return { yaw: [turn.yaw + yawRun[0], turn.yaw + yawRun[1]], pitch: pitchRun };
}

function palm(dt) {
  if (!turnAnchor) turnAnchor = { x: hand.x, y: hand.y, yaw: turn.yaw, pitch: turn.pitch };
  // Recompute coverage when the palm opens and every second while it turns.
  coverageAge += dt;
  if (coverageAge > 1) {
    coverage = coverageHere(camera.get());
    coverageAge = 0;
  }
  // Edge zone: holding the hand near the frame edge keeps turning that way.
  const edgePush = (v) => (Math.abs(v) <= EDGE_ZONE ? 0 : Math.sign(v) * (Math.abs(v) - EDGE_ZONE) / (1 - EDGE_ZONE));
  turnAnchor.yaw += edgePush(hand.x) * EDGE_TURN_SPEED * dt;
  turnAnchor.pitch += edgePush(hand.y) * EDGE_TURN_SPEED * 0.6 * dt;

  const yaw = turnAnchor.yaw + (hand.x - turnAnchor.x) * TURN_PER_HAND; // hand right = turn right
  const pitch = turnAnchor.pitch + (hand.y - turnAnchor.y) * TURN_PER_HAND; // hand up = look up
  turnTarget = { yaw: clamp(yaw, coverage.yaw), pitch: clamp(pitch, coverage.pitch) };
  // At a limit, pull the anchor back so moving the hand the other way responds at once.
  turnAnchor.yaw += turnTarget.yaw - yaw;
  turnAnchor.pitch += turnTarget.pitch - pitch;
  edge = turnTarget.yaw !== yaw || turnTarget.pitch !== pitch ? 'edge of captured view' : '';
}

/** Zoom: hand toward the camera (it looks bigger) moves forward, away moves back. */
function zoom(g, dt) {
  if (!(g.size > 0)) return;
  const raw = Math.log(g.size);
  logSizeRaw = raw;
  if (logSize === null) {
    logSize = logSizeStart = raw;
    return;
  }
  const smoothed = logSize + (raw - logSize) * ease(SIZE_SMOOTHING, dt);
  const change = smoothed - logSize;
  logSize = smoothed;
  // Sweeping sideways quickly blurs the hand, which makes its measured size unreliable.
  if (handSpeed > ZOOM_MAX_SIDE_SPEED) return;

  // Depth edge zone: holding the hand clearly closer (or farther) than at the start
  // keeps gliding that way, faster the further it is.
  const ratio = logSize - logSizeStart;
  if (Math.abs(ratio) > DEPTH_EDGE) {
    const depth = Math.min(1, (Math.abs(ratio) - DEPTH_EDGE) / (DEPTH_FULL - DEPTH_EDGE));
    glide = Math.sign(ratio) * depth * DEPTH_SPEED;
  }

  // Direct part: doubling the hand's apparent size (about half the distance to the
  // camera) moves PUSH_PER_DOUBLING units, so a faster push moves the camera faster.
  // Slow drift is ignored, more so for the palm, which also tilts while turning.
  if (Math.abs(change) < ZOOM_DEAD_ZONE * dt) return;
  pushPending += (change / Math.LN2) * PUSH_PER_DOUBLING;
}

/** Point / peace: slow constant glide, boosted by how fast the hand moves in or out. */
function glideZoom(g, gesture, dt) {
  const dir = gesture === 'point' ? 1 : -1; // forward for point, back for peace
  if (g.size > 0) {
    const raw = Math.log(g.size);
    logSizeRaw = raw;
    if (logSize === null) {
      logSize = logSizeStart = raw;
    } else {
      const smoothed = logSize + (raw - logSize) * ease(SIZE_SMOOTHING, dt);
      const rate = (smoothed - logSize) / Math.max(dt, 1e-3);
      logSize = smoothed;
      sizeRate += (rate - sizeRate) * ease(RATE_SMOOTHING, dt);
    }
  }
  // Only movement in the gesture's own direction speeds it up: toward the camera for
  // point, away for peace. Moving the other way just leaves the slow base glide.
  const boost = Math.max(0, dir * sizeRate);
  glide = dir * Math.min(GLIDE_MAX, GLIDE_BASE + GLIDE_PER_RATE * boost);
  lastGlide = glide;
}

/** True when the hand last looked much bigger than at the start: likely too close. */
const tooClose = () => logSizeRaw !== null && logSizeStart !== null && logSizeRaw - logSizeStart > TOO_CLOSE;

// ---------------------------------------------------------------- main loop

function update(now) {
  requestAnimationFrame(update);
  const dt = Math.min((now - lastTime) / 1000, 0.1);
  lastTime = now;
  if (!canvas) return;

  const g = client.state;
  // Fast movement can blur the hand so the tracker loses it for a frame or two. Keep
  // acting on palm/point (holding still) through such dropouts so the anchor survives.
  const steering = ['palm', 'point', 'peace'].includes(activeGesture);
  lostFor = g.gesture === 'none' && steering ? lostFor + dt : 0;
  const grace = tooClose() ? TOO_CLOSE_GRACE : DROPOUT_GRACE;
  const gesture = lostFor > 0 && lostFor < grace ? activeGesture : g.gesture;
  if (gesture !== activeGesture) {
    activeGesture = gesture;
    onGestureStart(g);
  }
  const seen = g.gesture === gesture; // false while riding out a dropout

  if (camera) {
    glide = 0;
    if (seen && gesture === 'palm') {
      trackHand(g, dt);
      palm(dt);
      zoom(g, dt);
    }
    if (seen && (gesture === 'point' || gesture === 'peace')) glideZoom(g, gesture, dt);
    // Hand briefly lost (motion blur, or too close to the camera after a push): keep
    // gliding as it was. A palm drops out holding still.
    if (!seen && (gesture === 'point' || gesture === 'peace')) glide = lastGlide;
    const state = camera.get();
    if (state.mode === 'fly') {
      const before = JSON.stringify([state.position, state.angles]);
      applyTurn(state, dt);
      applyPush(state, dt);
      if (JSON.stringify([state.position, state.angles]) !== before) camera.set(state);
    }
  }

  badge.textContent = !client.connected
    ? 'Gestures: not connected. Run python -m gestures.server'
    : `Gestures: ${LABELS[gesture] ?? gesture}${
      !seen && tooClose() ? ' (hand too close to track, still moving)' : edge ? ` (${edge})` : ''}`;
}

const badge = document.createElement('div');
badge.style.cssText = [
  'position:fixed', 'left:12px', 'bottom:12px', 'z-index:1000', 'padding:6px 10px',
  'border-radius:8px', 'background:rgba(0,0,0,.6)', 'color:#fff', 'pointer-events:none',
  'font:13px -apple-system,BlinkMacSystemFont,sans-serif',
].join(';');

async function loadCoverage() {
  // The viewer URL names the scene file (/room/<id>/scene.ply). Coverage from the start
  // view and a point sample for checking coverage anywhere sit beside it.
  const content = params.get('content');
  if (!content) return;
  try {
    const response = await fetch(content.replace(/scene\.ply$/, 'coverage.json'));
    if (response.ok) coverage = await response.json();
  } catch { /* keep the default range */ }
  try {
    const response = await fetch(content.replace(/scene\.ply$/, 'points.bin'));
    if (response.ok) points = new Float32Array(await response.arrayBuffer());
  } catch { /* fall back to the start-view coverage */ }
}

function waitForViewer() {
  // Input only counts when it targets the engine's render canvas.
  canvas = window.app?.graphicsDevice?.canvas ?? null;
  if (!canvas) {
    setTimeout(waitForViewer, 250);
    return;
  }
  document.body.appendChild(badge);
  // Fly mode lets the camera move freely through the captured room.
  setTimeout(() => {
    tapKey('Digit2');
    setTimeout(captureCameraHook, 300);
  }, 500);
}

if (params.has('gesturedebug')) {
  // Console access for tuning: gestureBridge.coverageHere(), gestureBridge.state().
  window.gestureBridge = {
    coverageHere: () => coverageHere(camera.get()),
    state: () => ({ turn, turnTarget, turnAnchor, hand, coverage, activeGesture }),
  };
}

if (!params.has('nogestures')) {
  client.start();
  loadCoverage();
  waitForViewer();
  requestAnimationFrame(update);
}
