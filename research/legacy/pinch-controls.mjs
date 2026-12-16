const FINGERS = [[6, 8], [10, 12], [14, 16], [18, 20]];
const FRAME_INTERVAL_MS = 50;
const STALE_FRAME_MS = 250;
const FORWARD_INPUT = 0.24;

function cameraControls() {
  // The pinned SuperSplat viewer exposes camera angles through its debug panel.
  // Keep the two functions and close the panel before the next render.
  const toggle = () => window.dispatchEvent(new KeyboardEvent('keydown', {
    code: 'KeyD', key: 'D', metaKey: true, shiftKey: true, cancelable: true,
  }));
  const alreadyOpen = Boolean(window.getCameraState);
  if (!alreadyOpen) toggle();
  const { getCameraState: get, setCameraState: set } = window;
  if (!alreadyOpen && get) toggle();
  if (!get || !set) throw new Error('Gesture navigation could not connect to the viewer.');
  return { get, set };
}

const PINCH_START = 0.32;
const PINCH_HOLD = 0.5;
const RELEASE_FRAMES = 3;
// Thumb-index ratio above which the hand is clearly not closing a pinch; the fingertip offset is learned only then.
const OPEN_RATIO = 0.45;
// Frames a fist or V must be held before it acts; shorter runs are usually a hand curling into a pinch.
const HOLD_FRAMES = 5;
// Frames a pointed-at object stays selected while the hand changes shape (curling into a pinch).
const HOVER_GRACE_FRAMES = 10;
// Frames of a held pinch during which a grab is retried.
const GRAB_WINDOW_FRAMES = 12;
const CURSOR_SMOOTHING = 0.45;
const CURSOR_GAIN = 1.6;

/** Thumb-tip to index-tip distance as a fraction of hand size (wrist to middle knuckle). */
export function pinchRatio(landmarks) {
  if (!landmarks) return Infinity;
  const [wrist, thumb, index, knuckle] = [landmarks[0], landmarks[4], landmarks[8], landmarks[9]];
  const size = Math.hypot(knuckle.x - wrist.x, knuckle.y - wrist.y);
  return size > 0 ? Math.hypot(thumb.x - index.x, thumb.y - index.y) / size : Infinity;
}

/**
 * Hand pose from MediaPipe landmarks.
 * pinch: thumb and index tips together;
 * point: index finger extended (alone or with the whole hand open) aims the cursor;
 * walk: index and middle only (a V); look: a fist.
 * Recordings showed people aim with an open hand and then pinch, so an open hand aims rather than
 * turning the camera. Pinch uses hysteresis so a held object is not dropped by jitter.
 */
export function poseOf(landmarks, pinching = false) {
  if (!landmarks) return null;
  const wrist = landmarks[0];
  const distance = (i) => Math.hypot(landmarks[i].x - wrist.x, landmarks[i].y - wrist.y);
  const reach = FINGERS.map(([joint, tip]) => distance(tip) / distance(joint));
  const [index, middle, ring, pinky] = reach.map((r) => r > 1.15);
  // Recorded fists never bring the thumb and index tips within the pinch threshold (ratio >= 0.32),
  // so a pinch is told apart from a fist by the ratio alone, even when the index curls to meet the thumb.
  if (pinchRatio(landmarks) < (pinching ? PINCH_HOLD : PINCH_START)) return 'pinch';
  if (index && middle && !ring && !pinky) return 'walk';
  if (index) return 'point';
  if (reach.every((r) => r < 1.0)) return 'look';
  return null;
}

/** Map a mirrored camera point to stage pixels, with gain so the edges are easy to reach. */
export function cursorPoint(point, width, height) {
  const scale = (v) => Math.min(1, Math.max(0, (v - 0.5) * CURSOR_GAIN + 0.5));
  return { x: scale(1 - point.x) * width, y: scale(point.y) * height };
}

const noHands = { objects: () => null, cursor: null, stage: null };
const EMPTY = {
  loading: 'Movable objects are still loading…',
  failed: 'Movable objects could not be loaded',
  none: "No movable objects in this room · open Andy's Kitchen · Interactive",
};

export function gestureInput(viewer, camera, setStatus, hands = noHands, onSample = () => {}) {
  let pose = null;
  let stableFrames = 0;
  let palm = null;
  let walking = false;
  let cursor = null;
  let held = null;
  let hovered = null;
  let grabFrames = 0;
  let releaseFrames = 0;
  let hoverAge = Infinity;
  let lastHovered = null;

  function emptyMessage() {
    return EMPTY[hands.emptyReason?.()] ?? EMPTY.none;
  }

  function hideCursor() {
    cursor = null;
    lock = null;
    lastOpenTip = null;
    if (hands.cursor) {
      hands.cursor.hidden = true;
      hands.cursor.classList.remove('can-grab');
    }
    hovered = null;
    lastHovered = null;
    hoverAge = Infinity;
    hands.objects()?.highlight(null);
  }

  function stopWalking() {
    if (walking) viewer.setMoveInput(0, 0);
    walking = false;
  }

  function release() {
    if (!held) return;
    const label = held.label;
    hands.objects()?.release();
    onSample({ action: 'release', object: label });
    held = null;
    setStatus(`Set down ${label}`);
  }

  function clear() {
    release();
    pose = null;
    stableFrames = 0;
    palm = null;
    releaseFrames = 0;
    grabFrames = 0;
    stopWalking();
    hideCursor();
    setStatus('Ready');
  }

  function moveCursor(point, pinched) {
    const stage = hands.stage;
    if (!stage || !hands.cursor) return null;
    const target = cursorPoint(point, stage.clientWidth, stage.clientHeight);
    cursor = cursor
      ? { x: cursor.x + (target.x - cursor.x) * CURSOR_SMOOTHING, y: cursor.y + (target.y - cursor.y) * CURSOR_SMOOTHING }
      : target;
    hands.cursor.hidden = false;
    hands.cursor.classList.toggle('pinched', pinched);
    hands.cursor.style.left = `${cursor.x}px`;
    hands.cursor.style.top = `${cursor.y}px`;
    return cursor;
  }

  // Closing a pinch bends the index finger, so its tip drops toward the thumb. While the hand is clearly
  // open the cursor follows the fingertip. As soon as the thumb starts closing, the cursor locks where the
  // fingertip was and from then on moves only with the index knuckle, which barely moves when pinching.
  let lock = null;
  let lastOpenTip = null;
  function aim(landmarks, pinched) {
    const knuckle = landmarks[5];
    const tip = landmarks[8];
    if (!pinched && pinchRatio(landmarks) > OPEN_RATIO) {
      lock = null;
      lastOpenTip = { x: tip.x, y: tip.y };
      return moveCursor(tip, false);
    }
    lock ??= { point: lastOpenTip ?? { x: tip.x, y: tip.y }, knuckle: { x: knuckle.x, y: knuckle.y } };
    return moveCursor({
      x: lock.point.x + knuckle.x - lock.knuckle.x,
      y: lock.point.y + knuckle.y - lock.knuckle.y,
    }, pinched);
  }

  function carry(landmarks, detected) {
    if (detected === 'pinch') releaseFrames = 0;
    else if (++releaseFrames >= RELEASE_FRAMES) {
      release();
      pose = detected;
      stableFrames = 0;
      grabFrames = 0;
      if (pose !== 'point') hideCursor();
      return;
    }
    const at = aim(landmarks, true);
    if (at) hands.objects()?.dragTo(at.x, at.y);
    setStatus(`Holding ${held.label} · open fingers to set down`);
  }

  function pointAt(at) {
    const objects = hands.objects();
    hovered = at && objects ? objects.nearest(at.x, at.y) : null;
    if (hovered) {
      lastHovered = hovered;
      hoverAge = 0;
    }
    objects?.highlight(hovered ?? (hoverAge <= HOVER_GRACE_FRAMES ? lastHovered : null));
    hands.cursor?.classList.toggle('can-grab', Boolean(hovered));
    if (hovered) setStatus(`Pointing at ${hovered.label} · pinch to pick up`);
    else if (objects) setStatus('Pointing · aim at an object');
    else setStatus(`Pointing · ${emptyMessage()}`);
  }

  function tryGrab(at) {
    const objects = hands.objects();
    if (!objects) {
      setStatus(emptyMessage());
      return;
    }
    // Prefer what the user was just pointing at, even if curling into the pinch moved the cursor.
    const recent = hoverAge <= HOVER_GRACE_FRAMES ? lastHovered : null;
    // On a crowded counter the nearest object at the pinch can be a neighbour; take what was highlighted.
    const target = recent ?? (at ? objects.nearest(at.x, at.y) : null);
    const ok = Boolean(target && objects.grab(target, at?.x ?? 0, at?.y ?? 0));
    onSample({ action: 'grab-attempt', object: target?.label ?? null, ok, frame: grabFrames });
    if (ok) {
      held = target;
      releaseFrames = 0;
      onSample({ action: 'grab', object: target.label });
      setStatus(`Holding ${held.label} · open fingers to set down`);
    } else {
      setStatus(target ? `Could not pick up ${target.label}` : 'Nothing to pick up here · point at an object first');
    }
  }

  function look(landmarks) {
    setStatus('Looking around');
    // Match the mirrored preview so moving right looks right.
    const hand = { x: 1 - landmarks[9].x, y: landmarks[9].y };
    palm ??= hand;
    const dx = hand.x - palm.x;
    const dy = hand.y - palm.y;
    const motion = Math.hypot(dx, dy);
    if (motion < 0.008) return;
    if (motion > 0.2) {
      palm = hand;
      return;
    }
    const x = dx * 0.6;
    const y = dy * 0.6;
    palm = { x: palm.x + x, y: palm.y + y };
    const view = camera.get();
    view.angles[0] = Math.max(-85, Math.min(85, view.angles[0] - y * 110));
    view.angles[1] -= x * 160;
    camera.set(view);
  }

  function sample(landmarks) {
    const detected = poseOf(landmarks, Boolean(held));
    if (held) {
      carry(landmarks, detected);
    } else {
      if (detected !== pose) {
        pose = detected;
        stableFrames = 0;
        palm = null;
        grabFrames = 0;
        if (pose !== 'walk') stopWalking();
      }
      stableFrames += 1;
      hoverAge += 1;
      if (pose === 'point') {
        pointAt(aim(landmarks, false));
      } else if (pose === 'pinch') {
        const at = aim(landmarks, true);
        if (stableFrames >= 2 && grabFrames < GRAB_WINDOW_FRAMES) {
          grabFrames += 1;
          tryGrab(at);
        }
      } else if (pose === null && cursor && hoverAge <= HOVER_GRACE_FRAMES) {
        // Hand is changing shape (often curling into a pinch): keep the cursor and the selection.
        aim(landmarks, false);
      } else if (pose === 'walk') {
        // A fist or V seen for a frame or two is often the hand passing into a pinch; only a held pose
        // drops the cursor and its selection.
        if (stableFrames >= HOLD_FRAMES && cursor) hideCursor();
        if (stableFrames >= HOLD_FRAMES && !walking) {
          viewer.setMoveInput(0, FORWARD_INPUT);
          walking = true;
          setStatus('Walking forward');
        }
      } else if (pose === 'look') {
        if (stableFrames >= HOLD_FRAMES && cursor) hideCursor();
        if (stableFrames >= HOLD_FRAMES) look(landmarks);
      } else {
        if (cursor) hideCursor();
        setStatus('Ready');
      }
    }
    onSample({
      pose: detected, pinch: Number.isFinite(pinchRatio(landmarks)) ? +pinchRatio(landmarks).toFixed(3) : null,
      cursor: cursor ? [Math.round(cursor.x), Math.round(cursor.y)] : null,
      hovered: hovered?.label ?? null, held: held?.label ?? null,
      landmarks: landmarks ? landmarks.map(({ x, y, z }) => [+x.toFixed(4), +y.toFixed(4), +z.toFixed(4)]) : null,
    });
  }

  return { sample, clear };
}

export async function startGestures({ viewer, video, status, signal, onError, hands, onSample }) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Open the walkthrough on localhost in a browser with camera access.');
  }
  viewer.state.cameraMode = 'walk';
  const camera = cameraControls();
  const setStatus = (text) => {
    if (status.textContent !== text) status.textContent = text;
  };
  const input = gestureInput(viewer, camera, setStatus, hands, onSample);
  let stream;
  let landmarker;
  let frameId;
  let lastFrame = -Infinity;
  let lastVideoTime = -1;

  signal.addEventListener('abort', () => {
    cancelAnimationFrame(frameId);
    input.clear();
    stream?.getTracks().forEach((track) => track.stop());
    landmarker?.close();
    if (video.srcObject === stream) video.srcObject = null;
  }, { once: true });
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
  } catch (error) {
    const message = error.name === 'NotAllowedError'
      ? 'Allow camera access in your browser to use gestures.'
      : 'Could not open the camera. Check that it is connected and available.';
    throw new Error(message);
  }
  if (signal.aborted) {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }

  stream.getVideoTracks()[0].addEventListener('ended', () => {
    onError('The gesture camera disconnected.');
  }, { signal });
  video.srcObject = stream;
  await video.play();
  if (signal.aborted) return;

  try {
    const { FilesetResolver, HandLandmarker } = await import('/hand-tracker/vision_bundle.mjs');
    const fileset = await FilesetResolver.forVisionTasks('/hand-tracker/wasm');
    if (signal.aborted) return;
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: '/hand-tracker/hand_landmarker.task', delegate: 'CPU' },
      runningMode: 'VIDEO',
      numHands: 1,
    });
  } catch (error) {
    console.error(error);
    throw new Error('Hand tracking could not start. Run setup.sh and try again.');
  }
  if (signal.aborted) {
    landmarker.close();
    return;
  }

  function update(now) {
    if (document.hidden || !document.hasFocus() || !viewer.state.inputEnabled || viewer.state.cameraMode !== 'walk') {
      input.clear();
    } else if (video.readyState >= 2 && video.currentTime !== lastVideoTime && now - lastFrame >= FRAME_INTERVAL_MS) {
      try {
        input.sample(landmarker.detectForVideo(video, now).landmarks[0]);
      } catch (error) {
        console.error(error);
        onError('Hand tracking stopped. Enable gestures to try again.');
        return;
      }
      lastFrame = now;
      lastVideoTime = video.currentTime;
    } else if (now - lastFrame > STALE_FRAME_MS) {
      input.clear();
    }
    frameId = requestAnimationFrame(update);
  }

  window.addEventListener('blur', input.clear, { signal });
  document.addEventListener('visibilitychange', input.clear, { signal });
  setStatus('Ready');
  frameId = requestAnimationFrame(update);
}
