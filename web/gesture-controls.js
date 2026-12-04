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

function poseOf(landmarks) {
  if (!landmarks) return null;
  const wrist = landmarks[0];
  const distance = (i) => Math.hypot(landmarks[i].x - wrist.x, landmarks[i].y - wrist.y);
  const [index, middle, ring, pinky] = FINGERS.map(([joint, tip]) => distance(tip) > 1.15 * distance(joint));
  if (index && middle && ring && pinky) return 'look';
  if (index && !middle && !ring && !pinky) return 'forward';
  if (!index && !middle && !ring && !pinky) return 'grab';
  return null;
}

export function gestureInput(viewer, camera, setStatus, getObjects = () => undefined) {
  let pose = null;
  let stableFrames = 0;
  let palm = null;
  let moving = false;

  function resetNavigation() {
    pose = null;
    stableFrames = 0;
    palm = null;
    if (moving) viewer.setMoveInput(0, 0);
    moving = false;
    setStatus('Ready');
  }

  function clear() {
    resetNavigation();
    getObjects()?.release();
  }

  function sample(landmarks) {
    const detected = poseOf(landmarks);
    if (detected !== pose) {
      resetNavigation();
      pose = detected;
    }
    if (++stableFrames < 3) return;
    const objects = getObjects();
    if (!landmarks) {
      objects?.release();
      setStatus('Ready');
      return;
    }

    // Match the mirrored preview so moving right looks right.
    const hand = { x: 1 - landmarks[9].x, y: landmarks[9].y };
    const grabStatus = objects?.grabInput(pose, hand);
    if (grabStatus) {
      setStatus(grabStatus);
      return;
    }
    if (pose !== 'look' && pose !== 'forward') return;
    if (pose === 'forward') {
      if (!moving) {
        viewer.setMoveInput(0, FORWARD_INPUT);
        moving = true;
        setStatus('Moving forward');
      }
      return;
    }

    setStatus('Looking around');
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

  return { sample, clear };
}

export async function startGestures({ viewer, video, status, signal, onError, getObjects }) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Open the walkthrough on localhost in a browser with camera access.');
  }
  viewer.state.cameraMode = 'walk';
  const camera = cameraControls();
  const setStatus = (text) => {
    if (status.textContent !== text) status.textContent = text;
  };
  const input = gestureInput(viewer, camera, setStatus, getObjects);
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
