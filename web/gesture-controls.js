const FINGERS = [[6, 8], [10, 12], [14, 16], [18, 20]];
const FRAME_INTERVAL_MS = 50;
const STALE_FRAME_MS = 250;
const FORWARD_INPUT = 0.24;
const trackerUrl = new URL('../hand-tracker/', import.meta.url);

export function poseOf(landmarks) {
  if (!landmarks) return null;
  const wrist = landmarks[0];
  const distance = (i) => Math.hypot(landmarks[i].x - wrist.x, landmarks[i].y - wrist.y);
  const [index, middle, ring, pinky] = FINGERS.map(([joint, tip]) => distance(tip) > 1.15 * distance(joint));
  if (index && middle && ring && pinky) return 'look';
  if (index && !middle && !ring && !pinky) return 'forward';
  if (!index && !middle && !ring && !pinky) return 'grab';
  return null;
}

export function gestureInput(setForward, camera, setStatus, getObjects, getLookSensitivity = () => 1) {
  let pose = null;
  let stableFrames = 0;
  let palm = null;

  function resetNavigation() {
    pose = null;
    stableFrames = 0;
    palm = null;
    setForward(0);
  }

  function clear(status = 'Show your hand') {
    resetNavigation();
    getObjects()?.release();
    setStatus(status);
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
      setStatus('Show your hand');
      return;
    }

    // Match the mirrored preview so moving right looks right.
    const hand = { x: 1 - landmarks[9].x, y: landmarks[9].y };
    const grabStatus = objects?.grabInput(pose, hand);
    if (grabStatus) {
      setStatus(grabStatus);
      return;
    }
    if (pose !== 'look' && pose !== 'forward') {
      setStatus('Open palm or index finger');
      return;
    }
    if (pose === 'forward') {
      setForward(FORWARD_INPUT);
      setStatus('Moving forward');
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
    const sensitivity = getLookSensitivity();
    view.angles[0] = Math.max(-85, Math.min(85, view.angles[0] - y * 110 * sensitivity));
    view.angles[1] -= x * 160 * sensitivity;
    camera.set(view);
  }

  return { sample, clear };
}

export async function startGestures({
  camera, video, status, signal, onError, getObjects, getLookSensitivity, setForward, shouldPause,
  onSample = () => {},
}) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Open the walkthrough on localhost in a browser with camera access.');
  }
  const setStatus = (text) => {
    if (status.textContent !== text) status.textContent = text;
  };
  const input = gestureInput(setForward, camera, setStatus, getObjects, getLookSensitivity);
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
    const { FilesetResolver, HandLandmarker } = await import(new URL('vision_bundle.mjs', trackerUrl).href);
    const fileset = await FilesetResolver.forVisionTasks(new URL('wasm', trackerUrl).href);
    if (signal.aborted) return;
    landmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: new URL('hand_landmarker.task', trackerUrl).href, delegate: 'CPU' },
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
    if (document.hidden || !document.hasFocus() || shouldPause()) {
      input.clear('Tracking paused');
    } else if (video.readyState >= 2 && video.currentTime !== lastVideoTime && now - lastFrame >= FRAME_INTERVAL_MS) {
      try {
        const landmarks = landmarker.detectForVideo(video, now).landmarks[0];
        input.sample(landmarks);
        // One log entry per tracked frame, for session recordings.
        onSample({
          pose: poseOf(landmarks), status: status.textContent,
          landmarks: landmarks ? landmarks.map(({ x, y, z }) => [+x.toFixed(4), +y.toFixed(4), +z.toFixed(4)]) : null,
        });
      } catch (error) {
        console.error(error);
        onError('Hand tracking stopped.');
        return;
      }
      lastFrame = now;
      lastVideoTime = video.currentTime;
    } else if (now - lastFrame > STALE_FRAME_MS) {
      input.clear();
    }
    frameId = requestAnimationFrame(update);
  }

  window.addEventListener('blur', () => input.clear('Tracking paused'), { signal });
  document.addEventListener('visibilitychange', () => input.clear(), { signal });
  setStatus('Show your hand');
  frameId = requestAnimationFrame(update);
}
