const BODY_INTERVAL = 60;
const HAND_INTERVAL = 105;
const STALE_FRAME = 300;

export async function trackProjector({
  video, deviceId, signal, onDevices, onBody, onHand, onPause, onError, trackHands,
}) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error('Open Room Explorer on localhost to give it camera access.');
  }

  let stream;
  let pose;
  let hands;
  let frame;
  function close() {
    cancelAnimationFrame(frame);
    stream?.getTracks().forEach((track) => track.stop());
    if (video.srcObject === stream) video.srcObject = null;
    pose?.close();
    hands?.close();
    pose = hands = undefined;
  }
  signal.addEventListener('abort', close, { once: true });

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } }),
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
    });
  } catch (error) {
    if (signal.aborted) return;
    throw new Error(error.name === 'NotAllowedError'
      ? 'Allow camera access, then retry.'
      : 'Could not open this camera. Check the connection or choose another camera.');
  }
  if (signal.aborted) {
    close();
    return;
  }

  const track = stream.getVideoTracks()[0];
  track.addEventListener('ended', () => onError('The tracking camera disconnected.'), { signal });
  video.srcObject = stream;
  await video.play();
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  if (signal.aborted) return;
  onDevices(devices.filter(({ kind }) => kind === 'videoinput'), track.getSettings().deviceId);

  try {
    const { FilesetResolver, PoseLandmarker, HandLandmarker } = await import('/hand-tracker/vision_bundle.mjs');
    const fileset = await FilesetResolver.forVisionTasks('/hand-tracker/wasm');
    if (signal.aborted) return;
    pose = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: '/hand-tracker/pose_landmarker_lite.task', delegate: 'CPU' },
      runningMode: 'VIDEO',
      numPoses: 1,
    });
    if (signal.aborted) {
      close();
      return;
    }
    if (trackHands) {
      hands = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: '/hand-tracker/hand_landmarker.task', delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands: 1,
      });
    }
  } catch (error) {
    console.error(error);
    throw new Error('Could not load the tracking models. Run bash setup.sh, then retry.');
  }
  if (signal.aborted) {
    close();
    return;
  }

  let lastFrame = -Infinity;
  let lastHand = -Infinity;
  let lastVideoTime = -1;

  function update(now) {
    const elapsed = now - lastFrame;
    if (document.hidden || !document.hasFocus()) {
      onPause();
    } else if (video.readyState >= 2 && video.currentTime !== lastVideoTime && elapsed >= BODY_INTERVAL) {
      if (elapsed > STALE_FRAME) onPause();
      lastFrame = now;
      lastVideoTime = video.currentTime;
      try {
        const body = pose.detectForVideo(video, now).landmarks[0];
        const bodyInPlay = onBody(body, now);
        if (bodyInPlay && hands && now - lastHand >= HAND_INTERVAL) {
          lastHand = now;
          onHand(hands.detectForVideo(video, now).landmarks[0]);
        }
      } catch (error) {
        console.error(error);
        onError('Tracking stopped. Retry the camera.');
        return;
      }
    } else if (elapsed > STALE_FRAME) {
      onPause();
    }
    if (!signal.aborted) frame = requestAnimationFrame(update);
  }

  window.addEventListener('blur', onPause, { signal });
  document.addEventListener('visibilitychange', onPause, { signal });
  frame = requestAnimationFrame(update);
}
