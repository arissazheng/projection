import { poseOf } from '../../../web/gesture-controls.js';
import { floorMapping } from './projector-floor.js';
import { bodySample, upperBodyPosition } from './projector-pose.js';
import { trackProjector } from './projector-tracking.js';

const MARKS = ['Back left', 'Back right', 'Wall right', 'Wall left', 'Center'];
const ROOM_SPAN = 1.5;
const SETTLE_TIME = 550;
const LOOK_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']);
const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const beyondDeadZone = (value, threshold) => Math.sign(value) * Math.max(0, Math.abs(value) - threshold);
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
const average = (points) => ({
  x: mean(points.map((point) => point.x)),
  y: mean(points.map((point) => point.y)),
});

export function projectorMode({ camera, signal, hasObjects, getObjects, present, viewport }) {
  const elements = Object.fromEntries([
    'panel', 'settings', 'camera', 'video', 'body-marker', 'head', 'step', 'status',
    'mark', 'restart', 'enter', 'exit', 'message', 'framing', 'floor-guide', 'floor-hint',
  ].map((id) => [id, document.querySelector(`#projector-${id}`)]));
  const { panel, settings, video, head, step, status, mark, restart, enter, exit, message, framing } = elements;
  const bodyMarker = elements['body-marker'];
  const markers = [...panel.querySelectorAll('[data-corner]')];
  const listen = (target, event, callback) => target.addEventListener(event, callback, { signal });
  let tracker;
  let trackingFrame;
  let deviceId = elements.camera.value;
  let cameraReady = false;
  let countdown = 0;
  let samples = [];
  let corners = [];
  let floor;
  let useFloor = framing.value === 'floor';
  let upperReference;
  let depth = 1;
  let neutralHead;
  let headRestSamples = [];
  let tiltDirection = 0;
  let tiltStarted = 0;
  const lookKeys = new Set();
  let motion;
  let ground;
  let validFrames = 0;
  let previousGround;
  let yawReference;
  let lastRender;
  let pose;
  let handFrames = 0;
  let armed = false;
  let objectMessage = '';
  let messageUntil = 0;
  let calibrationError = '';

  function report(element, text) {
    if (element.textContent !== text) element.textContent = text;
    if (element === message) element.hidden = !text;
  }

  function clearHands() {
    pose = undefined;
    handFrames = 0;
    armed = false;
    objectMessage = '';
    messageUntil = 0;
    getObjects()?.release();
  }

  function pause(text = 'Tracking paused') {
    ground = previousGround = motion = undefined;
    validFrames = 0;
    samples = [];
    headRestSamples = [];
    tiltDirection = 0;
    clearHands();
    if (panel.hidden) report(message, text);
  }

  function showControls() {
    panel.hidden = false;
    settings.hidden = true;
    lookKeys.clear();
    pause();
    report(message, '');
    exit.focus();
  }

  function updateSetup() {
    const index = corners.length;
    const calibrated = index === MARKS.length;
    step.textContent = calibrated ? 'Ready to project' : `${index + 1} of 5 · ${MARKS[index]}`;
    for (const [i, marker] of markers.entries()) {
      marker.dataset.state = i < index ? 'saved' : i === index ? 'current' : 'pending';
    }
    step.hidden = elements['floor-guide'].hidden = elements['floor-hint'].hidden = !useFloor;
    mark.hidden = !useFloor || calibrated;
    mark.disabled = !cameraReady || Boolean(countdown);
    enter.hidden = useFloor && !calibrated;
    enter.disabled = !cameraReady;
    restart.hidden = !useFloor && Boolean(tracker);
    restart.disabled = !cameraReady && Boolean(tracker);
    restart.textContent = tracker ? 'Start over' : 'Retry camera';
  }

  function resetSetup() {
    corners = [];
    floor = neutralHead = upperReference = undefined;
    countdown = 0;
    calibrationError = '';
    pause();
    report(status, useFloor ? 'Keep your full body in view and capture each marked position.'
      : 'Face the wall with both shoulders and hips in view.');
    updateSetup();
  }

  function cameraError(text) {
    tracker?.abort();
    tracker = undefined;
    cameraReady = false;
    bodyMarker.hidden = true;
    showControls();
    resetSetup();
    report(status, text);
    restart.focus();
  }

  async function connect() {
    tracker?.abort();
    const connection = new AbortController();
    tracker = connection;
    cameraReady = false;
    bodyMarker.hidden = true;
    resetSetup();
    report(status, 'Starting the camera and loading tracking…');
    try {
      await trackProjector({
        video, deviceId, signal: connection.signal, trackHands: hasObjects,
        onDevices(devices, current) {
          if (!devices.length) return;
          elements.camera.replaceChildren(...devices.map(({ deviceId: id, label }, index) =>
            new Option(label || `Camera ${index + 1}`, id)));
          elements.camera.value = current || devices[0].deviceId;
          deviceId = elements.camera.value;
        },
        onBody, onHand, onPause: () => pause(), onError: cameraError,
      });
    } catch (error) {
      if (!connection.signal.aborted) cameraError(error.message);
    }
  }

  function beginMark() {
    if (!useFloor || !cameraReady || countdown || corners.length === MARKS.length) return;
    calibrationError = '';
    samples = [];
    countdown = performance.now() + 3000;
    report(status, 'Move to the mark and face the wall.');
    updateSetup();
  }

  function calibrate(body, now) {
    const index = corners.length;
    if (index === MARKS.length) return;
    const needsHead = index === 4 && head.checked;
    if (!countdown) {
      report(status, calibrationError || (body?.feet ? 'Ready to capture. Face the wall and keep both feet planted.' :
        'Step into view. Keep your hips and both feet visible.'));
      return;
    }
    if (now < countdown) {
      report(status, `Hold still at ${MARKS[index].toLowerCase()} in ${Math.ceil((countdown - now) / 1000)}…`);
      return;
    }
    if (!body?.feet || (needsHead && body.headTilt === null)) {
      samples = [];
      report(status, needsHead
        ? 'Show your head, shoulders and feet, or turn off Head aim.'
        : 'Step into view. Keep your hips and both feet visible.');
      return;
    }
    if (samples.length && distance(body.feet, samples[0].feet) > 0.025) samples = [];
    samples.push({ ...body, now });
    report(status, 'Hold still…');
    if (samples.length < 6 || now - samples[0].now < SETTLE_TIME) return;
    const point = average(samples.map((sample) => sample.feet));
    const headSamples = samples.map((sample) => sample.headTilt);
    countdown = 0;
    samples = [];
    if (index === 4) {
      const center = floor.toFloor(point);
      if (!center || distance(center, { x: 0.5, y: 0.5 }) > 0.28) {
        calibrationError = 'Stand near the center of the four marks and capture again.';
        updateSetup();
        return;
      }
      if (headSamples.every(Number.isFinite)) neutralHead = mean(headSamples);
    }
    corners.push(point);
    if (index === 3) {
      floor = floorMapping(corners);
      if (!floor || !floor.horizontalSign) {
        resetSetup();
        calibrationError = 'The four marks did not form a visible rectangle. Spread them out and capture them in order.';
        return;
      }
    }
    updateSetup();
    report(status, index === 4
      ? `Walk to move.${head.checked ? ' Tilt your head toward a shoulder to turn.' : ''}`
      : 'Move to the next mark.');
    (index === 4 ? enter : mark).focus();
  }

  function acquireUpperReference(body, now) {
    const torso = body?.torso;
    if (!torso) {
      pause('Tracking paused · Show both shoulders and hips');
      return;
    }
    const first = samples[0]?.torso;
    if (first && (distance(first, torso) > 0.025 ||
        ['height', 'shoulderWidth', 'hipWidth'].some((key) => Math.abs(torso[key] / first[key] - 1) > 0.08))) {
      samples = [];
    }
    samples.push({ torso, headTilt: body.headTilt, now });
    report(message, 'Stand still briefly to start');
    if (samples.length < 6 || now - samples[0].now < SETTLE_TIME) return;
    const torsos = samples.map((sample) => sample.torso);
    upperReference = {
      ...average(torsos),
      height: mean(torsos.map((sample) => sample.height)),
      shoulderWidth: mean(torsos.map((sample) => sample.shoulderWidth)),
      hipWidth: mean(torsos.map((sample) => sample.hipWidth)),
    };
    depth = 1;
    const tilts = samples.map((sample) => sample.headTilt).filter(Number.isFinite);
    if (tilts.length >= 6 && Math.max(...tilts) - Math.min(...tilts) <= 8) neutralHead = mean(tilts);
    samples = [];
  }

  function headTurn(tilt, now) {
    if (!head.checked || tilt === null) {
      headRestSamples = [];
      tiltDirection = 0;
      return 0;
    }
    if (neutralHead === undefined) {
      if (headRestSamples.length && Math.abs(tilt - headRestSamples[0]) > 6) headRestSamples = [];
      headRestSamples.push(tilt);
      if (headRestSamples.length >= 6) neutralHead = mean(headRestSamples);
      return 0;
    }
    const angle = (tilt - neutralHead) * (floor?.horizontalSign ?? 1);
    const sign = Math.sign(angle);
    const magnitude = Math.abs(angle);
    const threshold = sign === tiltDirection ? 7 : 12;
    const direction = magnitude >= threshold && magnitude <= 45 ? sign : 0;
    if (direction !== tiltDirection) {
      tiltDirection = direction;
      tiltStarted = now;
    }
    if (!direction || now - tiltStarted < 160) return 0;
    return direction * clamp((magnitude - 7) / 20, 0, 1);
  }

  function onBody(landmarks, now) {
    const aspect = video.videoWidth / video.videoHeight || 4 / 3;
    const body = bodySample(landmarks, aspect);
    if (!cameraReady) {
      cameraReady = true;
      updateSetup();
    }
    if (!panel.hidden) {
      const point = useFloor ? body?.feet : body?.torso;
      bodyMarker.hidden = !point;
      if (point) {
        bodyMarker.style.left = `${100 * point.x}%`;
        bodyMarker.style.top = `${100 * point.y}%`;
      }
      if (useFloor) calibrate(body, now);
      else report(status, point
        ? 'Stand still briefly after entering. Step toward the wall to move forward.'
        : 'Face the wall with both shoulders and hips in view.');
      return false;
    }
    if (!useFloor && !upperReference) {
      acquireUpperReference(body, now);
      return false;
    }

    const position = useFloor
      ? (body?.feet && floor.toFloor(body.feet))
      : upperBodyPosition(body?.torso, upperReference, aspect, depth);
    if (!position || [position.x, position.y].some((value) => value < -0.12 || value > 1.12)) {
      const inFrame = useFloor ? body?.feet : body?.torso;
      pause(inFrame
        ? (useFloor ? 'Return to the marked area' : 'Face the wall and return toward your starting spot')
        : (useFloor ? 'Tracking paused · Step into view' : 'Tracking paused · Show both shoulders and hips'));
      return false;
    }
    const next = { x: clamp(position.x, 0, 1), y: clamp(position.y, 0, 1) };
    if (motion && distance(next, motion.position) > 0.23) pause('Finding your position…');
    if (!useFloor) depth = position.depth;
    motion = { position: next, turn: headTurn(body.headTilt, now) };
    if (++validFrames < 3) return false;
    report(message, now < messageUntil ? objectMessage : '');
    return true;
  }

  function onHand(landmarks) {
    const detected = poseOf(landmarks);
    if (detected !== pose) {
      pose = detected;
      handFrames = 0;
    }
    if (++handFrames < 2) return;
    if (!landmarks) {
      clearHands();
      return;
    }
    if (pose === 'look') armed = true;
    if (!armed || !landmarks[9]) return;
    const hand = { x: floor?.horizontalSign === -1 ? 1 - landmarks[9].x : landmarks[9].x, y: landmarks[9].y };
    const feedback = getObjects()?.grabInput(pose, hand, { relative: true });
    if (feedback) {
      objectMessage = feedback;
      messageUntil = performance.now() + 900;
      report(message, feedback);
    }
    if (feedback === 'Object placed') armed = false;
  }

  function render(now) {
    const seconds = Math.min((now - (lastRender ?? now)) / 1000, 0.05);
    lastRender = now;
    if (panel.hidden) renderMovement(seconds);
    trackingFrame = requestAnimationFrame(render);
  }

  function renderMovement(seconds) {
    let right = 0;
    let forward = 0;
    const keyboardYaw = Number(lookKeys.has('ArrowRight')) - Number(lookKeys.has('ArrowLeft'));
    const pitch = Number(lookKeys.has('ArrowUp')) - Number(lookKeys.has('ArrowDown'));
    let yaw = keyboardYaw;
    if (motion && validFrames >= 3) {
      const { position, turn } = motion;
      ground ??= { ...position };
      previousGround ??= { ...ground };
      const filter = 1 - Math.exp(-14 * seconds);
      ground.x += (position.x - ground.x) * filter;
      ground.y += (position.y - ground.y) * filter;
      right = beyondDeadZone(ground.x - previousGround.x, 0.012);
      forward = beyondDeadZone(ground.y - previousGround.y, 0.02);
      previousGround.x += right;
      previousGround.y += forward;
      if (!keyboardYaw) yaw = turn;
    }
    if (!right && !forward && !yaw && !pitch) return;
    const view = camera.get();
    const angle = yawReference * Math.PI / 180;
    // Walking stays aligned to the physical wall as the view turns.
    view.position[0] += ROOM_SPAN * (right * Math.cos(angle) - forward * Math.sin(angle));
    view.position[2] -= ROOM_SPAN * (right * Math.sin(angle) + forward * Math.cos(angle));
    if (pitch) view.angles[0] = clamp(view.angles[0] + pitch * seconds * 45, -75, 75);
    view.angles[1] -= yaw * seconds * 55;
    camera.set(view);
  }

  listen(mark, 'click', beginMark);
  listen(restart, 'click', () => tracker ? resetSetup() : connect());
  listen(elements.camera, 'change', () => {
    deviceId = elements.camera.value;
    connect();
  });
  listen(framing, 'change', () => {
    useFloor = framing.value === 'floor';
    resetSetup();
    if (!tracker) report(status, 'Retry the camera to continue.');
  });
  listen(head, 'change', () => {
    if (head.checked && neutralHead === undefined && corners.length === MARKS.length) {
      corners.pop();
      calibrationError = 'Capture the center again with your head upright and still.';
      updateSetup();
    }
  });
  listen(enter, 'click', () => {
    if (!cameraReady || (useFloor && (!floor || corners.length !== MARKS.length))) return;
    if (!useFloor) upperReference = neutralHead = undefined;
    yawReference ??= camera.get().angles[1];
    enter.textContent = 'Resume room';
    panel.hidden = true;
    settings.hidden = false;
    report(message, '');
    viewport.focus({ preventScroll: true });
    present();
  });
  listen(settings, 'click', showControls);
  listen(document, 'keydown', (event) => {
    if (event.defaultPrevented || event.altKey || event.metaKey || event.ctrlKey ||
        event.target.closest?.('input, select, button, summary, dialog')) return;
    if (panel.hidden && LOOK_KEYS.has(event.key)) {
      event.preventDefault();
      lookKeys.add(event.key);
      return;
    }
    if (event.repeat) return;
    if (event.key.toLowerCase() === 'c' || (event.key === 'Escape' && panel.hidden)) {
      event.preventDefault();
      showControls();
    } else if (event.code === 'Space' && !panel.hidden && !mark.hidden) {
      event.preventDefault();
      beginMark();
    }
  });
  listen(document, 'keyup', (event) => lookKeys.delete(event.key));
  listen(window, 'blur', () => lookKeys.clear());
  listen(document, 'visibilitychange', () => lookKeys.clear());
  signal.addEventListener('abort', () => {
    tracker?.abort();
    cancelAnimationFrame(trackingFrame);
    pause();
    panel.hidden = settings.hidden = true;
    report(message, '');
  }, { once: true });

  showControls();
  connect();
  trackingFrame = requestAnimationFrame(render);
  return {
    showControls,
    recenter() {
      yawReference = camera.get().angles[1];
      if (!useFloor) upperReference = neutralHead = undefined;
      lookKeys.clear();
      pause('');
    },
  };
}
