// Records a session for debugging and user studies: the screen (as the viewer sees it),
// the webcam at full resolution, and a timestamped log of every hand-tracking sample.
// Files are uploaded to the local server, which keeps them in .room-explorer/recordings/.

const MIME_TYPES = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'];

function recorderFor(stream) {
  const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) ?? '';
  const recorder = new MediaRecorder(stream, mimeType ? { mimeType, videoBitsPerSecond: 6_000_000 } : undefined);
  const chunks = [];
  recorder.addEventListener('dataavailable', (event) => {
    if (event.data.size) chunks.push(event.data);
  });
  const done = new Promise((resolve) => {
    recorder.addEventListener('stop', () => resolve(new Blob(chunks, { type: recorder.mimeType })), { once: true });
  });
  recorder.start(1000);
  return { recorder, done, extension: recorder.mimeType.includes('mp4') ? 'mp4' : 'webm' };
}

async function upload(id, name, body) {
  const response = await fetch(`/api/recordings/${id}/${name}`, { method: 'PUT', body });
  if (!response.ok) throw new Error(`Saving ${name} failed (HTTP ${response.status}).`);
}

export async function startRecording({ webcam, describe, onStop }) {
  const response = await fetch('/api/recordings', { method: 'POST' });
  if (!response.ok) throw new Error('The server could not start a recording.');
  const { id } = await response.json();

  // The browser asks which screen, window or tab to share; the current tab is offered first.
  const screen = await navigator.mediaDevices.getDisplayMedia({
    video: { frameRate: 30 },
    audio: false,
    preferCurrentTab: true,
    selfBrowserSurface: 'include',
  });
  let camera = webcam?.() ?? null;
  let ownCamera = false;
  if (!camera) {
    camera = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false })
      .catch(() => null);
    ownCamera = Boolean(camera);
  } else {
    camera = new MediaStream(camera.getVideoTracks().map((track) => track.clone()));
    ownCamera = true;
  }

  const started = performance.now();
  const startedAt = new Date().toISOString();
  const events = [];
  const tracks = { screen: recorderFor(screen) };
  if (camera) tracks.webcam = recorderFor(camera);
  let stopped = false;

  const log = (type, data = {}) => {
    if (!stopped) events.push(JSON.stringify({ t: +(performance.now() - started).toFixed(1), type, ...data }));
  };
  log('start', { startedAt, ...describe() });

  async function stop() {
    if (stopped) return null;
    log('stop', describe());
    stopped = true;
    for (const { recorder } of Object.values(tracks)) if (recorder.state !== 'inactive') recorder.stop();
    const blobs = await Promise.all(Object.entries(tracks).map(async ([name, track]) => [name, await track.done, track.extension]));
    screen.getTracks().forEach((track) => track.stop());
    if (ownCamera) camera.getTracks().forEach((track) => track.stop());
    for (const [name, blob, extension] of blobs) await upload(id, `${name}.${extension}`, blob);
    await upload(id, 'events.jsonl', new Blob([events.join('\n') + '\n'], { type: 'application/x-ndjson' }));
    await upload(id, 'session.json', new Blob([JSON.stringify({
      id, startedAt, durationSeconds: +((performance.now() - started) / 1000).toFixed(2),
      files: [...blobs.map(([name, , extension]) => `${name}.${extension}`), 'events.jsonl'],
      userAgent: navigator.userAgent,
    }, null, 2)], { type: 'application/json' }));
    return id;
  }

  // Ending the share from the browser's own bar also stops the recording.
  screen.getVideoTracks()[0].addEventListener('ended', () => {
    stop().then((saved) => saved && onStop(saved), (error) => onStop(null, error));
  }, { once: true });

  return { id, log, stop };
}
