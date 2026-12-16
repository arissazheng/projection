// Keep the walkthrough camera near where the capture was actually filmed.
//
// A splat scene holds together only close to the cameras that trained it; walk far from
// them and surfaces smear and break apart. Builds save every aligned camera position in
// capture.json (room_explorer/capture_quality.py). Each frame, if the camera has moved
// more than MARGIN horizontally from the nearest of those positions, it is pulled back
// to that distance. Rooms without capture.json (older builds) are not limited.

import { cameraControls } from './gesture-controls.js';

const MARGIN_SHARE = 0.25; // allowed distance from the filmed path, as a share of the camera's travel
const MIN_MARGIN = 0.3; // scene units

/** Load capture.json for a room, or null when the room has none. */
export async function loadCapture(url, signal) {
  try {
    const response = await fetch(`${url}/capture.json`, { signal });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

/** Limit walking to near the capture's camera path. Returns false when there is no path. */
export function keepNearCapture(viewer, capture, signal) {
  const path = capture?.cameras;
  if (!Array.isArray(path) || !path.length) return false;
  let camera;
  try {
    camera = cameraControls();
  } catch {
    return false;
  }
  const margin = Math.max(MIN_MARGIN, MARGIN_SHARE * (capture.travel ?? 3));

  const onUpdate = () => {
    const view = camera.get();
    const [x, y, z] = view.position;
    let best = Infinity;
    let nearest = path[0];
    for (const point of path) {
      const d = (x - point[0]) ** 2 + (z - point[2]) ** 2; // horizontal: walk mode keeps height
      if (d < best) {
        best = d;
        nearest = point;
      }
    }
    const distance = Math.sqrt(best);
    if (distance <= margin) return;
    const k = margin / distance;
    view.position = [nearest[0] + (x - nearest[0]) * k, y, nearest[2] + (z - nearest[2]) * k];
    camera.set(view);
  };

  viewer.app.on('update', onUpdate);
  signal.addEventListener('abort', () => viewer.app.off('update', onUpdate), { once: true });
  return true;
}
