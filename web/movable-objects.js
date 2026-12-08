const PICKUP_RANGE = 1.2;
const PICKUP_RADIUS = 0.2;
const HOLD_DISTANCE = 0.55;

function worldCenter({ entity, center }) {
  const point = entity.getPosition().clone();
  point.x += center[0];
  point.y += center[1];
  point.z += center[2];
  return point;
}

function pickupTarget(items, cameraEntity, width, height) {
  const eye = cameraEntity.getPosition();
  const camera = cameraEntity.camera;
  let target;
  let bestScore = Infinity;
  for (const item of items) {
    const center = worldCenter(item);
    const offset = center.clone().sub(eye);
    const distance = offset.length();
    if (distance > PICKUP_RANGE || offset.dot(cameraEntity.forward) <= camera.nearClip) continue;

    const screen = camera.worldToScreen(center);
    const aimError = Math.hypot(screen.x - width / 2, screen.y - height / 2) / Math.min(width, height);
    const score = aimError + 0.15 * distance / PICKUP_RANGE;
    if (aimError <= PICKUP_RADIUS && score < bestScore) {
      target = item;
      bestScore = score;
    }
  }
  return target;
}

function loadAsset(app, url) {
  return new Promise((resolve, reject) => {
    app.assets.loadFromUrl(url, 'gsplat', (error, asset) => {
      if (error) reject(new Error(String(error)));
      else resolve(asset);
    });
  });
}

// Read the splat centers straight from a binary little-endian PLY. The engine only keeps them
// on some renderers, so the outline does not rely on it.
async function plyCenters(url, signal) {
  const buffer = await (await fetch(url, { signal })).arrayBuffer();
  const bytes = new Uint8Array(buffer);
  const marker = 'end_header\n';
  let end = -1;
  for (let i = 0; i < Math.min(bytes.length, 65536) && end < 0; i++) {
    if (bytes[i] === 0x65 && new TextDecoder().decode(bytes.subarray(i, i + marker.length)) === marker) end = i + marker.length;
  }
  if (end < 0) return new Float32Array(0);
  const header = new TextDecoder().decode(bytes.subarray(0, end)).split('\n');
  const sizes = { char: 1, uchar: 1, short: 2, ushort: 2, int: 4, uint: 4, float: 4, double: 8,
    int8: 1, uint8: 1, int16: 2, uint16: 2, int32: 4, uint32: 4, float32: 4, float64: 8 };
  let count = 0;
  let stride = 0;
  let inVertex = false;
  const offsets = {};
  for (const line of header) {
    const tokens = line.trim().split(/\s+/);
    if (tokens[0] === 'element') {
      inVertex = tokens[1] === 'vertex';
      if (inVertex) count = Number(tokens[2]);
    } else if (tokens[0] === 'property' && inVertex) {
      if (['x', 'y', 'z'].includes(tokens[2])) offsets[tokens[2]] = stride;
      stride += sizes[tokens[1]] ?? 4;
    }
  }
  if (!count || !['x', 'y', 'z'].every((axis) => axis in offsets)) return new Float32Array(0);
  const view = new DataView(buffer, end);
  const centers = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    centers[i * 3] = view.getFloat32(i * stride + offsets.x, true);
    centers[i * 3 + 1] = view.getFloat32(i * stride + offsets.y, true);
    centers[i * 3 + 2] = view.getFloat32(i * stride + offsets.z, true);
  }
  return centers;
}

// Up to 400 of the object's splat centers in its own (PLY) coordinates, without the 5% farthest
// from its middle, so stray splats do not stretch the outline.
function outlinePoints(centers) {
  if (!centers?.length) return new Float32Array(0);
  const count = centers.length / 3;
  const middle = [0, 1, 2].map((axis) => {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) values[i] = centers[i * 3 + axis];
    return values.sort()[count >> 1];
  });
  const distances = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    distances[i] = Math.hypot(centers[i * 3] - middle[0], centers[i * 3 + 1] - middle[1], centers[i * 3 + 2] - middle[2]);
  }
  const limit = Float32Array.from(distances).sort()[Math.floor(count * 0.95)];
  const step = Math.max(1, Math.floor(count / 400));
  const points = [];
  for (let i = 0; i < count; i += step) {
    if (distances[i] <= limit) points.push(centers[i * 3], centers[i * 3 + 1], centers[i * 3 + 2]);
  }
  return Float32Array.from(points);
}

// Where the object touches the floor: the lowest slice of its splats, as a center and a radius in the PLY's own
// coordinates (the PLY's y points down, so the lowest splats have the largest y).
function footprintOf(points) {
  if (points.length < 9) return null;
  let top = Infinity;
  let bottom = -Infinity;
  for (let i = 1; i < points.length; i += 3) { top = Math.min(top, points[i]); bottom = Math.max(bottom, points[i]); }
  const slice = bottom - (bottom - top) * 0.15;
  let x = 0, z = 0, n = 0;
  for (let i = 0; i < points.length; i += 3) if (points[i + 1] >= slice) { x += points[i]; z += points[i + 2]; n++; }
  if (!n) return null;
  x /= n; z /= n;
  let radius = 0;
  for (let i = 0; i < points.length; i += 3) if (points[i + 1] >= slice) radius = Math.max(radius, Math.hypot(points[i] - x, points[i + 2] - z));
  return { x, y: bottom, z, radius: Math.max(radius, 0.02) };
}

// Convex hull of 2D points (monotone chain), counter-clockwise.
function convexHull(points) {
  points.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const point of points) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) lower.pop();
    lower.push(point);
  }
  const upper = [];
  for (let i = points.length - 1; i >= 0; i--) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], points[i]) <= 0) upper.pop();
    upper.push(points[i]);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

const SVG = 'http://www.w3.org/2000/svg';
const OUTLINE_PADDING = 5; // pixels the outline sits outside the object's splats

export async function attachObjects(viewer, url, signal, onSelection) {
  const { app } = viewer;
  const select = document.querySelector('#object-select');
  const overlay = document.querySelector('#object-drag');
  const marker = document.querySelector('#object-marker');
  const help = document.querySelector('#object-help');
  const mouseHelp = document.querySelector('#mouse-help');
  const folder = `${url}/objects`;
  const response = await fetch(`${folder}/objects.json`, { signal });
  if (!response.ok) throw new Error('Could not load the object list.');
  const { objects } = await response.json();
  if (signal.aborted) return;
  const urls = objects.map(({ ply }) => `${folder}/${encodeURIComponent(ply)}`);
  const [assets, centers] = await Promise.all([
    Promise.all(urls.map((objectUrl) => loadAsset(app, objectUrl))),
    Promise.all(urls.map((objectUrl) => plyCenters(objectUrl, signal).catch(() => new Float32Array(0)))),
  ]);
  if (signal.aborted || !assets.length) return;

  const Entity = app.root.constructor;
  const cameraEntity = app.root.findByName('camera');
  const camera = cameraEntity.camera;
  const highlights = document.querySelector('#object-highlights');
  const highlightButton = document.querySelector('#highlight-button');
  let highlighting = true;
  const items = objects.map(({ id, label, center }, index) => {
    const entity = new Entity(`object-${id}`, app);
    // The source PLYs share the room's coordinates. Match SuperSplat's import rotation.
    entity.setLocalEulerAngles(0, 0, 180);
    entity.addComponent('gsplat', { asset: assets[index], unified: true });
    app.root.addChild(entity);
    const box = document.createElement('div');
    box.className = 'object-highlight';
    const svg = document.createElementNS(SVG, 'svg');
    const outline = document.createElementNS(SVG, 'polygon');
    svg.append(outline);
    const tag = document.createElement('span');
    tag.textContent = label;
    box.append(svg, tag);
    highlights.append(box);
    return {
      entity, box, outline, points: outlinePoints(centers[index]), footprint: footprintOf(outlinePoints(centers[index])),
      home: [0, 0, 0],
      center: [-center[0], -center[1], center[2]], label: `${label} ${id + 1}`,
    };
  });
  let selected;
  let drag;
  let held;
  select.replaceChildren(new Option('Explore room', ''), ...items.map(({ label }, index) => new Option(label, index)));
  select.hidden = false;
  app.renderNextFrame = true;

  function updateMarker() {
    if (!selected) return;
    const point = worldCenter(selected);
    const screen = camera.worldToScreen(point);
    marker.hidden = screen.z <= 0 || screen.x < 0 || screen.y < 0 ||
      screen.x > overlay.clientWidth || screen.y > overlay.clientHeight;
    marker.style.left = `${screen.x}px`;
    marker.style.top = `${screen.y}px`;
  }

  function release() {
    if (!held) return;
    held.item.entity.setPosition(held.original);
    held = undefined;
    app.renderNextFrame = true;
  }

  function grabInput(pose, hand) {
    if (pose === 'look' && held) {
      const position = held.item.entity.getPosition();
      held.item.entity.setPosition(position.x, held.original.y, position.z);
      held = undefined;
      app.renderNextFrame = true;
      return 'Object placed';
    }
    if (!held && pose !== 'grab') return;

    const { clientWidth: width, clientHeight: height } = app.graphicsDevice.canvas;
    if (!width || !height) return 'Center a nearby object';
    if (!held) {
      const target = pickupTarget(items, cameraEntity, width, height);
      if (!target) return 'Center a nearby object';
      held = { item: target, original: target.entity.getPosition().clone() };
    }

    const x = width * (0.2 + 0.6 * hand.x);
    const y = height * (0.25 + 0.55 * hand.y);
    const point = camera.screenToWorld(x, y, HOLD_DISTANCE);
    const { item } = held;
    item.entity.setPosition(point.x - item.center[0], point.y - item.center[1], point.z - item.center[2]);
    app.renderNextFrame = true;
    return `Holding ${held.item.label} · Open palm to place`;
  }

  function planePoint(event) {
    const bounds = overlay.getBoundingClientRect();
    const ray = camera.screenToWorld(event.clientX - bounds.left, event.clientY - bounds.top, 1);
    const origin = cameraEntity.getPosition();
    const dy = ray.y - origin.y;
    if (Math.abs(dy) < 0.001) return null;
    const distance = (selected.center[1] - origin.y) / dy;
    if (distance <= 0 || distance > camera.farClip) return null;
    return [origin.x + (ray.x - origin.x) * distance, origin.z + (ray.z - origin.z) * distance];
  }

  // Outline every object on screen. Each outline is also a handle: press on it and drag to
  // slide that object along the floor, without picking it from the menu first.
  const corner = cameraEntity.getPosition().clone();
  const local = corner.clone();
  // The object's outline on screen: the convex hull of its projected splats, padded outward.
  function screenOutline(item) {
    const { points } = item;
    if (!points.length) return null;
    const transform = item.entity.getWorldTransform();
    const eye = cameraEntity.getPosition();
    const forward = cameraEntity.forward;
    const projected = [];
    for (let i = 0; i < points.length; i += 3) {
      local.set(points[i], points[i + 1], points[i + 2]);
      transform.transformPoint(local, corner);
      const depth = (corner.x - eye.x) * forward.x + (corner.y - eye.y) * forward.y + (corner.z - eye.z) * forward.z;
      if (depth <= camera.nearClip) continue;
      const screen = camera.worldToScreen(corner);
      projected.push([screen.x, screen.y]);
    }
    if (projected.length < Math.max(3, points.length / 6)) return null; // mostly behind the camera
    const hull = convexHull(projected);
    const cx = hull.reduce((sum, p) => sum + p[0], 0) / hull.length;
    const cy = hull.reduce((sum, p) => sum + p[1], 0) / hull.length;
    const padded = hull.map(([x, y]) => {
      const length = Math.hypot(x - cx, y - cy) || 1;
      return [x + (x - cx) / length * OUTLINE_PADDING, y + (y - cy) / length * OUTLINE_PADDING];
    });
    const xs = padded.map((p) => p[0]);
    const ys = padded.map((p) => p[1]);
    return {
      polygon: padded,
      left: Math.min(...xs), top: Math.min(...ys), right: Math.max(...xs), bottom: Math.max(...ys),
    };
  }

  // A soft contact shadow under any object that has been moved, so it reads as resting on the floor
  // instead of floating where the old, baked-in shadow no longer is.
  const shadowLayer = document.createElementNS(SVG, 'svg');
  shadowLayer.setAttribute('class', 'contact-shadows');
  highlights.before(shadowLayer);
  const shadowPoint = new corner.constructor();
  function updateShadow(item) {
    let shadow = item.shadow;
    const spot = item.footprint;
    const moved = spot && item.entity.getPosition().distance(new corner.constructor(0, 0, 0)) > 0.01;
    if (!moved) { if (shadow) shadow.setAttribute('visibility', 'hidden'); return; }
    if (!shadow) {
      // Six nested polygons fake a soft edge; an SVG blur filter rendered nothing in Chrome.
      shadow = document.createElementNS(SVG, 'g');
      for (let k = 0; k < 6; k++) shadow.append(document.createElementNS(SVG, 'polygon'));
      shadowLayer.append(shadow);
      item.shadow = shadow;
    }
    const transform = item.entity.getWorldTransform();
    const eye = cameraEntity.getPosition();
    const forward = cameraEntity.forward;
    const ring = [];
    for (let k = 0; k < 24; k++) {
      const angle = (k / 24) * Math.PI * 2;
      local.set(spot.x + Math.cos(angle) * spot.radius * 1.3, spot.y, spot.z + Math.sin(angle) * spot.radius * 1.3);
      transform.transformPoint(local, shadowPoint);
      const depth = (shadowPoint.x - eye.x) * forward.x + (shadowPoint.y - eye.y) * forward.y + (shadowPoint.z - eye.z) * forward.z;
      if (depth <= camera.nearClip) { shadow.setAttribute('visibility', 'hidden'); return; }
      const screen = camera.worldToScreen(shadowPoint);
      ring.push([screen.x, screen.y]);
    }
    const cx = ring.reduce((sum, point) => sum + point[0], 0) / ring.length;
    const cy = ring.reduce((sum, point) => sum + point[1], 0) / ring.length;
    [1, 0.9, 0.8, 0.7, 0.6, 0.5].forEach((scale, k) => {
      shadow.children[k].setAttribute('points',
        ring.map(([x, y]) => `${cx + (x - cx) * scale},${cy + (y - cy) * scale}`).join(' '));
    });
    shadow.setAttribute('visibility', 'visible');
  }

  function updateHighlights() {
    for (const item of items) updateShadow(item);
    const width = highlights.clientWidth;
    const height = highlights.clientHeight;
    const aimed = held ? undefined : pickupTarget(items, cameraEntity, width, height);
    for (const item of items) {
      const rect = highlighting && screenOutline(item);
      const visible = rect && rect.right > 0 && rect.bottom > 0 && rect.left < width && rect.top < height &&
        rect.right - rect.left < width * 1.5;
      item.box.hidden = !visible;
      if (!visible) continue;
      item.box.style.left = `${rect.left}px`;
      item.box.style.top = `${rect.top}px`;
      item.box.style.width = `${rect.right - rect.left}px`;
      item.box.style.height = `${rect.bottom - rect.top}px`;
      item.outline.setAttribute('points', rect.polygon.map(([x, y]) => `${x - rect.left},${y - rect.top}`).join(' '));
      item.box.classList.toggle('active', item === selected || item === held?.item || item === boxDrag?.item);
      item.box.classList.toggle('aimed', item === aimed);
      // Smaller outlines sit on top, so an object inside a larger one's box stays clickable.
      item.box.style.zIndex = String(Math.max(1, 100000 - Math.round(Math.sqrt((rect.right - rect.left) * (rect.bottom - rect.top)))));
    }
  }

  let boxDrag;
  function floorPoint(event, item) {
    const bounds = highlights.getBoundingClientRect();
    const ray = camera.screenToWorld(event.clientX - bounds.left, event.clientY - bounds.top, 1);
    const origin = cameraEntity.getPosition();
    const dy = ray.y - origin.y;
    if (Math.abs(dy) < 0.001) return null;
    const distance = (item.center[1] + item.entity.getPosition().y - origin.y) / dy;
    if (distance <= 0 || distance > camera.farClip) return null;
    return [origin.x + (ray.x - origin.x) * distance, origin.z + (ray.z - origin.z) * distance];
  }
  for (const item of items) {
    item.box.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || boxDrag || held) return;
      event.stopPropagation();
      const point = floorPoint(event, item);
      if (!point) return;
      boxDrag = { id: event.pointerId, item, point, position: item.entity.getPosition().clone() };
      item.box.setPointerCapture(event.pointerId);
      highlights.classList.add('dragging');
    }, { signal });
    item.box.addEventListener('pointermove', (event) => {
      if (boxDrag?.id !== event.pointerId) return;
      const point = floorPoint(event, boxDrag.item);
      if (!point) return;
      const { x, y, z } = boxDrag.position;
      boxDrag.item.entity.setPosition(x + point[0] - boxDrag.point[0], y, z + point[1] - boxDrag.point[1]);
      app.renderNextFrame = true;
    }, { signal });
    item.box.addEventListener('lostpointercapture', () => {
      boxDrag = undefined;
      highlights.classList.remove('dragging');
    }, { signal });
  }

  highlightButton.hidden = false;
  highlightButton.setAttribute('aria-pressed', 'true');
  highlightButton.addEventListener('click', () => {
    highlighting = !highlighting;
    highlightButton.setAttribute('aria-pressed', String(highlighting));
    updateHighlights();
  }, { signal });
  app.on('frameend', updateHighlights);
  // The camera only renders when something changes; keep outlines in step with resizes too.
  window.addEventListener('resize', updateHighlights, { signal });

  select.addEventListener('change', () => {
    selected = select.value === '' ? undefined : items[Number(select.value)];
    drag = undefined;
    overlay.hidden = help.hidden = !selected;
    mouseHelp.hidden = Boolean(selected);
    onSelection(Boolean(selected));
    updateMarker();
  }, { signal });
  select.addEventListener('keydown', (event) => event.stopPropagation(), { signal });

  overlay.addEventListener('pointerdown', (event) => {
    if (!selected || event.button !== 0 || drag) return;
    const point = planePoint(event);
    if (!point) return;
    drag = { id: event.pointerId, point, position: selected.entity.getPosition().clone() };
    overlay.setPointerCapture(drag.id);
  }, { signal });
  overlay.addEventListener('pointermove', (event) => {
    if (drag?.id !== event.pointerId) return;
    const point = planePoint(event);
    if (!point) return;
    const { x, y, z } = drag.position;
    selected.entity.setPosition(x + point[0] - drag.point[0], y, z + point[1] - drag.point[1]);
    app.renderNextFrame = true;
    updateMarker();
  }, { signal });
  overlay.addEventListener('lostpointercapture', () => { drag = undefined; }, { signal });
  app.on('frameend', updateMarker);
  updateHighlights();
  signal.addEventListener('abort', () => {
    release();
    app.off('frameend', updateMarker);
    app.off('frameend', updateHighlights);
    for (const item of items) { item.box.remove(); item.shadow?.remove(); }
    shadowLayer.remove();
    highlightButton.hidden = true;
    select.hidden = overlay.hidden = marker.hidden = help.hidden = true;
    onSelection(false);
  }, { once: true });
  return { grabInput, release };
}
