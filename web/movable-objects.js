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

// The object's box in its own (PLY) coordinates, ignoring the 5% of splats farthest out on
// each axis so a few strays do not inflate it.
function robustBounds(asset) {
  const centers = asset.resource?.centers;
  if (!centers?.length) {
    const box = asset.resource?.aabb;
    if (!box) return null;
    const { center: c, halfExtents: h } = box;
    return { low: [c.x - h.x, c.y - h.y, c.z - h.z], high: [c.x + h.x, c.y + h.y, c.z + h.z] };
  }
  const count = centers.length / 3;
  const low = [];
  const high = [];
  for (let axis = 0; axis < 3; axis++) {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i++) values[i] = centers[i * 3 + axis];
    values.sort();
    low.push(values[Math.floor(count * 0.05)]);
    high.push(values[Math.min(count - 1, Math.floor(count * 0.95))]);
  }
  return { low, high };
}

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
  const assets = await Promise.all(objects.map(({ ply }) => loadAsset(app, `${folder}/${encodeURIComponent(ply)}`)));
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
    const tag = document.createElement('span');
    tag.textContent = label;
    box.append(tag);
    highlights.append(box);
    return {
      entity, box, bounds: robustBounds(assets[index]),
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
  function screenRect(item) {
    if (!item.bounds) return null;
    const { low, high } = item.bounds;
    const transform = item.entity.getWorldTransform();
    const eye = cameraEntity.getPosition();
    const forward = cameraEntity.forward;
    let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
    for (let i = 0; i < 8; i++) {
      local.set(i & 1 ? high[0] : low[0], i & 2 ? high[1] : low[1], i & 4 ? high[2] : low[2]);
      transform.transformPoint(local, corner);
      const depth = (corner.x - eye.x) * forward.x + (corner.y - eye.y) * forward.y + (corner.z - eye.z) * forward.z;
      if (depth <= camera.nearClip) return null;
      const screen = camera.worldToScreen(corner);
      left = Math.min(left, screen.x);
      right = Math.max(right, screen.x);
      top = Math.min(top, screen.y);
      bottom = Math.max(bottom, screen.y);
    }
    return { left, top, right, bottom };
  }

  function updateHighlights() {
    const width = highlights.clientWidth;
    const height = highlights.clientHeight;
    const aimed = held ? undefined : pickupTarget(items, cameraEntity, width, height);
    for (const item of items) {
      const rect = highlighting && screenRect(item);
      const visible = rect && rect.right > 0 && rect.bottom > 0 && rect.left < width && rect.top < height &&
        rect.right - rect.left < width * 1.5;
      item.box.hidden = !visible;
      if (!visible) continue;
      item.box.style.left = `${rect.left}px`;
      item.box.style.top = `${rect.top}px`;
      item.box.style.width = `${rect.right - rect.left}px`;
      item.box.style.height = `${rect.bottom - rect.top}px`;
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
    for (const item of items) item.box.remove();
    highlightButton.hidden = true;
    select.hidden = overlay.hidden = marker.hidden = help.hidden = true;
    onSelection(false);
  }, { once: true });
  return { grabInput, release };
}
