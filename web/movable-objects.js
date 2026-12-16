import { attachOverlays, objectBounds } from './object-overlays.js';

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

export async function attachObjects(viewer, url, signal, onSelection) {
  const { app } = viewer;
  const layer = document.querySelector('#object-dots');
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
  const counts = new Map();
  const labels = objects.map(({ label }) => label.charAt(0).toUpperCase() + label.slice(1));
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  const ordinals = new Map();
  const items = objects.map((object, index) => {
    const { id, center } = object;
    const entity = new Entity(`object-${id}`, app);
    // The source PLYs share the room's coordinates. Match SuperSplat's import rotation.
    entity.setLocalEulerAngles(0, 0, 180);
    const asset = assets[index];
    entity.addComponent('gsplat', { asset, unified: true });
    app.root.addChild(entity);
    const label = labels[index];
    const number = (ordinals.get(label) ?? 0) + 1;
    ordinals.set(label, number);
    const name = counts.get(label) > 1 ? `${label} ${number}` : label;
    return { entity, center: [-center[0], -center[1], center[2]], label: name,
      bounds: objectBounds(object, asset.resource.aabb), restHeight: entity.getPosition().y };
  });
  const overlays = attachOverlays(layer, cameraEntity, items);
  let drag;
  let held;
  let highlighted;

  // A dot on every movable object tells people what can be moved. With a mouse, drag a dot to slide
  // its object along the floor; with gestures, the dots mark what a fist can pick up.
  const dots = items.map((item) => {
    const dot = document.createElement('button');
    dot.type = 'button';
    dot.className = 'object-dot';
    dot.dataset.label = item.label;
    dot.setAttribute('aria-label', `Move ${item.label}`);
    layer.append(dot);
    item.dot = dot;
    return dot;
  });
  layer.hidden = false;
  app.renderNextFrame = true;

  function placeDots() {
    const { clientWidth: width, clientHeight: height } = layer;
    for (const item of items) {
      const screen = camera.worldToScreen(worldCenter(item));
      item.dot.hidden = screen.z <= 0 || screen.x < 0 || screen.y < 0 || screen.x > width || screen.y > height;
      item.dot.style.left = `${screen.x}px`;
      item.dot.style.top = `${screen.y}px`;
    }
    overlays.update(drag?.item ?? held?.item ?? highlighted);
  }

  function setHeld(next) {
    held?.item.dot.classList.remove('active');
    held = next;
    held?.item.dot.classList.add('active');
  }

  function release() {
    if (!held) return;
    held.item.entity.setPosition(held.original);
    setHeld(undefined);
    app.renderNextFrame = true;
  }

  function grabInput(pose, hand, { relative = false } = {}) {
    if (pose === 'look' && held) {
      const position = held.item.entity.getPosition();
      held.item.entity.setPosition(position.x, held.original.y, position.z);
      setHeld(undefined);
      app.renderNextFrame = true;
      return 'Object placed';
    }
    if (!held && pose !== 'grab') return;

    const { clientWidth: width, clientHeight: height } = app.graphicsDevice.canvas;
    if (!width || !height) return 'Center a nearby object';
    if (!held) {
      const target = pickupTarget(items, cameraEntity, width, height);
      if (!target) return 'Center a nearby object';
      setHeld({ item: target, original: target.entity.getPosition().clone() });
      if (relative) {
        const center = worldCenter(target);
        const screen = camera.worldToScreen(center);
        held.anchor = {
          hand,
          screenX: screen.x / width,
          screenY: screen.y / height,
          depth: center.distance(cameraEntity.getPosition()),
        };
        return `Holding ${target.label} · Open palm to place`;
      }
    }

    const anchor = held.anchor;
    const limit = (value) => Math.max(0.05, Math.min(0.95, value));
    const x = anchor ? limit(anchor.screenX + 2 * (hand.x - anchor.hand.x)) : 0.2 + 0.6 * hand.x;
    const y = anchor ? limit(anchor.screenY + 2 * (hand.y - anchor.hand.y)) : 0.25 + 0.55 * hand.y;
    const point = camera.screenToWorld(width * x, height * y, anchor?.depth ?? HOLD_DISTANCE);
    const { item } = held;
    item.entity.setPosition(point.x - item.center[0], point.y - item.center[1], point.z - item.center[2]);
    app.renderNextFrame = true;
    return `Holding ${held.item.label} · Open palm to place`;
  }

  function planePoint(event, item) {
    const bounds = layer.getBoundingClientRect();
    const ray = camera.screenToWorld(event.clientX - bounds.left, event.clientY - bounds.top, 1);
    const origin = cameraEntity.getPosition();
    const dy = ray.y - origin.y;
    if (Math.abs(dy) < 0.001) return null;
    const distance = (worldCenter(item).y - origin.y) / dy;
    if (distance <= 0 || distance > camera.farClip) return null;
    return [origin.x + (ray.x - origin.x) * distance, origin.z + (ray.z - origin.z) * distance];
  }

  function endDrag() {
    if (!drag) return;
    drag.item.dot.classList.remove('active');
    drag = undefined;
    onSelection(false);
    placeDots();
  }

  items.forEach((item) => {
    const { dot } = item;
    for (const event of ['pointerenter', 'focus']) {
      dot.addEventListener(event, () => {
        highlighted = item;
        placeDots();
      }, { signal });
    }
    for (const event of ['pointerleave', 'blur']) {
      dot.addEventListener(event, () => {
        if (highlighted === item) highlighted = undefined;
        placeDots();
      }, { signal });
    }
    dot.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || drag || held) return;
      const point = planePoint(event, item);
      if (!point) return;
      event.preventDefault();
      event.stopPropagation();
      drag = { id: event.pointerId, item, point, position: item.entity.getPosition().clone() };
      dot.setPointerCapture(event.pointerId);
      dot.classList.add('active');
      onSelection(true);
    }, { signal });
    dot.addEventListener('pointermove', (event) => {
      if (drag?.id !== event.pointerId) return;
      const point = planePoint(event, item);
      if (!point) return;
      const { x, y, z } = drag.position;
      item.entity.setPosition(x + point[0] - drag.point[0], y, z + point[1] - drag.point[1]);
      app.renderNextFrame = true;
      placeDots();
    }, { signal });
    dot.addEventListener('lostpointercapture', endDrag, { signal });
  });

  app.on('frameend', placeDots);
  signal.addEventListener('abort', () => {
    release();
    endDrag();
    app.off('frameend', placeDots);
    overlays.destroy();
    for (const dot of dots) dot.remove();
    layer.hidden = true;
  }, { once: true });
  return {
    grabInput,
    release,
  };
}
