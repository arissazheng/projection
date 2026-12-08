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
  const picker = document.querySelector('#object-picker');
  const select = document.querySelector('#object-select');
  const overlay = document.querySelector('#object-drag');
  const marker = document.querySelector('#object-marker');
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
  const items = objects.map(({ id, center }, index) => {
    const entity = new Entity(`object-${id}`, app);
    // The source PLYs share the room's coordinates. Match SuperSplat's import rotation.
    entity.setLocalEulerAngles(0, 0, 180);
    entity.addComponent('gsplat', { asset: assets[index], unified: true });
    app.root.addChild(entity);
    const label = labels[index];
    const number = (ordinals.get(label) ?? 0) + 1;
    ordinals.set(label, number);
    const name = counts.get(label) > 1 ? `${label} ${number}` : label;
    return { entity, center: [-center[0], -center[1], center[2]], label: name };
  });
  let selected;
  let drag;
  let held;
  select.replaceChildren(new Option('Choose an object', ''), ...items.map(({ label }, index) => new Option(label, index)));
  picker.hidden = false;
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

  function grabInput(pose, hand, { relative = false } = {}) {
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

  function updateSelection() {
    selected = select.value === '' ? undefined : items[Number(select.value)];
    if (drag && overlay.hasPointerCapture(drag.id)) overlay.releasePointerCapture(drag.id);
    drag = undefined;
    overlay.hidden = !selected;
    onSelection(Boolean(selected));
    updateMarker();
  }

  select.addEventListener('change', updateSelection, { signal });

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
  signal.addEventListener('abort', () => {
    release();
    app.off('frameend', updateMarker);
    picker.hidden = overlay.hidden = marker.hidden = true;
  }, { once: true });
  return {
    grabInput,
    release,
    endSelection() {
      select.value = '';
      updateSelection();
    },
  };
}
