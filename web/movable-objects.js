import { moveMembers, readSupportGraph } from './support-review.mjs';

function loadAsset(app, url) {
  return new Promise((resolve, reject) => {
    app.assets.loadFromUrl(url, 'gsplat', (error, asset) => {
      if (error) reject(new Error(String(error)));
      else resolve(asset);
    });
  });
}

// Screen-vertical hand motion covers less ground than horizontal motion; scale it up for depth.
const HAND_DEPTH_GAIN = 2;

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
  const { objects, support_edges } = await response.json();
  const graph = readSupportGraph(support_edges, objects.map(({ id }) => id));
  const reviewPanel = document.querySelector('#support-review');
  const reviewLinks = document.querySelector('#support-review-links');
  const stage = overlay.parentElement ?? overlay;
  const handTarget = document.querySelector('#hand-target');
  const handLabel = handTarget?.querySelector('span');
  if (signal.aborted) return;
  const assets = await Promise.all(objects.map(({ ply }) => loadAsset(app, `${folder}/${encodeURIComponent(ply)}`)));
  if (signal.aborted || !assets.length) return;

  const Entity = app.root.constructor;
  const cameraEntity = app.root.findByName('camera');
  const camera = cameraEntity.camera;
  const items = objects.map(({ id, label, center }, index) => {
    const entity = new Entity(`object-${id}`, app);
    // The source PLYs share the room's coordinates. Match SuperSplat's import rotation.
    entity.setLocalEulerAngles(0, 0, 180);
    entity.addComponent('gsplat', { asset: assets[index], unified: true });
    app.root.addChild(entity);
    return { id, entity, center: [-center[0], -center[1], center[2]], label: `${label} ${id + 1}` };
  });
  const byId = new Map(items.map((item) => [item.id, item]));
  const leaveBehind = new Set();
  let reviewMarkers = [];
  let selected;
  let drag;
  let handDrag;
  let highlighted = null;
  select.replaceChildren(new Option('Explore room', ''), ...items.map(({ label }, index) => new Option(label, index)));
  select.hidden = false;
  app.renderNextFrame = true;

  function screenOf(item) {
    const point = item.entity.getPosition().clone();
    point.x += item.center[0];
    point.y += item.center[1];
    point.z += item.center[2];
    const screen = camera.worldToScreen(point);
    const visible = screen.z > 0 && screen.x >= 0 && screen.y >= 0 &&
      screen.x <= stage.clientWidth && screen.y <= stage.clientHeight;
    return { x: screen.x, y: screen.y, visible };
  }

  function placeMarker(item, element) {
    const { x, y, visible } = screenOf(item);
    element.hidden = !visible;
    element.style.left = `${x}px`;
    element.style.top = `${y}px`;
  }

  // Dots on every movable object while hand control is on, so users know what can be picked up.
  let dots = [];
  function placeDots() {
    for (const { item, element } of dots) placeMarker(item, element);
  }
  function showAll(on) {
    for (const { element } of dots) element.remove();
    dots = [];
    if (!on) return;
    for (const item of items) {
      const element = document.createElement('span');
      element.className = 'object-dot';
      element.setAttribute('aria-hidden', 'true');
      element.dataset.label = item.label;
      stage.append(element);
      dots.push({ item, element });
    }
    placeDots();
  }

  function updateMarker() {
    if (dots.length) placeDots();
    if (highlighted && handTarget) placeMarker(highlighted, handTarget);
    if (!selected) return;
    placeMarker(selected, marker);
    for (const { item, element } of reviewMarkers) placeMarker(item, element);
  }

  function clearReview() {
    reviewLinks.replaceChildren();
    for (const { element } of reviewMarkers) element.remove();
    reviewMarkers = [];
    reviewPanel.hidden = true;
  }

  function showReview() {
    clearReview();
    if (!selected) return;
    const { review } = moveMembers(graph, selected.id);
    reviewPanel.hidden = !review.length;
    for (const { child, parent, state } of review) {
      const item = byId.get(child);
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.addEventListener('change', () => {
        if (input.checked) leaveBehind.add(child);
        else leaveBehind.delete(child);
      });
      label.append(input, ` Leave ${item.label} (${state}, on ${byId.get(parent).label})`);
      reviewLinks.append(label);
      const element = document.createElement('span');
      element.className = 'support-review-marker';
      element.setAttribute('aria-hidden', 'true');
      overlay.append(element);
      reviewMarkers.push({ item, element });
    }
  }

  // Where a screen point meets the horizontal plane through the item's center.
  function planePoint(item, x, y) {
    const ray = camera.screenToWorld(x, y, 1);
    const origin = cameraEntity.getPosition();
    const dy = ray.y - origin.y;
    if (Math.abs(dy) < 0.001) return null;
    const distance = (item.center[1] - origin.y) / dy;
    if (distance <= 0 || distance > camera.farClip) return null;
    return [origin.x + (ray.x - origin.x) * distance, origin.z + (ray.z - origin.z) * distance];
  }

  function eventPoint(item, event) {
    const bounds = stage.getBoundingClientRect();
    return planePoint(item, event.clientX - bounds.left, event.clientY - bounds.top);
  }

  function beginDrag(item, point, without = leaveBehind) {
    const { members } = moveMembers(graph, item.id, without);
    const positions = Array.from(members, (id) => {
      const { entity } = byId.get(id);
      return { entity, position: entity.getPosition().clone() };
    });
    return { item, point, positions, members, displaced: false };
  }

  function moveDrag(active, point) {
    const dx = point[0] - active.point[0];
    const dz = point[1] - active.point[1];
    active.displaced = dx !== 0 || dz !== 0;
    for (const { entity, position: { x, y, z } } of active.positions) entity.setPosition(x + dx, y, z + dz);
    app.renderNextFrame = true;
    updateMarker();
  }

  function finishDrag(active) {
    if (!active.displaced) return;
    for (const [child, { parent }] of graph ?? []) {
      if (active.members.has(child) !== active.members.has(parent)) graph.delete(child);
    }
    leaveBehind.clear();
    showReview();
    updateMarker();
  }

  select.addEventListener('change', () => {
    selected = select.value === '' ? undefined : items[Number(select.value)];
    drag = undefined;
    overlay.hidden = help.hidden = !selected;
    mouseHelp.hidden = Boolean(selected);
    onSelection(Boolean(selected));
    leaveBehind.clear();
    showReview();
    updateMarker();
  }, { signal });
  select.addEventListener('keydown', (event) => event.stopPropagation(), { signal });

  overlay.addEventListener('pointerdown', (event) => {
    if (!selected || event.button !== 0 || drag) return;
    const point = eventPoint(selected, event);
    if (!point) return;
    drag = { ...beginDrag(selected, point), id: event.pointerId };
    overlay.setPointerCapture(drag.id);
  }, { signal });
  overlay.addEventListener('pointermove', (event) => {
    if (drag?.id !== event.pointerId) return;
    const point = eventPoint(drag.item, event);
    if (point) moveDrag(drag, point);
  }, { signal });
  overlay.addEventListener('lostpointercapture', (event) => {
    if (drag?.id !== event.pointerId) return;
    const active = drag;
    drag = undefined;
    finishDrag(active);
  }, { signal });
  app.on('frameend', updateMarker);
  function highlight(item) {
    if (item === highlighted) return;
    highlighted = item;
    if (!handTarget) return;
    handTarget.hidden = !item;
    handTarget.classList.toggle('held', Boolean(item && handDrag?.item === item));
    if (handLabel) handLabel.textContent = item ? item.label : '';
    if (item) placeMarker(item, handTarget);
  }

  // Hand control works in stage pixels, independent of the mouse selection.
  const hands = {
    nearest(x, y) {
      const radius = Math.max(80, 0.11 * Math.min(stage.clientWidth, stage.clientHeight));
      let best = null;
      let bestDistance = radius;
      for (const item of items) {
        const screen = screenOf(item);
        if (!screen.visible) continue;
        const distance = Math.hypot(screen.x - x, screen.y - y);
        if (distance < bestDistance) [best, bestDistance] = [item, distance];
      }
      return best;
    },
    highlight,
    showAll,
    grab(item, x, y) {
      if (drag || handDrag) return false;
      // Hand drags move in the camera's ground frame: left/right slides sideways, up/down pushes away or
      // pulls closer. Unlike the mouse's floor-plane projection, this never stalls when the hand rises above
      // the horizon.
      const flat = (v) => {
        const length = Math.hypot(v.x, v.z);
        return length > 1e-6 ? [v.x / length, v.z / length] : null;
      };
      const right = flat(cameraEntity.right);
      const forward = flat(cameraEntity.forward);
      if (!right || !forward) return false;
      const origin = cameraEntity.getPosition();
      const position = item.entity.getPosition();
      const range = Math.max(0.3, Math.hypot(position.x + item.center[0] - origin.x,
        position.y + item.center[1] - origin.y, position.z + item.center[2] - origin.z));
      const focal = stage.clientHeight / (2 * Math.tan((camera.fov * Math.PI) / 360));
      handDrag = { ...beginDrag(item, [0, 0], new Set()), start: [x, y], right, forward, scale: range / focal };
      highlighted = null;
      highlight(item);
      handTarget?.classList.add('held');
      return true;
    },
    dragTo(x, y) {
      if (!handDrag) return;
      const { start, right, forward, scale } = handDrag;
      const side = (x - start[0]) * scale;
      const depth = -(y - start[1]) * scale * HAND_DEPTH_GAIN;
      moveDrag(handDrag, [right[0] * side + forward[0] * depth, right[1] * side + forward[1] * depth]);
    },
    release() {
      if (!handDrag) return;
      const active = handDrag;
      handDrag = undefined;
      handTarget?.classList.remove('held');
      finishDrag(active);
    },
  };

  signal.addEventListener('abort', () => {
    hands.release();
    highlight(null);
    showAll(false);
    app.off('frameend', updateMarker);
    clearReview();
    select.hidden = overlay.hidden = marker.hidden = help.hidden = true;
    onSelection(false);
  }, { once: true });
  return hands;
}
