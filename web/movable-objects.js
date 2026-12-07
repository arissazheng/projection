import { moveMembers, readSupportGraph } from './support-review.mjs';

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
  select.replaceChildren(new Option('Explore room', ''), ...items.map(({ label }, index) => new Option(label, index)));
  select.hidden = false;
  app.renderNextFrame = true;

  function placeMarker(item, element) {
    const point = item.entity.getPosition().clone();
    point.x += item.center[0];
    point.y += item.center[1];
    point.z += item.center[2];
    const screen = camera.worldToScreen(point);
    element.hidden = screen.z <= 0 || screen.x < 0 || screen.y < 0 ||
      screen.x > overlay.clientWidth || screen.y > overlay.clientHeight;
    element.style.left = `${screen.x}px`;
    element.style.top = `${screen.y}px`;
  }

  function updateMarker() {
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
    const point = planePoint(event);
    if (!point) return;
    const { members } = moveMembers(graph, selected.id, leaveBehind);
    const positions = Array.from(members, (id) => {
      const { entity } = byId.get(id);
      return { entity, position: entity.getPosition().clone() };
    });
    drag = { id: event.pointerId, point, positions, members, displaced: false };
    overlay.setPointerCapture(drag.id);
  }, { signal });
  overlay.addEventListener('pointermove', (event) => {
    if (drag?.id !== event.pointerId) return;
    const point = planePoint(event);
    if (!point) return;
    const dx = point[0] - drag.point[0];
    const dz = point[1] - drag.point[1];
    drag.displaced = dx !== 0 || dz !== 0;
    for (const { entity, position: { x, y, z } } of drag.positions) entity.setPosition(x + dx, y, z + dz);
    app.renderNextFrame = true;
    updateMarker();
  }, { signal });
  overlay.addEventListener('lostpointercapture', (event) => {
    if (drag?.id !== event.pointerId) return;
    const { displaced, members } = drag;
    drag = undefined;
    if (!displaced) return;
    for (const [child, { parent }] of graph ?? []) {
      if (members.has(child) !== members.has(parent)) graph.delete(child);
    }
    leaveBehind.clear();
    showReview();
    updateMarker();
  }, { signal });
  app.on('frameend', updateMarker);
  signal.addEventListener('abort', () => {
    app.off('frameend', updateMarker);
    clearReview();
    select.hidden = overlay.hidden = marker.hidden = help.hidden = true;
    onSelection(false);
  }, { once: true });
}
