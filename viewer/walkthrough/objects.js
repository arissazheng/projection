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
  const { objects } = await response.json();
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
    return { entity, center: [-center[0], -center[1], center[2]], label: `${label} ${id + 1}` };
  });
  let selected;
  let drag;
  select.replaceChildren(new Option('Explore room', ''), ...items.map(({ label }, index) => new Option(label, index)));
  select.hidden = false;
  app.renderNextFrame = true;

  function updateMarker() {
    if (!selected) return;
    const point = selected.entity.getPosition().clone();
    point.x += selected.center[0];
    point.y += selected.center[1];
    point.z += selected.center[2];
    const screen = camera.worldToScreen(point);
    marker.hidden = screen.z <= 0 || screen.x < 0 || screen.y < 0 ||
      screen.x > overlay.clientWidth || screen.y > overlay.clientHeight;
    marker.style.left = `${screen.x}px`;
    marker.style.top = `${screen.y}px`;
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
  signal.addEventListener('abort', () => {
    app.off('frameend', updateMarker);
    select.hidden = overlay.hidden = marker.hidden = help.hidden = true;
    onSelection(false);
  }, { once: true });
}
