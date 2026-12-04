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
  // A transparent second render supplies the silhouettes to the CSS filter. It
  // uses the same splat assets and transforms, independent of object labels.
  attachGlow(viewer, folder, objects, items, signal).catch((error) => {
    if (!signal.aborted) console.error('Could not render interactive object glow:', error);
  });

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


async function attachGlow(viewer, folder, objects, items, signal) {
  const container = document.querySelector('#object-glow');
  const { createViewer } = await import('/splat-viewer/index.js');
  if (signal.aborted) return;
  const glow = await createViewer({
    container, contentUrl: `${folder}/${encodeURIComponent(objects[0].ply)}`,
    settings: `${folder}/../settings.json`,
    ui: false, noanim: true, nofx: true, renderer: 'webgl'
  });
  if (signal.aborted) { glow.destroy(); return; }
  const dispose = () => glow.destroy();
  signal.addEventListener('abort', dispose, { once: true });
  try {
    glow.state.inputEnabled = false;
    if (!glow.state.loaded) {
      await new Promise((resolve, reject) => {
        glow.events.once('loaded:changed', resolve);
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
      });
    }
    if (signal.aborted) return;
    const { app } = glow;
    const glowItems = [app.root.findByName('gsplat')];
    const assets = await Promise.all(objects.slice(1).map(({ ply }) => loadAsset(app, `${folder}/${encodeURIComponent(ply)}`)));
    if (signal.aborted) return;
    const Entity = app.root.constructor;
    for (const [index, asset] of assets.entries()) {
      const entity = new Entity(`glow-${index}`, app);
      entity.setLocalEulerAngles(0, 0, 180);
      entity.addComponent('gsplat', { asset, unified: true });
      app.root.addChild(entity);
      glowItems.push(entity);
    }
    // Give each object a distinct grayscale identity in this mask render. The
    // SVG filter extracts and outlines each identity independently.
    glowItems.forEach((entity, index) => {
      const gray = ((index + 1) / (objects.length + 1)).toFixed(8);
      entity.gsplat.setWorkBufferModifier({ glsl: `
        void modifySplatCenter(inout vec3 center) {}
        void modifySplatRotationScale(vec3 a, vec3 b, inout vec4 rotation, inout vec3 scale) {}
        void modifySplatColor(vec3 center, inout vec4 color) { color.rgb = vec3(${gray}); }
      ` });
    });
    configureGlowFilter(objects.length);
    const sourceCamera = viewer.app.root.findByName('camera');
    const camera = app.root.findByName('camera');
    // Viewer camera controllers run in update; copy the final pose immediately
    // before culling and sorting so that the mask tracks navigation and dragging.
    app.on('update', () => {
      camera.setPosition(sourceCamera.getPosition());
      camera.setRotation(sourceCamera.getRotation());
      camera.camera.fov = sourceCamera.camera.fov;
      camera.camera.horizontalFov = sourceCamera.camera.horizontalFov;
      camera.camera.nearClip = sourceCamera.camera.nearClip;
      camera.camera.farClip = sourceCamera.camera.farClip;
      camera.camera.clearColor.set(0, 0, 0, 0);
      glowItems.forEach((entity, index) => {
        const source = items[index].entity;
        if (!entity.getPosition().equals(source.getPosition())) entity.setPosition(source.getPosition());
        if (!entity.getRotation().equals(source.getRotation())) entity.setRotation(source.getRotation());
        if (!entity.getLocalScale().equals(source.getLocalScale())) entity.setLocalScale(source.getLocalScale());
      });
    });
    // Advance the mask immediately after the main viewer, rather than on a
    // separate animation-frame loop that can display the previous camera pose.
    cancelAnimationFrame(app.frameRequestId);
    app.frameRequestId = null;
    app.requestAnimationFrame = () => {};
    let mainWillRender = true;
    const beforeRender = () => { mainWillRender = viewer.app.autoRender || viewer.app.renderNextFrame; };
    const renderGlow = () => {
      if (!mainWillRender && !app.renderNextFrame) return;
      app.renderNextFrame = true;
      app.tick(performance.now());
    };
    viewer.app.on('framerender', beforeRender);
    viewer.app.on('frameend', renderGlow);
    signal.addEventListener('abort', () => {
      viewer.app.off('framerender', beforeRender);
      viewer.app.off('frameend', renderGlow);
    }, { once: true });
    app.renderNextFrame = true;
  } catch (error) {
    if (!signal.aborted) {
      signal.removeEventListener('abort', dispose);
      glow.destroy();
    }
    throw error;
  }
}


function configureGlowFilter(count) {
  const filter = document.querySelector('#interactive-object-glow');
  const ns = 'http://www.w3.org/2000/svg';
  filter.replaceChildren();
  function add(name, attrs, parent = filter) {
    const element = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  }
  // Extract the color value as alpha. Each band corresponds to one object;
  // multiplying by SourceAlpha keeps the transparent background transparent.
  add('feColorMatrix', { in: 'SourceGraphic', type: 'matrix', values: '0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  1 0 0 0 0', result: 'identity' });
  const edges = [];
  const step = 1 / (count + 1);
  const slope = 16 / step;
  for (let i = 0; i < count; i++) {
    const center = (i + 1) * step;
    let transfer = add('feComponentTransfer', { in: 'identity', result: `lower${i}` });
    add('feFuncA', { type: 'linear', slope, intercept: -slope * (center - step / 2) }, transfer);
    transfer = add('feComponentTransfer', { in: 'identity', result: `upper${i}` });
    add('feFuncA', { type: 'linear', slope: -slope, intercept: slope * (center + step / 2) }, transfer);
    add('feComposite', { in: `lower${i}`, in2: `upper${i}`, operator: 'in', result: `band${i}` });
    add('feComposite', { in: `band${i}`, in2: 'SourceAlpha', operator: 'in', result: `mask${i}` });
    add('feMorphology', { in: `mask${i}`, operator: 'dilate', radius: '1', result: `closed${i}` });
    add('feMorphology', { in: `closed${i}`, operator: 'erode', radius: '1', result: `filled${i}` });
    add('feGaussianBlur', { in: `filled${i}`, stdDeviation: '0.7', result: `soft${i}` });
    transfer = add('feComponentTransfer', { in: `soft${i}`, result: `silhouette${i}` });
    add('feFuncA', { type: 'linear', slope: '12', intercept: '-7' }, transfer);
    add('feMorphology', { in: `silhouette${i}`, operator: 'dilate', radius: '1', result: `expanded${i}` });
    add('feComposite', { in: `expanded${i}`, in2: `silhouette${i}`, operator: 'out', result: `edge${i}` });
    edges.push(`edge${i}`);
  }
  const merge = add('feMerge', { result: 'edges' });
  edges.forEach(edge => add('feMergeNode', { in: edge }, merge));
  add('feGaussianBlur', { in: 'edges', stdDeviation: '1', result: 'blur' });
  const halo = add('feMerge', { result: 'halo' });
  add('feMergeNode', { in: 'blur' }, halo);
  add('feMergeNode', { in: 'edges' }, halo);
  add('feFlood', { 'flood-color': 'white', 'flood-opacity': '0.9', result: 'white' });
  add('feComposite', { in: 'white', in2: 'halo', operator: 'in' });
}
