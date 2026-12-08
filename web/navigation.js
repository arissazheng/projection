export function cameraControls() {
  // The pinned SuperSplat viewer exposes camera angles through its debug panel.
  // Keep the two functions and close the panel before the next render.
  const toggle = () => window.dispatchEvent(new KeyboardEvent('keydown', {
    code: 'KeyD', key: 'D', metaKey: true, shiftKey: true, cancelable: true,
  }));
  const alreadyOpen = Boolean(window.getCameraState);
  if (!alreadyOpen) toggle();
  const { getCameraState: get, setCameraState: set } = window;
  if (!alreadyOpen && get) toggle();
  if (!get || !set) throw new Error('Camera controls could not connect to the viewer.');
  return { get, set };
}

const DIRECTIONS = {
  w: 'forward',
  s: 'back',
  a: 'left',
  d: 'right',
};

export function bindNavigation(viewer, surface, signal, resetView) {
  const keys = new Map();
  const pointers = new Set();
  let gestureForward = 0;

  // The pinned viewer otherwise starts point navigation on double-click.
  viewer.events.off('navigateTo');

  function updateMovement() {
    const directions = new Set(keys.values());
    const x = Number(directions.has('right')) - Number(directions.has('left'));
    const z = Number(directions.has('forward')) - Number(directions.has('back'));
    const scale = Math.hypot(x, z) || 1;
    viewer.setMoveInput(x / scale, keys.size || pointers.size ? z / scale : gestureForward);
  }

  function clear() {
    keys.clear();
    pointers.clear();
    gestureForward = 0;
    updateMovement();
  }

  document.addEventListener('keydown', (event) => {
    // SuperSplat's window shortcuts can exit Walk or capture the pointer.
    event.stopPropagation();
    if (event.metaKey || event.ctrlKey || event.altKey) {
      if (keys.size) clear();
      return;
    }
    if (event.target.closest?.('dialog, input, textarea, [contenteditable]')) return;
    const key = event.key.toLowerCase();
    if (key === 'r') {
      event.preventDefault();
      if (!event.repeat) resetView();
      return;
    }
    if (!viewer.state.inputEnabled || event.target.closest?.('select')) return;
    if (!Object.hasOwn(DIRECTIONS, key)) return;
    event.preventDefault();
    const code = event.code || key;
    if (event.repeat && !keys.has(code)) return;
    keys.set(code, DIRECTIONS[key]);
    updateMovement();
  }, { signal });

  document.addEventListener('keyup', (event) => {
    if (keys.delete(event.code || event.key.toLowerCase())) updateMovement();
  }, { signal });
  document.addEventListener('focusin', (event) => {
    if (keys.size && event.target.closest('input, select, textarea, [contenteditable]')) clear();
  }, { signal });
  window.addEventListener('blur', clear, { signal });
  document.addEventListener('visibilitychange', clear, { signal });

  surface.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || !viewer.state.inputEnabled) {
      event.stopPropagation();
      return;
    }
    pointers.add(event.pointerId);
    if (gestureForward) updateMovement();
  }, { capture: true, signal });

  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    window.addEventListener(type, (event) => {
      if (pointers.delete(event.pointerId) && gestureForward) updateMovement();
    }, { capture: true, signal });
  }

  surface.addEventListener('wheel', (event) => {
    event.stopPropagation();
  }, { capture: true, signal });

  return {
    clear,
    get manualInput() { return keys.size > 0 || pointers.size > 0; },
    setGestureForward(value) {
      if (gestureForward === value) return;
      gestureForward = value;
      updateMovement();
    },
  };
}
