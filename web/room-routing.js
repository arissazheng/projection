export const appRoot = new URL('../', import.meta.url);
export const isStatic = document.querySelector('base[data-static]') !== null;
export const defaultMode = isStatic ? 'keyboard' : 'gestures';
export const isEmbedded = isStatic && new URL(location.href).searchParams.get('embed') === '1';

export function homeUrl() {
  const target = new URL(appRoot);
  if (isEmbedded) target.searchParams.set('embed', '1');
  return target;
}

export function routeKey(url) {
  return isStatic ? url.searchParams.get('room') : url.pathname.replace(/\/$/, '');
}

export function matchesRoute(room, route) {
  return isStatic ? room.id === route || room.aliases?.includes(route) : room.url === route;
}

export function routeMode(url) {
  const requested = url.searchParams.get('view');
  if (requested === 'gestures') return 'gestures';
  if (requested === 'keyboard' || requested === 'projector') return 'keyboard';
  return defaultMode;
}

export function roomUrl(room, mode, source = location.href) {
  const target = new URL(source);
  if (isStatic) target.searchParams.set('room', room.id);
  else target.pathname = room.url;
  if (mode === defaultMode) target.searchParams.delete('view');
  else target.searchParams.set('view', mode);
  return target;
}

export async function fetchScenes() {
  const response = await fetch(new URL(isStatic ? 'rooms.json' : 'api/scenes', appRoot), { cache: 'no-store' });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const scenes = await response.json();
  if (isStatic) {
    for (const scene of scenes) {
      for (const key of ['url', 'preview', 'capture']) {
        if (scene[key]) scene[key] = new URL(scene[key], appRoot).pathname;
      }
    }
  }
  return scenes;
}
