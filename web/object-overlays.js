const SVG = 'http://www.w3.org/2000/svg';

function polygon(className) {
  const shape = document.createElementNS(SVG, 'polygon');
  shape.setAttribute('class', className);
  return shape;
}

export function objectBounds({ box_min, box_max }, resourceBounds) {
  const isPoint = point => Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  let minimum = box_min;
  let maximum = box_max;
  if ((!isPoint(minimum) || !isPoint(maximum)) && resourceBounds) {
    const low = resourceBounds.getMin();
    const high = resourceBounds.getMax();
    minimum = [low.x, low.y, low.z];
    maximum = [high.x, high.y, high.z];
  }
  if (!isPoint(minimum) || !isPoint(maximum)) return null;
  // The viewer rotates the source coordinates by 180° about Z.
  return [[-maximum[0], -maximum[1], minimum[2]], [-minimum[0], -minimum[1], maximum[2]]];
}

function hull(points) {
  const sorted = [...points].sort(([ax, ay], [bx, by]) => ax - bx || ay - by);
  const edge = (items) => {
    const chain = [];
    for (const next of items) {
      while (chain.length > 1) {
        const [a, b] = chain.slice(-2);
        if ((b[0] - a[0]) * (next[1] - a[1]) - (b[1] - a[1]) * (next[0] - a[0]) > 0) break;
        chain.pop();
      }
      chain.push(next);
    }
    return chain.slice(0, -1);
  };
  return [...edge(sorted), ...edge(sorted.reverse())];
}

function edges([minimum, maximum]) {
  const points = [];
  for (const x of [minimum[0], maximum[0]]) {
    for (const y of [minimum[1], maximum[1]]) {
      for (const z of [minimum[2], maximum[2]]) points.push([x, y, z]);
    }
  }
  return points;
}

function footprint([minimum, maximum], factor) {
  const x = (minimum[0] + maximum[0]) / 2;
  const z = (minimum[2] + maximum[2]) / 2;
  const rx = (maximum[0] - minimum[0]) * factor;
  const rz = (maximum[2] - minimum[2]) * factor;
  return Array.from({ length: 12 }, (_, index) => {
    const angle = index * Math.PI / 6;
    return [x + Math.cos(angle) * rx, minimum[1], z + Math.sin(angle) * rz];
  });
}

export function attachOverlays(layer, cameraEntity, items) {
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('class', 'object-overlays');
  svg.setAttribute('aria-hidden', 'true');
  layer.prepend(svg);
  const outline = polygon('object-outline');
  const shadows = new Map();
  const point = cameraEntity.getPosition().clone();

  function place(shape, points, position) {
    const screen = [];
    for (const [x, y, z] of points) {
      point.set(x + position.x, y + position.y, z + position.z);
      const projected = cameraEntity.camera.worldToScreen(point);
      if (projected.z <= cameraEntity.camera.nearClip) {
        shape.removeAttribute('points');
        return;
      }
      screen.push([projected.x, projected.y]);
    }
    shape.setAttribute('points', hull(screen).map(pair => pair.join(',')).join(' '));
  }

  function update(active) {
    for (const item of items) {
      if (!item.bounds) continue;
      const { x, z } = item.entity.getPosition();
      const position = { x, y: item.restHeight, z };
      let rings = shadows.get(item);
      if (Math.hypot(x, z) < .01) {
        rings?.forEach(({ shape }) => shape.removeAttribute('points'));
        continue;
      }
      if (!rings) {
        rings = [.68, .56, .45].map(factor => {
          const shape = polygon('object-shadow');
          svg.prepend(shape);
          return { shape, points: footprint(item.bounds, factor) };
        });
        shadows.set(item, rings);
      }
      for (const { shape, points } of rings) place(shape, points, position);
    }
    if (active?.bounds) {
      svg.append(outline);
      place(outline, edges(active.bounds), active.entity.getPosition());
    } else {
      outline.remove();
    }
  }

  return { update, destroy: () => svg.remove() };
}
