export function floorMapping(corners) {
  // Map the unit square (rear-left, rear-right, wall-right, wall-left) into the
  // image, then invert it so sideways and forward stay separate under perspective.
  const [a, b, c, d] = corners;
  const turns = corners.map((p, index) => {
    const q = corners[(index + 1) % 4];
    const r = corners[(index + 2) % 4];
    const first = Math.hypot(q.x - p.x, q.y - p.y);
    const second = Math.hypot(r.x - q.x, r.y - q.y);
    if (Math.min(first, second) < 0.025) return 0;
    return ((q.x - p.x) * (r.y - q.y) - (q.y - p.y) * (r.x - q.x)) / (first * second);
  });
  if (!turns.every((turn) => turn > 0.15) && !turns.every((turn) => turn < -0.15)) return null;

  const dx1 = b.x - c.x;
  const dx2 = d.x - c.x;
  const dy1 = b.y - c.y;
  const dy2 = d.y - c.y;
  const dx3 = a.x - b.x + c.x - d.x;
  const dy3 = a.y - b.y + c.y - d.y;
  const det = dx1 * dy2 - dx2 * dy1;
  const g = (dx3 * dy2 - dx2 * dy3) / det;
  const h = (dx1 * dy3 - dx3 * dy1) / det;
  if ([1 + g, 1 + h, 1 + g + h].some((scale) => scale < 0.15 || scale > 6)) return null;

  const xx = b.x - a.x + g * b.x;
  const xy = d.x - a.x + h * d.x;
  const yx = b.y - a.y + g * b.y;
  const yy = d.y - a.y + h * d.y;

  return {
    horizontalSign: Math.sign((b.x - a.x) + (c.x - d.x)),
    toFloor({ x, y }) {
      const m00 = xx - g * x;
      const m01 = xy - h * x;
      const m10 = yx - g * y;
      const m11 = yy - h * y;
      const determinant = m00 * m11 - m01 * m10;
      if (Math.abs(determinant) < 1e-7) return null;
      return {
        x: ((x - a.x) * m11 - (y - a.y) * m01) / determinant,
        y: (m00 * (y - a.y) - m10 * (x - a.x)) / determinant,
      };
    },
  };
}
