const midpoint = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const span = (a, b, aspect) => Math.hypot((a.x - b.x) * aspect, a.y - b.y);

function visible(landmarks, indices, confidence = 0.55) {
  return indices.every((index) => {
    const point = landmarks?.[index];
    return point?.visibility >= confidence && point.x >= 0.02 && point.x <= 0.98 &&
      point.y >= 0.02 && point.y <= 0.98;
  });
}

function roll(a, b, aspect) {
  const slope = (b.y - a.y) * Math.sign(b.x - a.x);
  return Math.atan2(slope, aspect * Math.abs(b.x - a.x));
}

export function bodySample(landmarks, aspect) {
  if (!visible(landmarks, [23, 24])) return null;
  const hips = midpoint(landmarks[23], landmarks[24]);
  const feet = visible(landmarks, [27, 28]) ? midpoint(landmarks[27], landmarks[28]) : null;
  const shoulders = visible(landmarks, [11, 12]) ? midpoint(landmarks[11], landmarks[12]) : null;
  if (!shoulders) return { feet, torso: null, headTilt: null };
  const height = span(shoulders, hips, aspect);
  const shoulderWidth = span(landmarks[11], landmarks[12], aspect);
  const hipWidth = span(landmarks[23], landmarks[24], aspect);
  const torso = hips.y > shoulders.y + 0.05 && Math.min(shoulderWidth, hipWidth) >= 0.045 ? {
    ...midpoint(shoulders, hips),
    height,
    shoulderWidth,
    hipWidth,
  } : null;
  let headTilt = null;
  if (torso && visible(landmarks, [7, 8], 0.65) && span(landmarks[7], landmarks[8], aspect) >= shoulderWidth * 0.2) {
    const earRoll = roll(landmarks[7], landmarks[8], aspect);
    const shoulderRoll = roll(landmarks[11], landmarks[12], aspect);
    headTilt = (earRoll - shoulderRoll) * 180 / Math.PI;
  }
  return { feet, torso, headTilt };
}

export function upperBodyPosition(torso, reference, aspect, lastDepth) {
  if (!torso) return null;
  const ratios = [
    reference.height / torso.height,
    reference.shoulderWidth / torso.shoulderWidth,
    reference.hipWidth / torso.hipWidth,
  ];
  const nearest = Math.min(...ratios);
  const farthest = Math.max(...ratios);
  // Update depth only in the direction supported by all three measurements.
  // A turn can narrow the torso without changing the player's distance.
  const depth = farthest / nearest <= 1.13 ? Math.max(nearest, Math.min(farthest, lastDepth)) : lastDepth;
  return {
    x: 0.5 + 0.33 * aspect * ((torso.x - 0.5) * depth - (reference.x - 0.5)) / reference.height,
    y: 0.5 + 1.25 * (depth - 1),
    depth,
  };
}
