import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cursorPoint, gestureInput, pinchRatio, poseOf } from '../research/legacy/pinch-controls.mjs';

// Synthetic MediaPipe hand: wrist low in the frame, fingers pointing up.
function hand({ index = false, middle = false, ring = false, pinky = false, pinch = false, at = [0, 0] } = {}) {
  const p = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.7, z: 0 }));
  const set = (i, x, y) => { p[i] = { x: x + at[0], y: y + at[1], z: 0 }; };
  set(0, 0.5, 0.8);
  set(9, 0.5, 0.62);
  const fingers = [[5, 6, 7, 8, 0.44, index], [9, 10, 11, 12, 0.5, middle], [13, 14, 15, 16, 0.56, ring], [17, 18, 19, 20, 0.61, pinky]];
  for (const [knuckle, joint, mid, tip, x, extended] of fingers) {
    if (knuckle !== 9) set(knuckle, x, 0.62);
    set(joint, x, 0.55);
    set(mid, x, extended ? 0.47 : 0.6);
    set(tip, x, extended ? 0.40 : 0.64);
  }
  set(1, 0.42, 0.75);
  set(2, 0.37, 0.7);
  set(3, 0.34, 0.66);
  if (pinch) set(4, p[8].x - at[0] + 0.01, p[8].y - at[1] + 0.02);
  else set(4, 0.3, 0.65);
  return p;
}

test('poses: open hand and index finger aim, two fingers walk, fist looks, pinch', () => {
  assert.equal(poseOf(hand({ index: true, middle: true, ring: true, pinky: true })), 'point');
  assert.equal(poseOf(hand()), 'look');
  assert.equal(poseOf(hand({ index: true })), 'point');
  assert.equal(poseOf(hand({ index: true, middle: true })), 'walk');
  assert.equal(poseOf(hand({ index: true, pinch: true })), 'pinch');
  assert.equal(poseOf(null), null);
});

test('pinch has hysteresis so a held object is not dropped by jitter', () => {
  const loose = hand({ index: true, pinch: true });
  loose[4] = { x: loose[8].x + 0.07, y: loose[8].y, z: 0 }; // ratio about 0.39
  const ratio = pinchRatio(loose);
  assert.ok(ratio > 0.32 && ratio < 0.5, `ratio ${ratio}`);
  assert.notEqual(poseOf(loose, false), 'pinch');
  assert.equal(poseOf(loose, true), 'pinch');
});

test('cursor is mirrored and reaches the edges', () => {
  assert.deepEqual(cursorPoint({ x: 0.5, y: 0.5 }, 1000, 500), { x: 500, y: 250 });
  assert.deepEqual(cursorPoint({ x: 0.9, y: 0.1 }, 1000, 500), { x: 0, y: 0 });
  assert.deepEqual(cursorPoint({ x: 0.1, y: 0.9 }, 1000, 500), { x: 1000, y: 500 });
});

function setup({ withObjects = true } = {}) {
  const calls = [];
  const mug = { label: 'mug 9' };
  const objects = {
    nearest: (x, y) => (Math.abs(x - 560) < 80 && Math.abs(y - 0) < 400 ? mug : null),
    highlight: (item) => calls.push(['highlight', item?.label ?? null]),
    grab: (item, x, y) => { calls.push(['grab', item.label]); return true; },
    dragTo: (x, y) => calls.push(['drag', Math.round(x), Math.round(y)]),
    release: () => calls.push(['release']),
  };
  const cursor = { hidden: true, style: {}, classList: { toggle() {}, remove() {} } };
  const stage = { clientWidth: 1000, clientHeight: 500 };
  const viewer = { setMoveInput: (...args) => calls.push(['walk', ...args]) };
  const camera = { get: () => ({ angles: [0, 0] }), set: () => {} };
  const statuses = [];
  const samples = [];
  const hands = { objects: () => (withObjects ? objects : null), cursor, stage };
  const input = gestureInput(viewer, camera, (s) => statuses.push(s), hands, (s) => samples.push(s));
  return { input, calls, cursor, statuses, samples };
}

test('point shows the cursor, pinch grabs, drag, open to drop', () => {
  const { input, calls, cursor, statuses, samples } = setup();
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true }));
  assert.equal(cursor.hidden, false);
  assert.ok(calls.some(([k, v]) => k === 'highlight' && v === 'mug 9'));
  assert.match(statuses.at(-1), /Pointing at mug 9/);
  assert.ok(!calls.some(([k]) => k === 'walk'), 'pointing must not walk');

  for (let i = 0; i < 2; i++) input.sample(hand({ index: true, pinch: true }));
  assert.ok(calls.some(([k]) => k === 'grab'));
  for (let i = 0; i < 4; i++) input.sample(hand({ index: true, pinch: true, at: [-0.05 * i, 0] }));
  assert.ok(calls.filter(([k]) => k === 'drag').length >= 4);
  assert.match(statuses.at(-1), /Holding mug 9/);

  input.sample(hand({ index: true }));
  input.sample(hand({ index: true }));
  assert.ok(!calls.some(([k]) => k === 'release'), 'one or two open frames must not drop');
  input.sample(hand({ index: true }));
  assert.ok(calls.some(([k]) => k === 'release'));
  assert.match(statuses.at(-1), /Set down mug 9/);
  assert.ok(samples.some((s) => s.action === 'grab') && samples.some((s) => s.action === 'release'));
  assert.ok(samples.some((s) => Array.isArray(s.landmarks) && s.landmarks.length === 21));
});

test('losing the hand while holding sets the object down', () => {
  const { input, calls } = setup();
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true }));
  for (let i = 0; i < 2; i++) input.sample(hand({ index: true, pinch: true }));
  input.clear();
  assert.deepEqual(calls.at(-2) ?? calls.at(-1), ['release']);
});

test('two fingers walk forward and stop when the pose changes', () => {
  const calls = [];
  const viewer = { setMoveInput: (...args) => calls.push(args) };
  const camera = { get: () => ({ angles: [0, 0] }), set: () => {} };
  const input = gestureInput(viewer, camera, () => {});
  for (let i = 0; i < 5; i++) input.sample(hand({ index: true, middle: true }));
  assert.deepEqual(calls.at(-1), [0, 0.24]);
  input.sample(hand({ index: true }));
  assert.deepEqual(calls.at(-1), [0, 0]);
});

test('pointing shows the cursor even in a room without movable objects', () => {
  const { input, calls, cursor, statuses } = setup({ withObjects: false });
  for (let i = 0; i < 2; i++) input.sample(hand({ index: true }));
  assert.equal(cursor.hidden, false);
  assert.match(statuses.at(-1), /No movable objects in this room/);
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true, pinch: true }));
  assert.ok(!calls.some(([k]) => k === 'grab'));
});

test('pinching on empty space does not grab', () => {
  const { input, calls, statuses } = setup();
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true, at: [0.3, 0] }));
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true, pinch: true, at: [0.3, 0] }));
  assert.ok(!calls.some(([k]) => k === 'grab'));
  assert.match(statuses.at(-1), /Nothing to pick up/);
});

test('curling into a pinch keeps the object that was pointed at', () => {
  const { input, calls } = setup();
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true }));
  assert.ok(calls.some(([k, v]) => k === 'highlight' && v === 'mug 9'));
  // The index finger bends on the way to the thumb: no pose for two frames, and the tip drifts off the object.
  const bending = (at) => {
    const p = hand({ at });
    p[8] = { x: p[8].x, y: 0.54 + at[1], z: 0 }; // index half bent: neither pointing nor a fist
    return p;
  };
  input.sample(bending([0.15, 0.1]));
  input.sample(bending([0.2, 0.1]));
  for (let i = 0; i < 2; i++) input.sample(hand({ index: true, pinch: true, at: [0.2, 0.1] }));
  assert.ok(calls.some(([k, v]) => k === 'grab' && v === 'mug 9'));
});

test('a pinch that starts off target is retried while it is held', () => {
  const { input, calls } = setup();
  for (let i = 0; i < 3; i++) input.sample(hand({ index: true, pinch: true, at: [0.3, 0] }));
  assert.ok(!calls.some(([k]) => k === 'grab'));
  for (let i = 0; i < 4; i++) input.sample(hand({ index: true, pinch: true }));
  assert.ok(calls.some(([k]) => k === 'grab'));
});

test('closing a pinch does not drag the cursor down with the bending fingertip', () => {
  const { input, cursor } = setup();
  for (let i = 0; i < 6; i++) input.sample(hand({ index: true }));
  const before = { x: cursor.style.left, y: cursor.style.top };
  // Same hand position, but the index tip has curled down onto the thumb.
  const pinch = hand({ index: true, pinch: true });
  pinch[8] = { x: pinch[8].x, y: pinch[8].y + 0.12, z: 0 };
  pinch[4] = { x: pinch[8].x + 0.01, y: pinch[8].y + 0.01, z: 0 };
  for (let i = 0; i < 6; i++) input.sample(pinch);
  const dy = Math.abs(parseFloat(cursor.style.top) - parseFloat(before.y));
  assert.ok(dy < 5, `cursor moved ${dy}px`);
});
