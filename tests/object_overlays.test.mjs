import assert from 'node:assert/strict';
import { test } from 'node:test';

import { objectBounds } from '../web/object-overlays.js';

test('objects in older manifests use bounds from the loaded splats', () => {
  const bounds = {
    getMin: () => ({ x: 1, y: 2, z: 3 }),
    getMax: () => ({ x: 4, y: 5, z: 6 })
  };
  assert.deepEqual(objectBounds({}, bounds), [[-4, -5, 3], [-1, -2, 6]]);
});
