import assert from 'node:assert/strict';
import { test } from 'node:test';
import { attachObjects } from '../research/legacy/support-editor.mjs';
import { readSupportGraph } from '../research/legacy/support-review.mjs';

const edges = [
  { child: 1, parent: 0, state: 'contact' },
  { child: 2, parent: 0, state: 'unassessed' }, // Deliberately wrong: the neighbor is on the table.
  { child: 3, parent: 2, state: 'contact' },
];

test('invalid support graphs fail closed', () => {
  assert.equal(readSupportGraph(undefined, [0, 1]), null);
  assert.equal(readSupportGraph([...edges, { child: 0, parent: 3, state: 'contact' }], [0, 1, 2, 3]), null);
  assert.equal(readSupportGraph(edges, [0, 1]), null);
  assert.equal(readSupportGraph([{ ...edges[0], state: 'gap' }], [0, 1]), null);
});

class Element extends EventTarget {
  children = [];
  style = {};
  clientWidth = 100;
  clientHeight = 100;
  append(...children) { for (const child of children) if (typeof child !== 'string') child.parent = this; this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  remove() { this.parent.children = this.parent.children.filter((child) => child !== this); }
  setAttribute() {}
  setPointerCapture() {}
  getBoundingClientRect() { return { left: 0, top: 0 }; }
  emit(type, fields) { this.dispatchEvent(Object.assign(new Event(type), fields)); }
}

class Entity {
  constructor() { this.setPosition(0, 0, 0); }
  setPosition(x, y, z) { this.position = { x, y, z, clone() { return { ...this }; } }; }
  getPosition() { return this.position; }
  addComponent() {}
  setLocalEulerAngles() {}
}

for (const [name, support_edges, choice, expected] of [
  ['no graph', undefined, [], [4, 0, 0, 0]],
  ['unanswered', edges, [], [4, 4, 4, 4]],
  ['keep after changing choice', edges, [true, false], [4, 4, 4, 4]],
  ['reject neighbor and its subtree', edges, [true], [4, 4, 0, 0]],
]) {
  test(`editor drag: ${name}`, async (context) => {
    const selectors = ['object-select', 'object-drag', 'object-marker', 'object-help', 'mouse-help', 'support-review', 'support-review-links'];
    const dom = Object.fromEntries(selectors.map((id) => [`#${id}`, new Element()]));
    const objects = ['tray', 'cup', 'neighbor', 'lid'].map((label, id) => ({ id, label, center: [0, 0, 0], ply: `${id}.ply` }));
    context.mock.method(globalThis, 'fetch', async () => ({ ok: true, json: async () => ({ objects, support_edges }) }));
    globalThis.document = { querySelector: (id) => dom[id], createElement: () => new Element() };
    globalThis.Option = Element;
    context.after(() => { delete globalThis.document; delete globalThis.Option; });
    const root = new Entity();
    const entities = [];
    root.addChild = (entity) => entities.push(entity);
    root.findByName = () => ({ getPosition: () => ({ x: 0, y: 1, z: 0 }), camera: {
      farClip: 100, screenToWorld: (x, y) => ({ x, y: 0, z: y }), worldToScreen: ({ x, z }) => ({ x, y: z, z: 1 }),
    } });
    const app = { root, assets: { loadFromUrl: (url, kind, cb) => cb(null, url) }, on() {}, off() {} };
    const controller = new AbortController();
    await attachObjects({ app }, '/test', controller.signal, () => {});
    const select = dom['#object-select'];
    const overlay = dom['#object-drag'];
    const review = dom['#support-review'];
    select.value = '0';
    select.emit('change');
    assert.equal(review.hidden, !support_edges);
    assert.equal(overlay.children.length, support_edges ? 1 : 0);
    for (const checked of choice) {
      const checkbox = dom['#support-review-links'].children[0].children[0];
      checkbox.checked = checked;
      checkbox.emit('change');
    }
    const draw = (to) => {
      overlay.emit('pointerdown', { pointerId: 1, button: 0, clientX: 0, clientY: 0 });
      overlay.emit('pointermove', { pointerId: 1, clientX: to, clientY: 0 });
      overlay.emit('lostpointercapture', { pointerId: 1 });
    };
    draw(4);
    assert.deepEqual(entities.map(({ position }) => position.x), expected);
    if (name.startsWith('reject')) {
      assert.equal(review.hidden, true);
      draw(4);
      assert.deepEqual(entities.map(({ position }) => position.x), [8, 8, 0, 0]);
    }
    controller.abort();
    assert.equal(review.hidden, true);
    assert.equal(overlay.children.length, 0);
  });
}
