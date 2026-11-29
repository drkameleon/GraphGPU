// @vitest-environment happy-dom
// ============================================================
// graphGPU - Public API tests (no GPU needed)
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GraphGPU } from '../src/index';

let frames = new Map<number, FrameRequestCallback>();
let nextFrameId = 1;

function flushFrames(count: number): void {
    for (let i = 0; i < count && frames.size > 0; i++) {
        const pending = [...frames.values()];
        frames = new Map();
        for (const cb of pending) cb(0);
    }
}

let canvas: HTMLCanvasElement;
let g: GraphGPU;

beforeEach(() => {
    frames = new Map();
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
        const id = nextFrameId++;
        frames.set(id, cb);
        return id;
    });
    vi.stubGlobal('cancelAnimationFrame', (id: number) => { frames.delete(id); });

    canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    g = new GraphGPU({ canvas });
    for (let i = 0; i < 20; i++) g.put('n', { name: `n${i}` });
    for (let i = 1; i < 20; i++) g.link(i - 1, 'e', i);
});

afterEach(() => {
    canvas.remove();
    vi.unstubAllGlobals();
});

describe('GraphGPU: layout lifecycle', () => {
    it('replaces the running layout instead of stacking loops', () => {
        g.startLayout({ minVelocity: 0 });
        g.startLayout({ minVelocity: 0 });
        g.startLayout({ minVelocity: 0 });
        flushFrames(3);
        expect(frames.size).toBe(1);
    });

    it('stops the layout', () => {
        g.startLayout({ minVelocity: 0 });
        flushFrames(2);
        g.stopLayout();
        expect(frames.size).toBe(0);
    });

    it('keeps animated mode when restarting the layout', () => {
        g.setAnimated(true);
        g.startLayout({ maxIterations: 3 });
        flushFrames(20);
        // Animated layouts never auto-stop
        expect(frames.size).toBe(1);
        g.stopLayout();
        expect(frames.size).toBe(0);
    });

    it('uses the layout options given at construction', () => {
        const c = document.createElement('canvas');
        const h = new GraphGPU({ canvas: c, layout: { type: 'force', centralGravity: 0, gravitationalConstant: 0 } });
        h.put('n', { name: 'lonely' });
        const x = h.positions[0], y = h.positions[1];
        h.startLayout();
        flushFrames(3);
        // No repulsion, no gravity, no edges: nothing moves
        expect([h.positions[0], h.positions[1]]).toEqual([x, y]);

        // ...unless overridden per call
        h.startLayout({ centralGravity: 0.05 });
        flushFrames(3);
        expect([h.positions[0], h.positions[1]]).not.toEqual([x, y]);
        h.destroy();
    });

    it('runs the layout in a worker with useWorker', () => {
        const workers: { url: string; type?: string; listeners: Record<string, (e: unknown) => void> }[] = [];
        vi.stubGlobal('Worker', class {
            listeners: Record<string, (e: unknown) => void> = {};
            constructor(url: URL | string, opts?: WorkerOptions) {
                workers.push({ url: String(url), type: opts?.type, listeners: this.listeners });
            }
            postMessage() {}
            addEventListener(type: string, cb: (e: unknown) => void) { this.listeners[type] = cb; }
            terminate() {}
        });

        const before = g.positions.slice(0, 40);
        g.startLayout({ useWorker: true });
        expect(workers).toHaveLength(1);
        expect(workers[0].url).toMatch(/\/ForceWorker\.(js|ts)/);
        expect(workers[0].type).toBe('module');
        // Nothing runs on the main thread meanwhile
        flushFrames(3);
        expect(g.positions.subarray(0, 40)).toEqual(before);

        // Script failed to load: tried once more, the fallback way...
        workers[0].listeners.error(new Event('error'));
        expect(workers).toHaveLength(2);
        expect(workers[1].url).toMatch(/^blob:/);
        flushFrames(3);
        expect(g.positions.subarray(0, 40)).toEqual(before);

        // ...then carry on, on the main thread
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        workers[1].listeners.error(new Event('error'));
        warn.mockRestore();
        flushFrames(3);
        expect(g.positions.subarray(0, 40)).not.toEqual(before);
        g.stopLayout();
    });

    it("runs big graphs in a worker by default ('auto')", () => {
        const spawned: string[] = [];
        vi.stubGlobal('Worker', class {
            constructor(url: URL | string) { spawned.push(String(url)); }
            postMessage() {}
            addEventListener() {}
            terminate() {}
        });

        // 20 nodes: main thread
        g.startLayout();
        expect(spawned).toHaveLength(0);
        g.stopLayout();

        const c = document.createElement('canvas');
        const big = new GraphGPU({ canvas: c });
        big.putMany('n', Array.from({ length: 2000 }, () => ({})));
        big.startLayout();
        expect(spawned).toHaveLength(1);
        big.stopLayout();

        // Explicitly off: main thread, whatever the size
        big.startLayout({ useWorker: false });
        expect(spawned).toHaveLength(1);
        big.destroy();
    });

    it('stabilizes without animation frames', async () => {
        const log: string[] = [];
        g.on('layout:start', () => log.push('start'));
        g.on('layout:stop', () => log.push('stop'));
        const before = Array.from(g.positions.subarray(0, 40));
        const ticks = await g.stabilize({ iterations: 12, minVelocity: 0 });
        expect(ticks).toBe(12);
        expect(Array.from(g.positions.subarray(0, 40))).not.toEqual(before);
        expect(log).toEqual(['start', 'stop']);
        expect(frames.size).toBe(0);
    });

    it('stabilize() replaces a running layout, and stopLayout() cancels it', async () => {
        g.startLayout({ minVelocity: 0 });
        const done = g.stabilize({ minVelocity: 0, frameBudget: 0, iterations: 100000 });
        // The rAF loop is gone
        flushFrames(1);
        expect(frames.size).toBe(0);
        await new Promise((r) => setTimeout(r, 0));
        g.stopLayout();
        expect(await done).toBeLessThan(100000);
    });

    it('stabilize() keeps animated mode', async () => {
        g.setAnimated(true);
        await g.stabilize({ iterations: 3 });
        flushFrames(1);
        expect(frames.size).toBe(1);
        g.stopLayout();
    });

    it('keeps nodes from overlapping at their drawn size', () => {
        const radius = () => (g as unknown as { layout: { config: { radiusScale: number } } }).layout.config.radiusScale;
        g.startLayout();
        expect(radius()).toBeCloseTo(0.06);   // node size 6 → 6 × 0.01
        g.setNodeSize(10);
        expect(radius()).toBeCloseTo(0.1);
        g.stopLayout();
        g.startLayout();
        expect(radius()).toBeCloseTo(0.1);
        g.stopLayout();

        // An explicit radiusScale wins
        const h = new GraphGPU({ canvas: document.createElement('canvas'), layout: { radiusScale: 0.5 } });
        h.put('n', {});
        h.startLayout();
        h.setNodeSize(20);
        expect((h as unknown as { layout: { config: { radiusScale: number } } }).layout.config.radiusScale).toBe(0.5);
        h.destroy();
    });

    it('moves nodes while running', () => {
        const before = g.positions.slice(0, 40);
        g.startLayout();
        flushFrames(3);
        expect(Array.from(g.positions.subarray(0, 40))).not.toEqual(Array.from(before));
        g.stopLayout();
    });
});

describe('GraphGPU: selection', () => {
    /** Per node: 1 if drawn selected (the renderer's NODE_SELECTED flag) */
    const selectionData = () => Array.from(
        (g as unknown as { renderer: { nodeFlags: Uint32Array } }).renderer.nodeFlags, (f) => f & 1);

    it('selects nodes from code, replacing the selection', () => {
        const log: string[] = [];
        g.on('node:select', (e) => log.push(`+${(e.target as { id: number }).id}`));
        g.on('node:deselect', (e) => log.push(`-${(e.target as { id: number }).id}`));
        g.selectNodes([1, 2]);
        g.selectNodes(3);
        expect(log).toEqual(['+1', '+2', '-1', '-2', '+3']);
        expect(g.getSelectedNodes()).toEqual([3]);
        expect(selectionData()[3]).toBe(1);
        expect(selectionData()[1]).toBe(0);
    });

    it('adds to the selection with additive', () => {
        g.selectNodes(1);
        g.selectNodes([2, 1], true);
        expect(g.getSelectedNodes().sort()).toEqual([1, 2]);
    });

    it('ignores ids that aren\'t in the graph', () => {
        g.selectNodes([1, 999, -1]);
        g.selectEdges([0, 999]);
        expect(g.getSelectedEdges()).toEqual([0]);
        g.selectNodes([1, 999], true);
        expect(g.getSelectedNodes()).toEqual([1]);
    });

    it('selects edges, replacing selected nodes too', () => {
        g.selectNodes(1);
        g.selectEdges([0, 1]);
        expect(g.getSelectedNodes()).toEqual([]);
        expect(g.getSelectedEdges()).toEqual([0, 1]);
        g.selectNodes(4);
        expect(g.getSelectedEdges()).toEqual([]);
    });

    it('deselects some or everything', () => {
        g.selectNodes([1, 2, 3]);
        g.selectEdges([0, 1], true);
        g.deselect([2], [1]);
        expect(g.getSelectedNodes()).toEqual([1, 3]);
        expect(g.getSelectedEdges()).toEqual([0]);
        g.clearSelection();
        expect(g.getSelectedNodes()).toEqual([]);
        expect(g.getSelectedEdges()).toEqual([]);
        expect(Array.from(selectionData()).every((v) => v === 0)).toBe(true);
    });

    it('doesn\'t leave a removed node selected for the next one in its slot', () => {
        g.selectNodes(5);
        const deselected = vi.fn();
        g.on('node:deselect', deselected);
        g.unput(5);
        expect(deselected).toHaveBeenCalledTimes(1);
        expect(g.getSelectedNodes()).toEqual([]);
        expect(selectionData()[5]).toBe(0);

        // The slot gets reused: the new node isn't selected
        const id = g.put('n', { name: 'new' });
        expect(g.getGraph().nodeSlot(id)).toBe(5);
        expect(g.getSelectedNodes()).toEqual([]);
    });

    it('forgets nodes and edges removed through getGraph()', () => {
        g.selectNodes([5, 6]);
        g.selectEdges([10], true);
        const deselected = vi.fn();
        g.on('node:deselect', deselected);
        g.getGraph().removeNode(5);
        g.getGraph().removeEdge(10);
        expect(deselected).toHaveBeenCalledTimes(1);
        expect(g.getSelectedNodes()).toEqual([6]);
        expect(g.getSelectedEdges()).toEqual([]);
        expect(selectionData()[5]).toBe(0);

        expect(g.getGraph().nodeSlot(g.put('n', { name: 'new' }))).toBe(5);
        expect(g.getSelectedNodes()).toEqual([6]);
        g.getGraph().clear();
        expect(g.getSelectedNodes()).toEqual([]);
    });

    it('drops the selection on clear()', () => {
        g.selectNodes([1, 2]);
        g.clear();
        expect(g.getSelectedNodes()).toEqual([]);
        expect(Array.from(selectionData()).every((v) => v === 0)).toBe(true);
    });
});

describe('GraphGPU: fitView', () => {
    it('centers on a lone node instead of jumping to the origin', () => {
        g.clear();
        g.put('n', { name: 'a' }, { x: 0.5, y: -0.3 });
        g.fitView();
        const view = g.getView();
        expect(view.x).toBeCloseTo(0.5);
        expect(view.y).toBeCloseTo(-0.3);
    });

    it('keeps whole nodes in view, not just their centers', () => {
        g.clear();
        g.put('n', { name: 'a' }, { x: -1, y: 0, size: 20 });
        g.put('n', { name: 'b' }, { x: 1, y: 0, size: 20 });
        g.fitView(0);
        const camera = (g as unknown as { camera: { worldToScreen(x: number, y: number): [number, number] } }).camera;
        const r = 20 * 6 * 0.01;
        const [left] = camera.worldToScreen(-1 - r, 0);
        const [right] = camera.worldToScreen(1 + r, 0);
        expect(left).toBeGreaterThanOrEqual(-1e-6);
        expect(right).toBeLessThanOrEqual(canvas.width + 1e-6);
        // Tall enough to be height-bound: the node tops touch the edges
        const [, top] = camera.worldToScreen(0, r);
        const [, bottom] = camera.worldToScreen(0, -r);
        expect(top).toBeCloseTo(0, 3);
        expect(bottom).toBeCloseTo(canvas.height, 3);
    });
});

describe('GraphGPU: focusing', () => {
    function place() {
        g.clear();
        const a = g.put('n', { name: 'a' }, { x: -0.8, y: 0.2 });
        const b = g.put('n', { name: 'b' }, { x: -0.4, y: 0.2 });
        g.put('n', { name: 'far' }, { x: 5, y: 5 });
        return [a, b];
    }

    it('fits just the given nodes', () => {
        const [a, b] = place();
        g.fitView(0.1, [a, b]);
        const all = g.getView();
        expect(all.x).toBeCloseTo(-0.6);
        expect(all.y).toBeCloseTo(0.2);

        g.selectNodes([a, b]);
        g.resetView();
        g.fitView(0.1, g.getSelectedNodes());
        expect(g.getView()).toEqual(all);
    });

    it('skips removed nodes and ignores an empty list', () => {
        const [a] = place();
        g.setView(1, 1, 2);
        g.fitView(0.1, []);
        g.fitView(0.1, [999]);
        expect(g.getView()).toMatchObject({ x: 1, y: 1, zoom: 2 });
        g.fitView(0.1, [a, 999]);
        expect(g.getView().x).toBeCloseTo(-0.8);
    });

    it('centers on a node, optionally zooming', () => {
        const [a, b] = place();
        g.setView(0, 0, 1.5);
        g.focusNode(a);
        expect(g.getView().x).toBeCloseTo(-0.8);
        expect(g.getView().zoom).toBe(1.5);
        expect(g.getView().y).toBeCloseTo(0.2);
        g.focusNode(b, 4);
        expect(g.getView().x).toBeCloseTo(-0.4);
        expect(g.getView().zoom).toBe(4);
        g.focusNode(999);
        expect(g.getView().x).toBeCloseTo(-0.4);
    });
});

describe('GraphGPU: palette', () => {
    it('keeps explicit node colors when switching palettes', () => {
        const red = g.put('custom', 'Red', {}, { color: '#ff0000' });
        g.setPalette('vibrant');
        expect(Array.from(g.colors.subarray(red * 4, red * 4 + 3))).toEqual([1, 0, 0]);
    });
});

describe('GraphGPU: layout events', () => {
    function record() {
        const log: string[] = [];
        const ticks: { iteration: number; energy?: number }[] = [];
        g.on('layout:start', () => log.push('start'));
        g.on<{ iteration: number; energy?: number }>('layout:tick', (e) => { log.push('tick'); ticks.push(e.target); });
        g.on('layout:stop', () => log.push('stop'));
        return { log, ticks };
    }

    it('emits start, ticks and stop', () => {
        const { log, ticks } = record();
        // No frame budget: always 3 ticks a frame, however slow the machine
        g.startLayout({ minVelocity: 0, frameBudget: Infinity });
        flushFrames(3);
        g.stopLayout();
        expect(log).toEqual(['start', 'tick', 'tick', 'tick', 'stop']);
        expect(ticks.map(t => t.iteration)).toEqual([3, 6, 9]);
        expect(ticks.every(t => typeof t.energy === 'number')).toBe(true);
    });

    it('emits stop when the layout settles by itself', () => {
        const { log } = record();
        g.startLayout({ maxIterations: 6, minVelocity: 0 });
        flushFrames(10);
        expect(log.at(-1)).toBe('stop');
        expect(log.filter(e => e === 'stop')).toHaveLength(1);
    });

    it('emits start for animated mode, and stop + start when restarted', () => {
        const { log } = record();
        g.setAnimated(true);
        expect(log).toEqual(['start']);
        g.startLayout();
        expect(log).toEqual(['start', 'stop', 'start']);
        g.stopLayout();
    });
});

describe('GraphGPU: static layouts', () => {
    it('applies a layout and stops the running one', () => {
        g.startLayout({ minVelocity: 0 });
        g.applyLayout('grid', { spacing: 0.5 });
        expect(frames.size).toBe(0);
        // 20 nodes: 5 columns
        expect(g.positions[0]).toBeCloseTo(-1);
        expect(g.positions[2]).toBeCloseTo(-0.5);
        g.applyLayout('circular');
        const r = Math.hypot(g.positions[0], g.positions[1]);
        expect(Math.hypot(g.positions[2], g.positions[3])).toBeCloseTo(r);
    });

    it('spaces nodes by their size by default, so they never overlap', () => {
        g.setNodeSize(8); // world diameter: 6 × 8 × 0.01 × 2 = 0.96
        g.applyLayout('grid');
        expect(Math.abs(g.positions[2] - g.positions[0])).toBeCloseTo(0.96 * 1.5);
    });
});

describe('GraphGPU: linking', () => {
    it('rejects a batch with a missing endpoint as a whole', () => {
        const before = g.edgeCount;
        expect(() => g.link([0, 1, 2], 'e', [3, 99])).toThrow(RangeError);
        expect(g.edgeCount).toBe(before);
    });
});

describe('GraphGPU: properties', () => {
    it('gives every edge of a link() batch its own properties', () => {
        const [e1, e2] = g.link(0, 'knows', [1, 2], { since: 2020 });
        g.getGraph().getEdge(e1)!.properties.since = 2024;
        expect(g.getGraph().getEdge(e2)!.properties.since).toBe(2020);
    });
});

describe('GraphGPU: stale ids', () => {
    it('never hands out the id of a removed node again', () => {
        g.unput(5);
        const id = g.put('n', { name: 'new' });
        expect(g.getGraph().nodeSlot(id)).toBe(5); // same slot...
        expect(id).not.toBe(5);                    // ...new id
        expect(g.what(5)).toBeNull();
        expect(g.what(id)!.properties.name).toBe('new');
        expect(g.what(id)!.id).toBe(id);
    });

    it('ignores stale ids instead of acting on whatever reused the slot', () => {
        g.unput(5);
        const id = g.put('n', { name: 'new' });
        g.unput(5);
        expect(g.what(id)).not.toBeNull();
        expect(g.related(5)).toEqual([]);
        expect(g.edges(5)).toEqual([]);
        g.selectNodes([5]);
        expect(g.getSelectedNodes()).toEqual([]);
        expect(() => g.link(5, 'e', 0)).toThrow(RangeError);
    });

    it('does the same for edges', () => {
        g.unlink(3);
        const [e] = g.link(0, 'e', 7);
        expect(g.getGraph().edgeSlot(e)).toBe(3);
        expect(e).not.toBe(3);
        g.unlink(3);
        expect(g.edgeCount).toBe(19);
        g.selectEdges([e]);
        expect(g.getSelectedEdges()).toEqual([e]);
    });

    it('reports current ids in views and events', () => {
        g.unput(5);
        const id = g.put('n', { name: 'new' });
        const [e] = g.link(id, 'e', 0);
        const edge = g.edges(id)[0];
        expect(edge.id).toBe(e);
        expect(edge.source).toBe(id);
        expect(g.related(0).map(n => n.id)).toContain(id);

        const selected = vi.fn();
        g.on('node:select', selected);
        g.selectNodes(id);
        expect(selected.mock.calls[0][0].target.id).toBe(id);
        expect(g.getSelectedNodes()).toEqual([id]);
    });

    it('retires every id on clear()', () => {
        g.clear();
        const id = g.put('n', { name: 'new' });
        expect(id).not.toBe(0);
        expect(g.what(0)).toBeNull();
    });
});

describe('GraphGPU: external keys', () => {
    it('looks nodes and edges up by key wherever ids are accepted', () => {
        const a = g.put('Person', { name: 'Alice' }, { key: 'n:42' });
        const b = g.put('Person', 'Bob', {}, { key: 'n:77' });
        const [e] = g.link('n:42', 'KNOWS', 'n:77', { since: 2020 }, { key: 'r:9' });

        expect(g.what('n:42')!.id).toBe(a);
        expect(g.what('n:42')!.key).toBe('n:42');
        expect(g.edge('r:9')!.id).toBe(e);
        expect(g.edge('r:9')!.source).toBe(a);
        expect(g.edge(e)!.key).toBe('r:9');
        expect(g.related('n:77').map(n => n.id)).toEqual([a]);
        expect(g.edges('n:42').map(x => x.key)).toEqual(['r:9']);

        g.selectNodes(['n:42', 'n:77']);
        expect(g.getSelectedNodes().sort()).toEqual([a, b].sort());

        g.unlink('r:9');
        expect(g.edge('r:9')).toBeNull();
        g.unput('n:42');
        expect(g.what('n:42')).toBeNull();
        expect(g.what(a)).toBeNull();
    });

    it('frees a key with its node, so it can be used again', () => {
        g.put('n', {}, { key: 'k' });
        g.unput('k');
        const id = g.put('n', { name: 'again' }, { key: 'k' });
        expect(g.what('k')!.id).toBe(id);
        g.clear();
        expect(g.what('k')).toBeNull();
        g.put('n', {}, { key: 'k' });
    });

    it('rejects duplicate keys and keyed batches', () => {
        g.put('n', {}, { key: 'k' });
        const before = g.nodeCount;
        expect(() => g.put('n', {}, { key: 'k' })).toThrow(RangeError);
        expect(g.nodeCount).toBe(before);
        expect(() => g.link(0, 'e', [1, 2], {}, { key: 'r' })).toThrow(RangeError);
        g.link(0, 'e', 1, {}, { key: 'r' });
        expect(() => g.link(0, 'e', 2, {}, { key: 'r' })).toThrow(RangeError);
        expect(() => g.link('missing', 'e', 0)).toThrow(RangeError);
    });

    it('reports keys in events', () => {
        g.put('n', {}, { key: 'k' });
        const selected = vi.fn();
        g.on('node:select', selected);
        g.selectNodes('k');
        expect(selected.mock.calls[0][0].target.key).toBe('k');
    });
});

describe('GraphGPU: updates', () => {
    const color = (id: number) => [...g.colors.subarray(id * 4, id * 4 + 3)];

    it('merges or replaces node properties', () => {
        g.update(1, { properties: { role: 'x' } });
        expect(g.what(1)!.properties).toEqual({ name: 'n1', role: 'x' });
        g.update(1, { properties: { role: 'y' }, replaceProperties: true });
        expect(g.what(1)!.properties).toEqual({ role: 'y' });
    });

    it('recolors on a tag change, unless the color was set explicitly', () => {
        const before = color(1);
        g.update(1, { tag: 'other' });
        expect(g.what(1)!.tag).toBe('other');
        expect(color(1)).not.toEqual(before);
        expect(color(1)).toEqual(color(g.put('other')));

        g.update(2, { color: '#ff0000' });
        expect(color(2)).toEqual([1, 0, 0]);
        g.update(2, { tag: 'other' });
        expect(color(2)).toEqual([1, 0, 0]);
        g.update(2, { color: null });
        expect(color(2)).toEqual(color(1));
    });

    it('moves and resizes nodes', () => {
        g.update(3, { x: 5 });
        expect(g.what(3)!.x).toBe(5);
        g.update(3, { y: -2, size: 9 });
        expect(g.what(3)).toMatchObject({ x: 5, y: -2, size: 9 });
    });

    it('updates edges', () => {
        const graph = g.getGraph();
        expect(g.updateEdge(0, { tag: 'rel', weight: 3, properties: { since: 1 } })).toBe(true);
        expect(g.edge(0)).toMatchObject({ tag: 'rel', weight: 3, properties: { since: 1 } });
        const tagged = [...graph.edgeColors.subarray(0, 3)];
        g.updateEdge(0, { color: '#00ff00' });
        expect([...graph.edgeColors.subarray(0, 3)]).toEqual([0, 1, 0]);
        g.setPalette('vibrant'); // explicit colors survive palette switches
        expect([...graph.edgeColors.subarray(0, 3)]).toEqual([0, 1, 0]);
        g.updateEdge(0, { color: null });
        expect([...graph.edgeColors.subarray(0, 3)]).not.toEqual([0, 1, 0]);
        expect(tagged).toHaveLength(3);
    });

    it('returns false for missing nodes and edges', () => {
        g.unput(4);
        expect(g.update(4, { size: 1 })).toBe(false);
        expect(g.update('nope', { size: 1 })).toBe(false);
        expect(g.updateEdge(999, { weight: 1 })).toBe(false);
    });

    it('upserts by key', () => {
        const before = g.nodeCount;
        const a = g.upsert('n:1', 'Person', { name: 'Alice' });
        expect(g.nodeCount).toBe(before + 1);
        const b = g.upsert('n:1', 'Person', { age: 30 }, { size: 20 });
        expect(b).toBe(a);
        expect(g.nodeCount).toBe(before + 1);
        expect(g.what('n:1')).toMatchObject({ size: 20, properties: { name: 'Alice', age: 30 } });
    });
});

describe('GraphGPU: pins', () => {
    const pos = (id: number) => [g.positions[id * 2], g.positions[id * 2 + 1]];

    it('keeps pins made before any layout, and across restarts', () => {
        g.pinNode(3);
        const before = pos(3);
        g.stepLayout(20);
        expect(pos(3)).toEqual(before);
        g.startLayout();
        g.stopLayout();
        g.stepLayout(20);
        expect(pos(3)).toEqual(before);
        expect(g.isPinned(3)).toBe(true);
        expect(g.getPinnedNodes()).toEqual([3]);

        g.unpinNode(3);
        expect(g.isPinned(3)).toBe(false);
        g.stepLayout(20);
        expect(pos(3)).not.toEqual(before);
    });

    it("doesn't pin whatever reuses a removed node's slot", () => {
        g.pinNode(3);
        g.unput(3);
        expect(g.getPinnedNodes()).toEqual([]);
        const id = g.put('n', { name: 'new' });
        expect(g.isPinned(id)).toBe(false);
        g.link(id, 'e', 4);
        const before = pos(id % 2 ** 26);
        g.stepLayout(20);
        expect(pos(id % 2 ** 26)).not.toEqual(before);
    });

    it('forgets pins on clear()', () => {
        g.pinNode(1);
        g.clear();
        expect(g.getPinnedNodes()).toEqual([]);
    });

    it("isn't undone by dragging in animated mode", () => {
        g.pinNode(2);
        g.setAnimated(true);
        const controls = (g as unknown as { dragPins: { pin(n: number): void; unpin(n: number): void } }).dragPins;
        controls.pin(2);
        controls.unpin(2); // letting go of the dragged node
        expect(g.isPinned(2)).toBe(true);
        const before = pos(2);
        g.stepLayout(20);
        expect(pos(2)).toEqual(before);
        g.setAnimated(false);
    });
});

describe('GraphGPU: placing new nodes', () => {
    const at = (id: number): [number, number] => {
        const n = g.what(id)!;
        return [n.x, n.y];
    };
    const dist = (a: [number, number], b: [number, number]) => Math.hypot(a[0] - b[0], a[1] - b[1]);

    /** Lay the graph out (spreads it well beyond [-1, 1]), then stop */
    function laidOut(): void {
        g.stepLayout(1);
        for (let i = 0; i < 20; i++) g.update(i, { x: i * 10, y: -i * 10 });
    }

    it('leaves the first load alone (nothing has a place yet)', () => {
        const fresh = new GraphGPU({ canvas: document.createElement('canvas') });
        const a = fresh.put('n', {});
        const b = fresh.put('n', {});
        const pa = [fresh.what(a)!.x, fresh.what(a)!.y];
        const pb = [fresh.what(b)!.x, fresh.what(b)!.y];
        fresh.link(a, 'e', b);
        expect([fresh.what(a)!.x, fresh.what(a)!.y]).toEqual(pa);
        expect([fresh.what(b)!.x, fresh.what(b)!.y]).toEqual(pb);
        fresh.destroy();
    });

    it('puts a node linked after a layout next to its neighbor', () => {
        laidOut();
        const anchor = 15;
        const n = g.put('n', {});
        g.link(anchor, 'e', n);
        expect(dist(at(n), at(anchor))).toBeLessThanOrEqual(0.2);
        expect(dist(at(n), at(anchor))).toBeGreaterThanOrEqual(0.1);
        // Either direction
        const m = g.put('n', {});
        g.link(m, 'e', anchor);
        expect(dist(at(m), at(anchor))).toBeLessThanOrEqual(0.2);
    });

    it('puts a node with several neighbors between them', () => {
        laidOut();
        const n = g.put('n', {});
        g.link(n, 'e', [4, 6]);
        // Midpoint of (40, -40) and (60, -60), plus the small ring
        expect(dist(at(n), [50, -50])).toBeLessThanOrEqual(0.2);
    });

    it('chains: a node linked to a just placed node goes next to it', () => {
        laidOut();
        const a = g.put('n', {});
        const b = g.put('n', {});
        g.link(a, 'e', b); // both fresh: nothing to go by yet
        g.link(10, 'e', a);
        expect(dist(at(a), [100, -100])).toBeLessThanOrEqual(0.2);
        g.link(b, 'e', a);
        // b moves next to a (the edge b-a was already there, this one places it)
        expect(dist(at(b), at(a))).toBeLessThanOrEqual(0.2);
    });

    it('never moves nodes that have a place', () => {
        laidOut();
        const placed = at(3);
        const n = g.put('n', {});
        g.link(3, 'e', n);
        expect(at(3)).toEqual(placed);
        // Explicit coordinates are kept
        const fixed = g.put('n', {}, { x: 500, y: 500 });
        g.link(fixed, 'e', 7);
        expect(at(fixed)).toEqual([500, 500]);
    });

    it('leaves a fresh node alone once something else moved it', () => {
        laidOut();
        const n = g.put('n', {});
        g.update(n, { x: 300, y: 300 });
        g.link(n, 'e', 2);
        expect(at(n)).toEqual([300, 300]);
    });

    it('places next to `near` right away', () => {
        laidOut();
        const n = g.put('n', {}, { near: 12 });
        expect(dist(at(n), [120, -120])).toBeLessThanOrEqual(0.2);
        // ...and the first link refines it, between both
        g.link(n, 'e', 14);
        expect(dist(at(n), [130, -130])).toBeLessThanOrEqual(0.2);
        // Also before any layout, and through upsert()
        const fresh = new GraphGPU({ canvas: document.createElement('canvas') });
        const a = fresh.put('n', {}, { x: 9, y: 9 });
        const b = fresh.upsert('k', 'n', {}, { near: a });
        expect(Math.hypot(fresh.what(b)!.x - 9, fresh.what(b)!.y - 9)).toBeLessThanOrEqual(0.2);
        fresh.destroy();
    });

    it('spreads the neighbors of one node around it, the same way every run', () => {
        laidOut();
        const ids = Array.from({ length: 12 }, () => g.put('n', {}));
        for (const id of ids) g.link(0, 'e', id);
        const spots = ids.map(at);
        const angles = new Set(spots.map(([x, y]) => Math.round(Math.atan2(y, x) * 4)));
        expect(angles.size).toBeGreaterThan(6);

        // Same graph, same moves: same spots
        const h = new GraphGPU({ canvas: document.createElement('canvas') });
        for (let i = 0; i < 20; i++) h.put('n', { name: `n${i}` });
        h.stepLayout(1);
        for (let i = 0; i < 20; i++) h.update(i, { x: i * 10, y: -i * 10 });
        const again = Array.from({ length: 12 }, () => h.put('n', {}));
        for (const id of again) h.link(0, 'e', id);
        expect(again.map((id) => [h.what(id)!.x, h.what(id)!.y])).toEqual(spots);
        h.destroy();
    });

    it('starts over after clear()', () => {
        laidOut();
        g.clear();
        const a = g.put('n', {}, { x: 50, y: 50 });
        const b = g.put('n', {});
        const pb = at(b);
        g.link(a, 'e', b);
        expect(at(b)).toEqual(pb);
    });
});

describe('GraphGPU: structured layouts', () => {
    it('applies tree, radial, hierarchical and concentric layouts, roots by key too', () => {
        const c = document.createElement('canvas');
        const h = new GraphGPU({ canvas: c });
        const root = h.put('n', {}, { key: 'root' });
        const kids = [h.put('n', {}), h.put('n', {}), h.put('n', {})];
        h.link(root, 'e', kids);
        const y = (id: number) => h.what(id)!.y;
        const x = (id: number) => h.what(id)!.x;

        h.applyLayout('tree', { roots: ['root'] });
        expect(kids.every((k) => y(k) < y(root))).toBe(true);
        h.applyLayout('tree', { roots: [kids[0]], direction: 'LR' });
        expect(x(kids[0])).toBeLessThan(x(root));

        h.applyLayout('radial', { roots: [root] });
        expect([x(root), y(root)]).toEqual([0, 0]);

        h.applyLayout('hierarchical', { direction: 'BT' });
        expect(kids.every((k) => y(k) > y(root))).toBe(true);

        h.applyLayout('concentric', { value: (n) => (n.key === 'root' ? 0 : 1) });
        expect(Math.hypot(x(root), y(root))).toBeGreaterThan(0);
        h.destroy();
    });

    it('runs one as the configured layout type', () => {
        const c = document.createElement('canvas');
        const h = new GraphGPU({ canvas: c, layout: { type: 'hierarchical' } });
        const a = h.put('n', {});
        const b = h.put('n', {});
        h.link(a, 'e', b);
        (h as unknown as { runAutoLayout(): void; autoLayoutPending: boolean }).autoLayoutPending = true;
        (h as unknown as { runAutoLayout(): void }).runAutoLayout();
        expect(h.what(a)!.y).toBeGreaterThan(h.what(b)!.y);
        expect(h.what(a)!.x).toBeCloseTo(h.what(b)!.x);
        h.destroy();
    });
});

describe('GraphGPU: layout transitions', () => {
    let clock = 0;
    beforeEach(() => {
        clock = 0;
        vi.spyOn(performance, 'now').mockImplementation(() => clock);
    });
    afterEach(() => { vi.restoreAllMocks(); });

    const at = (id: number) => [g.what(id)!.x, g.what(id)!.y];

    it('moves nodes smoothly to the new layout', async () => {
        const before = [0, 1, 2].map(at);
        const done = g.applyLayout('grid', { animate: 1000 });
        // Still where they were
        expect([0, 1, 2].map(at)).toEqual(before);

        clock = 500;
        flushFrames(1);
        const half = [0, 1, 2].map(at);

        clock = 1000;
        flushFrames(1);
        let resolved = false;
        await done.then(() => { resolved = true; });
        expect(resolved).toBe(true);
        expect(frames.size).toBe(0);
        const end = [0, 1, 2].map(at);

        // Halfway (eased: exactly the midpoint at t = 0.5)
        for (let k = 0; k < 3; k++) {
            expect(half[k][0]).toBeCloseTo((before[k][0] + end[k][0]) / 2, 5);
            expect(half[k][1]).toBeCloseTo((before[k][1] + end[k][1]) / 2, 5);
        }
        // ...and the end is the plain layout
        g.applyLayout('grid');
        expect([0, 1, 2].map(at)).toEqual(end);
    });

    it('is cut short by another layout, which starts from where nodes are', async () => {
        const done = g.applyLayout('circular', { animate: true });
        clock = 100;
        flushFrames(1);
        const mid = at(5);
        g.startLayout();
        await done;
        expect(at(5)).toEqual(mid);
        g.stopLayout();
        flushFrames(1);
        expect(at(5)).toEqual(mid);
    });

    it('lets go of nodes moved meanwhile, and of removed ones', async () => {
        const done = g.applyLayout('grid', { animate: 1000 });
        clock = 200;
        flushFrames(1);
        g.update(3, { x: 50, y: 50 }); // dragged, say
        g.unput(4);
        clock = 1000;
        flushFrames(1);
        await done;
        expect(at(3)).toEqual([50, 50]);
    });

    it('resolves right away without animate', async () => {
        await g.applyLayout('tree');
        expect(frames.size).toBe(0);
    });
});

describe('GraphGPU: screen positions', () => {
    it('converts between CSS pixels and world coordinates', () => {
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: 150, bottom: 75, width: 150, height: 75, x: 0, y: 0, toJSON: () => ({}),
        } as DOMRect);
        // happy-dom canvases are 300×150: 2 canvas px per CSS px
        const center = g.worldToScreen(0, 0);
        expect(center[0]).toBeCloseTo(75);
        expect(center[1]).toBeCloseTo(37.5);
        const [wx, wy] = g.screenToWorld(10, 20);
        const back = g.worldToScreen(wx, wy);
        expect(back[0]).toBeCloseTo(10);
        expect(back[1]).toBeCloseTo(20);
    });

    it("gives a node's screen position, null for unknown nodes", () => {
        const id = g.put('n', { name: 'here' }, { x: 0.5, y: -0.25 });
        expect(g.getNodeScreenPosition(id)).toEqual(g.worldToScreen(0.5, -0.25));
        g.unput(id);
        expect(g.getNodeScreenPosition(id)).toBeNull();
        expect(g.getNodeScreenPosition('nope')).toBeNull();
    });
});

describe('GraphGPU: visibility', () => {
    it('filters nodes and edges by predicate, and shows them all again', () => {
        // 20 nodes in a chain; hide the odd ones, keep edges tagged 'e' only
        g.link(0, 'other', 2);
        g.filter((n) => n.id % 2 === 0, (e) => e.tag === 'e');
        expect(g.isVisible(1)).toBe(false);
        expect(g.isVisible(2)).toBe(true);
        expect(g.isEdgeVisible(0)).toBe(false); // 0 → 1: 1 is hidden
        expect(g.isEdgeVisible(19)).toBe(false); // 'other': filtered out itself
        g.showAll();
        expect(g.isVisible(1) && g.isEdgeVisible(0) && g.isEdgeVisible(19)).toBe(true);
        expect(g.isVisible(999)).toBe(false);
    });

    it('hides by id or key', () => {
        const k = g.put('n', { name: 'keyed' }, { key: 'n:1' });
        g.setVisible(['n:1', 0], false);
        expect(g.isVisible(k)).toBe(false);
        expect(g.isVisible(0)).toBe(false);
        g.setVisible('n:1', true);
        expect(g.isVisible('n:1')).toBe(true);
    });

    it('fits the view to the visible nodes', () => {
        const far = g.put('n', { name: 'far' }, { x: 100, y: 100 });
        g.fitView();
        const wide = g.getView().zoom;
        g.setVisible(far, false);
        g.fitView();
        expect(g.getView().zoom).toBeGreaterThan(wide * 10);
        // ...unless asked for explicitly
        g.fitView(0.1, [far]);
        expect(g.getView().x).toBeCloseTo(100);
    });

    it("doesn't pick hidden nodes", () => {
        const controls = (g as unknown as { controls: { hitTest(x: number, y: number): number | null } }).controls;
        const camera = (g as unknown as { camera: { worldToScreen(x: number, y: number): [number, number] } }).camera;
        const id = g.put('n', { name: 'alone' }, { x: 50, y: 50 });
        g.setView(50, 50, 1);
        const [sx, sy] = camera.worldToScreen(50, 50);
        expect(controls.hitTest(sx, sy)).toBe(id);
        g.setVisible(id, false);
        expect(controls.hitTest(sx, sy)).toBeNull();
    });
});

describe('GraphGPU: highlightNeighbors', () => {
    function withHighlight() {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        const h = new GraphGPU({ canvas: c, interaction: { highlightNeighbors: true } });
        for (let i = 0; i < 6; i++) h.put('n', { name: `n${i}` });
        for (let i = 1; i < 6; i++) h.link(i - 1, 'e', i);
        const r = (h as unknown as { renderer: { highlightedNodes: Set<number>; highlightedEdges: Set<number> } }).renderer;
        const controls = (h as unknown as { controls: { emit(type: string, target: unknown): void } }).controls;
        return { h, c, r, controls };
    }

    it('highlights the hovered neighborhood, then the selected one', () => {
        const { h, c, r, controls } = withHighlight();
        controls.emit('node:hover', h.what(2));
        expect([...r.highlightedNodes].sort()).toEqual([1, 2, 3]);
        expect([...r.highlightedEdges].sort()).toEqual([1, 2]);
        controls.emit('node:hoverout', h.what(2));
        expect(r.highlightedNodes.size).toBe(0);

        h.selectNodes([5]);
        expect([...r.highlightedNodes].sort()).toEqual([4, 5]);
        controls.emit('node:hover', h.what(0));
        expect([...r.highlightedNodes].sort()).toEqual([0, 1]);
        controls.emit('node:hoverout', h.what(0));
        expect([...r.highlightedNodes].sort()).toEqual([4, 5]); // back to the selection's
        h.clearSelection();
        expect(r.highlightedNodes.size).toBe(0);
        c.remove();
    });

    it("leaves an app's own highlight alone until cleared", () => {
        const { h, c, r, controls } = withHighlight();
        h.highlight([0]);
        controls.emit('node:hover', h.what(3));
        expect([...r.highlightedNodes]).toEqual([0]);
        h.clearHighlight();
        expect([...r.highlightedNodes].sort()).toEqual([2, 3, 4]); // hover takes over again
        c.remove();
    });
});

describe('GraphGPU: camera transitions', () => {
    let clock = 0;
    beforeEach(() => {
        clock = 0;
        vi.spyOn(performance, 'now').mockImplementation(() => clock);
    });
    afterEach(() => { vi.restoreAllMocks(); });

    it('jumps by default', async () => {
        await g.setView(3, 4, 2);
        expect(g.getView()).toMatchObject({ x: 3, y: 4, zoom: 2 });
    });

    it('moves smoothly with animate, zooming geometrically', async () => {
        g.setView(0, 0, 1);
        const done = g.setView(10, -20, 4, { animate: 1000 });
        expect(g.getView()).toMatchObject({ x: 0, y: 0, zoom: 1 }); // starts where it was
        clock = 500;
        flushFrames(1);
        // Halfway (eased: the midpoint at t = 0.5); zoom: the geometric mean
        expect(g.getView().x).toBeCloseTo(5);
        expect(g.getView().y).toBeCloseTo(-10);
        expect(g.getView().zoom).toBeCloseTo(2);
        clock = 1000;
        flushFrames(1);
        await done;
        expect(g.getView()).toMatchObject({ x: 10, y: -20, zoom: 4 });
        expect(frames.size).toBe(0);
    });

    it('animates fitView, focusNode and resetView', async () => {
        const id = g.put('n', { name: 'far' }, { x: 50, y: 50 });
        for (const move of [
            () => g.focusNode(id, 2, { animate: true }),
            () => g.fitView(0.1, [id], { animate: true }),
            () => g.resetView({ animate: true }),
        ]) {
            const before = g.getView();
            clock = 0;
            const done = move();
            expect(g.getView()).toEqual(before);
            clock = 400; // the default duration
            flushFrames(1);
            await done;
        }
        expect(g.getView()).toMatchObject({ x: 0, y: 0, zoom: 1 });
    });

    it('stops where it is when the user pans or zooms, or another move starts', async () => {
        const first = g.setView(10, 0, 1, { animate: 1000 });
        clock = 500;
        flushFrames(1);
        const controls = (g as unknown as { controls: { emit(type: string, target: unknown): void } }).controls;
        controls.emit('canvas:pan', null);
        await first; // resolved, cut short
        expect(g.getView().x).toBeCloseTo(5);
        clock = 1000;
        flushFrames(1);
        expect(g.getView().x).toBeCloseTo(5); // stays there

        const second = g.setView(0, 0, 1, { animate: 1000 });
        const third = g.setView(-5, 0, 1, { animate: 1000 });
        await second; // replaced: resolved
        clock = 2000;
        flushFrames(1);
        await third;
        expect(g.getView().x).toBeCloseTo(-5);
    });
});
