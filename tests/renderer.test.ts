// @vitest-environment happy-dom
// ============================================================
// graphGPU - Renderer tests (fake GPU device)
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GraphGPU } from '../src/index';
import { gpu, installFakeWebGPU, installFakeFrames, flushFrames, pendingFrames, FakeBuffer, loseDevice, raiseGPUError } from './fake-gpu';

let canvas: HTMLCanvasElement;
let g: GraphGPU;

beforeEach(async () => {
    canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
        left: 0, top: 0, right: 800, bottom: 600,
        width: 800, height: 600, x: 0, y: 0,
        toJSON: () => ({}),
    } as DOMRect);

    installFakeWebGPU(canvas);
    installFakeFrames();

    g = new GraphGPU({ canvas, pixelRatio: 1 });
    for (let i = 0; i < 10; i++) g.put('n', { name: `n${i}` });
    for (let i = 1; i < 10; i++) g.link(i - 1, 'e', i);
    expect(await g.init()).toBe(true);
});

afterEach(() => {
    g.destroy();
    canvas.remove();
    vi.unstubAllGlobals();
});

/** Render passes submitted while running `frames` frames */
async function framesDrawn(frames: number, action?: () => void): Promise<number> {
    action?.();
    const before = gpu.renderPasses;
    await flushFrames(frames);
    return gpu.renderPasses - before;
}

describe('Renderer: render on demand', () => {
    it('draws the first frame, then idles', async () => {
        expect(await framesDrawn(1)).toBe(1);
        expect(await framesDrawn(30)).toBe(0);
        // ...while still waiting for changes
        expect(pendingFrames()).toBe(1);
    });

    it('draws nodes and edges', async () => {
        await flushFrames(1);
        // 6 vertices per instanced quad: 9 edges, 10 nodes
        expect(gpu.draws).toEqual([[6, 9], [6, 10]]);
    });

    it('redraws once after a camera change', async () => {
        await flushFrames(1);
        expect(await framesDrawn(10, () => g.setView(0.5, 0.5, 2))).toBe(1);
    });

    it('redraws once after a graph change', async () => {
        await flushFrames(1);
        expect(await framesDrawn(10, () => g.put('n', { name: 'new' }))).toBe(1);
        expect(await framesDrawn(10, () => g.unput(0))).toBe(1);
    });

    it('redraws once after an appearance change', async () => {
        await flushFrames(1);
        const changes: (() => void)[] = [
            () => g.setBackground([1, 1, 1, 1]),
            () => g.setNodeSize(3),
            () => g.setEdgeOpacity(0.5),
            () => g.setLabelsVisible(false),
            () => g.setPalette('vibrant'),
            () => g.resize(),
            () => g.requestRender(),
            () => g.markDirty(),
        ];
        for (const change of changes) {
            expect(await framesDrawn(5, change)).toBe(1);
        }
    });

    it('redraws once after an update', async () => {
        await flushFrames(1);
        const changes: (() => void)[] = [
            () => g.update(1, { properties: { name: 'renamed' } }),
            () => g.update(1, { tag: 'other' }),
            () => g.update(1, { color: '#f00' }),
            () => g.update(1, { size: 12 }),
            () => g.update(1, { x: 3 }),
            () => g.updateEdge(0, { tag: 'other' }),
            () => g.updateEdge(0, { color: '#0f0' }),
            () => g.updateEdge(0, { properties: { w: 1 } }),
            () => g.getGraph().setNodeProperty(2, 'name', 'raw'),
        ];
        for (const change of changes) {
            expect(await framesDrawn(5, change)).toBe(1);
        }
    });

    it('redraws once after a selection change', async () => {
        await flushFrames(1);
        const renderer = (g as unknown as { renderer: { setSelection(id: number, on: boolean): void } }).renderer;
        expect(await framesDrawn(5, () => renderer.setSelection(2, true))).toBe(1);
    });

    it('draws every frame while the layout runs, and idles after', async () => {
        await flushFrames(1);
        g.startLayout({ minVelocity: 0 });
        // The layout ticks in its own frame callback, after the renderer's,
        // so its first tick shows up one frame later
        expect(await framesDrawn(10)).toBeGreaterThanOrEqual(9);
        g.stopLayout();
        await flushFrames(1);
        expect(await framesDrawn(10)).toBe(0);
    });

    it('does not start a second loop on resume()', async () => {
        g.resume();
        g.resume();
        expect(pendingFrames()).toBe(1);
        g.pause();
        expect(pendingFrames()).toBe(0);
        g.resume();
        expect(await framesDrawn(1)).toBe(1);
    });
});

describe('Renderer: edges', () => {
    // Edge instances are 16 bytes: src, tgt, packed color, style
    const edgeWrites = () => gpu.writes.filter(w => w.bytes > 0 && w.bytes % 16 === 0 && w.bytes / 16 === g.getGraph().edgeSlots);
    const edgeBuffer = () => edgeWrites().at(-1)?.buffer as FakeBuffer;

    it('uploads 16 bytes per edge: endpoints, packed color and style', async () => {
        await flushFrames(1);
        const data = new Uint32Array(edgeBuffer().data, 0, 9 * 4);
        const edge = g.getGraph().getEdge(3)!;
        expect(data[3 * 4]).toBe(edge.source);
        expect(data[3 * 4 + 1]).toBe(edge.target);
        expect(data[3 * 4 + 2] >>> 24).toBe(0x80); // visible (live, no flags)
    });

    it('does not re-upload edges when nodes move', async () => {
        await flushFrames(1);
        const before = edgeWrites().length;
        g.getGraph().setNodePosition(0, 0.3, 0.3);
        expect(await framesDrawn(1)).toBe(1);
        g.startLayout({ minVelocity: 0 });
        await flushFrames(5);
        g.stopLayout();
        expect(edgeWrites().length).toBe(before);
    });

    it('re-uploads edges when they change: just the changed ones', async () => {
        await flushFrames(1);
        const buffer = edgeBuffer();
        const writes = () => gpu.writes.filter(w => w.buffer === buffer);
        let before = writes().length;
        const [id] = g.link(0, 'e', 5);
        await flushFrames(1);
        // One edge: one 16-byte write, at its slot
        expect(writes().slice(before).map(w => w.bytes)).toEqual([16]);
        const data = new Uint32Array(buffer.data);
        expect(data[(id % 2 ** 26) * 4]).toBe(0);
        expect(data[(id % 2 ** 26) * 4 + 1]).toBe(5);

        // Recolor + remove two neighbors: one write for the run of slots
        before = writes().length;
        g.updateEdge(3, { color: '#ff0000' });
        g.unlink(4);
        await flushFrames(1);
        expect(writes().slice(before).map(w => w.bytes)).toEqual([32]);
        expect(data[4 * 4 + 2] >>> 24).toBe(0);

        // Bulk change: everything at once
        before = writes().length;
        g.setPalette('vibrant');
        await flushFrames(1);
        expect(writes().slice(before).map(w => w.bytes)).toEqual([g.getGraph().edgeSlots * 16]);
    });

    it('does not re-upload edges when nodes are added', async () => {
        await flushFrames(1);
        const before = edgeWrites().length;
        const total = gpu.writes.length;
        g.put('n', {});
        await flushFrames(1);
        expect(edgeWrites().length).toBe(before);
        expect(gpu.writes.slice(total).every(w => w.buffer !== edgeBuffer())).toBe(true);
    });

    it('keeps the count of drawn edges right across patches', async () => {
        await flushFrames(1);
        const r = (g as unknown as { renderer: { visibleEdges: number } }).renderer;
        expect(r.visibleEdges).toBe(9);
        g.unlink(2);
        g.link(1, 'e', 7);
        g.link(2, 'e', 7);
        await flushFrames(1);
        expect(r.visibleEdges).toBe(10);
        g.unput(7);
        await flushFrames(1);
        expect(r.visibleEdges).toBe(g.edgeCount);
    });

    it('hides removed edges instead of compacting', async () => {
        await flushFrames(1);
        const ids = g.edges(4).map(e => e.id);
        g.unlink(ids[0]);
        await flushFrames(1);
        const data = new Uint32Array(edgeBuffer().data, 0, 9 * 4);
        expect(data[ids[0] * 3 + 2] >>> 24).toBe(0); // alpha 0 → culled in shader
        // Still one instance per slot
        expect(gpu.draws.at(-2)).toEqual([6, 9]);
    });
});

describe('Renderer: GPU layout with shared positions', () => {
    interface Internals {
        renderer: { gpuPositions: FakeBuffer; externalPositions: boolean };
    }
    const internals = () => (g as unknown as Internals).renderer;
    const positionWrites = () => gpu.writes.filter(w => w.buffer === internals().gpuPositions);
    const gpuPositions = () => new Float32Array(internals().gpuPositions.data);

    it('never uploads CPU positions while the GPU layout runs', async () => {
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(1);
        const before = positionWrites().length;

        expect(await framesDrawn(10)).toBe(10);
        expect(positionWrites().length).toBe(before);
        expect(gpu.errors).toEqual([]);
        g.stopGPULayout();
    });

    it('keeps the CPU copy of positions up to date in the background', async () => {
        await flushFrames(1);
        const x0 = g.positions[0];
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(5);
        // The fake compute moves every node by +1 per step
        expect(g.positions[0]).toBeGreaterThan(x0 + 2);
        g.stopGPULayout();
    });

    it('sends dragged nodes to the GPU as 8-byte writes', async () => {
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(1);

        const before = positionWrites().length;
        g.getGraph().setNodePosition(3, 42, -42);
        await flushFrames(1);
        const writes = positionWrites().slice(before);
        expect(writes).toEqual([{ buffer: internals().gpuPositions, bytes: 8 }]);
        g.stopGPULayout();
    });

    it('pins nodes in the GPU layout, before and after it starts', async () => {
        type Pins = { gpuLayout: { pinned: Set<number> }; dragPins: { pin(n: number): void; unpin(n: number): void } };
        const pins = () => (g as unknown as Pins).gpuLayout.pinned;
        g.pinNode(2);
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        expect([...pins()]).toEqual([2]);
        g.pinNode(5);
        g.unpinNode(2);
        expect([...pins()]).toEqual([5]);

        // Dragging holds the node in the GPU layout too (not only in animated mode)
        const drag = (g as unknown as Pins).dragPins;
        drag.pin(7);
        expect(pins().has(7)).toBe(true);
        drag.unpin(7);
        drag.unpin(5); // letting go of a pinned node keeps it pinned
        expect([...pins()]).toEqual([5]);

        g.unput(5);
        expect([...pins()]).toEqual([]);
        g.stopGPULayout();
    });

    it('syncs the CPU copy and hands positions back on stop', async () => {
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(3);
        g.stopLayout();
        await flushFrames(2);

        expect(internals().externalPositions).toBe(false);
        expect(Array.from(g.positions.subarray(0, 20))).toEqual(Array.from(gpuPositions().subarray(0, 20)));
    });

    it('stops by itself at maxIterations and hands positions back', async () => {
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 3 });
        await flushFrames(6);
        expect(internals().externalPositions).toBe(false);
    });

    it('carries GPU positions over when the buffer grows', async () => {
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(2);
        const node0 = gpuPositions()[0];

        for (let i = 0; i < 600; i++) g.put('late', { name: `l${i}` });
        await flushFrames(1);
        // Same node, carried over to the new buffer, then stepped on
        expect(gpuPositions()[0]).toBeGreaterThanOrEqual(node0);
        expect(gpuPositions().length).toBeGreaterThanOrEqual(610 * 2);
        expect(gpu.errors).toEqual([]);
        g.stopGPULayout();
    });
});

describe('Renderer: node uploads', () => {
    interface Internals {
        renderer: { gpuPositions: FakeBuffer; gpuColors: FakeBuffer; gpuSizes: FakeBuffer; gpuSelection: FakeBuffer };
    }
    const bufs = () => (g as unknown as Internals).renderer;
    const writesTo = (b: FakeBuffer) => gpu.writes.filter(w => w.buffer === b).length;
    const snapshot = () => {
        const r = bufs();
        return [writesTo(r.gpuPositions), writesTo(r.gpuColors), writesTo(r.gpuSizes), writesTo(r.gpuSelection)];
    };
    const diff = (a: number[], b: number[]) => b.map((v, i) => v - a[i]);

    it('only uploads positions when nodes move', async () => {
        await flushFrames(1);
        const before = snapshot();
        g.getGraph().setNodePosition(1, 0.5, 0.5);
        await flushFrames(1);
        // positions, colors, sizes, selection
        expect(diff(before, snapshot())).toEqual([1, 0, 0, 0]);

        const mid = snapshot();
        g.startLayout({ minVelocity: 0 });
        await flushFrames(4);
        g.stopLayout();
        const after = diff(mid, snapshot());
        expect(after[0]).toBeGreaterThan(0);
        expect(after.slice(1)).toEqual([0, 0, 0]);
    });

    it('uploads colors and sizes when they change', async () => {
        await flushFrames(1);
        let before = snapshot();
        g.getGraph().setNodeColor(2, [1, 0, 0, 1]);
        await flushFrames(1);
        expect(diff(before, snapshot()).slice(1, 3)).toEqual([1, 1]);

        before = snapshot();
        g.put('n', { name: 'new' });
        await flushFrames(1);
        expect(diff(before, snapshot()).slice(0, 3)).toEqual([1, 1, 1]);
    });

    it('only uploads selection when it changes', async () => {
        await flushFrames(1);
        const before = snapshot();
        (g as unknown as { renderer: { setSelection(id: number, on: boolean): void } }).renderer.setSelection(1, true);
        await flushFrames(1);
        expect(diff(before, snapshot())).toEqual([0, 0, 0, 1]);
    });

    it('uploads everything after markDirty()', async () => {
        await flushFrames(1);
        const before = snapshot();
        g.markDirty();
        await flushFrames(1);
        expect(diff(before, snapshot())).toEqual([1, 1, 1, 1]);
    });
});

describe('Renderer: events', () => {
    it('emits render:frame with stats for every drawn frame', async () => {
        const frames: { fps: number; frameTime: number; nodeCount: number; edgeCount: number }[] = [];
        g.on<typeof frames[number]>('render:frame', (e) => frames.push(e.target));
        await flushFrames(3); // only the first one draws
        expect(frames).toHaveLength(1);
        expect(frames[0].nodeCount).toBe(10);
        expect(frames[0].edgeCount).toBe(9);
        expect(frames[0].frameTime).toBeGreaterThanOrEqual(0);
    });

    it('emits layout events for the GPU layout too', async () => {
        const log: string[] = [];
        g.on('layout:start', (e) => log.push(`start:${(e.target as { gpu: boolean }).gpu}`));
        g.on('layout:tick', () => log.push('tick'));
        g.on('layout:stop', () => log.push('stop'));
        await flushFrames(1);
        await g.startGPULayout({ stepsPerFrame: 1, maxIterations: 1000 });
        await flushFrames(2);
        g.stopLayout();
        expect(log[0]).toBe('start:true');
        expect(log.filter(e => e === 'tick').length).toBeGreaterThanOrEqual(2);
        expect(log.at(-1)).toBe('stop');
    });
});

describe('Renderer: robustness', () => {
    it('recovers from a lost device', async () => {
        await flushFrames(1);
        expect(gpu.devices).toHaveLength(1);

        loseDevice('unknown');
        await flushFrames(1);
        expect(gpu.devices).toHaveLength(2);

        // Everything gets re-uploaded to the new device and drawn
        gpu.draws = [];
        expect(await framesDrawn(1, () => g.requestRender())).toBe(1);
        expect(gpu.draws).toEqual([[6, 9], [6, 10]]);
        expect(gpu.errors).toEqual([]);
    });

    it('stops the GPU layout when the device is lost', async () => {
        await flushFrames(1);
        await g.startGPULayout({ maxIterations: 1000 });
        await flushFrames(2);
        loseDevice('unknown');
        await flushFrames(3);
        // Only the render loop is left
        expect(pendingFrames()).toBe(1);
        expect((g as unknown as { gpuLayout: unknown }).gpuLayout).toBeNull();
    });

    it('ignores its own destroy()', async () => {
        await flushFrames(1);
        g.destroy();
        await flushFrames(1);
        expect(gpu.devices).toHaveLength(1);
    });

    it('reports device loss through onDeviceLost', async () => {
        const onDeviceLost = vi.fn();
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const other = new GraphGPU({ canvas: c, onDeviceLost });
        await other.init();
        loseDevice('unknown');
        await flushFrames(1);
        expect(onDeviceLost).toHaveBeenCalledWith(expect.objectContaining({ reason: 'unknown' }));
        other.destroy();
        c.remove();
    });

    it('survives a zero-size canvas', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        // happy-dom measures 0×0, like a hidden container
        const other = new GraphGPU({ canvas: c, pixelRatio: 1 });
        other.put('n', { name: 'a' });
        expect(await other.init()).toBe(true);
        expect(c.width).toBeGreaterThanOrEqual(1);
        expect(c.height).toBeGreaterThanOrEqual(1);
        const view = other.getView();
        expect(Number.isFinite(view.zoom) && Number.isFinite(view.x)).toBe(true);
        other.destroy();
        c.remove();
    });

    it('follows canvas size changes automatically', async () => {
        let observed: (() => void) | null = null;
        vi.stubGlobal('ResizeObserver', class {
            constructor(cb: () => void) { observed = cb; }
            observe() {}
            disconnect() {}
        });
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const rect = { left: 0, top: 0, right: 300, bottom: 200, width: 300, height: 200, x: 0, y: 0, toJSON: () => ({}) };
        vi.spyOn(c, 'getBoundingClientRect').mockImplementation(() => rect as DOMRect);
        const other = new GraphGPU({ canvas: c, pixelRatio: 2 });
        await other.init();
        expect([c.width, c.height]).toEqual([600, 400]);

        rect.width = 500; rect.height = 250;
        observed!();
        expect([c.width, c.height]).toEqual([1000, 500]);
        other.destroy();
        c.remove();
    });
});

describe('Renderer: edge selection', () => {
    it('marks selected edges with a 4-byte patch, not a full re-upload', async () => {
        await flushFrames(1);
        const renderer = (g as unknown as { renderer: { setEdgeSelection(id: number, on: boolean): void; gpuEdges: FakeBuffer } }).renderer;
        const before = gpu.writes.length;
        renderer.setEdgeSelection(3, true);
        const writes = gpu.writes.slice(before);
        expect(writes).toEqual([{ buffer: renderer.gpuEdges, bytes: 4 }]);
        const words = new Uint32Array(renderer.gpuEdges.data, 0, 9 * 4);
        expect(words[3 * 4 + 2] >>> 24).toBe(0x81);
        expect(await framesDrawn(1)).toBe(1);

        renderer.setEdgeSelection(3, false);
        expect(new Uint32Array(renderer.gpuEdges.data, 0, 9 * 4)[3 * 4 + 2] >>> 24).toBe(0x80);
    });

    it('keeps the selection across full edge uploads', async () => {
        await flushFrames(1);
        const renderer = (g as unknown as { renderer: { setEdgeSelection(id: number, on: boolean): void; gpuEdges: FakeBuffer } }).renderer;
        renderer.setEdgeSelection(2, true);
        g.link(0, 'e', 7); // structure change: full re-upload
        await flushFrames(1);
        expect(new Uint32Array(renderer.gpuEdges.data, 0, 10 * 4)[2 * 4 + 2] >>> 24).toBe(0x81);
    });
});

describe('Renderer: init', () => {
    it('only initializes once, however often init() is called', async () => {
        const c = document.createElement('canvas');
        const box = document.createElement('div');
        box.appendChild(c);
        document.body.appendChild(box);
        installFakeWebGPU(c);
        const before = gpu.devices.length;
        const other = new GraphGPU({ canvas: c });
        const results = await Promise.all([other.init(), other.init()]);
        expect(await other.init()).toBe(true);
        expect(results).toEqual([true, true]);
        expect(gpu.devices.length - before).toBe(1);
        expect(box.querySelectorAll('canvas')).toHaveLength(2); // the canvas + one label overlay
        other.destroy();
        box.remove();
    });

    it('resolves false after destroy()', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const before = gpu.devices.length;
        const other = new GraphGPU({ canvas: c });
        other.destroy();
        expect(await other.init()).toBe(false);
        expect(gpu.devices.length).toBe(before);
        c.remove();
    });

    it('reports a failing device request as unavailable, instead of throwing', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        vi.stubGlobal('navigator', {
            ...globalThis.navigator,
            gpu: {
                requestAdapter: async () => ({ requestDevice: async () => { throw new Error('nope'); } }),
                getPreferredCanvasFormat: () => 'bgra8unorm',
            },
        });
        const onWebGPUUnavailable = vi.fn();
        const other = new GraphGPU({ canvas: c, onWebGPUUnavailable });
        expect(await other.init()).toBe(false);
        expect(onWebGPUUnavailable).toHaveBeenCalledOnce();
        other.destroy();
        c.remove();
    });
});

describe('Renderer: errors', () => {
    it('reports uncaptured GPU errors as the error event, once per message', async () => {
        const errors: unknown[] = [];
        g.on('error', (e) => errors.push(e.target));
        raiseGPUError('bad bind group');
        raiseGPUError('bad bind group');
        raiseGPUError('bad pipeline');
        expect(errors).toEqual([
            { kind: 'validation', message: 'graphGPU: bad bind group' },
            { kind: 'validation', message: 'graphGPU: bad pipeline' },
        ]);
    });

    it('calls onError, and falls back to the console without either', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const onError = vi.fn();
        const other = new GraphGPU({ canvas: c, onError });
        await other.init();
        raiseGPUError('oops');
        expect(onError).toHaveBeenCalledWith({ kind: 'validation', message: 'graphGPU: oops' });
        other.destroy();

        installFakeWebGPU(c);
        const console = vi.spyOn(globalThis.console, 'error').mockImplementation(() => {});
        const quiet = new GraphGPU({ canvas: c });
        await quiet.init();
        raiseGPUError('oops');
        expect(console).toHaveBeenCalledWith('graphGPU: oops');
        console.mockRestore();
        quiet.destroy();
        c.remove();
    });

    it('says which allocation failed', async () => {
        const errors: { kind: string; message: string }[] = [];
        g.on('error', (e) => errors.push(e.target as { kind: string; message: string }));
        await flushFrames(1);
        gpu.allocationLimit = 64 * 1024;
        for (let i = 0; i < 6000; i++) g.link(i % 10, 'e', (i + 3) % 10);
        await flushFrames(2);
        expect(errors[0].message).toMatch(/couldn't allocate the edge buffer for \d+ edges/);
    });

    it('retries after a device loss, then gives up loudly', async () => {
        await flushFrames(1);
        const errors: unknown[] = [];
        g.on('error', (e) => errors.push(e.target));
        vi.useFakeTimers();
        try {
            gpu.noAdapter = true;
            loseDevice('unknown');
            await vi.advanceTimersByTimeAsync(100);
            expect(errors).toEqual([]); // still trying
            await vi.advanceTimersByTimeAsync(10_000);
            expect(errors).toEqual([{ kind: 'device-lost', message: expect.stringMatching(/couldn't be recovered/) }]);
        } finally {
            vi.useRealTimers();
        }
    });

    it('recovers if a retry finds a device', async () => {
        await flushFrames(1);
        vi.useFakeTimers();
        try {
            gpu.noAdapter = true;
            loseDevice('unknown');
            await vi.advanceTimersByTimeAsync(100);
            gpu.noAdapter = false;
            await vi.advanceTimersByTimeAsync(10_000);
        } finally {
            vi.useRealTimers();
        }
        expect(gpu.devices).toHaveLength(2);
        gpu.draws = [];
        expect(await framesDrawn(1, () => g.requestRender())).toBe(1);
        expect(gpu.draws).toEqual([[6, 9], [6, 10]]);
    });
});

describe('Renderer: device limits', () => {
    async function withLimits(adapterLimits: Record<string, number>, deviceLimits: Record<string, number> = {}) {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        gpu.adapterLimits = adapterLimits;
        gpu.deviceLimits = deviceLimits;
        const h = new GraphGPU({ canvas: c, pixelRatio: 1 });
        const errors: { kind: string; message: string }[] = [];
        h.on('error', (e) => errors.push(e.target as { kind: string; message: string }));
        await h.init();
        return { h, c, errors };
    }

    it('asks for the limits the adapter offers, beyond the defaults', async () => {
        const { h, c } = await withLimits({
            maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: 2 ** 30,
            maxComputeWorkgroupsPerDimension: 65535, maxTextureDimension2D: 16384,
        });
        // Only what's needed, and only where it's more than the default
        expect(gpu.requestedLimits).toEqual({ maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: 2 ** 30 });
        h.destroy();
        c.remove();
    });

    it('draws what fits and reports the rest, instead of failing', async () => {
        // Storage bindings of 8 KiB: room for 512 nodes (16 B of color each) and 512 edges (16 B each)
        const { h, c, errors } = await withLimits({}, { maxBufferSize: 12_000, maxStorageBufferBindingSize: 16 * 512 });
        for (let i = 0; i < 600; i++) h.put('n');
        for (let i = 0; i < 1500; i++) h.link(i % 600, 'e', (i + 1 + Math.floor(i / 600)) % 600);
        await flushFrames(2);
        expect(gpu.errors).toEqual([]);
        expect(gpu.draws.slice(-2)).toEqual([[6, 512], [6, 512]]);
        expect(errors.map((e) => e.kind)).toEqual(['limit', 'limit']);
        expect(errors[0].message).toMatch(/600 nodes don't fit .* only the first 512 are drawn/);
        expect(errors[1].message).toMatch(/1500 edges don't fit .* only the first 512 are drawn/);
        h.destroy();
        c.remove();
    });

    it("refuses to run the GPU layout on a graph that doesn't fit", async () => {
        const { h, c } = await withLimits({}, { maxStorageBufferBindingSize: 16 * 100 });
        for (let i = 0; i < 20; i++) h.put('n');
        for (let i = 0; i < 150; i++) h.link(i % 20, 'e', (i + 1) % 20);
        await expect(h.startGPULayout()).rejects.toThrow(/150 edges are too many for the GPU layout/);
        expect((h as unknown as { gpuLayout: unknown }).gpuLayout).toBeNull();
        h.destroy();
        c.remove();
    });

    it('stops the GPU layout (and says why) when the graph outgrows the device', async () => {
        const { h, c, errors } = await withLimits({}, { maxStorageBufferBindingSize: 16 * 100 });
        for (let i = 0; i < 20; i++) h.put('n');
        await h.startGPULayout({ maxIterations: 1000 });
        await flushFrames(2);
        for (let i = 0; i < 150; i++) h.link(i % 20, 'e', (i + 1) % 20);
        await flushFrames(2);
        // (the renderer's edge list hits the same limit: reported too)
        expect(errors.every((e) => e.kind === 'limit')).toBe(true);
        expect(errors.some((e) => /too many for the GPU layout/.test(e.message))).toBe(true);
        expect(gpu.errors).toEqual([]);
        h.destroy();
        c.remove();
    });
});

describe('Renderer: background', () => {
    it('is opaque by default', async () => {
        await flushFrames(1);
        expect(gpu.configs.at(-1)?.alphaMode).toBe('opaque');
        expect(gpu.clearValue?.a).toBe(1);
    });

    it('lets the page show through a see-through background (premultiplied)', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, background: [1, 0.5, 0, 0.5] });
        await h.init();
        await flushFrames(1);
        expect(gpu.configs.at(-1)?.alphaMode).toBe('premultiplied');
        expect(gpu.clearValue).toEqual({ r: 0.5, g: 0.25, b: 0, a: 0.5 });

        // Back to opaque, and to fully transparent: reconfigured each time
        h.setBackground('#ffffff');
        await flushFrames(1);
        expect(gpu.configs.at(-1)?.alphaMode).toBe('opaque');
        expect(gpu.clearValue).toEqual({ r: 1, g: 1, b: 1, a: 1 });
        h.setBackground('transparent');
        await flushFrames(1);
        expect(gpu.configs.at(-1)?.alphaMode).toBe('premultiplied');
        expect(gpu.clearValue).toEqual({ r: 0, g: 0, b: 0, a: 0 });
        const configs = gpu.configs.length;
        h.setBackground([0, 0, 1, 0.2]); // still see-through: no reconfigure
        expect(gpu.configs.length).toBe(configs);
        h.destroy();
        c.remove();
    });
});

describe('Renderer: pixel ratio', () => {
    /** A matchMedia whose queries can be made to stop matching */
    function fakeMatchMedia() {
        const queries: { media: string; listeners: Set<() => void>; removed: boolean }[] = [];
        vi.stubGlobal('matchMedia', (media: string) => {
            const q = { media, listeners: new Set<() => void>(), removed: false };
            queries.push(q);
            return {
                media,
                addEventListener: (_: string, cb: () => void) => q.listeners.add(cb),
                removeEventListener: (_: string, cb: () => void) => { q.listeners.delete(cb); q.removed = true; },
            };
        });
        return queries;
    }

    async function withRatio(ratio: number, opts: { pixelRatio?: number } = {}) {
        vi.stubGlobal('devicePixelRatio', ratio);
        const queries = fakeMatchMedia();
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        vi.spyOn(c, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: 400, bottom: 300, width: 400, height: 300, x: 0, y: 0, toJSON: () => ({}),
        } as DOMRect);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, ...opts });
        await h.init();
        return { h, c, queries };
    }

    it('follows devicePixelRatio changes (zoom, another screen)', async () => {
        const { h, c, queries } = await withRatio(1);
        expect([c.width, c.height]).toEqual([400, 300]);
        expect(queries.at(-1)!.media).toBe('(resolution: 1dppx)');

        vi.stubGlobal('devicePixelRatio', 2);
        for (const cb of queries.at(-1)!.listeners) cb();
        expect([c.width, c.height]).toEqual([800, 600]);
        // ...and keeps watching, at the new resolution
        expect(queries.at(-1)!.media).toBe('(resolution: 2dppx)');
        vi.stubGlobal('devicePixelRatio', 1.5);
        for (const cb of queries.at(-1)!.listeners) cb();
        expect([c.width, c.height]).toEqual([600, 450]);

        h.destroy();
        expect(queries.at(-1)!.removed).toBe(true);
        c.remove();
    });

    it('keeps an explicit pixelRatio', async () => {
        const { h, c, queries } = await withRatio(2, { pixelRatio: 1 });
        expect(queries).toHaveLength(0);
        expect(c.width).toBe(400);
        h.destroy();
        c.remove();
    });
});

describe('Renderer: stats', () => {
    it('counts the nodes and edges in view', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        vi.spyOn(c, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: 600, bottom: 600, width: 600, height: 600, x: 0, y: 0, toJSON: () => ({}),
        } as DOMRect);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, pixelRatio: 1, nodeSize: 1 });
        // World [-1, 1] fills the view: 3 nodes inside, 2 far out
        const ids = [[0, 0], [0.5, 0.5], [-0.9, 0.2], [5, 5], [7, -6]].map(([x, y]) => h.put('n', {}, { x, y }));
        h.link(ids[0], 'e', ids[1]); // inside
        h.link(ids[0], 'e', ids[3]); // crosses the border
        h.link(ids[3], 'e', ids[4]); // outside
        const frames: { visibleNodes: number; visibleEdges: number; nodeCount: number }[] = [];
        h.on('render:frame', (e) => frames.push(e.target as typeof frames[number]));
        await h.init();
        await flushFrames(1);
        expect(frames[0].nodeCount).toBe(5);
        expect(frames[0].visibleNodes).toBe(3);
        expect(frames[0].visibleEdges).toBe(2);

        h.setView(5, 5, 4);
        await flushFrames(1);
        expect(frames[1].visibleNodes).toBe(1);
        h.destroy();
        c.remove();
    });

    it('reports GPU time where timestamp queries are supported', async () => {
        const frames: { gpuTime?: number }[] = [];
        g.on('render:frame', (e) => frames.push(e.target as typeof frames[number]));
        await flushFrames(1);
        expect(frames[0].gpuTime).toBeUndefined(); // the fake adapter has no timestamp-query

        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        gpu.adapterFeatures = ['timestamp-query'];
        const h = new GraphGPU({ canvas: c });
        h.put('n');
        const timed: { gpuTime?: number }[] = [];
        h.on('render:frame', (e) => timed.push(e.target as typeof timed[number]));
        await h.init();
        await flushFrames(1);
        h.requestRender();
        await flushFrames(1);
        // Read back in the background: the next frame has it
        expect(timed[1].gpuTime).toBeCloseTo(2.5);
        expect(gpu.errors).toEqual([]);
        h.destroy();
        c.remove();
    });
});

describe('Renderer: parallel edges and self-loops', () => {
    const CURVE = 6 * 16; // vertices per curved edge

    /** The renderer's curve list, as [src | lane << 26, tgt] per entry */
    function curves(): [number, number][] {
        const r = (g as unknown as { renderer: { curveData: Uint32Array; curveCount: number } }).renderer;
        return Array.from({ length: r.curveCount }, (_, k) => [r.curveData[k * 4], r.curveData[k * 4 + 1]]);
    }

    it('draws the second edge of a pair, and loops, as curves', async () => {
        await flushFrames(1);
        g.link(1, 'again', 0); // 0 → 1 exists: lane 1
        g.link(3, 'self', 3);  // a loop
        gpu.draws = [];
        await flushFrames(1);
        expect(gpu.draws).toEqual([[6, 11], [CURVE, 2], [6, 10]]);
        expect(curves()).toEqual([[1 | (1 << 26), 0], [3, 3]]);
        expect(gpu.errors).toEqual([]);
    });

    it('keeps the curve list up to date incrementally', async () => {
        const [again] = g.link(1, 'again', 0);
        const [loop] = g.link(3, 'self', 3);
        const [third] = g.link(0, 'third', 1);
        await flushFrames(1);
        expect(curves()).toHaveLength(3);
        g.unlink(again); // swap-removed: the last one moves in
        await flushFrames(1);
        expect(curves()).toEqual([[0 | (2 << 26), 1], [3, 3]]);
        g.unput(3); // the loop goes with its node
        await flushFrames(1);
        expect(curves()).toEqual([[0 | (2 << 26), 1]]);
        g.unlink(third);
        gpu.draws = [];
        await flushFrames(1);
        expect(curves()).toEqual([]);
        expect(gpu.draws.some(([v]) => v === CURVE)).toBe(false);
        expect(g.edge(loop)).toBeNull();
        expect(gpu.errors).toEqual([]);
    });

    it('selects curved edges too', async () => {
        const [again] = g.link(1, 'again', 0);
        await flushFrames(1);
        g.selectEdges(again);
        await flushFrames(1);
        const r = (g as unknown as { renderer: { curveData: Uint32Array } }).renderer;
        expect(r.curveData[2] >>> 24).toBe(0x81); // live | selected
        g.clearSelection();
        await flushFrames(1);
        expect(r.curveData[2] >>> 24).toBe(0x80);
    });
});

describe('Renderer: arrowheads', () => {
    it('adds a triangle per edge when on (and costs nothing when off)', async () => {
        g.link(2, 'again', 1);
        g.link(4, 'self', 4);
        await flushFrames(1);
        expect(gpu.draws.slice(-3)).toEqual([[6, 11], [6 * 16, 2], [6, 10]]);
        gpu.draws = [];
        expect(await framesDrawn(1, () => g.setArrows(true))).toBe(1);
        expect(gpu.draws).toEqual([[9, 11], [6 * 16 + 3, 2], [6, 10]]);
    });

    it('takes the arrows option', async () => {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, arrows: true });
        h.link(h.put('n'), 'e', h.put('n'));
        await h.init();
        await flushFrames(1);
        expect(gpu.draws).toContainEqual([9, 1]);
        h.destroy();
        c.remove();
    });
});

describe('Renderer: hidden nodes and edges', () => {
    const renderer = () => g as unknown as { renderer: { nodeFlags: Uint32Array; visibleEdges: number; curveCount: number; edgeData: Uint32Array } };

    it("doesn't draw hidden nodes, or their edges", async () => {
        await flushFrames(1);
        g.setVisible(3, false); // edges 2-3 and 3-4 go too
        await flushFrames(1);
        const r = renderer().renderer;
        expect(r.nodeFlags[3] & 2).toBe(2);
        expect(r.nodeFlags[4] & 2).toBe(0);
        expect(r.visibleEdges).toBe(7);
        expect(r.edgeData[2 * 4 + 2] >>> 24).toBe(0); // edge 2 (2→3): not drawn
        g.setVisible(3, true);
        await flushFrames(1);
        expect(r.nodeFlags[3] & 2).toBe(0);
        expect(r.visibleEdges).toBe(9);
        expect(gpu.errors).toEqual([]);
    });

    it('hides edges, curved ones too', async () => {
        const [again] = g.link(1, 'again', 0);
        await flushFrames(1);
        const r = renderer().renderer;
        expect(r.curveCount).toBe(1);
        g.setEdgesVisible([0, again], false);
        await flushFrames(1);
        expect(r.curveCount).toBe(0);
        expect(r.visibleEdges).toBe(8);
        g.showAll();
        await flushFrames(1);
        expect(r.curveCount).toBe(1);
        expect(r.visibleEdges).toBe(10);
    });

    it('keeps selection and hidden flags apart', async () => {
        g.selectNodes([3]);
        g.setVisible(3, false);
        await flushFrames(1);
        const r = renderer().renderer;
        expect(r.nodeFlags[3]).toBe(3);
        g.clearSelection();
        await flushFrames(1);
        expect(r.nodeFlags[3]).toBe(2);
    });
});

describe('Renderer: hover and highlight', () => {
    type R = { nodeFlags: Uint32Array; edgeData: Uint32Array; gpuSelection: FakeBuffer; nodeUniformBuffer: FakeBuffer; edgeUniformBuffer: FakeBuffer };
    const renderer = () => (g as unknown as { renderer: R }).renderer;
    const controls = () => (g as unknown as { controls: { emit(type: string, target: unknown): void } }).controls;

    it('rings the hovered node, uploading just its flags', async () => {
        await flushFrames(1);
        gpu.writes = [];
        controls().emit('node:hover', g.what(4));
        await flushFrames(1);
        expect(renderer().nodeFlags[4] & 4).toBe(4);
        const flagWrites = gpu.writes.filter((w) => w.buffer === renderer().gpuSelection);
        expect(flagWrites.map((w) => w.bytes)).toEqual([4]);
        controls().emit('node:hoverout', g.what(4));
        await flushFrames(1);
        expect(renderer().nodeFlags[4] & 4).toBe(0);
    });

    it('highlights nodes and the edges among them, dimming the rest', async () => {
        await flushFrames(1);
        g.highlight([2, 3, 4]);
        await flushFrames(1);
        const r = renderer();
        expect([1, 2, 3, 4, 5].map((i) => r.nodeFlags[i] & 8)).toEqual([0, 8, 8, 8, 0]);
        // Edges 2→3 and 3→4: highlighted (0x80 | 2); 1→2 isn't
        expect([1, 2, 3].map((e) => r.edgeData[e * 4 + 2] >>> 24)).toEqual([0x80, 0x82, 0x82]);
        // dim on, in both shaders' uniforms
        expect(new Float32Array(r.nodeUniformBuffer.data)[16]).toBe(1);
        expect(new Float32Array(r.edgeUniformBuffer.data)[18]).toBe(1);

        g.clearHighlight();
        await flushFrames(1);
        expect(r.nodeFlags[3] & 8).toBe(0);
        expect(r.edgeData[2 * 4 + 2] >>> 24).toBe(0x80);
        expect(new Float32Array(r.nodeUniformBuffer.data)[16]).toBe(0);
        expect(gpu.errors).toEqual([]);
    });

    it('takes explicit edges, and neighborhoods', async () => {
        g.highlight([0], [5]);
        await flushFrames(1);
        const r = renderer();
        expect(r.edgeData[5 * 4 + 2] >>> 24).toBe(0x82);
        expect(r.edgeData[0 * 4 + 2] >>> 24).toBe(0x80);
        g.highlightNeighbors(5);
        await flushFrames(1);
        expect([3, 4, 5, 6, 7].map((i) => r.nodeFlags[i] & 8)).toEqual([0, 8, 8, 8, 0]);
        expect([4, 5].map((e) => r.edgeData[e * 4 + 2] >>> 24)).toEqual([0x82, 0x82]);
        expect(r.edgeData[5 * 4 + 2] >>> 24).toBe(0x82); // 5→6 still (now as a neighbor edge)
    });

    it('forgets removed nodes', async () => {
        g.highlight([3, 4]);
        controls().emit('node:hover', g.what(3));
        g.unput(3);
        const id = g.put('n', { name: 'reused' }); // slot 3 again
        await flushFrames(1);
        expect(renderer().nodeFlags[id % (1 << 26)] & (4 | 8)).toBe(0);
    });
});

describe('Renderer: edge styles', () => {
    it('uploads the style word with the edge, and patches it on change', async () => {
        await flushFrames(1);
        const r = (g as unknown as { renderer: { edgeData: Uint32Array } }).renderer;
        expect(r.edgeData[2 * 4 + 3]).toBe(0);
        const before = gpu.writes.length;
        g.updateEdge(2, { width: 3, dash: 'dashed', opacity: 1 });
        await flushFrames(1);
        expect(r.edgeData[2 * 4 + 3]).toBe((48 | (255 << 16) | (1 << 24)) >>> 0);
        expect(gpu.writes.slice(before).filter((w) => w.bytes === 16)).toHaveLength(1);
        expect(gpu.errors).toEqual([]);
    });

    it('takes styles in link()', async () => {
        const [id] = g.link(0, 'dashed', 5, {}, { dash: 'dash-dot', width: 1 });
        expect(g.edge(id)).toMatchObject({ dash: 'dash-dot', width: 1 });
    });
});

describe('Renderer: node styles', () => {
    it('packs shape and border into the node style words', async () => {
        await flushFrames(1);
        g.update(4, { shape: 'diamond', borderWidth: 2, borderColor: [0, 1, 0, 1] });
        await flushFrames(1);
        const data = (g as unknown as { renderer: { nodeStyleData: Uint32Array } }).renderer.nodeStyleData;
        expect(data[4 * 2] & 7).toBe(2);                         // diamond
        expect((data[4 * 2] >>> 3) & 0x1FFF).toBe(2 * 4 + 1);    // 2 px
        expect(data[4 * 2 + 1]).toBe((0xFF << 8 | 0xFF << 24) >>> 0); // green, opaque
        expect(data[3 * 2]).toBe(0);
        expect(gpu.errors).toEqual([]);
    });
});

describe('Renderer: culling', () => {
    async function culled(culling: boolean | 'auto') {
        await flushFrames(1); // (the shared graph's first frame)
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, culling });
        for (let i = 0; i < 10; i++) h.put('n');
        for (let i = 1; i < 10; i++) h.link(i - 1, 'e', i);
        h.link(3, 'loop', 3);
        await h.init();
        gpu.draws = [];
        gpu.indirectDraws = [];
        await flushFrames(1);
        return { h, c };
    }

    it('draws through the culling pass: indirect draws of the visible lists', async () => {
        const { h, c } = await culled(true);
        expect(gpu.entryPoints).toEqual(expect.arrayContaining(['cs_mark_nodes', 'cs_mark_edges', 'cs_mark_curves', 'cs_scan', 'cs_scatter']));
        expect(gpu.draws).toEqual([]);
        // Straight edges, curves, nodes: their draw arguments, 256 bytes apart
        expect(gpu.indirectDraws.map((d) => d.offset)).toEqual([256, 512, 0]);
        const args = new Uint32Array(gpu.indirectDraws[0].buffer.data);
        expect([args[0], args[64], args[128]]).toEqual([6, 6, 6 * 16]); // vertex counts (instance counts: the pass's)
        expect(gpu.errors).toEqual([]);
        h.destroy();
        c.remove();
    });

    it("doesn't cull small graphs by default ('auto')", async () => {
        const { h, c } = await culled('auto');
        expect(gpu.indirectDraws).toEqual([]);
        expect(gpu.draws).toEqual([[6, 10], [6 * 16, 1], [6, 10]]); // (the loop's slot too: skipped in the shader)
        h.destroy();
        c.remove();
    });
});

describe('Renderer: edge density', () => {
    async function drawn(edgeDensity?: boolean | 'auto') {
        await flushFrames(1); // (the shared graph's first frame)
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, edgeDensity, culling: false });
        for (let i = 0; i < 10; i++) h.put('n');
        for (let i = 1; i < 10; i++) h.link(i - 1, 'e', i);
        h.link(3, 'loop', 3);
        await h.init();
        gpu.draws = [];
        await flushFrames(1);
        return { h, c };
    }

    it('adds the edges up in a pass of their own, then tone-maps them under the nodes', async () => {
        const { h, c } = await drawn(true);
        // Density pass: straight edges, curves; main pass: one triangle, nodes
        expect(gpu.draws).toEqual([[6, 10], [6 * 16, 1], [3, 1], [6, 10]]);
        expect(gpu.errors).toEqual([]);

        // Off at runtime: the edges are drawn as usual again
        gpu.draws = [];
        h.setEdgeDensity(false);
        await flushFrames(1);
        expect(gpu.draws).toEqual([[6, 10], [6 * 16, 1], [6, 10]]);
        h.destroy();
        c.remove();
    });

    it("is off by default, and 'auto' leaves small graphs alone", async () => {
        for (const mode of [undefined, 'auto'] as const) {
            const { h, c } = await drawn(mode);
            expect(gpu.draws).toEqual([[6, 10], [6 * 16, 1], [6, 10]]);
            h.destroy();
            c.remove();
        }
    });
});

describe('Renderer: GPU labels', () => {
    /** A 2D context for the glyph atlas: every glyph a 10 px wide block */
    function stubGlyphCanvas() {
        vi.stubGlobal('OffscreenCanvas', class {
            getContext() {
                return {
                    font: '', fillStyle: '', textAlign: '', textBaseline: '',
                    measureText: () => ({ width: 10 }),
                    clearRect() {}, fillText() {},
                    getImageData: (_x: number, _y: number, w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4).fill(255) }),
                };
            }
        });
    }

    it('draws a quad per glyph (+ an ellipsis per label), over the nodes', async () => {
        stubGlyphCanvas();
        g.setLabelOptions({ gpu: true });
        await flushFrames(1);
        gpu.draws = [];
        g.requestRender();
        await flushFrames(1);
        // 9 edge labels "e" (1 glyph each, no ellipsis), then 10 node
        // labels "n0".."n9" (2 glyphs + an ellipsis each) on top
        expect(gpu.draws.slice(-2)).toEqual([[6, 9], [6, 30]]);
        expect(gpu.errors).toEqual([]);
    });

    it('rebuilds when label text changes, not every frame', async () => {
        stubGlyphCanvas();
        g.setLabelOptions({ gpu: true });
        await flushFrames(1);
        const build = vi.spyOn((g as unknown as { renderer: { buildGlyphs: () => void } }).renderer, 'buildGlyphs');
        g.setView(0.1, 0, 1.2);
        await flushFrames(2);
        expect(build).not.toHaveBeenCalled(); // camera moves: nothing rebuilt
        g.update(0, { properties: { name: 'n10' } });
        await flushFrames(1);
        expect(build).toHaveBeenCalledOnce();
        expect(gpu.draws.at(-1)).toEqual([6, 31]);
    });

    it('edge labels: off with labels.edges false', async () => {
        stubGlyphCanvas();
        g.setLabelOptions({ gpu: true, edges: false });
        await flushFrames(1);
        gpu.draws = [];
        g.requestRender();
        await flushFrames(1);
        expect(gpu.draws).toEqual([[6, 9], [6, 10], [6, 30]]); // edges, nodes, node labels
    });

    it('off (default): no label draws', async () => {
        stubGlyphCanvas();
        gpu.draws = [];
        g.requestRender();
        await flushFrames(1);
        expect(gpu.draws).toEqual([[6, 9], [6, 10]]); // edges, nodes
    });
});

describe('Renderer: layout.engine', () => {
    async function start(nodes: number, opts?: Parameters<GraphGPU['startLayout']>[0], engine?: 'auto' | 'cpu' | 'gpu') {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, layout: engine ? { engine } : undefined });
        await h.init();
        for (let i = 0; i < nodes; i++) h.put('n', {}, { x: i % 100, y: Math.floor(i / 100) });
        const started: { gpu: boolean }[] = [];
        h.on('layout:start', (e) => started.push(e.target as { gpu: boolean }));
        h.startLayout(opts);
        await flushFrames(1);
        h.stopLayout();
        h.destroy();
        c.remove();
        return started.map((e) => e.gpu);
    }

    it("'auto' runs big graphs on the GPU, small ones on the CPU", async () => {
        expect(await start(6000)).toEqual([true]);
        expect(await start(100)).toEqual([false]);
    });

    it('can be forced either way', async () => {
        expect(await start(100, undefined, 'gpu')).toEqual([true]);
        expect(await start(6000, undefined, 'cpu')).toEqual([false]);
        expect(await start(6000, { engine: 'cpu' })).toEqual([false]);
    });

    it('keeps CPU-only settings on the CPU', async () => {
        expect(await start(6000, { barnesHutTheta: 0.5 })).toEqual([false]);
        expect(await start(6000, { useWorker: false })).toEqual([false]);
    });
});

describe('Renderer: GPU picking', () => {
    it('renders ids around the point and reads one texel back', async () => {
        await flushFrames(1);
        const before = gpu.renderPasses;
        expect(await g.pickAt(100, 100)).toBeNull(); // (the fake target holds nothing)
        expect(gpu.renderPasses).toBe(before + 1);
        expect(gpu.errors).toEqual([]);
    });

    it('hovers through it while the GPU layout runs', async () => {
        await flushFrames(1);
        const r = (g as unknown as { renderer: { pick: (x: number, y: number) => Promise<unknown> } }).renderer;
        const pick = vi.spyOn(r, 'pick').mockResolvedValue({ type: 'node', slot: 4 });
        const hovers: { id: number; x?: number }[] = [];
        g.on('node:hover', (e) => hovers.push({ id: (e.target as { id: number }).id, x: e.x }));
        canvas.dispatchEvent(new PointerEvent('pointermove', { clientX: 10, clientY: 10, pointerType: 'mouse' }));
        expect(pick).not.toHaveBeenCalled(); // no GPU layout: CPU picking
        await g.startGPULayout({ maxIterations: 1000 });
        canvas.dispatchEvent(new PointerEvent('pointermove', { clientX: 20, clientY: 30, pointerType: 'mouse' }));
        await new Promise((resolve) => setTimeout(resolve, 0));
        expect(pick).toHaveBeenCalledWith(20, 30);
        expect(hovers).toEqual([{ id: 4, x: 20 }]);
        g.stopLayout();
    });
});

describe('Renderer: GPU queries', () => {
    it('fits the view to the GPU bounds while the GPU layout runs', async () => {
        await flushFrames(1);
        const r = (g as unknown as { renderer: { nodeBounds: () => Promise<unknown> } }).renderer;
        const bounds = vi.spyOn(r, 'nodeBounds').mockResolvedValue([10, 10, 12, 12]);
        await g.fitView(0);
        expect(bounds).not.toHaveBeenCalled(); // no GPU layout: CPU positions
        await g.startGPULayout({ maxIterations: 1000 });
        await g.fitView(0);
        expect(bounds).toHaveBeenCalledTimes(1);
        expect(g.getView().x).toBeCloseTo(11);
        expect(g.getView().y).toBeCloseTo(11);
        g.stopLayout();
    });
});

describe('Renderer: layout.type', () => {
    async function withLayout(type: 'force' | 'circular' | 'none' | undefined, setup?: (h: GraphGPU) => void) {
        const c = document.createElement('canvas');
        document.body.appendChild(c);
        installFakeWebGPU(c);
        const h = new GraphGPU({ canvas: c, layout: type ? { type } : undefined });
        const started = vi.fn();
        h.on('layout:start', started);
        await h.init();
        setup?.(h);
        for (let i = 0; i < 12; i++) h.put('n', { name: `n${i}` });
        await flushFrames(2);
        return { h, c, started };
    }

    it('starts the configured layout once nodes are added after init()', async () => {
        const { h, c, started } = await withLayout('force');
        expect(started).toHaveBeenCalledOnce();
        h.put('n');
        await flushFrames(2);
        expect(started).toHaveBeenCalledOnce(); // only once
        h.destroy();
        c.remove();
    });

    it('applies static layouts', async () => {
        const { h, c } = await withLayout('circular');
        const r = Math.hypot(h.positions[0], h.positions[1]);
        expect(r).toBeGreaterThan(0);
        expect(Math.hypot(h.positions[6], h.positions[7])).toBeCloseTo(r);
        h.destroy();
        c.remove();
    });

    it('does nothing without a type, or with none', async () => {
        for (const type of [undefined, 'none'] as const) {
            const { h, c, started } = await withLayout(type);
            expect(started).not.toHaveBeenCalled();
            h.destroy();
            c.remove();
        }
    });

    it('steps aside when a layout is chosen explicitly', async () => {
        const { h, c, started } = await withLayout('force', (h) => h.applyLayout('grid'));
        expect(started).not.toHaveBeenCalled();
        h.destroy();
        c.remove();
    });
});
