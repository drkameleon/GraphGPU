// @vitest-environment happy-dom
// ============================================================
// graphGPU - Memory goes back down (#103)
// ============================================================

import { describe, it, expect, vi, afterEach } from 'vitest';
import { GraphGPU } from '../src/index';
import { Graph } from '../src/core/Graph';
import { installFakeWebGPU, installFakeFrames, flushFrames } from './fake-gpu';

describe('Graph: clear() gives the memory back', () => {
    it('goes back to the initial capacity', () => {
        const g = new Graph({ maxNodes: 64, maxEdges: 64 });
        for (let i = 0; i < 10_000; i++) g.addNode({ tag: 'n' });
        for (let i = 1; i < 10_000; i++) g.addEdge({ tag: 'e', source: i - 1, target: i });
        expect(g.positions.length).toBeGreaterThanOrEqual(20_000);
        g.clear();
        expect(g.positions.length).toBe(128);
        expect(g.sizes.length).toBe(64);
        expect(g.edgeIndices.length).toBe(128);
        expect(g.positions.every((v) => v === 0)).toBe(true);

        // And works as before
        const a = g.addNode({ tag: 'n', x: 1, y: 2 });
        const b = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: a, target: b });
        expect(g.numNodes).toBe(2);
        expect([g.positions[0], g.positions[1]]).toEqual([1, 2]);
    });

    it("never hands out an id from before clear(), even in slots that were let go", () => {
        const g = new Graph({ maxNodes: 4, maxEdges: 4 });
        const before: number[] = [];
        for (let i = 0; i < 100; i++) before.push(g.nodeHandle(g.addNode({ tag: 'n' })));
        const edgesBefore = [g.edgeHandle(g.addEdge({ tag: 'e', source: 0, target: 1 }))];
        g.clear();
        g.clear(); // (twice: still past them)
        const after: number[] = [];
        for (let i = 0; i < 100; i++) after.push(g.nodeHandle(g.addNode({ tag: 'n' })));
        const edgesAfter = [g.edgeHandle(g.addEdge({ tag: 'e', source: 0, target: 1 }))];
        expect(after.filter((id) => before.includes(id))).toEqual([]);
        expect(edgesAfter.filter((id) => edgesBefore.includes(id))).toEqual([]);
        // Old ids don't resolve
        expect(before.every((id) => g.nodeSlot(id) < 0)).toBe(true);
    });
});

describe('Renderer: buffers shrink', () => {
    let canvas: HTMLCanvasElement;
    let g: GraphGPU;

    afterEach(() => {
        g.destroy();
        canvas.remove();
        vi.unstubAllGlobals();
    });

    it('after a big graph is cleared', async () => {
        canvas = document.createElement('canvas');
        document.body.appendChild(canvas);
        installFakeWebGPU(canvas);
        installFakeFrames();
        g = new GraphGPU({ canvas, pixelRatio: 1 });
        expect(await g.init()).toBe(true);
        const r = (g as unknown as { renderer: { gpuNodeCapacity: number; gpuEdgeCapacity: number; edgeData: Uint32Array } }).renderer;

        for (let i = 0; i < 20_000; i++) g.put('n', {});
        for (let i = 1; i < 20_000; i++) g.link(i - 1, 'e', i);
        await flushFrames(1);
        expect(r.gpuNodeCapacity).toBeGreaterThanOrEqual(20_000);
        expect(r.gpuEdgeCapacity).toBeGreaterThanOrEqual(20_000);

        g.clear();
        const ids = Array.from({ length: 10 }, () => g.put('n', {}));
        g.link(ids[0], 'e', ids[1]);
        await flushFrames(1);
        expect(r.gpuNodeCapacity).toBe(256);
        expect(r.gpuEdgeCapacity).toBe(512);
        expect(r.edgeData.length).toBeLessThan(20_000);
        expect(g.nodeCount).toBe(10);

        // Grows again as needed
        for (let i = 0; i < 1000; i++) g.put('n', {});
        await flushFrames(1);
        expect(r.gpuNodeCapacity).toBeGreaterThanOrEqual(1010);
    });
});
