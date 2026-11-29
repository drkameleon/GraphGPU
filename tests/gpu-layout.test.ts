// ============================================================
// graphGPU - GPUForceLayout lifecycle tests (fake GPU device)
// ============================================================

import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { Graph } from '../src/core/Graph';
import { GPUForceLayout, buildAdjacency } from '../src/layout/GPUForceLayout';
import { randomGraph } from './helpers';
import {
    gpu, fakeDevice, releaseMaps,
    installFakeWebGPU, installFakeFrames, flushFrames, pendingFrames,
} from './fake-gpu';

beforeEach(() => {
    installFakeWebGPU();
    installFakeFrames();
});

afterEach(() => {
    vi.unstubAllGlobals();
});

// -----------------------------------------------------------
// Tests
// -----------------------------------------------------------

describe('GPUForceLayout', () => {
    it('never lets an unset option override a default', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const layout = new GPUForceLayout(fakeDevice(), g, { damping: undefined, gravity: 0 } as object);
        const config = (layout as unknown as { config: Record<string, unknown> }).config;
        expect(config.damping).toBe(0.18);
        expect(config.centralGravity).toBe(0);
        layout.destroy();
    });

    it('reads positions back after stepping', async () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0.5, y: -0.5 });
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1 });

        await layout.step(2);
        expect(g.positions[0]).toBeCloseTo(2.5);
        expect(g.positions[1]).toBeCloseTo(1.5);
        expect(gpu.errors).toEqual([]);
        layout.destroy();
    });

    it('picks up nodes added while running, without out-of-range copies', async () => {
        const g = randomGraph(10, 10);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1 });
        await layout.start();

        for (let i = 0; i < 200; i++) g.addNode({ tag: 'late', x: 0, y: 0 });
        g.addEdge({ tag: 'e', source: 0, target: 150 });
        await flushFrames(2);

        expect(gpu.errors).toEqual([]);
        // The new nodes were uploaded and stepped too
        expect(g.positions[150 * 2]).toBeGreaterThan(0);
        layout.destroy();
    });

    it('drops a readback that finishes after stop()', async () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1 });

        gpu.holdMaps = true;
        const started = layout.start();
        layout.stop();

        // The user moves the node meanwhile
        g.setNodePosition(0, 0.25, 0.25);
        releaseMaps();
        await started;

        expect(g.positions[0]).toBeCloseTo(0.25);
        layout.destroy();
    });

    it('survives destroy() during a pending readback', async () => {
        const g = randomGraph(20, 20);
        const before = g.positions.slice(0, 40);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1 });

        gpu.holdMaps = true;
        const started = layout.start();
        layout.destroy();

        // Must resolve, not reject (an unhandled rejection fails the run)
        await expect(started).resolves.toBeUndefined();
        expect(Array.from(g.positions.subarray(0, 40))).toEqual(Array.from(before));
        expect(pendingFrames()).toBe(0);
    });

    it('runs a single loop after stop() + start()', async () => {
        const g = randomGraph(20, 20);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1, maxIterations: 1000 });
        await layout.start();
        layout.stop();
        await layout.start();
        await flushFrames(3);
        expect(pendingFrames()).toBe(1);
        expect(layout.isRunning()).toBe(true);
        layout.destroy();
        expect(pendingFrames()).toBe(0);
    });

    it('stops by itself at maxIterations', async () => {
        const g = randomGraph(20, 20);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 2, maxIterations: 6 });
        await layout.start();
        await flushFrames(10);
        expect(layout.isRunning()).toBe(false);
        layout.destroy();
    });

    it('re-uploads just the springs when an edge weight changes', async () => {
        const g = randomGraph(20, 20);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1, maxIterations: 1000, minVelocity: 0 });
        await layout.start();
        await flushFrames(1);
        const inner = layout as unknown as { uploadAdjacency: () => void; uploadData: () => void };
        const springs = vi.spyOn(inner, 'uploadAdjacency');
        const all = vi.spyOn(inner, 'uploadData');

        await flushFrames(2);
        expect(springs).not.toHaveBeenCalled();
        g.setEdgeWeight(0, 3);
        await flushFrames(2);
        expect(springs).toHaveBeenCalledTimes(1);
        expect(all).not.toHaveBeenCalled();
        expect(gpu.errors).toEqual([]);
        layout.destroy();
    });

    it('does nothing once destroyed', async () => {
        const g = randomGraph(5, 5);
        const layout = new GPUForceLayout(fakeDevice(), g);
        layout.destroy();
        await layout.start();
        await layout.step(3);
        expect(layout.isRunning()).toBe(false);
        expect(pendingFrames()).toBe(0);
    });
});

/** buildAdjacency, with the neighbor ids and spring factors split out */
function adjacency(g: Graph, n = g.nodeSlots, influence?: number) {
    const { offsets, springs } = buildAdjacency(g, n, g.edgeSlots, influence);
    const factors = new Float32Array(springs.buffer);
    const neighbors = springs.filter((_, k) => k % 2 === 0);
    return { offsets, neighbors, factors: factors.filter((_, k) => k % 2 === 1) };
}

describe('buildAdjacency', () => {
    const lists = (g: Graph) => {
        const { offsets, neighbors } = adjacency(g);
        return Array.from({ length: g.nodeSlots }, (_, i) =>
            Array.from(neighbors.subarray(offsets[i], offsets[i + 1])).sort((a, b) => a - b));
    };

    it('lists every edge under both endpoints', () => {
        const g = new Graph();
        for (let i = 0; i < 4; i++) g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: 0, target: 1 });
        g.addEdge({ tag: 'e', source: 0, target: 2 });
        g.addEdge({ tag: 'e', source: 3, target: 0 });
        expect(lists(g)).toEqual([[1, 2, 3], [0], [0], [0]]);
    });

    it('keeps parallel edges (each one is a spring)', () => {
        const g = new Graph();
        g.addNode({ tag: 'n' });
        g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: 0, target: 1 });
        g.addEdge({ tag: 'e', source: 1, target: 0 });
        expect(lists(g)).toEqual([[1, 1], [0, 0]]);
    });

    it('skips removed edges, self-loops and out-of-range endpoints', () => {
        const g = new Graph();
        for (let i = 0; i < 3; i++) g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'e', source: 0, target: 1 });
        g.addEdge({ tag: 'e', source: 2, target: 2 });
        g.addEdge({ tag: 'e', source: 1, target: 2 });
        g.removeEdge(e);
        expect(lists(g)).toEqual([[], [2], [1]]);

        const { offsets } = adjacency(g, 2);
        expect(Array.from(offsets)).toEqual([0, 0, 0]);
    });

    it('handles a large random graph consistently', () => {
        const g = randomGraph(500, 2000, 3);
        const { offsets, neighbors } = adjacency(g);
        let selfLoops = 0;
        for (const id of g.activeEdgeIds()) {
            if (g.edgeIndices[id * 2] === g.edgeIndices[id * 2 + 1]) selfLoops++;
        }
        expect(neighbors.length).toBe((2000 - selfLoops) * 2);
        expect(offsets[500]).toBe(neighbors.length);
        for (let i = 0; i < 500; i++) expect(offsets[i + 1]).toBeGreaterThanOrEqual(offsets[i]);
    });

    it("stores each spring's strength factor from the edge weight, on both ends", () => {
        const g = new Graph();
        for (let i = 0; i < 4; i++) g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: 0, target: 1 });              // default weight 1
        g.addEdge({ tag: 'e', source: 0, target: 2, weight: 4 });
        g.addEdge({ tag: 'e', source: 3, target: 0, weight: 0 });   // no spring
        g.addEdge({ tag: 'e', source: 1, target: 2, weight: 1e6 }); // capped
        const factorOf = (influence?: number) => {
            const { offsets, neighbors, factors } = adjacency(g, g.nodeSlots, influence);
            const out: Record<string, number> = {};
            for (let i = 0; i < 4; i++) {
                for (let k = offsets[i]; k < offsets[i + 1]; k++) out[`${i}-${neighbors[k]}`] = factors[k];
            }
            return out;
        };
        expect(factorOf()).toEqual({ '0-1': 1, '1-0': 1, '0-2': 4, '2-0': 4, '0-3': 0, '3-0': 0, '1-2': 50, '2-1': 50 });
        expect(factorOf(0.5)['0-2']).toBe(2);
        expect(Object.values(factorOf(0)).every((f) => f === 1)).toBe(true);
    });
});

describe('GPUForceLayout: approximated repulsion', () => {
    it("'auto' uses Barnes-Hut only for large graphs", async () => {
        const small = new GPUForceLayout(fakeDevice(), randomGraph(1000, 1000), { stepsPerFrame: 1 });
        await small.step(1);
        expect(gpu.dispatches.some((d) => d.entryPoint === 'cs_tree_forces')).toBe(false);
        small.destroy();

        const large = new GPUForceLayout(fakeDevice(), randomGraph(20000, 20000), { stepsPerFrame: 1 });
        await large.step(1);
        expect(gpu.dispatches.some((d) => d.entryPoint === 'cs_tree_forces')).toBe(true);
        large.destroy();
    });

    it('builds the tree bottom-up, level by level', async () => {
        // 20k nodes: 256 leaves per side (2^8): levels 7 .. 1 above them
        const layout = new GPUForceLayout(fakeDevice(), randomGraph(20000, 100), { stepsPerFrame: 1 });
        await layout.step(1);
        const reduce = gpu.dispatches.filter((d) => d.entryPoint === 'cs_tree_reduce');
        expect(reduce.map((d) => d.x)).toEqual([7, 6, 5, 4, 3, 2, 1].map((l) => Math.ceil(4 ** l / 64)));
        expect(gpu.errors).toEqual([]);
        layout.destroy();
    });

    it("'grid' keeps the uniform grid", async () => {
        const layout = new GPUForceLayout(fakeDevice(), randomGraph(20000, 100), { stepsPerFrame: 1, approximateRepulsion: 'grid' });
        await layout.step(1);
        expect(gpu.dispatches.some((d) => d.entryPoint === 'cs_grid_forces')).toBe(true);
        expect(gpu.dispatches.some((d) => d.entryPoint === 'cs_tree_forces')).toBe(false);
        layout.destroy();
    });

    it('steps and grows without out-of-range writes', async () => {
        const g = randomGraph(500, 500);
        const x0 = g.positions[0];
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1, approximateRepulsion: true, maxIterations: 1000 });
        await layout.start();
        await flushFrames(2);
        for (let i = 0; i < 3000; i++) g.addNode({ tag: 'late', x: 0, y: 0 });
        await flushFrames(3);
        expect(gpu.errors).toEqual([]);
        expect(g.positions[0]).toBeGreaterThan(x0);
        layout.destroy();
    });

    it('can be turned off explicitly', async () => {
        const layout = new GPUForceLayout(fakeDevice(), randomGraph(20000, 100), { approximateRepulsion: false });
        await layout.step(1);
        expect(gpu.entryPoints).not.toContain('cs_grid_forces');
        layout.destroy();
    });
});

describe('GPUForceLayout: settling', () => {
    it('stops by itself once nodes stop moving', async () => {
        gpu.stepDelta = 0; // the fake compute leaves positions alone
        const g = randomGraph(20, 20);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1, maxIterations: 100000 });
        await layout.start();
        await flushFrames(10);
        expect(layout.isRunning()).toBe(false);
        layout.destroy();
    });

    it('keeps running while nodes move', async () => {
        const g = randomGraph(20, 20);
        const layout = new GPUForceLayout(fakeDevice(), g, { stepsPerFrame: 1, maxIterations: 100000 });
        await layout.start();
        await flushFrames(10);
        expect(layout.isRunning()).toBe(true);
        layout.destroy();
    });
});
