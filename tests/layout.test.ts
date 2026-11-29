// ============================================================
// graphGPU - ForceLayout tests
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { Graph } from '../src/core/Graph';
import { ForceLayout } from '../src/layout/ForceLayout';
import { randomGraph, nodeDistance } from './helpers';

// -----------------------------------------------------------
// Manual requestAnimationFrame, so loops can be stepped
// -----------------------------------------------------------

let frames = new Map<number, FrameRequestCallback>();
let nextFrameId = 1;

function flushFrames(count: number): void {
    for (let i = 0; i < count && frames.size > 0; i++) {
        const pending = [...frames.values()];
        frames = new Map();
        for (const cb of pending) cb(0);
    }
}

beforeEach(() => {
    frames = new Map();
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
        const id = nextFrameId++;
        frames.set(id, cb);
        return id;
    });
    vi.stubGlobal('cancelAnimationFrame', (id: number) => { frames.delete(id); });
});

afterEach(() => {
    vi.unstubAllGlobals();
});

// -----------------------------------------------------------
// Physics
// -----------------------------------------------------------

describe('ForceLayout: physics', () => {
    it('does nothing on an empty graph', () => {
        const layout = new ForceLayout(new Graph(), { type: 'force' });
        expect(layout.step(10)).toBe(0);
    });

    it('pushes unconnected nodes apart', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: -0.01, y: 0 });
        const b = g.addNode({ tag: 'n', x: 0.01, y: 0 });
        const before = nodeDistance(g, a, b);

        new ForceLayout(g, { type: 'force', centralGravity: 0 }).step(20);
        expect(nodeDistance(g, a, b)).toBeGreaterThan(before);
    });

    it('pulls connected nodes together', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: -0.9, y: 0 });
        const b = g.addNode({ tag: 'n', x: 0.9, y: 0 });
        g.addEdge({ tag: 'e', source: a, target: b });
        const before = nodeDistance(g, a, b);

        new ForceLayout(g, { type: 'force', gravitationalConstant: 0, centralGravity: 0 }).step(50);
        expect(nodeDistance(g, a, b)).toBeLessThan(before);
    });

    it('does not stop mid-oscillation', () => {
        // Default minVelocity: a single calm tick at a turning point used to stop it early
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: -0.9, y: 0 });
        const b = g.addNode({ tag: 'n', x: 0.9, y: 0 });
        g.addEdge({ tag: 'e', source: a, target: b });

        new ForceLayout(g, {
            type: 'force', gravitationalConstant: 0, centralGravity: 0, springLength: 0.4, maxIterations: 10000,
            preventOverlap: false, // default nodes (radius 0.36) would overlap at the rest length
        }).step(10000);
        expect(nodeDistance(g, a, b)).toBeCloseTo(0.4, 1);
    });

    it('relaxes springs toward their rest length', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: -0.9, y: 0 });
        const b = g.addNode({ tag: 'n', x: 0.9, y: 0 });
        g.addEdge({ tag: 'e', source: a, target: b });

        new ForceLayout(g, {
            type: 'force',
            gravitationalConstant: 0,
            centralGravity: 0,
            springLength: 0.4,
            minVelocity: 0,
            preventOverlap: false, // default nodes (radius 0.36) would overlap at the rest length
        }).step(3000);
        expect(nodeDistance(g, a, b)).toBeCloseTo(0.4, 1);
    });

    it('pulls isolated nodes toward the origin', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: 0.8, y: 0.6 });
        const before = Math.hypot(g.positions[0], g.positions[1]);

        new ForceLayout(g, { type: 'force' }).step(50);
        expect(Math.hypot(g.positions[a * 2], g.positions[a * 2 + 1])).toBeLessThan(before);
    });

    it('clamps velocity to maxVelocity', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: -0.001, y: 0 });
        g.addNode({ tag: 'n', x: 0.001, y: 0 });

        const maxVel = new ForceLayout(g, { type: 'force', maxVelocity: 0.01 }).step(1);
        // Per-axis clamp → magnitude ≤ √2 · maxVelocity
        expect(maxVel).toBeLessThanOrEqual(0.01 * Math.SQRT2 + 1e-9);
    });

    it('stops early once stable (non-animated)', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const layout = new ForceLayout(g, { type: 'force' });
        expect(layout.step(100)).toBeLessThan(0.0005);
    });

    it('keeps pinned nodes in place', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: 0.5, y: 0.5 });
        const b = g.addNode({ tag: 'n', x: -0.5, y: -0.5 });
        g.addEdge({ tag: 'e', source: a, target: b });

        const layout = new ForceLayout(g, { type: 'force' });
        layout.pin(a);
        layout.step(30);
        expect(g.positions[a * 2]).toBeCloseTo(0.5);
        expect(g.positions[a * 2 + 1]).toBeCloseTo(0.5);

        layout.unpin(a);
        layout.step(30);
        expect(g.positions[a * 2]).not.toBeCloseTo(0.5);
    });

    it('skips removed nodes and their edges', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: 0.5, y: 0 });
        const b = g.addNode({ tag: 'n', x: -0.5, y: 0 });
        const c = g.addNode({ tag: 'n', x: 0, y: 0.5 });
        g.addEdge({ tag: 'e', source: a, target: b });
        g.addEdge({ tag: 'e', source: b, target: c });
        g.removeNode(b);

        new ForceLayout(g, { type: 'force' }).step(20);
        expect(g.positions[b * 2]).toBe(0);
        expect(g.positions[b * 2 + 1]).toBe(0);
        for (const v of g.positions.subarray(0, 6)) expect(Number.isFinite(v)).toBe(true);
    });

    it('stays finite on a random graph (Barnes-Hut and brute-force)', () => {
        for (const theta of [0, 0.5]) {
            const g = randomGraph(300, 600, 11);
            new ForceLayout(g, { type: 'force', barnesHutTheta: theta }).step(100);
            for (const v of g.positions.subarray(0, 600)) {
                expect(Number.isFinite(v)).toBe(true);
            }
        }
    });

    it('separates nodes placed at the same position', () => {
        for (const theta of [0, 0.5]) {
            const g = new Graph();
            const a = g.addNode({ tag: 'n', x: 0.2, y: 0.2 });
            const b = g.addNode({ tag: 'n', x: 0.2, y: 0.2 });
            g.addNode({ tag: 'n', x: -0.4, y: 0.1 });

            expect(() => new ForceLayout(g, { type: 'force', barnesHutTheta: theta }).step(20)).not.toThrow();
            expect(nodeDistance(g, a, b)).toBeGreaterThan(0.01);
            for (const v of g.positions.subarray(0, 6)) expect(Number.isFinite(v)).toBe(true);
        }
    });

    it('marks the graph dirty after a step', () => {
        const g = randomGraph(10, 10);
        g.dirtyNodes = false;
        g.dirtyEdges = false;
        new ForceLayout(g, { type: 'force' }).step(1);
        expect(g.dirtyNodes).toBe(true);
        expect(g.dirtyEdges).toBe(true);
    });

    it('handles nodes added after construction', () => {
        const g = randomGraph(5, 5);
        const layout = new ForceLayout(g, { type: 'force' });
        for (let i = 0; i < 50; i++) g.addNode({ tag: 'late', x: i / 100, y: 0.3 });

        expect(() => layout.step(5)).not.toThrow();
        for (const v of g.positions.subarray(0, g.nodeSlots * 2)) {
            expect(Number.isFinite(v)).toBe(true);
        }
    });

    it('moves nodes added after construction', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const layout = new ForceLayout(g, { type: 'force' });
        layout.step(1);

        const late = g.addNode({ tag: 'n', x: 0.05, y: 0 });
        layout.step(10);
        expect(g.positions[late * 2]).toBeGreaterThan(0.05);
    });

    it('supports the legacy option names without breaking', () => {
        const g = randomGraph(20, 20);
        const layout = new ForceLayout(g, { type: 'force', repulsion: 1, attraction: 1, gravity: 1 });
        expect(() => layout.step(5)).not.toThrow();
    });
});

// -----------------------------------------------------------
// Run loop
// -----------------------------------------------------------

describe('ForceLayout: run loop', () => {
    it('starts, ticks and stops', () => {
        const g = randomGraph(50, 80);
        const layout = new ForceLayout(g, { type: 'force' });
        const onTick = vi.fn();
        const onStop = vi.fn();
        layout.onTick = onTick;
        layout.onStop = onStop;

        layout.start();
        expect(layout.isRunning()).toBe(true);

        flushFrames(3);
        expect(onTick).toHaveBeenCalledTimes(3);

        layout.stop();
        expect(layout.isRunning()).toBe(false);
        expect(onStop).toHaveBeenCalled();

        flushFrames(3);
        expect(onTick).toHaveBeenCalledTimes(3);
    });

    it('runs a single loop after a quick stop + start', () => {
        const g = randomGraph(20, 20);
        const layout = new ForceLayout(g, { type: 'force', minVelocity: 0 });
        const onTick = vi.fn();
        layout.onTick = onTick;

        layout.start();
        layout.stop();
        layout.start();
        flushFrames(5);
        expect(onTick).toHaveBeenCalledTimes(5);
        expect(frames.size).toBe(1);
        layout.stop();
        expect(frames.size).toBe(0);
    });

    it('only reports stop when it was running', () => {
        const layout = new ForceLayout(randomGraph(5, 5), { type: 'force' });
        const onStop = vi.fn();
        layout.onStop = onStop;
        layout.stop();
        expect(onStop).not.toHaveBeenCalled();
        layout.start();
        layout.stop();
        layout.stop();
        expect(onStop).toHaveBeenCalledTimes(1);
    });

    it('auto-stops once settled', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const layout = new ForceLayout(g, { type: 'force', maxIterations: 100000 });
        layout.start();
        flushFrames(10);
        expect(layout.isRunning()).toBe(false);
    });

    it('auto-stops at maxIterations', () => {
        const g = randomGraph(50, 80);
        const layout = new ForceLayout(g, { type: 'force', maxIterations: 9, minVelocity: 0 });
        layout.start();
        flushFrames(100);
        expect(layout.isRunning()).toBe(false);
    });

    it('never auto-stops in animated mode', () => {
        const g = randomGraph(50, 80);
        const layout = new ForceLayout(g, { type: 'force', maxIterations: 9 });
        layout.setAnimated(true);
        expect(layout.isAnimated()).toBe(true);
        expect(layout.isRunning()).toBe(true);

        flushFrames(20);
        expect(layout.isRunning()).toBe(true);
        layout.stop();
    });

    it('keeps running when nodes are added in animated mode', () => {
        const g = randomGraph(20, 30);
        const layout = new ForceLayout(g, { type: 'force' });
        layout.setAnimated(true);
        flushFrames(2);

        for (let i = 0; i < 100; i++) g.addNode({ tag: 'late', x: i / 200, y: -0.1 });
        expect(() => flushFrames(5)).not.toThrow();
        expect(layout.isRunning()).toBe(true);
        for (const v of g.positions.subarray(0, g.nodeSlots * 2)) {
            expect(Number.isFinite(v)).toBe(true);
        }
        layout.stop();
    });
});

describe('ForceLayout: frame budget', () => {
    /** Fake clock: every tick (one positions write) takes `tickMs` */
    function timedLayout(tickMs: number, frameBudget?: number) {
        const g = randomGraph(30, 40);
        const layout = new ForceLayout(g, { frameBudget, minVelocity: 0 });
        let t = 0;
        vi.spyOn(performance, 'now').mockImplementation(() => t);
        // Advance the clock once per tick: wrap the private tick
        const inner = layout as unknown as { tick: () => number };
        const tick = inner.tick.bind(layout);
        inner.tick = () => { t += tickMs; return tick(); };
        return layout;
    }

    afterEach(() => { vi.restoreAllMocks(); });

    it('runs 3 ticks a frame when they are fast', () => {
        const layout = timedLayout(1);
        layout.advance();
        expect(layout.iterations).toBe(3);
    });

    it('stops before a tick that would go past the budget', () => {
        // 1 tick: 3 ms, 2 more would make 9 > 8
        const layout = timedLayout(3);
        layout.advance();
        expect(layout.iterations).toBe(2);
    });

    it('always runs at least one tick', () => {
        const layout = timedLayout(2000);
        layout.advance();
        expect(layout.iterations).toBe(1);
        layout.advance();
        expect(layout.iterations).toBe(2);
    });

    it('takes the budget from the options', () => {
        const layout = timedLayout(3, 100);
        layout.advance();
        expect(layout.iterations).toBe(3);
        const zero = timedLayout(0.001, 0);
        zero.advance();
        expect(zero.iterations).toBe(1);
    });

    it('still finishes at maxIterations when ticks are slow', () => {
        const g = randomGraph(30, 40);
        const layout = new ForceLayout(g, { maxIterations: 4, minVelocity: 0, frameBudget: 0 });
        const results = [layout.advance(), layout.advance(), layout.advance(), layout.advance()];
        expect(results.map((r) => r.finished)).toEqual([false, false, false, true]);
    });
});

describe('ForceLayout: edge weights', () => {
    /** Two nodes, one spring of `weight`, nothing else: distance after `ticks` */
    function pair(weight: number, opts: object = {}, ticks = 1): number {
        const g = new Graph();
        g.addNode({ tag: 'n', x: -0.5, y: 0 });
        g.addNode({ tag: 'n', x: 0.5, y: 0 });
        g.addEdge({ tag: 'e', source: 0, target: 1, weight });
        const layout = new ForceLayout(g, {
            gravitationalConstant: 0, centralGravity: 0, maxVelocity: 1e9, preventOverlap: false, ...opts,
        });
        layout.step(ticks);
        return nodeDistance(g, 0, 1);
    }

    it('scales spring stiffness with the weight', () => {
        // One tick from rest: displacement ∝ force ∝ k × weight
        const pull = (w: number) => 1 - pair(w);
        expect(pull(2) / pull(1)).toBeCloseTo(2, 5);
        expect(pull(0.5) / pull(1)).toBeCloseTo(0.5, 5);
    });

    it('has no spring for a weight of 0 or less', () => {
        expect(pair(0)).toBeCloseTo(1, 6);
        expect(pair(-3)).toBeCloseTo(1, 6);
    });

    it('ignores weights with edgeWeightInfluence: 0, and takes powers of them otherwise', () => {
        const pull = (w: number, influence: number) => 1 - pair(w, { edgeWeightInfluence: influence });
        expect(pull(9, 0)).toBeCloseTo(pull(1, 0), 6);
        expect(pull(9, 0.5) / pull(1, 0.5)).toBeCloseTo(3, 5);
    });

    it('stays stable with huge weights (capped)', () => {
        const d = pair(1e9, {}, 300);
        expect(Number.isFinite(d)).toBe(true);
        // Settles near the rest length (0.2), with defaults otherwise
        expect(pair(1e9, { maxVelocity: undefined }, 600)).toBeCloseTo(0.2, 1);
    });

    it('picks up weight changes', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: -0.5, y: 0 });
        g.addNode({ tag: 'n', x: 0.5, y: 0 });
        const e = g.addEdge({ tag: 'e', source: 0, target: 1, weight: 0 });
        const layout = new ForceLayout(g, { gravitationalConstant: 0, centralGravity: 0 });
        layout.step(5);
        expect(nodeDistance(g, 0, 1)).toBeCloseTo(1, 6);
        g.setEdgeWeight(e, 1);
        layout.step(5);
        expect(nodeDistance(g, 0, 1)).toBeLessThan(0.99);
    });
});

describe('ForceLayout: degree mass', () => {
    const positionsOf = (g: Graph) => Array.from(g.positions.subarray(0, g.nodeSlots * 2));

    /** Star: hub 0 with `leaves` leaves, plus a ring of `ring` nodes elsewhere */
    function star(leaves: number): Graph {
        const g = new Graph({ seed: 4 });
        for (let i = 0; i <= leaves; i++) g.addNode({ tag: 'n' });
        for (let i = 1; i <= leaves; i++) g.addEdge({ tag: 'e', source: 0, target: i });
        return g;
    }

    function meanLeafDistance(g: Graph, leaves: number): number {
        let sum = 0;
        for (let i = 1; i <= leaves; i++) sum += nodeDistance(g, 0, i);
        return sum / leaves;
    }

    it('changes nothing when every node has the same degree', () => {
        for (const theta of [0, 0.5]) {
            const ring = (degreeMass: boolean) => {
                const g = new Graph({ seed: 2 });
                for (let i = 0; i < 30; i++) g.addNode({ tag: 'n' });
                for (let i = 0; i < 30; i++) g.addEdge({ tag: 'e', source: i, target: (i + 1) % 30 });
                new ForceLayout(g, { degreeMass, barnesHutTheta: theta, minVelocity: 0 }).step(50);
                return positionsOf(g);
            };
            const on = ring(true), off = ring(false);
            for (let k = 0; k < on.length; k++) expect(on[k]).toBeCloseTo(off[k], 5);
        }
    });

    it("spreads out a hub's neighborhood", () => {
        const settle = (degreeMass: boolean) => {
            const g = star(40);
            new ForceLayout(g, { degreeMass, maxIterations: 3000 }).step(3000);
            return meanLeafDistance(g, 40);
        };
        expect(settle(true)).toBeGreaterThan(settle(false) * 1.2);
    });

    it('agrees between Barnes-Hut and brute force', () => {
        const run = (theta: number) => {
            const g = star(30);
            for (let i = 1; i < 30; i += 3) g.addEdge({ tag: 'e', source: i, target: i + 1 });
            new ForceLayout(g, { barnesHutTheta: theta, minVelocity: 0 }).step(1);
            return positionsOf(g);
        };
        const exact = run(0), approx = run(0.05);
        for (let k = 0; k < exact.length; k++) expect(approx[k]).toBeCloseTo(exact[k], 3);
    });

    it('stays stable with light leaves on very stiff springs', () => {
        const g = star(60);
        for (const id of g.activeEdgeIds()) g.setEdgeWeight(id, 1e6);
        new ForceLayout(g, { minVelocity: 0 }).step(500);
        expect(positionsOf(g).every(Number.isFinite)).toBe(true);
        expect(meanLeafDistance(g, 60)).toBeLessThan(5);
    });
});

describe('ForceLayout: stabilize', () => {
    it('runs the same ticks as step(), without animation frames', async () => {
        const a = randomGraph(40, 60);
        const b = randomGraph(40, 60);
        const ticks = await new ForceLayout(a, { minVelocity: 0 }).stabilize({ iterations: 25 });
        new ForceLayout(b, { minVelocity: 0 }).step(25);
        expect(ticks).toBe(25);
        expect(Array.from(a.positions.subarray(0, 80))).toEqual(Array.from(b.positions.subarray(0, 80)));
        expect(frames.size).toBe(0);
    });

    it('stops once settled', async () => {
        const g = randomGraph(10, 12);
        const layout = new ForceLayout(g, { minVelocity: 0.05 });
        const ticks = await layout.stabilize();
        expect(ticks).toBeGreaterThan(0);
        expect(ticks).toBeLessThan(1000);
        expect(layout.isRunning()).toBe(false);
    });

    it('yields between chunks and reports progress', async () => {
        const g = randomGraph(20, 20);
        // No budget: one tick per chunk
        const layout = new ForceLayout(g, { minVelocity: 0, frameBudget: 0 });
        const progress: number[] = [];
        let yielded = 0;
        const counting = (async () => { while (progress.length < 5) { await new Promise((r) => setTimeout(r, 0)); yielded++; } })();
        await layout.stabilize({ iterations: 5, onProgress: (i) => progress.push(i) });
        await counting;
        expect(progress).toEqual([1, 2, 3, 4, 5]);
        expect(yielded).toBeGreaterThan(0);
    });

    it('fires start, ticks and stop', async () => {
        const g = randomGraph(20, 20);
        const layout = new ForceLayout(g, { minVelocity: 0, frameBudget: 0 });
        const events: string[] = [];
        layout.onStart = () => events.push('start');
        layout.onTick = () => events.push('tick');
        layout.onStop = () => events.push('stop');
        await layout.stabilize({ iterations: 2 });
        expect(events).toEqual(['start', 'tick', 'tick', 'stop']);
    });

    it('is cancelled by stop()', async () => {
        const g = randomGraph(20, 20);
        const layout = new ForceLayout(g, { minVelocity: 0, frameBudget: 0 });
        const done = layout.stabilize({ iterations: 1000, onProgress: (i) => { if (i === 3) layout.stop(); } });
        expect(await done).toBe(3);
        expect(layout.isRunning()).toBe(false);
    });

    it('is cancelled by a new run', async () => {
        const g = randomGraph(20, 20);
        const layout = new ForceLayout(g, { minVelocity: 0, frameBudget: 0 });
        const first = layout.stabilize({ iterations: 1000 });
        const second = layout.stabilize({ iterations: 4 });
        expect(await first).toBeLessThan(1000);
        expect(await second).toBe(4);
        expect(layout.iterations).toBe(4);
    });
});

describe('ForceLayout: overlap prevention', () => {
    /** `count` nodes of `size` piled up near the origin, no other forces */
    function pile(count: number, size: number, opts: object = {}): Graph {
        const g = new Graph({ seed: 8 });
        for (let i = 0; i < count; i++) g.addNode({ tag: 'n', size, x: (i % 5) * 0.01, y: Math.floor(i / 5) * 0.01 });
        new ForceLayout(g, {
            gravitationalConstant: 0, minVelocity: 0, maxIterations: 1e6, ...opts,
        }).step(2000);
        return g;
    }

    function worstOverlap(g: Graph, radiusScale = 0.06): number {
        let worst = 0;
        for (let i = 0; i < g.nodeSlots; i++) {
            for (let j = i + 1; j < g.nodeSlots; j++) {
                const rr = (g.sizes[i] + g.sizes[j]) * radiusScale;
                worst = Math.max(worst, (rr - nodeDistance(g, i, j)) / rr);
            }
        }
        return worst;
    }

    it('pushes overlapping nodes apart until they just touch', () => {
        const g = pile(25, 2);
        // Gravity squeezes the pile a little: that's the balance
        expect(worstOverlap(g)).toBeLessThan(0.1);
        // ...and no further: nothing else pushes them
        let closest = Infinity;
        for (let i = 0; i < 25; i++) for (let j = i + 1; j < 25; j++) closest = Math.min(closest, nodeDistance(g, i, j));
        expect(closest).toBeLessThan(0.24 * 1.05);
    });

    it('takes each node\'s size into account', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', size: 10, x: 0, y: 0 });
        g.addNode({ tag: 'n', size: 1, x: 0.1, y: 0 });
        new ForceLayout(g, { gravitationalConstant: 0, minVelocity: 0 }).step(2000);
        expect(nodeDistance(g, 0, 1) / ((10 + 1) * 0.06)).toBeCloseTo(1, 1);
    });

    it('separates coincident nodes', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', size: 3, x: 1, y: 1 });
        g.addNode({ tag: 'n', size: 3, x: 1, y: 1 });
        new ForceLayout(g, { gravitationalConstant: 0, minVelocity: 0 }).step(2000);
        expect(nodeDistance(g, 0, 1) / 0.36).toBeCloseTo(1, 1);
    });

    it('follows radiusScale, and can be turned off', () => {
        expect(worstOverlap(pile(25, 2, { radiusScale: 0.1 }), 0.1)).toBeLessThan(0.1);
        expect(worstOverlap(pile(25, 2, { preventOverlap: false }))).toBeGreaterThan(0.5);
        const g = pile(25, 2, { radiusScale: 0 });
        expect(worstOverlap(g)).toBeGreaterThan(0.5);
    });

    it('finds overlaps across hash cells and with mixed sizes', () => {
        // Many small nodes around a big one, on negative coordinates too
        const g = new Graph({ seed: 3 });
        g.addNode({ tag: 'n', size: 20, x: -3, y: -3 });
        for (let i = 0; i < 200; i++) g.addNode({ tag: 'n', size: 1 + (i % 3), x: -3 + (i % 20) * 0.05 - 0.5, y: -3 + Math.floor(i / 20) * 0.05 - 0.25 });
        // No gravity: nothing squeezes them, so any pair left overlapping was missed
        new ForceLayout(g, { gravitationalConstant: 0, centralGravity: 0, minVelocity: 0, maxIterations: 1e6 }).step(3000);
        expect(worstOverlap(g)).toBeLessThan(0.01);
    });
});
