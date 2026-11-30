// ============================================================
// graphGPU - WorkerForceLayout tests
// ============================================================
// The worker is faked in-process: messages go through
// structuredClone (with transfers, so buffers really detach)
// to the real worker-side handler, delivered asynchronously.

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { Graph } from '../src/core/Graph';
import { ForceLayout } from '../src/layout/ForceLayout';
import { WorkerForceLayout, type WorkerLike } from '../src/layout/WorkerForceLayout';
import { createForceWorker, type ForceWorkerRequest } from '../src/layout/ForceWorker';
import { randomGraph } from './helpers';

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

class FakeWorker implements WorkerLike {
    sent: ForceWorkerRequest[] = [];
    /** Positions of each frame sent, as the worker got them */
    framePositions: Float32Array[] = [];
    terminated = false;
    private inbox: unknown[] = [];
    private listeners: { message: ((e: MessageEvent) => void)[]; error: ((e: Event) => void)[] } =
        { message: [], error: [] };
    private handle = createForceWorker((msg, transfer) => {
        this.inbox.push(structuredClone(msg, { transfer }));
    });

    postMessage(msg: ForceWorkerRequest, transfer: Transferable[] = []): void {
        if (this.terminated) return;
        const copy = structuredClone(msg, { transfer });
        this.sent.push(copy);
        if (copy.type === 'frame' && copy.positions) this.framePositions.push(new Float32Array(copy.positions).slice());
        this.handle(copy);
    }

    // eslint-disable-next-line @typescript-eslint/no-explicit-any -- stands in for both listener types
    addEventListener(type: 'message' | 'error', cb: (e: any) => void): void {
        this.listeners[type].push(cb);
    }

    terminate(): void {
        this.terminated = true;
    }

    /** Deliver the worker's replies (they're async in a real worker) */
    deliver(): number {
        const msgs = this.inbox;
        this.inbox = [];
        for (const data of msgs) {
            if (this.terminated) break;
            for (const cb of this.listeners.message) cb({ data } as MessageEvent);
        }
        return msgs.length;
    }

    fail(): void {
        for (const cb of this.listeners.error) cb(new Event('error'));
    }
}

/** Deliver replies and run animation frames, `count` times */
function pump(worker: FakeWorker, count: number): void {
    for (let i = 0; i < count; i++) {
        worker.deliver();
        flushFrames(1);
    }
}

function setup(nodes = 50, edges = 80, opts = {}) {
    const g = randomGraph(nodes, edges, 7);
    const worker = new FakeWorker();
    const layout = new WorkerForceLayout(g, { type: 'force', ...opts }, () => worker);
    return { g, worker, layout };
}

describe('WorkerForceLayout', () => {
    it('runs the same physics as the main-thread layout', () => {
        // No frame budget: the tick count per frame mustn't depend on timing
        const { g, worker, layout } = setup(50, 80, { frameBudget: Infinity });
        const ref = randomGraph(50, 80, 7);
        const refLayout = new ForceLayout(ref, { type: 'force', frameBudget: Infinity });

        layout.start();
        expect(layout.inWorker).toBe(true);
        pump(worker, 10);
        for (let i = 0; i < 10; i++) refLayout.advance();

        expect(Array.from(g.positions.subarray(0, 100)))
            .toEqual(Array.from(ref.positions.subarray(0, 100)));
        layout.destroy();
    });

    it('hands the positions buffer over instead of copying it', () => {
        const { worker, layout } = setup();
        layout.start();
        pump(worker, 3);
        // The worker got the buffer, then gave it back (detached here)
        const frames = worker.sent.filter((m) => m.type === 'frame');
        expect(frames.length).toBeGreaterThan(1);
        expect(worker.framePositions.every((p) => p.length === 100)).toBe(true);
        for (const m of frames) expect((m as { positions: ArrayBuffer }).positions.byteLength).toBe(0);
        layout.destroy();
    });

    it('only sends the graph structure when it changes', () => {
        const { worker, layout } = setup();
        layout.start();
        pump(worker, 4);
        const withEdges = () => worker.sent.filter((m) => m.type === 'frame' && m.edges).length;
        expect(withEdges()).toBe(1);
        layout.destroy();
    });

    it('fires start, tick and stop', () => {
        const { worker, layout } = setup(20, 20, { maxIterations: 9, frameBudget: Infinity });
        const events: string[] = [];
        layout.onStart = () => events.push('start');
        layout.onTick = () => events.push('tick');
        layout.onStop = () => events.push('stop');

        layout.start();
        pump(worker, 10);
        expect(events).toEqual(['start', 'tick', 'tick', 'tick', 'stop']);
        expect(layout.isRunning()).toBe(false);
        expect(frames.size).toBe(0);
    });

    it('drops a frame that arrives after stop()', () => {
        const { g, worker, layout } = setup();
        layout.start();
        layout.stop();
        const before = g.positions.slice(0, 100);
        worker.deliver();
        expect(g.positions.subarray(0, 100)).toEqual(before);
        expect(frames.size).toBe(0);
    });

    it('can be restarted', () => {
        const { g, worker, layout } = setup();
        layout.start();
        pump(worker, 2);
        layout.stop();
        worker.deliver();

        const before = g.positions.slice(0, 100);
        layout.start();
        pump(worker, 2);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
        layout.destroy();
    });

    it('keeps nodes moved on the main thread while a frame is in flight', () => {
        const { g, worker, layout } = setup();
        layout.start();
        g.setNodePosition(3, 0.5, -0.5);
        worker.deliver();
        expect(g.positions[6]).toBe(0.5);
        expect(g.positions[7]).toBe(-0.5);

        // ...and the worker carries on from there
        flushFrames(1);
        const last = worker.framePositions.at(-1)!;
        expect(last[6]).toBe(0.5);
        expect(last[7]).toBe(-0.5);
        layout.destroy();
    });

    it('holds pinned nodes in place', () => {
        const { g, worker, layout } = setup();
        layout.pin(4);
        layout.start();
        pump(worker, 5);
        const x = g.positions[8], y = g.positions[9];
        pump(worker, 5);
        expect(g.positions[8]).toBe(x);
        expect(g.positions[9]).toBe(y);
        expect(worker.sent.some((m) => m.type === 'pin' && m.node === 4)).toBe(true);
        layout.destroy();
    });

    it('picks up nodes added while running', () => {
        const { g, worker, layout } = setup();
        layout.start();
        pump(worker, 2);
        const id = g.addNode({ tag: 'new', x: 0, y: 0 });
        g.addEdge({ tag: 'e', source: id, target: 0 });
        pump(worker, 3);
        expect(g.positions[id * 2] !== 0 || g.positions[id * 2 + 1] !== 0).toBe(true);
        layout.destroy();
    });

    it('never stops in animated mode', () => {
        const { worker, layout } = setup(20, 20, { maxIterations: 3 });
        layout.setAnimated(true);
        expect(layout.isRunning()).toBe(true);
        pump(worker, 10);
        expect(layout.isRunning()).toBe(true);
        layout.destroy();
        expect(worker.terminated).toBe(true);
    });

    it('runs on the main thread when workers are unavailable', () => {
        const g = randomGraph(50, 80, 7);
        const layout = new WorkerForceLayout(g, { type: 'force' }, () => null);
        const before = g.positions.slice(0, 100);
        layout.start();
        expect(layout.inWorker).toBe(false);
        expect(layout.isRunning()).toBe(true);
        flushFrames(3);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
        layout.destroy();
        expect(frames.size).toBe(0);
    });

    it('falls back to the main thread if the worker fails', () => {
        const { g, worker, layout } = setup();
        const starts = vi.fn();
        layout.onStart = starts;
        layout.start();
        worker.deliver(); // it did load (answered): a crash, not a load failure
        worker.fail();
        expect(worker.terminated).toBe(true);
        expect(layout.isRunning()).toBe(true);
        expect(starts).toHaveBeenCalledTimes(1);

        const before = g.positions.slice(0, 100);
        flushFrames(3);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
        layout.destroy();
    });

    it("loads the worker the fallback way if its script doesn't load (Vite dev)", () => {
        const g = randomGraph(50, 80, 7);
        const broken = new FakeWorker();
        const working = new FakeWorker();
        const spawn = vi.fn((fallback?: boolean) => fallback ? working : broken);
        const layout = new WorkerForceLayout(g, { type: 'force', minVelocity: 0 }, spawn);
        layout.pin(3);
        layout.start();
        broken.fail(); // a 404: no answer ever came
        expect(spawn).toHaveBeenLastCalledWith(true);
        expect(broken.terminated).toBe(true);
        // The new one gets everything the old one never processed
        expect(working.sent.map((m) => m.type)).toEqual(['init', 'pin', 'frame']);
        const frame = working.sent[2] as Extract<ForceWorkerRequest, { type: 'frame' }>;
        expect(frame.restart).toBe(true);
        expect(frame.edges?.length).toBe(g.numEdges * 2);
        expect(frame.sizes?.length).toBe(g.nodeSlots);
        expect(layout.inWorker).toBe(true);

        const before = g.positions.slice(0, 100);
        pump(working, 3);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
        layout.destroy();
    });

    it("runs on the main thread, with a hint, if the worker can't be loaded at all", () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const g = randomGraph(50, 80, 7);
        const broken = new FakeWorker();
        const layout = new WorkerForceLayout(g, { type: 'force', minVelocity: 0 }, (fallback) => fallback ? null : broken);
        layout.start();
        broken.fail();
        expect(layout.inWorker).toBe(false);
        expect(layout.isRunning()).toBe(true);
        expect(warn).toHaveBeenCalledWith(expect.stringContaining("optimizeDeps: { exclude: ['graphgpu'] }"));
        const before = g.positions.slice(0, 100);
        flushFrames(3);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
        layout.destroy();
        warn.mockRestore();
    });

    it('steps synchronously on the main thread', () => {
        const { g, layout } = setup();
        const before = g.positions.slice(0, 100);
        layout.step(5);
        expect(g.positions.subarray(0, 100)).not.toEqual(before);
    });
});

describe('WorkerForceLayout: no Worker support', () => {
    it('still lays out (Node has no Worker)', () => {
        const g = new Graph();
        expect(typeof Worker).toBe('undefined');
        const layout = new WorkerForceLayout(g, { type: 'force' });
        g.addNode({ tag: 'a', x: 0.01, y: 0 });
        g.addNode({ tag: 'a', x: -0.01, y: 0 });
        layout.start();
        expect(layout.inWorker).toBe(false);
        flushFrames(2);
        expect(Math.abs(g.positions[0])).toBeGreaterThan(0.01);
        layout.destroy();
    });
});

describe('WorkerForceLayout: edge weights', () => {
    it('sends weights with the edges, and again when one changes', () => {
        const { g, worker, layout } = setup(20, 20, { frameBudget: Infinity });
        layout.start();
        pump(worker, 3);
        const frames = () => worker.sent.filter((m) => m.type === 'frame') as Extract<ForceWorkerRequest, { type: 'frame' }>[];
        expect(frames().filter((m) => m.weights)).toHaveLength(1);
        expect(frames()[0].weights!.length).toBe(frames()[0].edges!.length / 2);

        const id = [...g.activeEdgeIds()][0];
        g.setEdgeWeight(id, 7);
        pump(worker, 3);
        const withWeights = frames().filter((m) => m.weights);
        expect(withWeights).toHaveLength(2);
        // Weights only: the edges themselves didn't change
        expect(withWeights[1].edges).toBeUndefined();
        expect(Array.from(withWeights[1].weights!)).toContain(7);
        layout.destroy();
    });

    it('runs the same weighted physics as the main thread', () => {
        const { g, worker, layout } = setup(50, 80, { frameBudget: Infinity });
        const ref = randomGraph(50, 80, 7);
        let k = 0;
        for (const id of g.activeEdgeIds()) {
            const w = (k++ % 4) + 0.5;
            g.setEdgeWeight(id, w);
            ref.setEdgeWeight(id, w);
        }
        const refLayout = new ForceLayout(ref, { frameBudget: Infinity });
        layout.start();
        pump(worker, 6);
        for (let i = 0; i < 6; i++) refLayout.advance();
        expect(Array.from(g.positions.subarray(0, 100))).toEqual(Array.from(ref.positions.subarray(0, 100)));
    });
});

describe('WorkerForceLayout: stabilize', () => {
    /** Deliver replies until the promise settles */
    async function drive<T>(worker: FakeWorker, done: Promise<T>): Promise<T> {
        let result: { value: T } | null = null;
        done.then((value) => { result = { value }; });
        for (let i = 0; i < 10000 && !result; i++) {
            worker.deliver();
            await new Promise((r) => setTimeout(r, 0));
        }
        expect(result).not.toBeNull();
        return result!.value;
    }

    it('runs in the worker, frames back to back', async () => {
        const { g, worker, layout } = setup(50, 80, { minVelocity: 0, frameBudget: Infinity });
        const ref = randomGraph(50, 80, 7);
        new ForceLayout(ref, { minVelocity: 0 }).step(30);

        const progress: number[] = [];
        const ticks = await drive(worker, layout.stabilize({ iterations: 30, onProgress: (i) => progress.push(i) }));
        expect(ticks).toBe(30);
        // 3 ticks a frame, the last one stopping right at the limit
        expect(progress).toEqual([3, 6, 9, 12, 15, 18, 21, 24, 27, 30]);
        expect(Array.from(g.positions.subarray(0, 100))).toEqual(Array.from(ref.positions.subarray(0, 100)));
        // No animation frames involved
        expect(frames.size).toBe(0);
        expect(layout.isRunning()).toBe(false);
        layout.destroy();
    });

    it('stops at the limit mid-frame', async () => {
        const { worker, layout } = setup(20, 20, { minVelocity: 0, frameBudget: Infinity });
        expect(await drive(worker, layout.stabilize({ iterations: 7 }))).toBe(7);
        layout.destroy();
    });

    it('is cancelled by stop()', async () => {
        const { worker, layout } = setup(20, 20, { minVelocity: 0 });
        const done = layout.stabilize({ iterations: 100000, onProgress: (i) => { if (i >= 6) layout.stop(); } });
        const ticks = await drive(worker, done);
        expect(ticks).toBeGreaterThanOrEqual(6);
        expect(ticks).toBeLessThan(100);
        expect(layout.isRunning()).toBe(false);
        // Nothing left in flight
        const sent = worker.sent.length;
        await drive(worker, new Promise((r) => setTimeout(r, 5)));
        expect(worker.sent.length).toBe(sent);
        layout.destroy();
    });

    it('finishes on the main thread if the worker fails', async () => {
        const { worker, layout } = setup(20, 20, { minVelocity: 0, frameBudget: Infinity });
        const done = layout.stabilize({ iterations: 20 });
        worker.deliver(); // first frame: 3 ticks in the worker
        await new Promise((r) => setTimeout(r, 0));
        worker.fail();
        expect(await done).toBe(20);
        expect(layout.inWorker).toBe(false);
        layout.destroy();
    });

    it('runs on the main thread when workers are unavailable', async () => {
        const g = randomGraph(20, 20, 7);
        const layout = new WorkerForceLayout(g, { minVelocity: 0 }, () => null);
        expect(await layout.stabilize({ iterations: 5 })).toBe(5);
        expect(layout.inWorker).toBe(false);
        layout.destroy();
    });
});

describe('WorkerForceLayout: radius scale', () => {
    it('passes a new radius scale on to the worker', () => {
        const { worker, layout } = setup(20, 20);
        layout.start();
        pump(worker, 1);
        layout.setRadiusScale(0.2);
        expect(worker.sent.at(-1)).toEqual({ type: 'radius', scale: 0.2 });
        layout.destroy();
    });
});

describe('WorkerForceLayout: shared memory', () => {
    beforeEach(() => {
        vi.stubGlobal('crossOriginIsolated', true);
    });

    it('moves the nodes in a SharedArrayBuffer: same physics, nothing copied', () => {
        const { g, worker, layout } = setup(50, 80, { frameBudget: Infinity });
        const ref = randomGraph(50, 80, 7);
        const refLayout = new ForceLayout(ref, { type: 'force', frameBudget: Infinity });

        layout.start();
        expect(layout.sharedMemory).toBe(true);
        expect(g.positions.buffer).toBeInstanceOf(SharedArrayBuffer);
        pump(worker, 10);
        // (the next frame is in flight, and already shows: it moves the nodes in place)
        for (let i = 0; i < 11; i++) refLayout.advance();
        expect(Array.from(g.positions.subarray(0, 100))).toEqual(Array.from(ref.positions.subarray(0, 100)));

        // The buffer went over once; frames carry no positions either way
        const frames = worker.sent.filter((m) => m.type === 'frame') as Extract<ForceWorkerRequest, { type: 'frame' }>[];
        expect(frames.filter((m) => m.shared).length).toBe(1);
        expect(frames.every((m) => m.positions === undefined && m.nodeSlots === 50)).toBe(true);
        layout.destroy();
    });

    it('keeps edits made while a frame was in flight', () => {
        const { g, worker, layout } = setup();
        layout.start();
        // (the fake worker ran the frame already: it wrote over everything)
        g.setNodePosition(5, 9, -9);
        worker.deliver();
        expect([g.positions[10], g.positions[11]]).toEqual([9, -9]);
        // And the worker carries on from there
        flushFrames(1);
        worker.deliver();
        expect(Math.abs(g.positions[10] - 9)).toBeLessThan(1);
        layout.destroy();
    });

    it('hands the worker the new buffer when the graph grows', () => {
        const { g, worker, layout } = setup(50, 80);
        layout.start();
        pump(worker, 2);
        const before = g.positions.buffer;
        for (let i = 0; i < 5000; i++) g.addNode({ tag: 'n' });
        expect(g.positions.buffer).not.toBe(before);
        expect(g.positions.buffer).toBeInstanceOf(SharedArrayBuffer);
        pump(worker, 3);
        const frames = worker.sent.filter((m) => m.type === 'frame') as Extract<ForceWorkerRequest, { type: 'frame' }>[];
        expect(frames.filter((m) => m.shared).length).toBe(2);
        expect(frames.at(-1)!.nodeSlots).toBe(5050);
        // New nodes get moved too
        expect(layout.isRunning()).toBe(true);
        const seen = new Set<number>();
        for (let i = 0; i < 4; i++) {
            seen.add(g.positions[5049 * 2]);
            pump(worker, 1);
        }
        expect(seen.size).toBeGreaterThan(1);
        layout.destroy();
    });

    it("copies as before where the page can't share memory", () => {
        vi.stubGlobal('crossOriginIsolated', false);
        const { g, worker, layout } = setup();
        layout.start();
        pump(worker, 2);
        expect(layout.sharedMemory).toBe(false);
        expect(g.positions.buffer).not.toBeInstanceOf(SharedArrayBuffer);
        layout.destroy();
    });
});
