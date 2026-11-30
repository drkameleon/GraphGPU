// ============================================================
// graphGPU - Force Layout in a Web Worker (main thread side)
// ============================================================
// Same API as ForceLayout, but the physics run in a worker, so a
// big CPU layout doesn't block the main thread. Each frame the
// worker hands the positions back, the main thread merges them
// into the graph and returns the buffer on the next animation
// frame (see ForceWorker.ts for the protocol).
//
// Edits made on the main thread win: a node moved (e.g. dragged)
// while a frame was in flight keeps its new position, and the
// worker picks it up with the next frame. Graph changes (nodes or
// edges added/removed, sizes changed) are synced the same way.
//
// Where the page can share memory (crossOriginIsolated), the
// graph's positions go into a SharedArrayBuffer that the worker
// moves the nodes in: nothing is copied in or out each frame, the
// main thread only re-applies the edits made while a frame was in
// flight (the worker may have written over them).
//
// Falls back to running on the main thread when workers aren't
// available or the worker script fails to load.
// ============================================================

import type { LayoutOptions } from '../types/index.js';
import type { Graph } from '../core/Graph.js';
import { ForceLayout, nextTask, DEFAULT_MAX_ITERATIONS, type StabilizeOptions } from './ForceLayout.js';
import type { ForceWorkerFrame, ForceWorkerRequest } from './ForceWorker.js';
import './ForceWorker.js';

/**
 * `useWorker: 'auto'`: graphs with at least this many nodes run the
 * layout in a worker. Around here a main-thread tick starts eating
 * a good part of a frame (~10-20 ms).
 */
export const AUTO_WORKER_NODES = 2000;

/** The bits of a Worker we use (so tests can fake one) */
export interface WorkerLike {
    postMessage(msg: ForceWorkerRequest, transfer?: Transferable[]): void;
    addEventListener(type: 'message', cb: (e: MessageEvent<ForceWorkerFrame>) => void): void;
    addEventListener(type: 'error', cb: (e: Event) => void): void;
    terminate(): void;
}

// The standalone (IIFE) build has no import.meta.url: it runs the
// worker from its own script instead. Remember it while it's current.
const scriptSrc = typeof document !== 'undefined'
    ? (document.currentScript as HTMLScriptElement | null)?.src
    : undefined;

/** Load a script in a worker; cross-origin scripts (or `viaBlob`) go through a blob */
function workerFor(url: string, type: WorkerType, viaBlob: boolean = false): Worker {
    try {
        if (viaBlob) throw new Error('blob');
        return new Worker(url, { type });
    } catch {
        const code = type === 'module'
            ? `import ${JSON.stringify(url)};`
            : `importScripts(${JSON.stringify(url)});`;
        const blob = new Blob([code], { type: 'text/javascript' });
        return new Worker(URL.createObjectURL(blob), { type });
    }
}

/**
 * Start the layout worker, or null if that isn't possible here.
 *
 * `fallback`: the usual worker script didn't load (e.g. Vite's dev
 * server pre-bundles the library, and ForceWorker.js isn't there):
 * load this very module in a worker instead. It imports the worker
 * side, which installs itself in a worker scope, so that works from
 * wherever the library's code ended up.
 */
export function spawnForceWorker(fallback: boolean = false): WorkerLike | null {
    if (typeof Worker === 'undefined') return null;
    if (fallback) {
        try {
            return workerFor(import.meta.url, 'module', true);
        } catch { /* no import.meta.url: standalone build (loaded the bundle already) */ }
        return null;
    }
    try {
        // Literal `new Worker(new URL(...))`, so bundlers (Vite,
        // webpack) spot the worker and bundle it
        return new Worker(new URL('./ForceWorker.js', import.meta.url), { type: 'module' });
    } catch { /* cross-origin, or no import.meta.url */ }
    try {
        const url = new URL('./ForceWorker.js', import.meta.url).href;
        return workerFor(url, 'module');
    } catch { /* no import.meta.url: standalone build */ }
    try {
        // Only our own bundle, never some app bundle that happens to include us
        if (scriptSrc && /graphgpu[^/]*\.js(\?|#|$)/i.test(scriptSrc)) {
            return workerFor(scriptSrc, 'classic');
        }
    } catch { /* give up */ }
    return null;
}

export class WorkerForceLayout {
    /** Main-thread layout: fallback, and synchronous step() */
    private local: ForceLayout;
    private worker: WorkerLike | null = null;
    /** Worker unusable: everything runs on `local` */
    private fallback: boolean = false;

    private running: boolean = false;
    private animated: boolean = false;
    private pinned: Set<number> = new Set();
    private frameId: number = 0;
    /** A frame is in flight (the worker holds the buffer) */
    private pending: boolean = false;
    /** Next frame starts a new run */
    private restartNext: boolean = false;

    /** A stabilize() run: frames go back to back, not once per animation frame */
    private stabilizing: {
        limit: number;
        iteration: number;
        onProgress?: StabilizeOptions['onProgress'];
        resolve: (iterations: number) => void;
    } | null = null;

    /** Positions as sent with the in-flight frame (to spot main-thread edits) */
    private sent: Float32Array = new Float32Array(0);
    /** Shared memory: positions in a SharedArrayBuffer the worker moves nodes in */
    private shared: boolean = false;
    /** Shared memory: the positions buffer the worker has */
    private sentShared: SharedArrayBuffer | null = null;
    /** Shared memory: helper workers splitting the repulsion pass with the worker */
    private helpers: WorkerLike[] = [];
    /** The ping-pong buffer, while it's on this side */
    private buffer: ArrayBuffer | null = null;
    /** What the worker has of the graph */
    private syncedStructure: number = -1;
    private syncedWeights: number = -1;
    private syncedSizes: Float32Array = new Float32Array(0);

    onStart?: () => void;
    onTick?: (iteration: number, energy: number) => void;
    onStop?: () => void;

    /** The worker answered at least once (so it did load) */
    private heard: boolean = false;
    /** Already tried the fallback way of loading the worker */
    private respawned: boolean = false;
    /** The last frame sent started a new run */
    private sentRestart: boolean = false;

    constructor(
        private graph: Graph,
        private opts: LayoutOptions,
        private spawn: (fallback?: boolean) => WorkerLike | null = spawnForceWorker,
    ) {
        this.local = new ForceLayout(graph, opts);
        this.local.onStart = () => this.onStart?.();
        this.local.onTick = (i, e) => this.onTick?.(i, e);
        this.local.onStop = () => this.onStop?.();
    }

    /** Whether the physics run in a worker (false once fallen back) */
    get inWorker(): boolean {
        return !this.fallback && this.worker !== null;
    }

    /** Whether the worker moves the nodes in shared memory */
    get sharedMemory(): boolean {
        return this.shared && this.inWorker;
    }

    // =========================================================
    // Animated mode + Pinning
    // =========================================================

    setAnimated(enabled: boolean): void {
        this.animated = enabled;
        if (this.fallback) {
            this.local.setAnimated(enabled);
            return;
        }
        if (enabled && !this.running) this.start();
    }

    isAnimated(): boolean {
        return this.fallback ? this.local.isAnimated() : this.animated;
    }

    pin(nodeId: number): void {
        this.pinned.add(nodeId);
        this.local.pin(nodeId);
        this.worker?.postMessage({ type: 'pin', node: nodeId });
    }

    unpin(nodeId: number): void {
        this.pinned.delete(nodeId);
        this.local.unpin(nodeId);
        this.worker?.postMessage({ type: 'unpin', node: nodeId });
    }

    /** Node radius per unit of size changed (e.g. a new node size) */
    setRadiusScale(scale: number): void {
        this.opts = { ...this.opts, radiusScale: scale };
        this.local.setRadiusScale(scale);
        this.worker?.postMessage({ type: 'radius', scale });
    }

    // =========================================================
    // Step / Start / Stop
    // =========================================================

    /** Synchronous steps run on the main thread */
    step(steps: number = 1): number {
        return this.local.step(steps);
    }

    start(): void {
        if (this.fallback) {
            this.local.start();
            return;
        }
        if (this.running) return;
        if (!this.worker && !this.startWorker()) {
            this.useFallback(true);
            return;
        }

        this.trackEdits();
        this.running = true;
        this.restartNext = !this.animated;
        this.onStart?.();
        if (!this.pending) this.sendFrame();
    }

    /**
     * Run until settled (or `iterations` ticks), as fast as it goes:
     * frames go back to back instead of once per animation frame.
     * See ForceLayout.stabilize(). Resolves with the ticks run.
     */
    stabilize(opts: StabilizeOptions = {}): Promise<number> {
        if (this.fallback) return this.local.stabilize(opts);
        this.stop();
        if (!this.worker && !this.startWorker()) {
            this.useFallback(false);
            return this.local.stabilize(opts);
        }
        const limit = opts.iterations ?? this.opts.maxIterations ?? DEFAULT_MAX_ITERATIONS;
        return new Promise((resolve) => {
            this.trackEdits();
            this.stabilizing = { limit, iteration: 0, onProgress: opts.onProgress, resolve };
            this.running = true;
            this.restartNext = true;
            this.onStart?.();
            if (!this.pending) this.sendFrame();
        });
    }

    stop(): void {
        if (this.fallback) {
            this.local.stop();
            return;
        }
        if (this.frameId) {
            cancelAnimationFrame(this.frameId);
            this.frameId = 0;
        }
        this.finishStabilizing();
        if (!this.running) return;
        this.running = false;
        this.onStop?.();
    }

    /** Shared memory: record edits from here on (another layout may have stopped recording) */
    private trackEdits(): void {
        if (this.shared) this.graph.trackPositionEdits(true);
    }

    /** Resolve a stabilize() run, if there is one */
    private finishStabilizing(): void {
        const run = this.stabilizing;
        if (!run) return;
        this.stabilizing = null;
        run.resolve(run.iteration);
    }

    isRunning(): boolean {
        return this.fallback ? this.local.isRunning() : this.running;
    }

    reset(): void {
        this.local.reset();
        this.worker?.postMessage({ type: 'reset' });
    }

    destroy(): void {
        this.stop();
        this.local.destroy();
        this.worker?.terminate();
        this.worker = null;
        this.stopHelpers();
        if (this.shared) this.graph.trackPositionEdits(false);
        this.shared = false;
    }

    // =========================================================
    // Worker
    // =========================================================

    private startWorker(fallback: boolean = false): boolean {
        let worker: WorkerLike | null = null;
        try {
            worker = this.spawn(fallback);
        } catch {
            worker = null;
        }
        if (!worker) return false;

        this.worker = worker;
        // Share the positions where the page allows it
        this.shared = canShareMemory() && this.graph.sharePositions();
        if (this.shared) this.graph.trackPositionEdits(true);
        this.sentShared = null;
        worker.addEventListener('message', (e) => {
            if (worker !== this.worker) return;
            this.heard = true;
            this.receive(e.data);
        });
        worker.addEventListener('error', () => {
            if (worker !== this.worker) return;
            // Never loaded: try loading it the other way, once
            if (!this.heard && !this.respawned && this.respawn()) return;
            // Crashed, or can't be loaded at all: carry on, on the main thread
            if (!this.heard) warnWorkerUnavailable();
            this.useFallback(this.running);
        });
        worker.postMessage({ type: 'init', options: this.opts });
        for (const node of this.pinned) worker.postMessage({ type: 'pin', node });
        if (this.shared) this.startHelpers(worker, helperCount(this.opts.workers, this.graph.numNodes), fallback);
        return true;
    }

    /** Helper workers for the repulsion pass, each linked to the worker by a channel */
    private startHelpers(worker: WorkerLike, count: number, fallback: boolean): void {
        const ports: MessagePort[] = [];
        for (let i = 0; i < count; i++) {
            let helper: WorkerLike | null;
            try {
                helper = this.spawn(fallback);
            } catch {
                helper = null;
            }
            if (!helper) break;
            const channel = new MessageChannel();
            helper.postMessage({ type: 'helper', port: channel.port2 }, [channel.port2]);
            ports.push(channel.port1);
            this.helpers.push(helper);
        }
        if (ports.length > 0) worker.postMessage({ type: 'helpers', ports }, ports);
    }

    private stopHelpers(): void {
        for (const helper of this.helpers) helper.terminate();
        this.helpers = [];
    }

    /**
     * The worker script didn't load: start over with the fallback
     * worker, resending what the first one never got
     */
    private respawn(): boolean {
        this.respawned = true;
        this.worker?.terminate();
        this.worker = null;
        this.stopHelpers();
        // Whatever was in flight is lost with it
        const inFlight = this.pending;
        this.pending = false;
        this.buffer = null;
        this.syncedStructure = -1;
        this.syncedWeights = -1;
        this.syncedSizes = new Float32Array(0);
        if (!this.startWorker(true)) return false;
        if (inFlight) {
            this.restartNext ||= this.sentRestart;
            this.sendFrame();
        }
        return true;
    }

    /** Switch to the main thread for good, resuming if `resume` */
    private useFallback(resume: boolean): void {
        if (this.fallback) return;
        if (this.frameId) cancelAnimationFrame(this.frameId);
        this.frameId = 0;
        this.pending = false;
        this.worker?.terminate();
        this.worker = null;
        this.stopHelpers();
        this.fallback = true;
        if (this.shared) this.graph.trackPositionEdits(false);
        this.shared = false;

        // Mid-run: carry on without a second onStart
        const wasRunning = this.running;
        const run = this.stabilizing;
        this.stabilizing = null;
        this.running = false;
        if (wasRunning) this.local.onStart = undefined;
        if (run) {
            // Finish a stabilize() run on the main thread
            this.local.stabilize({
                iterations: Math.max(run.limit - run.iteration, 0),
                onProgress: run.onProgress,
            }).then((n) => run.resolve(run.iteration + n));
        } else if (this.animated) this.local.setAnimated(true);
        else if (resume) this.local.start();
        this.local.onStart = () => this.onStart?.();
    }

    /** Hand the positions (and any graph changes) to the worker */
    private sendFrame(): void {
        this.frameId = 0;
        // Not running, or a frame is already in flight (one at a time:
        // the buffer is in the worker)
        if (!this.running || !this.worker || this.pending) return;

        const g = this.graph;
        const len = g.nodeSlots * 2;
        let msg: ForceWorkerRequest & { type: 'frame' };
        const transfer: Transferable[] = [];

        if (this.shared && g.positions.buffer instanceof SharedArrayBuffer) {
            // The worker reads (and moves) them in place; edits made up
            // to now are in there too
            msg = { type: 'frame', nodeSlots: g.nodeSlots };
            if (g.positions.buffer !== this.sentShared) {
                this.sentShared = g.positions.buffer;
                msg.shared = g.positions.buffer;
            }
            g.takePositionEdits();
        } else {
            // Reuse the ping-pong buffer when it still fits
            const positions = this.buffer && this.buffer.byteLength === len * 4
                ? new Float32Array(this.buffer)
                : new Float32Array(len);
            this.buffer = null;
            positions.set(g.positions.subarray(0, len));
            if (this.sent.length !== len) this.sent = new Float32Array(len);
            this.sent.set(positions);
            msg = { type: 'frame', positions: positions.buffer };
            transfer.push(positions.buffer);
        }

        const structureChanged = g.structureVersion !== this.syncedStructure;
        if (structureChanged || g.edgeWeightVersion !== this.syncedWeights) {
            // Weights go along with the edges (same order)
            const { edges, weights } = this.activeEdges();
            if (structureChanged) {
                msg.edges = edges;
                transfer.push(edges.buffer);
            }
            msg.weights = weights;
            transfer.push(weights.buffer);
            this.syncedStructure = g.structureVersion;
            this.syncedWeights = g.edgeWeightVersion;
        }
        const sizes = g.sizes.subarray(0, g.nodeSlots);
        if (!sameValues(sizes, this.syncedSizes)) {
            this.syncedSizes = sizes.slice();
            msg.sizes = sizes.slice();
            transfer.push(msg.sizes.buffer);
        }
        this.sentRestart = this.restartNext;
        if (this.restartNext) {
            msg.restart = true;
            this.restartNext = false;
        }
        if (this.stabilizing) msg.limit = this.stabilizing.limit;

        this.pending = true;
        this.worker.postMessage(msg, transfer);
    }

    private receive(frame: ForceWorkerFrame): void {
        if (frame?.type !== 'frame') return;
        this.pending = false;
        const g = this.graph;
        if (frame.positions) {
            this.buffer = frame.positions;
            // Stopped meanwhile: keep the buffer, drop the result
            if (!this.running) return;
            // Merge, keeping nodes moved on this side since the frame was sent
            const result = new Float32Array(frame.positions);
            const pos = g.positions;
            const sent = this.sent;
            const len = Math.min(result.length, g.nodeSlots * 2);
            for (let i = 0; i < len; i += 2) {
                if (pos[i] === sent[i] && pos[i + 1] === sent[i + 1]) {
                    pos[i] = result[i];
                    pos[i + 1] = result[i + 1];
                }
            }
        } else {
            // Shared memory: the nodes moved in place. Edits made here
            // meanwhile win (the worker may have written over them).
            g.reapplyPositionEdits();
            if (!this.running) return;
        }
        g.dirtyNodes = true;
        g.dirtyEdges = true;

        this.onTick?.(frame.iteration, frame.energy);

        const run = this.stabilizing;
        if (run) {
            run.iteration = frame.iteration;
            run.onProgress?.(frame.iteration, frame.energy);
            if (frame.finished || frame.iteration >= run.limit) {
                this.stop();
                return;
            }
            // Back to back, but let the page breathe in between
            nextTask().then(() => this.sendFrame());
            return;
        }

        if (frame.finished && !this.animated) {
            this.stop();
            return;
        }
        this.frameId = requestAnimationFrame(() => this.sendFrame());
    }

    /** Active edges, packed as [src, tgt, ...], and their weights */
    private activeEdges(): { edges: Uint32Array; weights: Float32Array } {
        const g = this.graph;
        const idx = g.edgeIndices;
        const w = g.edgeWeights;
        const edges = new Uint32Array(g.numEdges * 2);
        const weights = new Float32Array(g.numEdges);
        let k = 0;
        for (let e = 0; e < g.edgeSlots && k < weights.length; e++) {
            if (!g.isEdgeActive(e)) continue;
            edges[k * 2] = idx[e * 2];
            edges[k * 2 + 1] = idx[e * 2 + 1];
            weights[k++] = w[e];
        }
        return k === weights.length
            ? { edges, weights }
            : { edges: edges.slice(0, k * 2), weights: weights.slice(0, k) };
    }
}

/**
 * How many helper workers (besides the layout worker) for the
 * `workers` option: 'auto' gives graphs of 20 000+ nodes one worker
 * per spare core, up to 4 in all
 */
export function helperCount(workers: number | 'auto' | undefined, nodes: number): number {
    if (typeof workers === 'number') return Math.max(0, Math.floor(workers) - 1);
    if (nodes < 20_000) return 0;
    const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 2;
    return Math.max(0, Math.min(4, cores - 1) - 1);
}

/** Whether this page can share memory with workers (SharedArrayBuffer needs crossOriginIsolated) */
function canShareMemory(): boolean {
    return typeof SharedArrayBuffer !== 'undefined' &&
        (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
}

let warnedWorkerUnavailable = false;

/** Say why the layout runs on the main thread although a worker was asked for (once) */
function warnWorkerUnavailable(): void {
    if (warnedWorkerUnavailable) return;
    warnedWorkerUnavailable = true;
    console.warn(
        "graphGPU: the layout worker couldn't be loaded, so the layout runs on the main thread. " +
        "If your bundler moved the library's files (e.g. Vite in dev), add " +
        "`optimizeDeps: { exclude: ['graphgpu'] }` to its config.",
    );
}

function sameValues(a: Float32Array, b: Float32Array): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
}
