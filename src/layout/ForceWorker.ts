// ============================================================
// graphGPU - Force Layout Worker (worker side)
// ============================================================
// Runs the CPU ForceLayout inside a Web Worker. The main thread
// (WorkerForceLayout) and the worker play ping-pong with one
// positions buffer: each 'frame' message hands the buffer over
// (transferred, not copied), the worker runs a frame of ticks on
// it and hands it back. So the worker is idle between frames, and
// never runs ahead of the main thread.
//
// Where the page can share memory (crossOriginIsolated), the
// positions live in a SharedArrayBuffer instead: the worker moves
// the nodes in place, and the messages only carry what changed.
//
// This module installs itself when loaded as a worker script
// (the ESM build loads it directly; the standalone build loads
// the whole bundle), and does nothing on the main thread.
// ============================================================

import type { LayoutOptions } from '../types/index.js';
import { ForceLayout, type LayoutGraph } from './ForceLayout.js';
import { RepulsionPool, runHelper } from './ParallelRepulsion.js';

/** Main thread → worker */
export type ForceWorkerRequest =
    | { type: 'init'; options: LayoutOptions }
    | {
        type: 'frame';
        /** Positions for the first `nodeSlots` nodes (transferred; not with shared memory) */
        positions?: ArrayBuffer;
        /** Shared memory: the positions buffer, when it's a new one */
        shared?: SharedArrayBuffer;
        /** Shared memory: how many node slots there are */
        nodeSlots?: number;
        /** Node sizes, when they changed since the last frame */
        sizes?: Float32Array;
        /** Active edges as [src, tgt, ...], when they changed */
        edges?: Uint32Array;
        /** Their weights (same order), when edges or weights changed */
        weights?: Float32Array;
        /** First frame of a run: reset the run counters */
        restart?: boolean;
        /** Finish at this many iterations (default: maxIterations) */
        limit?: number;
    }
    | { type: 'pin' | 'unpin'; node: number }
    /** Shared memory: helper workers to split the repulsion pass with (one port each) */
    | { type: 'helpers'; ports: MessagePort[] }
    /** This worker is a helper: jobs come over the port */
    | { type: 'helper'; port: MessagePort }
    | { type: 'radius'; scale: number }
    | { type: 'reset' };

/** Worker → main thread */
export interface ForceWorkerFrame {
    type: 'frame';
    /** The positions handed back (not with shared memory: they're already there) */
    positions?: ArrayBuffer;
    iteration: number;
    energy: number;
    finished: boolean;
}

type Post = (msg: ForceWorkerFrame, transfer: Transferable[]) => void;

/**
 * Worker-side message handler: owns a ForceLayout over a plain
 * graph copy, kept in sync by the main thread.
 */
export function createForceWorker(post: Post): (msg: ForceWorkerRequest) => void {
    const graph: { -readonly [K in keyof LayoutGraph]: LayoutGraph[K] } = {
        nodeSlots: 0,
        edgeSlots: 0,
        positions: new Float32Array(0),
        sizes: new Float32Array(0),
        edgeIndices: new Uint32Array(0),
        edgeWeights: new Float32Array(0),
        isEdgeActive: () => true,
        dirtyNodes: false,
        dirtyEdges: false,
    };
    let layout: ForceLayout | null = null;
    let shared: SharedArrayBuffer | null = null;
    let pool: RepulsionPool | null = null;

    return (msg) => {
        switch (msg.type) {
            case 'init':
                layout = new ForceLayout(graph, msg.options);
                if (pool) layout.useHelpers(pool);
                break;
            case 'frame': {
                if (!layout) return;
                if (msg.shared) shared = msg.shared;
                const positions = msg.positions
                    ? new Float32Array(msg.positions)
                    : new Float32Array(shared!, 0, msg.nodeSlots! * 2);
                graph.positions = positions;
                graph.nodeSlots = positions.length / 2;
                if (msg.sizes) graph.sizes = msg.sizes;
                if (msg.edges) {
                    graph.edgeIndices = msg.edges;
                    graph.edgeSlots = msg.edges.length / 2;
                }
                if (msg.weights) graph.edgeWeights = msg.weights;
                if (msg.restart) layout.restart();

                const { energy, finished } = layout.advance(msg.limit);
                const frame: ForceWorkerFrame = { type: 'frame', iteration: layout.iterations, energy, finished };
                if (msg.positions) {
                    frame.positions = msg.positions;
                    post(frame, [msg.positions]);
                } else {
                    post(frame, []);
                }
                break;
            }
            case 'helpers':
                pool?.close();
                pool = new RepulsionPool(msg.ports);
                layout?.useHelpers(pool);
                break;
            case 'helper':
                runHelper(msg.port);
                break;
            case 'pin':
                layout?.pin(msg.node);
                break;
            case 'unpin':
                layout?.unpin(msg.node);
                break;
            case 'reset':
                layout?.reset();
                break;
            case 'radius':
                layout?.setRadiusScale(msg.scale);
                break;
        }
    };
}

// Install when running as a worker script
const scope = globalThis as unknown as {
    WorkerGlobalScope?: new () => unknown;
    postMessage(msg: unknown, transfer: Transferable[]): void;
    addEventListener(type: 'message', cb: (e: MessageEvent) => void): void;
};
if (typeof scope.WorkerGlobalScope === 'function' && scope instanceof scope.WorkerGlobalScope) {
    const handle = createForceWorker((msg, transfer) => scope.postMessage(msg, transfer));
    scope.addEventListener('message', (e) => {
        // Ignore anything that isn't our protocol
        if (e.data && typeof e.data.type === 'string') handle(e.data);
    });
}
