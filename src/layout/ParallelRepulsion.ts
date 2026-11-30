// ============================================================
// graphGPU - Barnes-Hut repulsion over several workers
// ============================================================
// With shared memory (crossOriginIsolated), the layout worker can
// hand most of the repulsion pass to helper workers: it builds the
// quadtree (in shared memory) as usual, then each helper computes
// the forces on a slice of the nodes, the layout worker the first
// slice itself. Every node's force is the same computation as
// without helpers, so the layout comes out exactly the same.
//
// Signalling is with Atomics on a small shared control block:
//   GEN   bumped for each job (helpers wait on it)
//   CMD   what the job is: COMPUTE, or REBIND (new buffers coming
//         by message: helpers acknowledge and return to their
//         event loop to get it)
//   DONE  helpers done with this job (the layout worker waits on it)
// Waiting blocks a worker, never the page. A helper that doesn't
// answer in time (crashed) makes the layout worker do the work
// itself from then on.
// ============================================================

import { QuadTree } from './QuadTree.js';

const GEN = 0, CMD = 1, DONE = 2, COUNT = 3, CHUNK = 4;
const COMPUTE = 1, REBIND = 2;
/** Doubles after the ints: G, theta */
const PARAMS_OFFSET = 8;

/** A helper taking longer than this (ms) for its slice is given up on */
const HELPER_TIMEOUT = 5000;

/** Below this many nodes, helpers cost more than they save */
export const PARALLEL_MIN_NODES = 4000;

/** Layout worker → helper (over its MessagePort) */
interface BindMessage {
    type: 'bind';
    control: SharedArrayBuffer;
    /** The job generation to wait past */
    gen: number;
    /** Helper number (0-based): which slice it takes */
    index: number;
    positions: Float32Array;
    sizes: Float32Array;
    masses: Float32Array | null;
    pool: Float32Array;
    nextBody: Int32Array;
    /** Where the helper writes its forces */
    out: Float32Array;
}

function sharedFloats(n: number): Float32Array {
    return new Float32Array(new SharedArrayBuffer(Math.max(n, 1) * 4));
}

/** Copy into a shared array, (re)allocating when too small; returns it */
function shareCopy(target: Float32Array | null, source: Float32Array, n: number): Float32Array {
    const out = target && target.length >= n ? target : sharedFloats(n * 2);
    out.set(source.subarray(0, n));
    return out;
}

/** Layout worker side: the helpers, and the shared buffers they read */
export class RepulsionPool {
    private control = new SharedArrayBuffer(PARAMS_OFFSET * 4 + 2 * 8);
    private ints = new Int32Array(this.control, 0, PARAMS_OFFSET);
    private params = new Float64Array(this.control, PARAMS_OFFSET * 4, 2);
    private sizes: Float32Array | null = null;
    private masses: Float32Array | null = null;
    private out: Float32Array | null = null;
    /** What the helpers have (to know when to rebind) */
    private bound: unknown[] = [];
    private started = false;
    private broken = false;

    constructor(private ports: MessagePort[]) {}

    get helpers(): number {
        return this.broken ? 0 : this.ports.length;
    }

    /**
     * Add the repulsion of `tree` (built from these positions, sizes
     * and masses; shared) into `forces` for nodes [0, n). False if it
     * can't (no helpers, positions not shared): do it serially.
     */
    compute(
        tree: QuadTree, n: number, positions: Float32Array, sizes: Float32Array,
        forces: Float32Array, G: number, theta: number, masses: Float32Array | null,
    ): boolean {
        if (this.broken || this.ports.length === 0 || !(positions.buffer instanceof SharedArrayBuffer)) return false;
        const { pool, nextBody, empty } = tree.buffers;
        if (empty) return true; // nothing to push apart
        const k = this.ports.length + 1;
        const chunk = Math.ceil(n / k);

        // Shared copies of what isn't shared already
        this.sizes = shareCopy(this.sizes, sizes, n);
        this.masses = masses ? shareCopy(this.masses, masses, n) : null;
        if (!this.out || this.out.length < n * 2) this.out = sharedFloats(n * 4);
        const buffers = [positions.buffer, this.sizes.buffer, this.masses?.buffer, this.out.buffer, pool.buffer, nextBody.buffer];
        if (buffers.some((b, i) => b !== this.bound[i])) {
            // (whole buffers: they're bigger than what's in use, which can grow)
            this.rebind(new Float32Array(positions.buffer), new Float32Array(pool.buffer), new Int32Array(nextBody.buffer));
            this.bound = buffers;
        }

        // The job
        const ints = this.ints;
        this.params[0] = G;
        this.params[1] = theta;
        Atomics.store(ints, COUNT, n);
        Atomics.store(ints, CHUNK, chunk);
        if (!this.signal(COMPUTE)) {
            this.broken = true;
            return false;
        }

        // The first slice here, meanwhile
        for (let i = 0; i < Math.min(chunk, n); i++) {
            if (sizes[i] <= 0) continue;
            const [fx, fy] = tree.computeForce(i, positions[i * 2], positions[i * 2 + 1], G, theta);
            forces[i * 2] += fx;
            forces[i * 2 + 1] += fy;
        }
        if (!this.wait()) {
            this.broken = true;
            return false;
        }
        const out = this.out;
        for (let i = chunk * 2; i < n * 2; i++) forces[i] += out[i];
        return true;
    }

    /** Send the helpers the current buffers */
    private rebind(positions: Float32Array, pool: Float32Array, nextBody: Int32Array): void {
        const gen = Atomics.load(this.ints, GEN) + (this.started ? 1 : 0);
        this.ports.forEach((port, index) => {
            const msg: BindMessage = {
                type: 'bind', control: this.control, gen, index,
                positions, sizes: this.sizes!, masses: this.masses, pool, nextBody, out: this.out!,
            };
            port.postMessage(msg);
        });
        // Helpers already waiting for jobs: tell them to go and get it
        if (this.started && !this.signal(REBIND)) this.broken = true;
        else if (this.started && !this.wait()) this.broken = true;
        this.started = true;
    }

    /** Start a job: bump the generation, wake the helpers */
    private signal(cmd: number): boolean {
        const ints = this.ints;
        Atomics.store(ints, DONE, 0);
        Atomics.store(ints, CMD, cmd);
        Atomics.add(ints, GEN, 1);
        Atomics.notify(ints, GEN);
        return true;
    }

    /** Wait for every helper to finish the job (false: one didn't, in time) */
    private wait(): boolean {
        const ints = this.ints;
        const k = this.ports.length;
        const deadline = Date.now() + HELPER_TIMEOUT;
        for (let done = Atomics.load(ints, DONE); done < k; done = Atomics.load(ints, DONE)) {
            const left = deadline - Date.now();
            if (left <= 0) return false;
            Atomics.wait(ints, DONE, done, left);
        }
        return true;
    }

    close(): void {
        for (const port of this.ports) port.close();
        this.ports = [];
    }
}

/** Helper side: take slices of the repulsion pass, as told over `port` */
export function runHelper(port: MessagePort): void {
    port.onmessage = (e: MessageEvent<BindMessage>) => {
        const msg = e.data;
        if (msg?.type !== 'bind') return;
        const ints = new Int32Array(msg.control, 0, PARAMS_OFFSET);
        const params = new Float64Array(msg.control, PARAMS_OFFSET * 4, 2);
        const tree = QuadTree.view(msg.pool, msg.nextBody, msg.masses, false);
        const { positions, sizes, out, index } = msg;
        let seen = msg.gen;
        // Blocks this worker until the next job (it has nothing else to do)
        for (;;) {
            Atomics.wait(ints, GEN, seen);
            seen = Atomics.load(ints, GEN);
            const cmd = Atomics.load(ints, CMD);
            if (cmd === REBIND) {
                // New buffers are in the next message: go and get it
                Atomics.add(ints, DONE, 1);
                Atomics.notify(ints, DONE);
                return;
            }
            if (cmd === COMPUTE) {
                const n = Atomics.load(ints, COUNT);
                const chunk = Atomics.load(ints, CHUNK);
                const G = params[0], theta = params[1];
                const from = (index + 1) * chunk, to = Math.min(from + chunk, n);
                for (let i = from; i < to; i++) {
                    if (sizes[i] <= 0) {
                        out[i * 2] = 0;
                        out[i * 2 + 1] = 0;
                        continue;
                    }
                    const [fx, fy] = tree.computeForce(i, positions[i * 2], positions[i * 2 + 1], G, theta);
                    out[i * 2] = fx;
                    out[i * 2 + 1] = fy;
                }
                Atomics.add(ints, DONE, 1);
                Atomics.notify(ints, DONE);
            }
        }
    };
}
