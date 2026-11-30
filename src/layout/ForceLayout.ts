// ============================================================
// graphGPU - Force-Directed Layout (CPU)
// ============================================================
// Physics simulation inspired by vis.js network:
//   - Gravitational repulsion between all nodes (N-body)
//     → Barnes-Hut quadtree approximation: O(n log n)
//     → Falls back to brute-force O(n²) when theta = 0
//   - Hooke's law springs along edges (with rest length)
//   - Central gravity pulling toward origin
//   - Proper velocity integration: a = (F - damping*v) / mass
//   - maxVelocity clamping to prevent explosions
//   - Stabilization detection (minVelocity threshold)
//   - Animated mode: physics never auto-stops, pinned nodes
//     for drag interaction
// ============================================================

import type { LayoutOptions } from '../types/index.js';
import type { Graph } from '../core/Graph.js';
import { QuadTree, coincidentDirection } from './QuadTree.js';
import { PARALLEL_MIN_NODES, type RepulsionPool } from './ParallelRepulsion.js';
import {
    resolveLayoutOptions, springFactor, degreeMass, baseMass,
    OVERLAP_STIFFNESS, DEFAULT_RADIUS_SCALE,
} from './options.js';

export interface ForceLayoutConfig {
    // ── Repulsion (gravitational) ──
    gravitationalConstant: number; // negative = repulsive (vis.js default: -2000)
    // ── Barnes-Hut ──
    barnesHutTheta: number;        // approximation threshold (0 = brute-force, 0.5 = typical)
    // ── Springs (edges) ──
    springLength: number;          // rest length of edge springs (vis.js: 95)
    springConstant: number;        // spring stiffness (vis.js: 0.04)
    edgeWeightInfluence: number;   // stiffness × weight^influence (0 = ignore weights)
    // ── Mass ──
    degreeMass: boolean;           // mass = 1 + degree (hubs push harder, move slower)
    // ── Overlap ──
    preventOverlap: boolean;       // push apart overlapping nodes
    radiusScale: number;           // node radius = size × radiusScale
    // ── Central gravity ──
    centralGravity: number;        // pull toward origin (vis.js: 0.3)
    // ── Integration ──
    damping: number;               // velocity damping coefficient (vis.js: 0.09)
    timestep: number;              // integration timestep (vis.js: 0.5)
    maxVelocity: number;           // velocity clamp (vis.js: 50)
    minVelocity: number;           // stabilization threshold (vis.js: 0.75)
    // ── Limits ──
    maxIterations: number;
    frameBudget: number;           // ms per animation frame (see advance())
}

/** Ticks before a run stops by itself, settled or not */
export const DEFAULT_MAX_ITERATIONS = 1000;

const DEFAULTS: ForceLayoutConfig = {
    // Tuned for GraphGPU coordinate space (positions in [-1, 1] range).
    gravitationalConstant: -0.25,  // moderate repulsion
    barnesHutTheta: 0.3,           // Barnes-Hut approximation (0 = brute-force)
    springLength: 0.2,             // short rest length → compact clusters
    springConstant: 0.06,          // moderate spring stiffness
    edgeWeightInfluence: 1,        // stiffness proportional to edge weight
    degreeMass: true,              // spreads out hubs' neighborhoods
    preventOverlap: true,
    radiusScale: DEFAULT_RADIUS_SCALE,
    centralGravity: 0.012,         // strong pull → keeps graph centered and compact
    damping: 0.18,                 // higher damping → smooth elastic settling
    timestep: 0.35,                // smaller steps → stable integration
    maxVelocity: 0.06,             // prevent sudden jumps
    minVelocity: 0.0005,           // stabilization threshold
    maxIterations: DEFAULT_MAX_ITERATIONS,
    frameBudget: 8,                // ms per frame (see TICKS_PER_FRAME)
};

/**
 * Consecutive calm ticks (max velocity below minVelocity) before the
 * layout counts as settled. A single calm tick isn't enough: velocity
 * also drops to ~0 at the turning points of an oscillation.
 */
const STABLE_TICKS = 10;

/**
 * Max simulation ticks per animation frame (faster convergence).
 * Within the frame budget though: no further tick starts once it
 * would go past it, so a big graph runs 1 tick a frame instead of
 * blocking for several. At least one tick always runs.
 */
const TICKS_PER_FRAME = 3;

/**
 * Overlap pass: cells holding more nodes than this are skipped. That
 * only happens where the graph is still a dense ball (start of a
 * layout), which repulsion spreads out first; it keeps the pass at
 * O(n · cap) instead of O(n²) there.
 */
const OVERLAP_CELL_CAP = 48;

const now: () => number = typeof performance !== 'undefined'
    ? () => performance.now()
    : () => Date.now();

/**
 * Resolve on the next macrotask: lets the page handle input and
 * render. MessageChannel, since nested setTimeout(0)s get clamped
 * to 4 ms.
 */
export function nextTask(): Promise<void> {
    if (typeof MessageChannel === 'undefined') {
        return new Promise((resolve) => setTimeout(resolve, 0));
    }
    return new Promise((resolve) => {
        const channel = new MessageChannel();
        channel.port1.onmessage = () => {
            channel.port1.close();
            resolve();
        };
        channel.port2.postMessage(null);
    });
}

/** Options for stabilize() */
export interface StabilizeOptions {
    /** Max ticks (default: the layout's maxIterations) */
    iterations?: number;
    /** Called after every chunk of ticks */
    onProgress?: (iteration: number, energy: number) => void;
}

/**
 * The parts of a Graph the layout reads and writes. A plain object
 * with these fields works too (e.g. the copy inside a Web Worker).
 */
export type LayoutGraph = Pick<Graph,
    'nodeSlots' | 'edgeSlots' | 'positions' | 'sizes' | 'edgeIndices' | 'edgeWeights' |
    'isEdgeActive' | 'dirtyNodes' | 'dirtyEdges'>;

export class ForceLayout {
    private config: ForceLayoutConfig;
    // Per-node: vx, vy (interleaved)
    private velocities: Float32Array;
    // Per-node: fx, fy (interleaved, reset each tick); per unit mass
    private forces: Float32Array;
    // Per-node mass (degreeMass), recomputed each tick
    private masses: Float32Array = new Float32Array(0);
    private running: boolean = false;
    private iteration: number = 0;
    private calmTicks: number = 0;
    private frameId: number = 0;
    /** Bumped by stop(): a stabilize() loop from before quits */
    private runToken: number = 0;

    /** Overlap pass: spatial hash (bucket heads, per-node next), reused */
    private hashStart: Int32Array = new Int32Array(0);
    private hashFill: Int32Array = new Int32Array(0);
    private hashEntries: Int32Array = new Int32Array(0);

    /** Barnes-Hut quadtree — reused across ticks (no re-allocation) */
    private quadTree: QuadTree;
    /** Helper workers sharing the repulsion pass (see ParallelRepulsion) */
    private helpers: RepulsionPool | null = null;

    /** Animated mode: layout never auto-stops, physics always live */
    private animated: boolean = false;

    /** Pinned nodes: position set externally (e.g. by drag), skip integration */
    private pinned: Set<number> = new Set();

    // Callbacks
    onStart?: () => void;
    onTick?: (iteration: number, energy: number) => void;
    onStop?: () => void;

    constructor(
        private graph: LayoutGraph,
        options?: LayoutOptions,
    ) {
        const opts = resolveLayoutOptions<Partial<LayoutOptions>>(options);
        this.config = {
            gravitationalConstant: opts?.gravitationalConstant ?? DEFAULTS.gravitationalConstant,
            barnesHutTheta: opts?.barnesHutTheta ?? DEFAULTS.barnesHutTheta,
            springLength: opts?.springLength ?? DEFAULTS.springLength,
            springConstant: opts?.springConstant ?? DEFAULTS.springConstant,
            edgeWeightInfluence: opts?.edgeWeightInfluence ?? DEFAULTS.edgeWeightInfluence,
            degreeMass: opts?.degreeMass ?? DEFAULTS.degreeMass,
            preventOverlap: opts?.preventOverlap ?? DEFAULTS.preventOverlap,
            radiusScale: opts?.radiusScale ?? DEFAULTS.radiusScale,
            centralGravity: opts?.centralGravity ?? DEFAULTS.centralGravity,
            damping: opts?.damping ?? DEFAULTS.damping,
            timestep: opts?.timestep ?? DEFAULTS.timestep,
            maxVelocity: opts?.maxVelocity ?? DEFAULTS.maxVelocity,
            minVelocity: opts?.minVelocity ?? DEFAULTS.minVelocity,
            maxIterations: opts?.maxIterations ?? DEFAULTS.maxIterations,
            frameBudget: opts?.frameBudget ?? DEFAULTS.frameBudget,
        };

        const n = graph.nodeSlots;
        this.velocities = new Float32Array(n * 2);
        this.forces = new Float32Array(n * 2);
        this.quadTree = new QuadTree();
    }

    // =========================================================
    // Animated mode + Pinning
    // =========================================================

    setAnimated(enabled: boolean): void {
        this.animated = enabled;
        if (enabled && !this.running) {
            this.start();
        }
    }

    isAnimated(): boolean {
        return this.animated;
    }

    pin(nodeId: number): void {
        this.pinned.add(nodeId);
        this.velocities[nodeId * 2] = 0;
        this.velocities[nodeId * 2 + 1] = 0;
    }

    unpin(nodeId: number): void {
        this.pinned.delete(nodeId);
    }

    /** Node radius per unit of size changed (e.g. a new node size) */
    /** Share the repulsion pass with helper workers (the tree goes into shared memory) @internal */
    useHelpers(pool: RepulsionPool): void {
        this.helpers = pool;
        this.quadTree = new QuadTree(true);
    }

    setRadiusScale(scale: number): void {
        this.config.radiusScale = scale;
    }

    // =========================================================
    // Step / Start / Stop
    // =========================================================

    step(steps: number = 1): number {
        let maxVel = 0;
        for (let s = 0; s < steps; s++) {
            maxVel = this.tick();
            this.iteration++;
            if (this.settled(maxVel) && !this.animated) break;
        }
        return maxVel;
    }

    start(): void {
        if (this.running) return;
        this.running = true;
        this.restart();

        this.ensureBuffers();
        this.onStart?.();

        const loop = () => {
            if (!this.running) return;

            const { energy, finished } = this.advance();
            this.onTick?.(this.iteration, energy);

            if (finished && !this.animated) {
                this.stop();
                return;
            }

            this.frameId = requestAnimationFrame(loop);
        };

        this.frameId = requestAnimationFrame(loop);
    }

    /**
     * Run one animation frame's worth of ticks: up to TICKS_PER_FRAME,
     * within the frame budget (at least one). `finished` once the
     * layout has settled or used up its iterations (`limit`, default:
     * maxIterations; callers ignore it in animated mode).
     */
    advance(limit: number = this.config.maxIterations): { energy: number; finished: boolean } {
        let energy = 0;
        let settled = false;
        const budget = this.config.frameBudget;
        const start = now();
        for (let i = 1; i <= TICKS_PER_FRAME; i++) {
            energy = this.tick();
            this.iteration++;
            settled = this.settled(energy);
            if (i === TICKS_PER_FRAME || this.iteration >= limit) break;
            // Stop if another tick (as long as the average so far)
            // wouldn't fit in the budget
            const elapsed = now() - start;
            if (elapsed + elapsed / i > budget) break;
        }
        return { energy, finished: settled || this.iteration >= limit };
    }

    /**
     * Run the layout until it settles (or for `iterations` ticks), as
     * fast as it goes: in chunks of about `frameBudget` ms, yielding
     * to the page in between (so it stays responsive, and renders the
     * progress). Not paced by animation frames, so it gets there much
     * sooner than start(). stop() cancels it. Resolves with the ticks
     * run.
     */
    async stabilize(opts: StabilizeOptions = {}): Promise<number> {
        this.stop();
        const token = this.runToken;
        const limit = opts.iterations ?? this.config.maxIterations;
        const budget = this.config.frameBudget;
        this.running = true;
        this.iteration = 0;
        this.calmTicks = 0;
        this.ensureBuffers();
        this.onStart?.();

        while (this.iteration < limit) {
            // A chunk: at least one tick, then as many as fit in the budget
            const start = now();
            let energy: number;
            let settled: boolean;
            for (let i = 1; ; i++) {
                energy = this.tick();
                this.iteration++;
                settled = this.settled(energy);
                if (settled || this.iteration >= limit) break;
                const elapsed = now() - start;
                if (elapsed + elapsed / i > budget) break;
            }
            this.onTick?.(this.iteration, energy);
            opts.onProgress?.(this.iteration, energy);
            if (settled) break;

            await nextTask();
            // Stopped (or restarted) meanwhile
            if (token !== this.runToken) return this.iteration;
        }
        this.stop();
        return this.iteration;
    }

    /** Reset the per-run counters, as start() does */
    restart(): void {
        this.calmTicks = 0;
        if (!this.animated) this.iteration = 0;
    }

    /** Ticks run so far (in this run) */
    get iterations(): number {
        return this.iteration;
    }

    stop(): void {
        this.runToken++;
        // Cancel the pending frame, so a quick stop() + start()
        // can't leave two loops running
        if (this.frameId) {
            cancelAnimationFrame(this.frameId);
            this.frameId = 0;
        }
        if (!this.running) return;
        this.running = false;
        this.onStop?.();
    }

    isRunning(): boolean {
        return this.running;
    }

    /** Stop and release resources */
    destroy(): void {
        this.stop();
    }

    reset(): void {
        this.velocities.fill(0);
        this.forces.fill(0);
        this.iteration = 0;
        this.calmTicks = 0;
    }

    /** Track calm ticks; true once the layout has been calm for a while */
    private settled(maxVel: number): boolean {
        this.calmTicks = maxVel < this.config.minVelocity ? this.calmTicks + 1 : 0;
        return this.calmTicks >= STABLE_TICKS;
    }

    // =========================================================
    // Core simulation tick (vis.js-style physics)
    // =========================================================

    private tick(): number {
        // Grow first: nodes may have been added since the last tick,
        // and the locals below must point at the resized buffers
        this.ensureBuffers();

        const n = this.graph.nodeSlots;
        const pos = this.graph.positions;
        const vel = this.velocities;
        const forces = this.forces;
        const edgeIdx = this.graph.edgeIndices;
        const edgeCount = this.graph.edgeSlots;
        const sizes = this.graph.sizes;
        const pinned = this.pinned;
        const cfg = this.config;

        // Reset forces
        forces.fill(0);

        // Masses (null: all 1). Forces are accumulated per unit mass
        // (accelerations): F/m for springs, and repulsion from j pulls
        // with j's mass (F = G·mi·mj/d², a = F/mi)
        const masses = cfg.degreeMass ? this.computeMasses(n, sizes, edgeIdx, edgeCount) : null;

        // ── 1. Node-node repulsion ──
        const G = cfg.gravitationalConstant;
        if (G !== 0) {
            if (cfg.barnesHutTheta > 0) {
                // Barnes-Hut: O(n log n)
                this.repulsionBarnesHut(n, pos, sizes, forces, G, cfg.barnesHutTheta, masses);
            } else {
                // Brute-force: O(n²)
                this.repulsionBruteForce(n, pos, sizes, forces, G, masses);
            }
        }

        // ── 1b. Overlap: push apart nodes whose circles overlap ──
        if (cfg.preventOverlap && cfg.radiusScale > 0) {
            this.repulsionOverlap(n, pos, sizes, forces, cfg.radiusScale, masses);
        }

        // ── 2. Edge springs (Hooke's law) ──
        // vis.js: springForce = springConstant * (springLength - distance) / distance
        // Stiffness scaled by the edge's weight (springFactor)
        const springK = cfg.springConstant;
        const springL = cfg.springLength;
        const weights = this.graph.edgeWeights;
        const influence = cfg.edgeWeightInfluence;

        for (let e = 0; e < edgeCount; e++) {
            if (!this.graph.isEdgeActive(e)) continue;

            const src = edgeIdx[e * 2];
            const tgt = edgeIdx[e * 2 + 1];
            if (sizes[src] <= 0 || sizes[tgt] <= 0) continue;
            const k = influence === 0 ? springK : springK * springFactor(weights[e], influence);
            if (k === 0) continue;

            const sx = src * 2, sy = sx + 1;
            const tx = tgt * 2, ty = tx + 1;

            const dx = pos[sx] - pos[tx];
            const dy = pos[sy] - pos[ty];
            const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 0.01);

            // Hooke's law with rest length
            const springForce = k * (springL - dist) / dist;
            const fx = dx * springForce;
            const fy = dy * springForce;

            if (masses) {
                const ms = masses[src], mt = masses[tgt];
                forces[sx] += fx / ms;
                forces[sy] += fy / ms;
                forces[tx] -= fx / mt;
                forces[ty] -= fy / mt;
            } else {
                forces[sx] += fx;
                forces[sy] += fy;
                forces[tx] -= fx;
                forces[ty] -= fy;
            }
        }

        // ── 3. Central gravity ──
        // vis.js: gravityForce = centralGravity / distance (toward origin)
        const cg = cfg.centralGravity;
        if (cg !== 0) {
            for (let i = 0; i < n; i++) {
                if (sizes[i] <= 0) continue;
                const ix = i * 2;
                const iy = ix + 1;
                const dx = -pos[ix];
                const dy = -pos[iy];
                const dist = Math.max(Math.sqrt(dx * dx + dy * dy), 0.01);
                const gForce = cg / dist;
                forces[ix] += dx * gForce;
                forces[iy] += dy * gForce;
            }
        }

        // ── 4. Velocity integration + position update ──
        // vis.js: v += (F - damping*v) / mass * dt; x += v * dt
        const dt = cfg.timestep;
        const damp = cfg.damping;
        const maxV = cfg.maxVelocity;
        let maxNodeVel = 0;

        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            if (pinned.has(i)) continue;

            const ix = i * 2;
            const iy = ix + 1;

            // acceleration = (force - damping*velocity) / mass
            const ax = forces[ix] - damp * vel[ix];
            const ay = forces[iy] - damp * vel[iy];

            vel[ix] += ax * dt;
            vel[iy] += ay * dt;

            // Clamp velocity
            if (Math.abs(vel[ix]) > maxV) vel[ix] = vel[ix] > 0 ? maxV : -maxV;
            if (Math.abs(vel[iy]) > maxV) vel[iy] = vel[iy] > 0 ? maxV : -maxV;

            // Update position
            pos[ix] += vel[ix] * dt;
            pos[iy] += vel[iy] * dt;

            const nodeVel = Math.sqrt(vel[ix] * vel[ix] + vel[iy] * vel[iy]);
            if (nodeVel > maxNodeVel) maxNodeVel = nodeVel;
        }

        this.graph.dirtyNodes = true;
        this.graph.dirtyEdges = true;

        return maxNodeVel;
    }

    // =========================================================
    // Repulsion strategies
    // =========================================================

    /**
     * Barnes-Hut approximation: O(n log n).
     * Builds a quadtree, then walks it per-node, approximating
     * distant clusters as single point masses.
     */
    private repulsionBarnesHut(
        n: number,
        pos: Float32Array,
        sizes: Float32Array,
        forces: Float32Array,
        G: number,
        theta: number,
        masses: Float32Array | null,
    ): void {
        // Rebuild quadtree (O(n), the tree object is reused)
        this.quadTree.build(pos, sizes, n, masses);
        if (this.helpers && n >= PARALLEL_MIN_NODES &&
            this.helpers.compute(this.quadTree, n, pos, sizes, forces, G, theta, masses)) return;

        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            const ix = i * 2;
            const iy = ix + 1;

            const [fx, fy] = this.quadTree.computeForce(
                i, pos[ix], pos[iy], G, theta,
            );

            forces[ix] += fx;
            forces[iy] += fy;
        }
    }

    /**
     * Brute-force O(n²) repulsion. Used when barnesHutTheta = 0
     * or for very small graphs where the overhead isn't worth it.
     */
    private repulsionBruteForce(
        n: number,
        pos: Float32Array,
        sizes: Float32Array,
        forces: Float32Array,
        G: number,
        masses: Float32Array | null,
    ): void {
        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            const ix = i * 2;
            const iy = ix + 1;
            const mi = masses ? masses[i] : 1;

            for (let j = i + 1; j < n; j++) {
                if (sizes[j] <= 0) continue;
                const jx = j * 2;
                const jy = jx + 1;

                let dx = pos[ix] - pos[jx];
                let dy = pos[iy] - pos[jy];
                let dist = Math.sqrt(dx * dx + dy * dy);

                if (dist === 0) {
                    // Coincident: push apart in a fixed (per pair) direction
                    const [ux, uy] = coincidentDirection(i, j);
                    dx = 0.1 * ux;
                    dy = 0.1 * uy;
                    dist = 0.1;
                }

                // G is negative → force pushes nodes apart. Per unit
                // mass: F = G·mi·mj/d², so i feels mj and j feels mi
                const forceMag = G / (dist * dist);
                const fx = (dx / dist) * forceMag;
                const fy = (dy / dist) * forceMag;
                const mj = masses ? masses[j] : 1;

                // Newton's 3rd law
                forces[ix] -= fx * mj;
                forces[iy] -= fy * mj;
                forces[jx] += fx * mi;
                forces[jy] += fy * mi;
            }
        }
    }

    /**
     * Contact force between overlapping nodes: F = k·overlap, along
     * the line between them (radius = size × radiusScale).
     *
     * Candidate pairs come from a spatial hash with cells about as big
     * as an average node; a node goes into every cell its bounding box
     * covers (big ones into many), and a pair is handled only in the
     * cell holding the corner of their boxes' overlap, so once.
     *
     * Where the graph is still a dense ball (start of a layout: every
     * node overlaps many) this would be O(n²): crowded cells are
     * skipped (OVERLAP_CELL_CAP) and repulsion spreads them out first.
     * Once nodes are spread, it's O(n).
     */
    private repulsionOverlap(
        n: number,
        pos: Float32Array,
        sizes: Float32Array,
        forces: Float32Array,
        radiusScale: number,
        masses: Float32Array | null,
    ): void {
        let sumSize = 0;
        let active = 0;
        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            if (!Number.isFinite(pos[i * 2]) || !Number.isFinite(pos[i * 2 + 1])) continue;
            sumSize += sizes[i];
            active++;
        }
        if (active < 2) return;
        const cell = 2 * (sumSize / active) * radiusScale;
        if (!(cell > 0)) return;
        const inv = 1 / cell;

        // Cell range of a node's box, per axis
        const lo = (v: number, r: number) => Math.floor((v - r) * inv);
        const hi = (v: number, r: number) => Math.floor((v + r) * inv);

        // Hash table: power of two, ≥ 2 slots per node
        let slots = 1;
        while (slots < active * 2) slots <<= 1;
        const mask = slots - 1;
        const slotOf = (cx: number, cy: number) =>
            (Math.imul(cx, 0x9E3779B1) ^ Math.imul(cy, 0x85EBCA77)) & mask;

        // Counting sort of (slot, node) entries: count, prefix, fill
        if (this.hashStart.length !== slots + 1) this.hashStart = new Int32Array(slots + 1);
        const start = this.hashStart;
        start.fill(0);
        let entries = 0;
        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            const x = pos[i * 2], y = pos[i * 2 + 1];
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            const r = sizes[i] * radiusScale;
            const x1 = hi(x, r), y1 = hi(y, r);
            for (let cy = lo(y, r); cy <= y1; cy++) {
                for (let cx = lo(x, r); cx <= x1; cx++) {
                    start[slotOf(cx, cy) + 1]++;
                    entries++;
                }
            }
        }

        for (let k = 0; k < slots; k++) start[k + 1] += start[k];
        if (this.hashEntries.length < entries) this.hashEntries = new Int32Array(entries);
        const list = this.hashEntries;
        const fill = this.hashFill.length >= slots ? this.hashFill : (this.hashFill = new Int32Array(slots));
        fill.set(start.subarray(0, slots));
        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            const x = pos[i * 2], y = pos[i * 2 + 1];
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            const r = sizes[i] * radiusScale;
            const x1 = hi(x, r), y1 = hi(y, r);
            for (let cy = lo(y, r); cy <= y1; cy++) {
                for (let cx = lo(x, r); cx <= x1; cx++) list[fill[slotOf(cx, cy)]++] = i;
            }
        }

        for (let i = 0; i < n; i++) {
            if (sizes[i] <= 0) continue;
            const xi = pos[i * 2], yi = pos[i * 2 + 1];
            if (!Number.isFinite(xi) || !Number.isFinite(yi)) continue;
            const ri = sizes[i] * radiusScale;
            const mi = masses ? masses[i] : 1;
            const x1 = hi(xi, ri), y1 = hi(yi, ri);
            for (let cy = lo(yi, ri); cy <= y1; cy++) {
                for (let cx = lo(xi, ri); cx <= x1; cx++) {
                    const h = slotOf(cx, cy);
                    if (start[h + 1] - start[h] > OVERLAP_CELL_CAP) continue; // dense ball
                    for (let k = start[h]; k < start[h + 1]; k++) {
                        const j = list[k];
                        if (j <= i) continue; // each pair from its lower id
                        const rj = sizes[j] * radiusScale;
                        const xj = pos[j * 2], yj = pos[j * 2 + 1];
                        // Handled in the cell of the boxes' overlap corner only
                        // (same arithmetic as lo(), so the cells agree exactly)
                        if (Math.floor(Math.max(xi - ri, xj - rj) * inv) !== cx) continue;
                        if (Math.floor(Math.max(yi - ri, yj - rj) * inv) !== cy) continue;
                        const rr = ri + rj;
                        let dx = xi - xj;
                        let dy = yi - yj;
                        const d2 = dx * dx + dy * dy;
                        if (d2 >= rr * rr) continue;
                        let d = Math.sqrt(d2);
                        const overlap = rr - d;
                        if (d < 1e-9) {
                            const [ux, uy] = coincidentDirection(i, j);
                            dx = ux; dy = uy; d = 1;
                        }
                        // Push apart, per unit mass
                        const f = OVERLAP_STIFFNESS * overlap / d;
                        const mj = masses ? masses[j] : 1;
                        forces[i * 2] += dx * f / mi;
                        forces[i * 2 + 1] += dy * f / mi;
                        forces[j * 2] -= dx * f / mj;
                        forces[j * 2 + 1] -= dy * f / mj;
                    }
                }
            }
        }
    }

    /**
     * Mass per node: 1 + degree, relative to a typical node's (see
     * degreeMass()). Edges count like the GPU layout's springs:
     * active, between two active nodes, not self-loops.
     */
    private computeMasses(n: number, sizes: Float32Array, edgeIdx: Uint32Array, edgeCount: number): Float32Array {
        if (this.masses.length < n) this.masses = new Float32Array(n);
        const m = this.masses;
        m.fill(0, 0, n);
        for (let e = 0; e < edgeCount; e++) {
            if (!this.graph.isEdgeActive(e)) continue;
            const a = edgeIdx[e * 2], b = edgeIdx[e * 2 + 1];
            if (a === b || sizes[a] <= 0 || sizes[b] <= 0) continue;
            m[a]++;
            m[b]++;
        }
        const base = baseMass((i) => m[i], sizes, n);
        for (let i = 0; i < n; i++) m[i] = degreeMass(m[i], base);
        return m;
    }

    // =========================================================
    // Buffer management
    // =========================================================

    private ensureBuffers(): void {
        const needed = this.graph.nodeSlots * 2;
        if (this.velocities.length < needed) {
            const oldVel = this.velocities;
            this.velocities = new Float32Array(needed);
            this.velocities.set(oldVel.subarray(0, Math.min(oldVel.length, needed)));
        }
        if (this.forces.length < needed) {
            this.forces = new Float32Array(needed);
        }
    }
}
