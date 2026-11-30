// ============================================================
// graphGPU - Structured Layouts
// ============================================================
// Static layouts that follow the graph's structure:
//
//   hierarchical  layers along edge direction (Sugiyama-style:
//                 cycles broken, longest-path layering, barycenter
//                 ordering), for DAGs: dependencies, lineage...
//   tree          a BFS tree from the root(s), parents centered
//                 over their children
//   radial        the same tree on rings around the root
//   concentric    rings by a value (default: degree), highest in
//                 the middle
//
// All O(V + E) (plus sorting), deterministic, and per connected
// component where it matters (packed side by side).
// ============================================================

import type { Graph } from '../core/Graph.js';
import type { NodeId } from '../types/index.js';
import type { StaticLayoutOptions } from './StaticLayouts.js';

export type LayoutDirection = 'TB' | 'BT' | 'LR' | 'RL';

export interface StructuredLayoutOptions extends StaticLayoutOptions {
    /**
     * Flow direction (hierarchical, tree): top to bottom, bottom to
     * top, left to right, right to left. Default: 'TB'
     */
    direction?: LayoutDirection;
    /** Distance between layers / tree levels / rings. Default: 2.5 × spacing */
    levelSpacing?: number;
    /**
     * Root(s) (tree, radial): one per component at most. Default: per
     * component, a node without incoming edges (the one with the most
     * outgoing), else the one with the highest degree.
     */
    roots?: NodeId[];
    /** concentric: a node's value; higher values go further in. Default: degree */
    value?: (id: NodeId) => number;
}

// -----------------------------------------------------------
// Adjacency (active nodes and edges, no self-loops)
// -----------------------------------------------------------

interface Adjacency {
    /** Active node ids, ascending */
    nodes: NodeId[];
    /** Node slot → index into `nodes` (-1 = inactive) */
    index: Int32Array;
    /** Outgoing / incoming / both, CSR over node indices */
    outStart: Uint32Array; out: Uint32Array;
    inStart: Uint32Array; inn: Uint32Array;
    allStart: Uint32Array; all: Uint32Array;
}

function csr(n: number, pairs: Uint32Array, count: number, from: 0 | 1): { start: Uint32Array; list: Uint32Array } {
    const start = new Uint32Array(n + 1);
    for (let e = 0; e < count; e++) start[pairs[e * 2 + from] + 1]++;
    for (let i = 0; i < n; i++) start[i + 1] += start[i];
    const fill = start.slice(0, n);
    const list = new Uint32Array(count);
    for (let e = 0; e < count; e++) list[fill[pairs[e * 2 + from]]++] = pairs[e * 2 + 1 - from];
    return { start, list };
}

function adjacency(graph: Graph): Adjacency {
    const nodes = [...graph.activeNodeIds()];
    const index = new Int32Array(graph.nodeSlots).fill(-1);
    nodes.forEach((id, i) => { index[id] = i; });

    const idx = graph.edgeIndices;
    const pairs = new Uint32Array(graph.numEdges * 2);
    let m = 0;
    for (let e = 0; e < graph.edgeSlots; e++) {
        if (!graph.isEdgeActive(e)) continue;
        const a = index[idx[e * 2]], b = index[idx[e * 2 + 1]];
        if (a < 0 || b < 0 || a === b) continue;
        pairs[m * 2] = a;
        pairs[m * 2 + 1] = b;
        m++;
    }
    const n = nodes.length;
    const outs = csr(n, pairs, m, 0);
    const ins = csr(n, pairs, m, 1);
    // Both directions: concatenate the out- and in-lists per node
    const allStart = new Uint32Array(n + 1);
    for (let i = 0; i < n; i++) {
        allStart[i + 1] = allStart[i] + (outs.start[i + 1] - outs.start[i]) + (ins.start[i + 1] - ins.start[i]);
    }
    const all = new Uint32Array(m * 2);
    for (let i = 0; i < n; i++) {
        let k = allStart[i];
        for (let e = outs.start[i]; e < outs.start[i + 1]; e++) all[k++] = outs.list[e];
        for (let e = ins.start[i]; e < ins.start[i + 1]; e++) all[k++] = ins.list[e];
    }
    return {
        nodes, index,
        outStart: outs.start, out: outs.list,
        inStart: ins.start, inn: ins.list,
        allStart, all,
    };
}

/** Weakly connected components, each as node indices (in ascending order of their first node) */
function components(adj: Adjacency): number[][] {
    const n = adj.nodes.length;
    const seen = new Uint8Array(n);
    const result: number[][] = [];
    const stack: number[] = [];
    for (let s = 0; s < n; s++) {
        if (seen[s]) continue;
        const comp: number[] = [];
        seen[s] = 1;
        stack.push(s);
        while (stack.length) {
            const v = stack.pop()!;
            comp.push(v);
            for (let k = adj.allStart[v]; k < adj.allStart[v + 1]; k++) {
                const w = adj.all[k];
                if (!seen[w]) { seen[w] = 1; stack.push(w); }
            }
        }
        comp.sort((a, b) => a - b);
        result.push(comp);
    }
    return result;
}

// -----------------------------------------------------------
// Placement helpers
// -----------------------------------------------------------

/**
 * Write positions: `pos` holds (x along the layer, layer coordinate)
 * per node index; the direction maps them to world axes, and the
 * whole thing is centered on `center`.
 */
function placeOriented(
    graph: Graph, adj: Adjacency, pos: Float64Array, placed: Uint8Array,
    direction: LayoutDirection, center: [number, number],
): void {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const world = new Float64Array(pos.length);
    for (let i = 0; i < adj.nodes.length; i++) {
        if (!placed[i]) continue;
        const along = pos[i * 2], level = pos[i * 2 + 1];
        let x: number, y: number;
        switch (direction) {
            case 'BT': x = along; y = level; break;
            case 'LR': x = level; y = -along; break;
            case 'RL': x = -level; y = -along; break;
            default: x = along; y = -level; break; // TB: first layer on top
        }
        world[i * 2] = x;
        world[i * 2 + 1] = y;
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    }
    if (minX === Infinity) return;
    const dx = center[0] - (minX + maxX) / 2;
    const dy = center[1] - (minY + maxY) / 2;
    for (let i = 0; i < adj.nodes.length; i++) {
        if (!placed[i]) continue;
        graph.setNodePosition(adj.nodes[i], world[i * 2] + dx, world[i * 2 + 1] + dy);
    }
}

function settings(opts: StructuredLayoutOptions) {
    const spacing = opts.spacing ?? 0.08;
    return {
        spacing,
        level: opts.levelSpacing ?? spacing * 2.5,
        direction: opts.direction ?? 'TB',
        center: opts.center ?? [0, 0] as [number, number],
    };
}

// -----------------------------------------------------------
// Hierarchical
// -----------------------------------------------------------

/** Barycenter sweeps per direction: enough to untangle most graphs */
const ORDER_SWEEPS = 4;

/**
 * Layered layout along edge direction (source above target, with
 * 'TB'). Cycles are broken by ignoring DFS back edges; each node goes
 * one layer below its lowest predecessor (longest path); nodes in a
 * layer are ordered to reduce crossings (barycenter heuristic).
 * Components are laid out separately, side by side.
 */
export function hierarchicalLayout(graph: Graph, opts: StructuredLayoutOptions = {}): void {
    const adj = adjacency(graph);
    const n = adj.nodes.length;
    if (n === 0) return;
    const { spacing, level, direction, center } = settings(opts);

    // 1. Break cycles: an edge to a node still on the DFS stack is a back edge
    const backEdge = new Uint8Array(adj.out.length);
    const state = new Uint8Array(n); // 0 new, 1 on stack, 2 done
    const stackNode: number[] = [];
    const stackEdge: number[] = [];
    // Start from sources first, so back edges are the "late" ones
    const starts: number[] = [];
    for (let i = 0; i < n; i++) if (adj.inStart[i + 1] === adj.inStart[i]) starts.push(i);
    for (let i = 0; i < n; i++) starts.push(i);
    for (const s of starts) {
        if (state[s]) continue;
        state[s] = 1;
        stackNode.push(s);
        stackEdge.push(adj.outStart[s]);
        while (stackNode.length) {
            const top = stackNode.length - 1;
            const v = stackNode[top];
            const e = stackEdge[top];
            if (e >= adj.outStart[v + 1]) {
                state[v] = 2;
                stackNode.pop();
                stackEdge.pop();
                continue;
            }
            stackEdge[top] = e + 1;
            const w = adj.out[e];
            if (state[w] === 1) backEdge[e] = 1;
            else if (state[w] === 0) {
                state[w] = 1;
                stackNode.push(w);
                stackEdge.push(adj.outStart[w]);
            }
        }
    }

    // 2. Longest-path layering over the remaining (acyclic) edges, Kahn order
    const indeg = new Uint32Array(n);
    for (let v = 0; v < n; v++) {
        for (let e = adj.outStart[v]; e < adj.outStart[v + 1]; e++) if (!backEdge[e]) indeg[adj.out[e]]++;
    }
    const layer = new Uint32Array(n);
    const queue: number[] = [];
    for (let v = 0; v < n; v++) if (indeg[v] === 0) queue.push(v);
    for (let q = 0; q < queue.length; q++) {
        const v = queue[q];
        for (let e = adj.outStart[v]; e < adj.outStart[v + 1]; e++) {
            if (backEdge[e]) continue;
            const w = adj.out[e];
            if (layer[v] + 1 > layer[w]) layer[w] = layer[v] + 1;
            if (--indeg[w] === 0) queue.push(w);
        }
    }

    // 3. Per component: order within layers, then coordinates
    const pos = new Float64Array(n * 2);
    const placed = new Uint8Array(n);
    const order = new Float64Array(n); // position of a node within its layer
    let offset = 0;
    for (const comp of components(adj)) {
        // Layers of this component, in Kahn (topological) order to start with
        const inComp = new Set(comp);
        const layers: number[][] = [];
        for (const v of queue) {
            if (!inComp.has(v)) continue;
            (layers[layer[v]] ??= []).push(v);
        }
        for (const l of layers) if (l) l.forEach((v, k) => { order[v] = k; });

        const sweep = (l: number[], useIn: boolean) => {
            const bary = new Map<number, number>();
            for (const v of l) {
                let sum = 0, count = 0;
                const start = useIn ? adj.inStart : adj.outStart;
                const list = useIn ? adj.inn : adj.out;
                for (let e = start[v]; e < start[v + 1]; e++) {
                    const w = list[e];
                    // Only neighbors already ordered on the side we come from
                    if (useIn ? layer[w] < layer[v] : layer[w] > layer[v]) { sum += order[w]; count++; }
                }
                bary.set(v, count > 0 ? sum / count : order[v]);
            }
            l.sort((a, b) => (bary.get(a)! - bary.get(b)!) || (order[a] - order[b]));
            l.forEach((v, k) => { order[v] = k; });
        };
        for (let s = 0; s < ORDER_SWEEPS; s++) {
            for (let i = 1; i < layers.length; i++) if (layers[i]) sweep(layers[i], true);
            for (let i = layers.length - 2; i >= 0; i--) if (layers[i]) sweep(layers[i], false);
        }

        // Coordinates: each layer centered on the component's middle
        let width = 0;
        for (const l of layers) if (l) width = Math.max(width, l.length);
        const mid = offset + ((width - 1) * spacing) / 2;
        for (let li = 0; li < layers.length; li++) {
            const l = layers[li];
            if (!l) continue;
            const start = mid - ((l.length - 1) * spacing) / 2;
            l.forEach((v, k) => {
                pos[v * 2] = start + k * spacing;
                pos[v * 2 + 1] = li * level;
                placed[v] = 1;
            });
        }
        offset += width * spacing + spacing; // one empty slot between components
    }

    placeOriented(graph, adj, pos, placed, direction, center);
}

// -----------------------------------------------------------
// Tree / radial
// -----------------------------------------------------------

interface Forest {
    /** Node indices in BFS order, per tree */
    trees: number[][];
    depth: Uint32Array;
    /** Children per node index, in BFS discovery order */
    children: number[][];
    /** Leaf-slot coordinate along the level (parents centered over children) */
    along: Float64Array;
    /** Total leaf slots used */
    width: number;
}

/** Pick a root for a component: a source with the most out-edges, else the highest degree */
function pickRoot(adj: Adjacency, comp: number[]): number {
    let best = -1, bestScore = -1;
    for (const v of comp) {
        const indeg = adj.inStart[v + 1] - adj.inStart[v];
        const outdeg = adj.outStart[v + 1] - adj.outStart[v];
        // Sources first (offset by a big number), then by degree
        const score = (indeg === 0 ? 1e9 : 0) + (indeg === 0 ? outdeg : indeg + outdeg);
        if (score > bestScore) { best = v; bestScore = score; }
    }
    return best;
}

/** BFS trees (edges in both directions) from the roots, one per component */
function bfsForest(adj: Adjacency, roots: NodeId[] | undefined): Forest {
    const n = adj.nodes.length;
    const depth = new Uint32Array(n);
    const children: number[][] = Array.from({ length: n }, () => []);
    const seen = new Uint8Array(n);
    const trees: number[][] = [];

    const grow = (root: number) => {
        const order = [root];
        seen[root] = 1;
        for (let q = 0; q < order.length; q++) {
            const v = order[q];
            for (let k = adj.allStart[v]; k < adj.allStart[v + 1]; k++) {
                const w = adj.all[k];
                if (seen[w]) continue;
                seen[w] = 1;
                depth[w] = depth[v] + 1;
                children[v].push(w);
                order.push(w);
            }
        }
        trees.push(order);
    };

    // Given roots first (in the order given), then one per remaining component
    for (const id of roots ?? []) {
        const v = id >= 0 && id < adj.index.length ? adj.index[id] : -1;
        if (v >= 0 && !seen[v]) grow(v);
    }
    for (const comp of components(adj)) {
        if (seen[comp[0]]) continue;
        grow(pickRoot(adj, comp));
    }

    // Leaf slots come from assignLeafSlots()
    return { trees, depth, children, along: new Float64Array(n), width: 0 };
}

/**
 * Leaves in tree order: a DFS that visits children in order, so
 * every subtree gets a contiguous range of leaf slots (no crossings).
 */
function assignLeafSlots(forest: Forest): void {
    let next = 0;
    const stack: number[] = [];
    const { children, along } = forest;
    for (const tree of forest.trees) {
        stack.push(tree[0]);
        const post: number[] = [];
        while (stack.length) {
            const v = stack.pop()!;
            post.push(v);
            const kids = children[v];
            if (kids.length === 0) along[v] = next++;
            for (let k = kids.length - 1; k >= 0; k--) stack.push(kids[k]);
        }
        // Parents in the middle of their first and last child (deepest first)
        for (let i = post.length - 1; i >= 0; i--) {
            const v = post[i];
            const kids = children[v];
            if (kids.length > 0) along[v] = (along[kids[0]] + along[kids[kids.length - 1]]) / 2;
        }
    }
    forest.width = next;
}

/**
 * Tree layout: a BFS tree from the root(s) (one per component; edges
 * followed in both directions), one level per depth, every subtree
 * over its own range of leaf slots and parents centered over their
 * children. Trees side by side.
 */
export function treeLayout(graph: Graph, opts: StructuredLayoutOptions = {}): void {
    const adj = adjacency(graph);
    const n = adj.nodes.length;
    if (n === 0) return;
    const { spacing, level, direction, center } = settings(opts);
    const forest = bfsForest(adj, opts.roots);
    assignLeafSlots(forest);

    const pos = new Float64Array(n * 2);
    const placed = new Uint8Array(n).fill(1);
    for (let v = 0; v < n; v++) {
        pos[v * 2] = forest.along[v] * spacing;
        pos[v * 2 + 1] = forest.depth[v] * level;
    }
    placeOriented(graph, adj, pos, placed, direction, center);
}

/**
 * Radial tree: the tree layout on rings, the root in the middle
 * and each level a ring further out (at least `levelSpacing`, more
 * where a ring needs room for its nodes), every subtree in its own
 * wedge. Several trees share the circle around an empty middle.
 */
export function radialLayout(graph: Graph, opts: StructuredLayoutOptions = {}): void {
    const adj = adjacency(graph);
    const n = adj.nodes.length;
    if (n === 0) return;
    const { spacing, level, center } = settings(opts);
    const forest = bfsForest(adj, opts.roots);
    assignLeafSlots(forest);

    // Several trees: their roots go on the first ring
    const shift = forest.trees.length > 1 ? 1 : 0;
    const slots = Math.max(1, forest.width);
    let maxDepth = 0;
    for (let v = 0; v < n; v++) maxDepth = Math.max(maxDepth, forest.depth[v] + shift);

    // Ring radii: at least `level` apart, and big enough that the
    // closest two nodes on a ring (Δ leaf slots apart: their chord is
    // 2r·sin(π·Δ/slots)) are `spacing` apart
    const byDepth: number[][] = Array.from({ length: maxDepth + 1 }, () => []);
    for (let v = 0; v < n; v++) byDepth[forest.depth[v] + shift].push(forest.along[v]);
    const radius = new Float64Array(maxDepth + 1);
    for (let d = 1; d <= maxDepth; d++) {
        const along = byDepth[d].sort((a, b) => a - b);
        let gap = slots;
        for (let k = 1; k < along.length; k++) gap = Math.min(gap, along[k] - along[k - 1]);
        if (along.length > 1) gap = Math.min(gap, slots - along[along.length - 1] + along[0]);
        const fit = along.length > 1 ? spacing / (2 * Math.sin(Math.min(Math.PI / 2, (Math.PI * gap) / slots))) : 0;
        radius[d] = Math.max(radius[d - 1] + level, fit);
    }

    const [cx, cy] = center;
    for (let v = 0; v < n; v++) {
        const r = radius[forest.depth[v] + shift];
        const angle = ((forest.along[v] + 0.5) / slots) * Math.PI * 2 - Math.PI / 2;
        graph.setNodePosition(adj.nodes[v], cx + Math.cos(angle) * r, cy + Math.sin(angle) * r);
    }
}

// -----------------------------------------------------------
// Concentric
// -----------------------------------------------------------

/** Distinct value levels (rings, before splitting full ones) */
const CONCENTRIC_LEVELS = 5;

/**
 * Concentric rings by value (default: degree), highest in the
 * middle. Values are bucketed into a few levels; a level that
 * doesn't fit its ring (nodes `spacing` apart) spills onto more.
 */
export function concentricLayout(graph: Graph, opts: StructuredLayoutOptions = {}): void {
    const adj = adjacency(graph);
    const n = adj.nodes.length;
    if (n === 0) return;
    const { spacing, level, center } = settings(opts);
    const value = opts.value
        ?? ((id: NodeId) => {
            const v = adj.index[id];
            return adj.allStart[v + 1] - adj.allStart[v];
        });

    const values = adj.nodes.map((id) => {
        const v = value(id);
        return Number.isFinite(v) ? v : 0;
    });
    let min = Infinity, max = -Infinity;
    for (const v of values) { min = Math.min(min, v); max = Math.max(max, v); }
    const width = (max - min) / CONCENTRIC_LEVELS || 1;
    const bucket = (v: number) => Math.min(CONCENTRIC_LEVELS - 1, Math.floor((max - v) / width));

    // Highest first; ties by tag, then id (stable, like the other static layouts)
    const order = adj.nodes.map((_, i) => i);
    const tags = adj.nodes.map((id) => graph.getNodeTag(id) ?? '');
    order.sort((a, b) => (values[b] - values[a]) || (tags[a] < tags[b] ? -1 : tags[a] > tags[b] ? 1 : 0) || (a - b));

    // Fill rings: a new ring on a new level, or once the ring is full
    const rings: number[][] = [];
    let ringBucket = -1;
    for (const i of order) {
        const b = bucket(values[i]);
        const current = rings[rings.length - 1];
        const r = (rings.length - 1) * level;
        const capacity = rings.length === 1 ? 1 : Math.max(1, Math.floor((2 * Math.PI * r) / spacing));
        if (!current || b !== ringBucket || current.length >= capacity) {
            rings.push([i]);
            ringBucket = b;
        } else {
            current.push(i);
        }
    }

    const [cx, cy] = center;
    rings.forEach((members, k) => {
        // The middle ring holds one node at the center; others go around
        const r = k * level;
        members.forEach((i, j) => {
            const angle = (j / members.length) * Math.PI * 2 - Math.PI / 2;
            graph.setNodePosition(adj.nodes[i], cx + Math.cos(angle) * r, cy + Math.sin(angle) * r);
        });
    });
}
