// ============================================================
// graphGPU - Graph Data Structure
// ============================================================
// Struct-of-Arrays layout for GPU-friendly data.
// All node/edge data lives in contiguous typed arrays.
// Object accessors are compile-time only views.
// ============================================================

import { PairIndex } from './PairIndex.js';
import type { EdgeDash, EdgeStyle, NodeShape, NodeStyle, ImageSource } from '../types/index.js';
import type {
    NodeId, EdgeId, Node, Edge,
    NodeInput, EdgeInput,
} from '../types/index.js';
import { TagColorMap } from '../utils/palette.js';
import { parseColor, writeColorToBuffer, type RGBA } from '../utils/color.js';
import { seededRandom, hashPoint } from '../utils/random.js';

// -----------------------------------------------------------
// Buffer growth strategy
// -----------------------------------------------------------

const GROWTH_FACTOR = 2;

/** Node shapes, by their id in the renderer's node style */
const SHAPES: NodeShape[] = ['circle', 'square', 'diamond', 'triangle', 'hexagon'];

/** Dash patterns, by their id in the packed edge style */
const DASHES: EdgeDash[] = ['solid', 'dashed', 'dotted', 'dash-dot'];
const DEFAULT_MAX_NODES = 4096;
const DEFAULT_MAX_EDGES = 8192;

/** Edge edits tracked one by one, beyond which the renderer re-uploads all edges */
const MAX_EDGE_EDITS = 4096;

/** Seed for initial positions, when none is given */
const DEFAULT_SEED = 1;

// -----------------------------------------------------------
// Handles: slot + generation
// -----------------------------------------------------------
// Slots get reused after removals, so public ids carry the slot's
// generation (bumped on every removal): id = slot + gen × SLOT_SPAN.
// A slot's first id is the slot itself. Kept below 2^53 (exact in
// a JS number), so no bit ops: plain multiply / modulo.

/** Max node/edge slots (2^26 ≈ 67M) */
export const SLOT_SPAN = 2 ** 26;
/** Generations wrap after 2^27 reuses of one slot */
const GEN_SPAN = 2 ** 27;

function growBuffer<T extends Float32Array | Uint32Array | Uint16Array | Uint8Array>(
    old: T,
    newLength: number,
    shared: boolean = false,
): T {
    const Ctor = old.constructor as { new(length: number): T; new(buffer: ArrayBufferLike): T; BYTES_PER_ELEMENT: number };
    const next = shared
        ? new Ctor(new SharedArrayBuffer(newLength * Ctor.BYTES_PER_ELEMENT))
        : new Ctor(newLength);
    next.set(old.length > newLength ? old.subarray(0, newLength) as T : old);
    return next;
}

/** The largest value in an array (at least `floor`) */
function maxOf(values: Uint32Array, floor: number): number {
    let max = floor;
    for (let i = 0; i < values.length; i++) if (values[i] > max) max = values[i];
    return max;
}

/**
 * Pop a reusable slot off a free list, or -1 if there is none.
 * Entries go stale when the tail shrinks past them (and the slot
 * may since have been reused sequentially), so skip any slot
 * that is out of range or already active.
 */
function popFreeSlot(
    free: number[],
    tags: (string | undefined)[],
    count: number,
): number {
    while (free.length > 0) {
        const id = free.pop()!;
        if (id < count && tags[id] === undefined) return id;
    }
    return -1;
}

/** Called before a node or edge is removed, or before the graph is cleared (id -1) */
export type GraphRemovalListener = (type: 'node' | 'edge' | 'clear', id: number) => void;

// -----------------------------------------------------------
// Graph
// -----------------------------------------------------------

/** Why a node is hidden (bits): the user hid it, or it's collapsed into a group */
export const HIDDEN_BY_USER = 1;
export const HIDDEN_IN_GROUP = 2;

export class Graph {
    // --- Node SoA buffers ---
    positions!: Float32Array;   // [x0, y0, x1, y1, ...]
    colors!: Float32Array;      // [r0, g0, b0, a0, r1, ...]
    sizes!: Float32Array;       // [s0, s1, ...]

    /** 1 if a node's color was set explicitly (kept on palette changes) */
    private customColor!: Uint8Array;

    /** Per-slot generation, bumped when the slot's node is removed */
    private nodeGen!: Uint32Array;

    // --- Node metadata (not uploaded to GPU) ---
    private nodeTags!: string[];
    private nodeProperties!: Record<string, unknown>[];
    private nodeCount: number = 0;     // slots in use (highest id + 1)
    private liveNodes: number = 0;     // active nodes
    private nodeCapacity: number;

    // --- Edge SoA buffers ---
    edgeIndices!: Uint32Array;  // [src0, tgt0, src1, tgt1, ...]
    edgeWeights!: Float32Array; // [w0, w1, ...]
    edgeColors!: Float32Array;  // [r0, g0, b0, r1, g1, b1, ...]  per-edge RGB

    /** 1 if an edge's color was set explicitly (kept on palette/tag changes) */
    private edgeCustomColor!: Uint8Array;

    // --- Edge metadata ---
    private edgeTags!: string[];
    private edgeProperties!: Record<string, unknown>[];
    private edgeCount: number = 0;     // slots in use (highest id + 1)
    private liveEdges: number = 0;     // active edges
    private edgeCapacity: number;

    /** Per-slot generation, bumped when the slot's edge is removed */
    private edgeGen!: Uint32Array;

    // --- External keys: key → slot, and each slot's key ---
    private nodeKeyIndex = new Map<string, number>();
    private nodeKeys: (string | undefined)[] = [];
    private edgeKeyIndex = new Map<string, number>();
    private edgeKeys: (string | undefined)[] = [];

    // --- Free lists for reuse after deletion ---
    private freeNodes: NodeId[] = [];
    private freeEdges: EdgeId[] = [];

    // --- Adjacency index: nodeId → Set of edgeIds ---
    // Avoids O(edges) scan when removing a node's edges
    // Built lazily (on first need) and maintained from then on, so
    // bulk-adding edges stays cheap. null = not built yet.
    // node id → its edge ids (plain arrays: much cheaper to build than Sets)
    private nodeAdj: (EdgeId[] | undefined)[] | null = null;

    // --- Visibility: hidden nodes/edges stay in the graph, undrawn ---
    // (allocated once something is first hidden: free until then)
    private nodeHidden: Uint8Array | null = null;
    private edgeHidden: Uint8Array | null = null;
    /** Hidden nodes / edges (to skip work when there are none) */
    private hiddenNodes = 0;
    private hiddenEdges = 0;

    /** Bumped whenever a node or edge is hidden or shown */
    visibilityVersion: number = 0;

    // --- Node styles: shape, border, icon / image (allocated once one is set) ---
    // Shape id and border width × 4 (CSS px) per node, border colors
    // (RGBA 0-1, a < 0: default rim), icons and images by node.
    private nodeShapes: Uint8Array | null = null;
    private nodeBorderWidths: Uint16Array | null = null;
    private nodeBorderColors: Float32Array | null = null;
    private nodeIcons: Map<NodeId, string> | null = null;
    private nodeImages: Map<NodeId, ImageSource> | null = null;
    /** Bumped when any node's style changes (the renderer re-packs them) */
    nodeStyleVersion: number = 0;

    // --- Edge styles: width, opacity, dash (allocated once one is set) ---
    // Per edge, packed as the renderer uses it: width × 16 (CSS px,
    // 16 bits), opacity byte (0: default, else 1 + 254 × opacity), dash.
    private edgeStyles: Uint32Array | null = null;

    // --- Lanes: edges sharing a pair of nodes are drawn apart ---
    // Per edge slot: 0 = straight, else curved (see PairIndex). Built
    // on first use (by the renderer), maintained from then on; until
    // then (e.g. no renderer), edges cost nothing extra.
    private lanes: Uint8Array | null = null;
    private pairs: PairIndex | null = null;

    // --- Color management ---
    readonly tagColors: TagColorMap;

    // --- Dirty tracking for GPU upload ---
    private _dirtyNodes: boolean = true;

    /** Anything about nodes changed (incl. positions) */
    get dirtyNodes(): boolean {
        return this._dirtyNodes;
    }
    set dirtyNodes(dirty: boolean) {
        this._dirtyNodes = dirty;
        if (dirty) this.nodesVersion++;
    }

    /**
     * Bumped whenever nodes are marked dirty (moved, added, removed,
     * resized...), so caches like the picking grid know to rebuild.
     */
    nodesVersion: number = 0;
    dirtyNodeAttributes: boolean = true;  // colors / sizes (not just positions)
    dirtyEdges: boolean = true;
    /** Labels changed (node properties / tags, edge tags): redraw */
    dirtyLabels: boolean = false;
    /** Bumped when label text may have changed (properties, tags, captions) */
    labelsVersion: number = 0;

    /**
     * Bumped whenever nodes/edges are added or removed (not on
     * position/color changes), so consumers like the GPU layout
     * know when to re-upload the graph structure.
     */
    structureVersion: number = 0;

    /** Bumped when edge colors change in bulk (e.g. palette switch) */
    edgeColorVersion: number = 0;

    /** Bumped when an edge's weight changes (layouts re-read them) */
    edgeWeightVersion: number = 0;

    /**
     * Edge slots changed (added, removed, recolored) since the renderer
     * last took them, so it uploads just those. `edgeEditsAll`: too
     * many to track, or a bulk change: re-upload everything.
     */
    private edgeEdits = new Set<EdgeId>();
    private edgeEditsAll: boolean = true;

    /**
     * Position edits made while positions live on the GPU (GPU layout
     * running): node id → [x, y]. null when not tracking.
     */
    private positionEdits: Map<NodeId, [number, number]> | null = null;

    // --- Default node size ---
    private defaultNodeSize: number;

    // --- Capacities clear() goes back to ---
    private readonly initialNodeCapacity: number;
    private readonly initialEdgeCapacity: number;
    /**
     * Generation new slots start at: after clear() shrinks the buffers,
     * past every generation handed out before, so no old id matches
     */
    private nodeGenFloor = 0;
    private edgeGenFloor = 0;

    // --- Initial positions: seeded, so a graph always looks the same ---
    private readonly seed: number;
    private random: () => number;

    // --- Removal listeners (selection, hover... must forget removed ids) ---
    private removalListeners: GraphRemovalListener[] = [];

    constructor(opts?: {
        maxNodes?: number;
        maxEdges?: number;
        nodeSize?: number;
        palette?: string;
        seed?: number;
    }) {
        this.nodeCapacity = opts?.maxNodes ?? DEFAULT_MAX_NODES;
        this.seed = opts?.seed ?? DEFAULT_SEED;
        this.random = seededRandom(this.seed);
        this.edgeCapacity = opts?.maxEdges ?? DEFAULT_MAX_EDGES;
        this.defaultNodeSize = opts?.nodeSize ?? 6;
        this.initialNodeCapacity = this.nodeCapacity;
        this.initialEdgeCapacity = this.edgeCapacity;

        this.allocNodes(this.nodeCapacity, true);
        this.allocEdges(this.edgeCapacity, true);

        // Color management
        this.tagColors = new TagColorMap(opts?.palette ?? 'default');
    }

    // =========================================================
    // Removal notifications
    // =========================================================

    /**
     * Get told about every node/edge about to be removed (and about
     * clear()), however it's removed. Called while the item can still
     * be looked up. Returns a function that unsubscribes.
     */
    onRemove(listener: GraphRemovalListener): () => void {
        this.removalListeners.push(listener);
        return () => {
            const i = this.removalListeners.indexOf(listener);
            if (i >= 0) this.removalListeners.splice(i, 1);
        };
    }

    private notifyRemoval(type: 'node' | 'edge' | 'clear', id: number): void {
        const listeners = this.removalListeners;
        for (let i = 0; i < listeners.length; i++) listeners[i](type, id);
    }

    // =========================================================
    // Handles
    // =========================================================
    // Graph methods take and return slot indices. The ids handed out
    // by GraphGPU (and in Node / Edge views) are handles: the slot
    // plus its generation, so ids of removed nodes/edges stay dead
    // even once their slot is reused.

    /** The id of the node currently in a slot */
    nodeHandle(slot: number): NodeId {
        return slot + this.nodeGen[slot] * SLOT_SPAN;
    }

    /** The slot of a node id, or -1 if it's not a current node */
    nodeSlot(id: NodeId): number {
        if (!Number.isInteger(id) || id < 0) return -1;
        const slot = id % SLOT_SPAN;
        return this.isNodeActive(slot) && this.nodeHandle(slot) === id ? slot : -1;
    }

    /** The id of the edge currently in a slot */
    edgeHandle(slot: number): EdgeId {
        return slot + this.edgeGen[slot] * SLOT_SPAN;
    }

    /** The slot of an edge id, or -1 if it's not a current edge */
    edgeSlot(id: EdgeId): number {
        if (!Number.isInteger(id) || id < 0) return -1;
        const slot = id % SLOT_SPAN;
        return this.isEdgeActive(slot) && this.edgeHandle(slot) === id ? slot : -1;
    }

    /** The slot of the node with an external key, or -1 */
    nodeSlotByKey(key: string): number {
        return this.nodeKeyIndex.get(key) ?? -1;
    }

    /** The slot of the edge with an external key, or -1 */
    edgeSlotByKey(key: string): number {
        return this.edgeKeyIndex.get(key) ?? -1;
    }

    /** A node's external key, if it has one */
    getNodeKey(slot: number): string | undefined {
        return this.nodeKeys[slot];
    }

    /** An edge's external key, if it has one */
    getEdgeKey(slot: number): string | undefined {
        return this.edgeKeys[slot];
    }

    private checkKey(index: Map<string, number>, key: string | undefined, what: string): void {
        if (key === undefined) return;
        if (typeof key !== 'string') throw new TypeError(`graphGPU: ${what} key must be a string`);
        if (index.has(key)) throw new RangeError(`graphGPU: ${what} key "${key}" already exists`);
    }

    // =========================================================
    // Node operations
    // =========================================================

    /** Number of active nodes */
    get numNodes(): number {
        return this.liveNodes;
    }

    /** Number of active edges */
    get numEdges(): number {
        return this.liveEdges;
    }

    /**
     * Number of node slots in use (highest node id + 1), including
     * removed ones. This is the extent of the node buffers.
     */
    get nodeSlots(): number {
        return this.nodeCount;
    }

    /**
     * Number of edge slots in use (highest edge id + 1), including
     * removed ones. This is the extent of the edge buffers.
     */
    get edgeSlots(): number {
        return this.edgeCount;
    }

    /** Add a node, returns its ID */
    addNode(input: NodeInput): NodeId {
        this.checkKey(this.nodeKeyIndex, input.key, 'node');
        let id: NodeId;

        const free = popFreeSlot(this.freeNodes, this.nodeTags, this.nodeCount);
        if (free >= 0) {
            id = free;
        } else {
            id = this.nodeCount;
            if (id >= SLOT_SPAN) throw new RangeError(`graphGPU: more than ${SLOT_SPAN} nodes`);
            if (id >= this.nodeCapacity) {
                this.growNodes();
            }
        }

        this.nodeCount = Math.max(this.nodeCount, id + 1);
        this.liveNodes++;
        this.structureVersion++;

        // Position: given, or seeded (from the key if there is one,
        // so a keyed node gets the same spot in any insertion order)
        let px = input.x;
        let py = input.y;
        if (px === undefined || py === undefined) {
            const [u, v] = input.key !== undefined
                ? hashPoint(input.key, this.seed)
                : [this.random(), this.random()];
            px ??= (u - 0.5) * 2;
            py ??= (v - 0.5) * 2;
        }
        this.positions[id * 2] = px;
        this.positions[id * 2 + 1] = py;
        this.positionEdits?.set(id, [px, py]);

        // Size
        this.sizes[id] = input.size ?? this.defaultNodeSize;

        // Color (auto-assign from palette if not provided)
        const tagColor = this.tagColors.getColor(input.tag);
        const color: RGBA = input.color
            ? parseColor(input.color)
            : tagColor.bg;
        writeColorToBuffer(this.colors, id * 4, color);
        this.customColor[id] = input.color ? 1 : 0;

        // Metadata
        this.nodeTags[id] = input.tag;
        // Own copy: never shared with the caller or other nodes
        this.nodeProperties[id] = input.properties ? { ...input.properties } : {};
        if (input.key !== undefined) {
            this.nodeKeys[id] = input.key;
            this.nodeKeyIndex.set(input.key, id);
        }

        // Shape, border, icon (a reused slot starts plain)
        if (this.nodeShapes) this.resetNodeStyle(id);
        if (input.shape != null || input.borderWidth != null || input.borderColor != null ||
            input.icon != null || input.image != null) {
            this.setNodeStyle(id, input);
        }

        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
        return id;
    }

    /** Whether a node's color was given (not its tag's) */
    hasCustomColor(id: NodeId): boolean {
        return this.customColor[id] === 1;
    }

    /** Whether an edge's color was given (not its tag's) */
    hasCustomEdgeColor(id: EdgeId): boolean {
        return this.edgeCustomColor[id] === 1;
    }

    /** The size nodes get when none is given */
    get nodeSizeDefault(): number {
        return this.defaultNodeSize;
    }

    /** Batch-add nodes (minimizes overhead) */
    addNodes(inputs: NodeInput[]): NodeId[] {
        const ids: NodeId[] = new Array(inputs.length);
        for (let i = 0; i < inputs.length; i++) {
            ids[i] = this.addNode(inputs[i]);
        }
        return ids;
    }

    /** Remove a node and all its edges */
    removeNode(id: NodeId): void {
        if (id < 0 || id >= this.nodeCount) return;
        if (this.nodeTags[id] === undefined) return; // already deleted
        this.notifyRemoval('node', id);

        // Remove all edges connected to this node
        this.removeNodeEdges(id);

        // Zero out buffers
        this.positions[id * 2] = 0;
        this.positions[id * 2 + 1] = 0;
        this.colors[id * 4] = 0;
        this.colors[id * 4 + 1] = 0;
        this.colors[id * 4 + 2] = 0;
        this.colors[id * 4 + 3] = 0;
        this.sizes[id] = 0;
        this.customColor[id] = 0;
        this.resetNodeStyle(id);
        if (this.hiddenNodes > 0 && this.nodeHidden![id]) {
            // A new node in this slot starts visible
            this.nodeHidden![id] = 0;
            this.hiddenNodes--;
            this.visibilityVersion++;
        }

        // Clear metadata
        this.nodeTags[id] = undefined!;
        this.nodeProperties[id] = undefined!;
        const key = this.nodeKeys[id];
        if (key !== undefined) {
            this.nodeKeyIndex.delete(key);
            this.nodeKeys[id] = undefined;
        }
        this.nodeGen[id] = (this.nodeGen[id] + 1) % GEN_SPAN;

        this.freeNodes.push(id);
        this.liveNodes--;
        this.structureVersion++;

        // Shrink nodeCount if we deleted from the tail
        // This avoids iterating/uploading dead trailing slots
        while (this.nodeCount > 0 && this.nodeTags[this.nodeCount - 1] === undefined) {
            this.nodeCount--;
        }
        // Free-list entries beyond nodeCount are now stale; they are
        // skipped lazily by popFreeSlot instead of filtered here (O(1))

        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
    }

    /** Get a node view (allocates - use sparingly in hot paths) */
    getNode(id: NodeId): Node | null {
        if (id < 0 || id >= this.nodeCount || this.nodeTags[id] === undefined) return null;
        const node: Node = {
            id: this.nodeHandle(id),
            key: this.nodeKeys[id],
            tag: this.nodeTags[id],
            x: this.positions[id * 2],
            y: this.positions[id * 2 + 1],
            size: this.sizes[id],
            r: this.colors[id * 4],
            g: this.colors[id * 4 + 1],
            b: this.colors[id * 4 + 2],
            a: this.colors[id * 4 + 3],
            properties: this.nodeProperties[id],
        };
        // (only when styles exist at all: this is a hot path)
        return this.nodeShapes ? Object.assign(node, this.getNodeStyle(id)) : node;
    }

    // --- Node styles ---

    /**
     * Set (parts of) a node's own shape, border and icon / image; null
     * goes back to the default, left out stays as it is
     */
    setNodeStyle(id: NodeId, style: NodeStyle): void {
        if (!this.isNodeActive(id)) return;
        this.allocNodeStyles();
        if (style.shape !== undefined) {
            this.nodeShapes![id] = style.shape === null ? 0 : Math.max(0, SHAPES.indexOf(style.shape));
        }
        if (style.borderWidth !== undefined) {
            this.nodeBorderWidths![id] = style.borderWidth === null ? 0
                : Math.min(0xFFFF, 1 + Math.round(Math.max(0, style.borderWidth) * 4));
        }
        if (style.borderColor !== undefined) {
            const c = style.borderColor === null ? [0, 0, 0, -1] : parseColor(style.borderColor);
            this.nodeBorderColors!.set(c, id * 4);
        }
        if (style.icon !== undefined) {
            if (style.icon === null || style.icon === '') this.nodeIcons!.delete(id);
            else this.nodeIcons!.set(id, style.icon);
        }
        if (style.image !== undefined) {
            if (style.image === null || style.image === '') this.nodeImages!.delete(id);
            else this.nodeImages!.set(id, style.image);
        }
        this.nodeStyleVersion++;
        this.dirtyNodeAttributes = true;
    }

    private allocNodeStyles(): void {
        if (this.nodeShapes) return;
        this.nodeShapes = new Uint8Array(this.nodeCapacity);
        this.nodeBorderWidths = new Uint16Array(this.nodeCapacity);
        this.nodeBorderColors = new Float32Array(this.nodeCapacity * 4);
        for (let i = 3; i < this.nodeBorderColors.length; i += 4) this.nodeBorderColors[i] = -1;
        this.nodeIcons = new Map();
        this.nodeImages = new Map();
    }

    private resetNodeStyle(id: NodeId): void {
        if (!this.nodeShapes) return;
        const had = this.nodeShapes[id] !== 0 || this.nodeBorderWidths![id] !== 0 ||
            this.nodeBorderColors![id * 4 + 3] >= 0 || this.nodeIcons!.has(id) || this.nodeImages!.has(id);
        this.nodeShapes[id] = 0;
        this.nodeBorderWidths![id] = 0;
        this.nodeBorderColors!.set([0, 0, 0, -1], id * 4);
        this.nodeIcons!.delete(id);
        this.nodeImages!.delete(id);
        if (had) this.nodeStyleVersion++;
    }

    /** A node's own style (only what's set) */
    getNodeStyle(id: NodeId): {
        shape?: NodeShape; borderWidth?: number; borderColor?: [number, number, number, number];
        icon?: string; image?: ImageSource;
    } {
        if (!this.nodeShapes) return {};
        const style: ReturnType<Graph['getNodeStyle']> = {};
        if (this.nodeShapes[id]) style.shape = SHAPES[this.nodeShapes[id]];
        const bw = this.nodeBorderWidths![id];
        if (bw) style.borderWidth = (bw - 1) / 4;
        const bc = this.nodeBorderColors!;
        if (bc[id * 4 + 3] >= 0) style.borderColor = [bc[id * 4], bc[id * 4 + 1], bc[id * 4 + 2], bc[id * 4 + 3]];
        const icon = this.nodeIcons!.get(id);
        if (icon !== undefined) style.icon = icon;
        const image = this.nodeImages!.get(id);
        if (image !== undefined) style.image = image;
        return style;
    }

    /** Whether any node has its own style (to skip per-node lookups when none does) */
    get hasNodeStyles(): boolean {
        return this.nodeShapes !== null;
    }

    /** For the renderer: shape id, border width × 4 + 1 (0: default), border color (a < 0: default) */
    nodeShapeOf(id: NodeId): number { return this.nodeShapes ? this.nodeShapes[id] : 0; }
    nodeBorderOf(id: NodeId): number { return this.nodeBorderWidths ? this.nodeBorderWidths[id] : 0; }
    nodeBorderColorsArray(): Float32Array | null { return this.nodeBorderColors; }
    nodeIconOf(id: NodeId): string | undefined { return this.nodeIcons?.get(id); }
    nodeImageOf(id: NodeId): ImageSource | undefined { return this.nodeImages?.get(id); }

    /** Get node properties without allocating a view */
    getNodeProperties(id: NodeId): Record<string, unknown> | undefined {
        return this.nodeProperties[id];
    }

    /** Get edge tag without allocating */
    getEdgeTag(id: EdgeId): string | undefined {
        return this.edgeTags[id];
    }

    /** Get node tag without allocating */
    /** An edge's properties (undefined if there's no such edge) */
    getEdgeProperties(id: EdgeId): Record<string, unknown> | undefined {
        return this.isEdgeActive(id) ? this.edgeProperties[id] : undefined;
    }

    getNodeTag(id: NodeId): string | undefined {
        return this.nodeTags[id];
    }

    /** Check if a node ID is active */
    isNodeActive(id: NodeId): boolean {
        return id >= 0 && id < this.nodeCount && this.nodeTags[id] !== undefined;
    }

    /** Update node position (hot path - zero alloc) */
    setNodePosition(id: NodeId, x: number, y: number): void {
        this.positions[id * 2] = x;
        this.positions[id * 2 + 1] = y;
        this.positionEdits?.set(id, [x, y]);
        this.dirtyNodes = true;
        this.dirtyEdges = true;  // edges reference node positions
    }

    // --- Shared positions (for the layout worker) ---

    /** Positions are in a SharedArrayBuffer (from now on, also when they grow) */
    private sharedPositions = false;

    /**
     * Keep the positions in a SharedArrayBuffer, so a layout worker
     * can move the nodes in place (no copies each frame). False if
     * this page can't share memory (it needs to be crossOriginIsolated).
     */
    sharePositions(): boolean {
        if (this.sharedPositions) return true;
        if (typeof SharedArrayBuffer === 'undefined') return false;
        this.sharedPositions = true;
        this.positions = growBuffer(this.positions, this.positions.length, true);
        return true;
    }

    /** Whether the positions are in a SharedArrayBuffer */
    get positionsShared(): boolean {
        return this.sharedPositions;
    }

    // --- Position edits (while positions live on the GPU) ---

    /** Start/stop recording position edits */
    trackPositionEdits(enabled: boolean): void {
        this.positionEdits = enabled ? new Map() : null;
    }

    /** Take (and clear) the recorded position edits */
    takePositionEdits(): [NodeId, [number, number]][] {
        if (!this.positionEdits || this.positionEdits.size === 0) return [];
        const edits = [...this.positionEdits];
        this.positionEdits.clear();
        return edits;
    }

    /** Re-apply pending edits over positions read back from the GPU */
    reapplyPositionEdits(): void {
        if (!this.positionEdits) return;
        for (const [id, [x, y]] of this.positionEdits) {
            this.positions[id * 2] = x;
            this.positions[id * 2 + 1] = y;
        }
    }

    /** Update node color */
    setNodeColor(id: NodeId, color: RGBA): void {
        writeColorToBuffer(this.colors, id * 4, color);
        this.customColor[id] = 1;
        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
    }

    /** Update node size */
    setNodeSize(id: NodeId, size: number): void {
        this.sizes[id] = size;
        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
    }

    /** Back to the node's tag color (after an explicit setNodeColor) */
    resetNodeColor(id: NodeId): void {
        if (!this.isNodeActive(id)) return;
        writeColorToBuffer(this.colors, id * 4, this.tagColors.getColor(this.nodeTags[id]).bg);
        this.customColor[id] = 0;
        this.dirtyNodeAttributes = true;
    }

    /** Update node property */
    setNodeProperty(id: NodeId, key: string, value: unknown): void {
        if (this.nodeProperties[id]) {
            this.nodeProperties[id][key] = value;
            this.dirtyLabels = true;
            this.labelsVersion++;
        }
    }

    /** Merge properties into a node's (or replace them all) */
    setNodeProperties(id: NodeId, properties: Record<string, unknown>, replace: boolean = false): void {
        if (!this.isNodeActive(id)) return;
        if (replace) this.nodeProperties[id] = { ...properties };
        else Object.assign(this.nodeProperties[id], properties);
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    /** Change a node's tag (recolored, unless its color was set explicitly) */
    setNodeTag(id: NodeId, tag: string): void {
        if (!this.isNodeActive(id) || this.nodeTags[id] === tag) return;
        this.nodeTags[id] = tag;
        if (!this.customColor[id]) {
            writeColorToBuffer(this.colors, id * 4, this.tagColors.getColor(tag).bg);
            this.dirtyNodeAttributes = true;
        }
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    // =========================================================
    // Edge operations
    // =========================================================

    /** Add an edge, returns its ID. Both endpoints must be active nodes. */
    addEdge(input: EdgeInput): EdgeId {
        this.checkEndpoint(input.source, 'source');
        this.checkEndpoint(input.target, 'target');
        this.checkKey(this.edgeKeyIndex, input.key, 'edge');

        let id: EdgeId;

        const free = popFreeSlot(this.freeEdges, this.edgeTags, this.edgeCount);
        if (free >= 0) {
            id = free;
        } else {
            id = this.edgeCount;
            if (id >= SLOT_SPAN) throw new RangeError(`graphGPU: more than ${SLOT_SPAN} edges`);
            if (id >= this.edgeCapacity) {
                this.growEdges();
            }
        }

        this.edgeCount = Math.max(this.edgeCount, id + 1);
        this.liveEdges++;
        this.structureVersion++;
        this.markEdge(id);

        this.edgeIndices[id * 2] = input.source;
        this.edgeIndices[id * 2 + 1] = input.target;
        this.edgeWeights[id] = input.weight ?? 1.0;

        this.edgeTags[id] = input.tag;
        // Own copy: link() batches would otherwise share one object
        this.edgeProperties[id] = input.properties ? { ...input.properties } : {};
        if (input.key !== undefined) {
            this.edgeKeys[id] = input.key;
            this.edgeKeyIndex.set(input.key, id);
        }

        this.edgeCustomColor[id] = 0;
        this.writeEdgeTagColor(id);

        // Update adjacency index
        if (this.nodeAdj) {
            this.adjAdd(input.source, id);
            if (input.target !== input.source) this.adjAdd(input.target, id);
        }
        if (this.pairs) this.lanes![id] = this.pairs.take(input.source, input.target);
        if (this.edgeStyles) this.edgeStyles[id] = 0;
        if (input.width != null || input.opacity != null || (input.dash && input.dash !== 'solid')) {
            this.setEdgeStyle(id, input);
        }

        this.dirtyEdges = true;
        return id;
    }

    /** An edge's color from its tag (gray if untagged) */
    private writeEdgeTagColor(id: EdgeId): void {
        const tag = this.edgeTags[id];
        if (tag) {
            const bg = this.tagColors.getColor(tag).bg;
            this.edgeColors[id * 3] = bg[0];
            this.edgeColors[id * 3 + 1] = bg[1];
            this.edgeColors[id * 3 + 2] = bg[2];
        } else {
            // Default gray for untagged edges
            this.edgeColors[id * 3] = 0.55;
            this.edgeColors[id * 3 + 1] = 0.53;
            this.edgeColors[id * 3 + 2] = 0.68;
        }
    }

    /** Change an edge's tag (recolored, unless its color was set explicitly) */
    setEdgeTag(id: EdgeId, tag: string): void {
        if (!this.isEdgeActive(id) || this.edgeTags[id] === tag) return;
        this.edgeTags[id] = tag;
        if (!this.edgeCustomColor[id]) {
            this.writeEdgeTagColor(id);
            this.edgeColorVersion++;
            this.markEdge(id);
            this.dirtyEdges = true;
        }
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    /** Set an edge's color explicitly, or (null) back to its tag color */
    setEdgeColor(id: EdgeId, color: RGBA | null): void {
        if (!this.isEdgeActive(id)) return;
        if (color) {
            this.edgeColors[id * 3] = color[0];
            this.edgeColors[id * 3 + 1] = color[1];
            this.edgeColors[id * 3 + 2] = color[2];
            this.edgeCustomColor[id] = 1;
        } else {
            this.writeEdgeTagColor(id);
            this.edgeCustomColor[id] = 0;
        }
        this.edgeColorVersion++;
        this.markEdge(id);
        this.dirtyEdges = true;
    }

    /** Change an edge's weight */
    setEdgeWeight(id: EdgeId, weight: number): void {
        if (!this.isEdgeActive(id)) return;
        this.edgeWeights[id] = weight;
        this.edgeWeightVersion++;
        this.dirtyEdges = true;
    }

    /** Merge properties into an edge's (or replace them all) */
    setEdgeProperties(id: EdgeId, properties: Record<string, unknown>, replace: boolean = false): void {
        if (!this.isEdgeActive(id)) return;
        if (replace) this.edgeProperties[id] = { ...properties };
        else Object.assign(this.edgeProperties[id], properties);
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    /**
     * Edges to nodes that don't exist (yet, or anymore) would come
     * alive once their slot gets (re)used, attached to some other node
     */
    private checkEndpoint(id: NodeId, which: string): void {
        if (!Number.isInteger(id) || !this.isNodeActive(id)) {
            throw new RangeError(`graphGPU: edge ${which} ${id} is not an existing node`);
        }
    }

    /** Batch-add edges */
    addEdges(inputs: EdgeInput[]): EdgeId[] {
        const ids: EdgeId[] = new Array(inputs.length);
        for (let i = 0; i < inputs.length; i++) {
            ids[i] = this.addEdge(inputs[i]);
        }
        return ids;
    }

    /** Remove an edge */
    removeEdge(id: EdgeId): void {
        if (id < 0 || id >= this.edgeCount) return;
        if (this.edgeTags[id] === undefined) return;
        this.notifyRemoval('edge', id);

        // Clean adjacency index before zeroing
        const src = this.edgeIndices[id * 2];
        const tgt = this.edgeIndices[id * 2 + 1];
        if (this.nodeAdj) {
            this.adjRemove(src, id);
            if (tgt !== src) this.adjRemove(tgt, id);
        }
        if (this.pairs) {
            this.pairs.release(src, tgt, this.lanes![id]);
            this.lanes![id] = 0;
        }
        if (this.edgeStyles) this.edgeStyles[id] = 0;
        if (this.hiddenEdges > 0 && this.edgeHidden![id]) {
            this.edgeHidden![id] = 0;
            this.hiddenEdges--;
            this.visibilityVersion++;
        }

        this.edgeIndices[id * 2] = 0;
        this.edgeIndices[id * 2 + 1] = 0;
        this.edgeWeights[id] = 0;
        this.edgeTags[id] = undefined!;
        this.edgeProperties[id] = undefined!;
        const key = this.edgeKeys[id];
        if (key !== undefined) {
            this.edgeKeyIndex.delete(key);
            this.edgeKeys[id] = undefined;
        }
        this.edgeGen[id] = (this.edgeGen[id] + 1) % GEN_SPAN;

        this.freeEdges.push(id);
        this.liveEdges--;
        this.structureVersion++;
        this.markEdge(id);

        // Shrink edgeCount if we deleted from the tail
        while (this.edgeCount > 0 && this.edgeTags[this.edgeCount - 1] === undefined) {
            this.edgeCount--;
        }

        this.dirtyEdges = true;
    }

    /** Remove all edges connected to a node — O(degree) via adjacency index */
    removeNodeEdges(nodeId: NodeId): void {
        const index = this.adjacency();
        const edgeIds = index[nodeId];
        if (!edgeIds) return;
        // Detach the node's own list first, so each removal only has to
        // update the other endpoint's list (no O(degree²) for hubs)
        index[nodeId] = undefined;
        for (const eid of edgeIds) {
            this.removeEdge(eid);
        }
    }

    // --- Visibility ---

    /** Whether a node is hidden, for any reason (it stays in the graph, but isn't drawn or picked) */
    isNodeHidden(id: NodeId): boolean {
        return this.hiddenNodes > 0 && this.nodeHidden![id] !== 0;
    }

    /** Whether a node is hidden for this reason (HIDDEN_BY_USER, HIDDEN_IN_GROUP) */
    isNodeHiddenBy(id: NodeId, reason: number): boolean {
        return this.hiddenNodes > 0 && (this.nodeHidden![id] & reason) !== 0;
    }

    /** Whether an edge is hidden itself (it's also not drawn if one of its nodes is) */
    isEdgeHidden(id: EdgeId): boolean {
        return this.hiddenEdges > 0 && this.edgeHidden![id] === 1;
    }

    /** An active node that isn't hidden */
    isNodeVisible(id: NodeId): boolean {
        return this.isNodeActive(id) && !this.isNodeHidden(id);
    }

    /** An active edge that isn't hidden, between visible nodes */
    isEdgeVisible(id: EdgeId): boolean {
        if (!this.isEdgeActive(id) || this.isEdgeHidden(id)) return false;
        return this.hiddenNodes === 0 ||
            (this.nodeHidden![this.edgeIndices[id * 2]] === 0 && this.nodeHidden![this.edgeIndices[id * 2 + 1]] === 0);
    }

    /** Whether anything is hidden at all */
    get hasHidden(): boolean {
        return this.hiddenNodes > 0 || this.hiddenEdges > 0;
    }

    /**
     * Hide or show a node (and so its edges), for a reason: the user's
     * (setVisible, filter), or being collapsed into a group. It's
     * hidden while any reason holds.
     */
    setNodeHidden(id: NodeId, hidden: boolean, reason: number = HIDDEN_BY_USER): void {
        if (!this.isNodeActive(id) || this.isNodeHiddenBy(id, reason) === hidden) return;
        this.nodeHidden ??= new Uint8Array(this.nodeCapacity);
        const was = this.nodeHidden[id] !== 0;
        this.nodeHidden[id] = hidden ? this.nodeHidden[id] | reason : this.nodeHidden[id] & ~reason;
        const is = this.nodeHidden[id] !== 0;
        if (was === is) return;
        this.hiddenNodes += is ? 1 : -1;
        this.visibilityVersion++;
        // Its edges get (un)drawn
        const edges = this.adjacency()[id];
        if (edges) for (const e of edges) this.markEdge(e);
        this.dirtyEdges = true;
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    /** Hide or show an edge */
    setEdgeHidden(id: EdgeId, hidden: boolean): void {
        if (!this.isEdgeActive(id) || this.isEdgeHidden(id) === hidden) return;
        this.edgeHidden ??= new Uint8Array(this.edgeCapacity);
        this.edgeHidden[id] = hidden ? 1 : 0;
        this.hiddenEdges += hidden ? 1 : -1;
        this.visibilityVersion++;
        this.markEdge(id);
        this.dirtyEdges = true;
        this.dirtyLabels = true;
        this.labelsVersion++;
    }

    // --- Lanes ---

    /**
     * Per edge slot, its lane between its two nodes: 0 for the first
     * edge of a pair (drawn straight), 1, 2, ... for more edges between
     * the same two nodes, either direction (drawn curved, alternating
     * sides, further out each 2). Self-loops get lanes too (one loop
     * each). Built on first call (O(edges)), kept up to date after.
     */
    edgeLanes(): Uint8Array {
        if (!this.pairs || !this.lanes) {
            const lanes = new Uint8Array(this.edgeCapacity);
            const pairs = new PairIndex(this.liveEdges);
            for (let id = 0; id < this.edgeCount; id++) {
                if (this.edgeTags[id] === undefined) continue;
                lanes[id] = pairs.take(this.edgeIndices[id * 2], this.edgeIndices[id * 2 + 1]);
            }
            this.lanes = lanes;
            this.pairs = pairs;
        }
        return this.lanes;
    }

    // --- Adjacency index helpers ---

    /** The adjacency index, built on first use: O(edges) once */
    private adjacency(): (EdgeId[] | undefined)[] {
        if (!this.nodeAdj) {
            this.nodeAdj = [];
            for (let id = 0; id < this.edgeCount; id++) {
                if (this.edgeTags[id] === undefined) continue;
                const a = this.edgeIndices[id * 2];
                const b = this.edgeIndices[id * 2 + 1];
                this.adjAdd(a, id);
                if (b !== a) this.adjAdd(b, id);
            }
        }
        return this.nodeAdj;
    }

    private adjAdd(nodeId: NodeId, edgeId: EdgeId): void {
        const list = this.nodeAdj![nodeId];
        if (list) list.push(edgeId);
        else this.nodeAdj![nodeId] = [edgeId];
    }

    private adjRemove(nodeId: NodeId, edgeId: EdgeId): void {
        const list = this.nodeAdj![nodeId];
        if (!list) return;
        const i = list.lastIndexOf(edgeId);
        if (i < 0) return;
        // Swap-remove (order doesn't matter, queries sort)
        list[i] = list[list.length - 1];
        list.pop();
        if (list.length === 0) this.nodeAdj![nodeId] = undefined;
    }

    /** Get an edge view */
    getEdge(id: EdgeId): Edge | null {
        if (id < 0 || id >= this.edgeCount || this.edgeTags[id] === undefined) return null;
        const edge: Edge = {
            id: this.edgeHandle(id),
            key: this.edgeKeys[id],
            tag: this.edgeTags[id],
            source: this.nodeHandle(this.edgeIndices[id * 2]),
            target: this.nodeHandle(this.edgeIndices[id * 2 + 1]),
            weight: this.edgeWeights[id],
            properties: this.edgeProperties[id],
        };
        // (only when it has a style: most don't, and this is a hot path)
        return this.edgeStyles && this.edgeStyles[id] !== 0 ? Object.assign(edge, this.getEdgeStyle(id)) : edge;
    }

    // --- Edge styles ---

    /**
     * Set (parts of) an edge's own width, opacity and dash; null goes
     * back to the default, left out stays as it is
     */
    setEdgeStyle(id: EdgeId, style: EdgeStyle): void {
        if (!this.isEdgeActive(id)) return;
        let word = this.edgeStyles?.[id] ?? 0;
        if (style.width !== undefined) {
            const w = style.width === null ? 0 : Math.min(0xFFFF, Math.max(1, Math.round(style.width * 16)));
            word = (word & ~0xFFFF) | w;
            this.maxEdgeWidth = Math.max(this.maxEdgeWidth, w / 16);
        }
        if (style.opacity !== undefined) {
            const o = style.opacity === null ? 0 : 1 + Math.round(Math.min(1, Math.max(0, style.opacity)) * 254);
            word = (word & ~(0xFF << 16)) | (o << 16);
        }
        if (style.dash !== undefined) {
            const d = style.dash === null ? 0 : Math.max(0, DASHES.indexOf(style.dash));
            word = (word & ~(0xF << 24)) | (d << 24);
        }
        word >>>= 0;
        if (word === (this.edgeStyles?.[id] ?? 0)) return;
        this.edgeStyles ??= new Uint32Array(this.edgeCapacity);
        this.edgeStyles[id] = word;
        this.markEdge(id);
        this.dirtyEdges = true;
    }

    /** An edge's own style (only what's set) */
    getEdgeStyle(id: EdgeId): { width?: number; opacity?: number; dash?: EdgeDash } {
        const word = this.edgeStyles?.[id] ?? 0;
        if (word === 0) return {};
        const style: { width?: number; opacity?: number; dash?: EdgeDash } = {};
        if (word & 0xFFFF) style.width = (word & 0xFFFF) / 16;
        if ((word >>> 16) & 0xFF) style.opacity = (((word >>> 16) & 0xFF) - 1) / 254;
        if ((word >>> 24) & 0xF) style.dash = DASHES[(word >>> 24) & 0xF];
        return style;
    }

    /** An edge's packed style word (0: all defaults), for the renderer */
    edgeStyleWord(id: EdgeId): number {
        return this.edgeStyles?.[id] ?? 0;
    }

    /** Whether any edge has its own style (to skip per-edge lookups when none does) */
    get hasEdgeWidths(): boolean {
        return this.edgeStyles !== null;
    }

    /** The widest own edge width set so far, CSS px (an upper bound, for picking) */
    maxEdgeWidth: number = 0;

    /** An edge's own width (CSS px), or 0 for the default */
    edgeWidthOf(id: EdgeId): number {
        return ((this.edgeStyles?.[id] ?? 0) & 0xFFFF) / 16;
    }

    /** Check if an edge ID is active */
    isEdgeActive(id: EdgeId): boolean {
        return id >= 0 && id < this.edgeCount && this.edgeTags[id] !== undefined;
    }

    // =========================================================
    // Query operations (graphGPU-style)
    // =========================================================

    /** Fetch nodes by tag, optionally filtering by properties */
    fetchByTag(
        tag: string,
        filter?: Record<string, unknown>,
    ): Node[] {
        const results: Node[] = [];
        for (let i = 0; i < this.nodeCount; i++) {
            if (this.nodeTags[i] !== tag) continue;
            if (filter) {
                const props = this.nodeProperties[i];
                let match = true;
                for (const [k, v] of Object.entries(filter)) {
                    if (props[k] !== v) { match = false; break; }
                }
                if (!match) continue;
            }
            results.push(this.getNode(i)!);
        }
        return results;
    }

    /** Get all edges for a given node */
    /** Ids of a node's edges, in ascending order — O(degree) */
    getNodeEdgeIds(nodeId: NodeId): EdgeId[] {
        const list = this.adjacency()[nodeId];
        return list ? list.slice().sort((a, b) => a - b) : [];
    }

    getNodeEdges(nodeId: NodeId): Edge[] {
        return this.getNodeEdgeIds(nodeId).map(id => this.getEdge(id)!);
    }

    /** Get all related nodes (neighbors) for a given node — O(degree) */
    getRelatedNodes(nodeId: NodeId): Node[] {
        const neighborIds = new Set<NodeId>();
        for (const i of this.getNodeEdgeIds(nodeId)) {
            const src = this.edgeIndices[i * 2];
            const tgt = this.edgeIndices[i * 2 + 1];
            if (src === nodeId) neighborIds.add(tgt);
            if (tgt === nodeId) neighborIds.add(src);
        }
        return [...neighborIds]
            .map(id => this.getNode(id))
            .filter((n): n is Node => n !== null);
    }

    /** Get all unique node tags */
    getAllTags(): string[] {
        const tags = new Set<string>();
        for (let i = 0; i < this.nodeCount; i++) {
            if (this.nodeTags[i] !== undefined) tags.add(this.nodeTags[i]);
        }
        return [...tags];
    }

    /** Iterate over active node IDs (no allocation per node) */
    *activeNodeIds(): Generator<NodeId> {
        for (let i = 0; i < this.nodeCount; i++) {
            if (this.nodeTags[i] !== undefined) yield i;
        }
    }

    /** Iterate over active edge IDs */
    *activeEdgeIds(): Generator<EdgeId> {
        for (let i = 0; i < this.edgeCount; i++) {
            if (this.edgeTags[i] !== undefined) yield i;
        }
    }

    // --- Edge edits (for incremental GPU uploads) ---

    /** An edge slot changed: the renderer re-uploads it */
    private markEdge(id: EdgeId): void {
        if (this.edgeEditsAll) return;
        this.edgeEdits.add(id);
        // Past this, a full upload is cheaper than tracking (and patching)
        if (this.edgeEdits.size > MAX_EDGE_EDITS) this.invalidateEdges();
    }

    /** Everything about edges changed: the renderer re-uploads them all */
    invalidateEdges(): void {
        this.edgeEditsAll = true;
        this.edgeEdits.clear();
    }

    /**
     * Take the edge slots changed since the last call (null: all of
     * them), and start tracking afresh. For the renderer.
     */
    takeEdgeEdits(): EdgeId[] | null {
        const edits = this.edgeEditsAll ? null : [...this.edgeEdits];
        this.edgeEditsAll = false;
        this.edgeEdits.clear();
        return edits;
    }

    /** Any edge changes waiting for the renderer */
    get hasEdgeEdits(): boolean {
        return this.edgeEditsAll || this.edgeEdits.size > 0;
    }

    /** Clear entire graph */
    clear(): void {
        this.notifyRemoval('clear', -1);
        this.invalidateEdges();
        // Retire the ids of everything that's still there
        for (let id = 0; id < this.nodeCount; id++) {
            if (this.nodeTags[id] !== undefined) this.nodeGen[id] = (this.nodeGen[id] + 1) % GEN_SPAN;
        }
        for (let id = 0; id < this.edgeCount; id++) {
            if (this.edgeTags[id] !== undefined) this.edgeGen[id] = (this.edgeGen[id] + 1) % GEN_SPAN;
        }
        this.nodeCount = 0;
        this.edgeCount = 0;
        this.liveNodes = 0;
        this.liveEdges = 0;
        this.structureVersion++;
        this.freeNodes.length = 0;
        this.freeEdges.length = 0;
        // Back to the initial capacity: memory doesn't stay at the
        // high-water mark (#103). New slots start past every
        // generation used so far, so old ids stay retired.
        this.nodeGenFloor = maxOf(this.nodeGen, this.nodeGenFloor);
        this.edgeGenFloor = maxOf(this.edgeGen, this.edgeGenFloor);
        this.allocNodes(this.initialNodeCapacity, true);
        this.allocEdges(this.initialEdgeCapacity, true);
        this.nodeAdj = null;
        this.pairs = null;
        this.lanes = null;
        this.edgeStyles = null;
        this.maxEdgeWidth = 0;
        this.nodeShapes = null;
        this.nodeBorderWidths = null;
        this.nodeBorderColors = null;
        this.nodeIcons = null;
        this.nodeImages = null;
        this.nodeStyleVersion++;
        this.nodeHidden = null;
        this.edgeHidden = null;
        this.hiddenNodes = 0;
        this.hiddenEdges = 0;
        this.visibilityVersion++;
        this.nodeKeyIndex.clear();
        this.nodeKeys.length = 0;
        this.edgeKeyIndex.clear();
        this.edgeKeys.length = 0;
        this.tagColors.clear();
        // Start over: the same nodes added again land on the same spots
        this.random = seededRandom(this.seed);
        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
        this.dirtyEdges = true;
    }

    /**
     * Re-apply tag colors (e.g. after a palette change) to all nodes
     * and tagged edges. Nodes with an explicit color keep it.
     */
    applyTagColors(): void {
        for (let id = 0; id < this.nodeCount; id++) {
            const tag = this.nodeTags[id];
            if (tag === undefined || this.customColor[id]) continue;
            writeColorToBuffer(this.colors, id * 4, this.tagColors.getColor(tag).bg);
        }
        for (let id = 0; id < this.edgeCount; id++) {
            const tag = this.edgeTags[id];
            if (!tag || this.edgeCustomColor[id]) continue; // removed, untagged (stays gray) or explicit
            const bg = this.tagColors.getColor(tag).bg;
            this.edgeColors[id * 3] = bg[0];
            this.edgeColors[id * 3 + 1] = bg[1];
            this.edgeColors[id * 3 + 2] = bg[2];
        }
        this.edgeColorVersion++;
        this.invalidateEdges();
        this.dirtyNodes = true;
        this.dirtyNodeAttributes = true;
        this.dirtyEdges = true;
    }

    /**
     * Re-randomize positions of all active nodes (for layout restart).
     * Seeded too: each call gives a new arrangement, but the sequence
     * is the same on every run.
     */
    resetPositions(): void {
        for (const id of this.activeNodeIds()) {
            const x = (this.random() - 0.5) * 2;
            const y = (this.random() - 0.5) * 2;
            this.positions[id * 2] = x;
            this.positions[id * 2 + 1] = y;
            this.positionEdits?.set(id, [x, y]);
        }
        this.dirtyNodes = true;
        this.dirtyEdges = true; // edges depend on node positions
    }

    // =========================================================
    // Internal: buffer growth
    // =========================================================

    /** (Re)allocate the node arrays for this many slots, keeping what fits (or, `fresh`, empty) */
    private allocNodes(newCapacity: number, fresh: boolean = false): void {
        if (fresh) {
            this.positions = new Float32Array(0);
            this.colors = new Float32Array(0);
            this.sizes = new Float32Array(0);
            this.customColor = new Uint8Array(0);
            this.nodeGen = new Uint32Array(0);
            this.nodeTags = [];
            this.nodeProperties = [];
        }
        const old = this.nodeGen.length;
        this.positions = growBuffer(this.positions, newCapacity * 2, this.sharedPositions);
        this.colors = growBuffer(this.colors, newCapacity * 4);
        this.sizes = growBuffer(this.sizes, newCapacity);
        this.customColor = growBuffer(this.customColor, newCapacity);
        this.nodeGen = growBuffer(this.nodeGen, newCapacity);
        if (newCapacity > old) this.nodeGen.fill(this.nodeGenFloor, old);
        this.nodeTags.length = newCapacity;
        this.nodeProperties.length = newCapacity;
        this.nodeCapacity = newCapacity;
    }

    private allocEdges(newCapacity: number, fresh: boolean = false): void {
        if (fresh) {
            this.edgeIndices = new Uint32Array(0);
            this.edgeWeights = new Float32Array(0);
            this.edgeColors = new Float32Array(0);
            this.edgeGen = new Uint32Array(0);
            this.edgeCustomColor = new Uint8Array(0);
            this.edgeTags = [];
            this.edgeProperties = [];
        }
        const old = this.edgeGen.length;
        this.edgeIndices = growBuffer(this.edgeIndices, newCapacity * 2);
        this.edgeWeights = growBuffer(this.edgeWeights, newCapacity);
        this.edgeColors = growBuffer(this.edgeColors, newCapacity * 3);
        this.edgeGen = growBuffer(this.edgeGen, newCapacity);
        if (newCapacity > old) this.edgeGen.fill(this.edgeGenFloor, old);
        this.edgeCustomColor = growBuffer(this.edgeCustomColor, newCapacity);
        this.edgeTags.length = newCapacity;
        this.edgeProperties.length = newCapacity;
        this.edgeCapacity = newCapacity;
    }

    private growNodes(): void {
        const newCapacity = this.nodeCapacity * GROWTH_FACTOR;
        this.allocNodes(newCapacity);
        if (this.nodeHidden) this.nodeHidden = growBuffer(this.nodeHidden, newCapacity);
        if (this.nodeShapes) {
            this.nodeShapes = growBuffer(this.nodeShapes, newCapacity);
            this.nodeBorderWidths = growBuffer(this.nodeBorderWidths!, newCapacity);
            const old = this.nodeBorderColors!;
            this.nodeBorderColors = growBuffer(old, newCapacity * 4);
            for (let i = old.length + 3; i < this.nodeBorderColors.length; i += 4) this.nodeBorderColors[i] = -1;
        }
    }

    private growEdges(): void {
        const newCapacity = this.edgeCapacity * GROWTH_FACTOR;
        this.allocEdges(newCapacity);
        if (this.edgeHidden) this.edgeHidden = growBuffer(this.edgeHidden, newCapacity);
        if (this.lanes) this.lanes = growBuffer(this.lanes, newCapacity);
        if (this.edgeStyles) this.edgeStyles = growBuffer(this.edgeStyles, newCapacity);
    }
}
