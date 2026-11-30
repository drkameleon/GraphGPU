// ============================================================
// graphGPU - Renderer base
// ============================================================
// Everything a renderer does that isn't tied to a graphics API:
// canvas & camera, the render loop (on demand), what to upload
// when (node data, edge instances incl. the curve list, per-node
// flags), selection / hover / highlight state, the label overlay
// and stats. Backends (WebGPU: Renderer, WebGL2: GLRenderer) only
// set up their API, allocate, write ranges of the staged data and
// draw.
// ============================================================

import type { GraphGPUOptions, GraphGPUError, RenderStats, ColorInput, Node, LabelOptions, ImageOptions } from '../types/index.js';
import type { Graph } from './Graph.js';
import { Camera } from './Camera.js';
import { DIM_OPACITY } from '../shaders/index.js';
import { curveControl } from './EdgeCurves.js';
import { IconAtlas, type AtlasLevel } from './IconAtlas.js';
import { NodeGrid } from '../interaction/SpatialIndex.js';
import { parseColor } from '../utils/color.js';
import { offsetWithin } from '../utils/dom.js';
import { refit, SHRINK_RATIO } from '../utils/buffers.js';

// -----------------------------------------------------------
// Uniforms (as laid out for WebGPU, std140 aligned)
// -----------------------------------------------------------

// NodeUniforms: camera (3×vec4) + viewport (vec2) + time (f32) + nodeScale (f32)
//               + dim + minNodePx + maxNodePx + atlasRows + pixelRatio (+ 3 pad)
export const NODE_UNIFORM_SIZE = 4 * (12 + 2 + 1 + 1 + 4 + 4); // 96 bytes

// EdgeUniforms: camera (3×vec4) + viewport (vec2) + edgeOpacity + nodeScale
//               + edgeWidth + arrows + dim (+ 1 pad) + minNodePx + maxNodePx (+ 2 pad)
export const EDGE_UNIFORM_SIZE = 4 * (12 + 2 + 1 + 1 + 4 + 4); // 96 bytes

/** Nodes are never drawn smaller than this radius on screen, CSS px (they'd flicker in and out) */
export const DEFAULT_MIN_NODE_SIZE = 1.5;

export const DEFAULT_FONT_FAMILY = '-apple-system,"Segoe UI",Helvetica,Arial,sans-serif';

/** Per-node flags (the node shader's `flags`) */
const NODE_SELECTED = 1;
const NODE_HIDDEN = 2;
const NODE_HOVERED = 4;
const NODE_HIGHLIGHTED = 8;
const NODE_FOCUSED = 16;

/**
 * Edge instances: [src | lane << 26, tgt, color (alpha byte: flags), style]
 * (style: width × 16 CSS px, opacity byte, dash; see Graph.setEdgeStyle)
 */
export const EDGE_WORDS = 4;
export const EDGE_BYTES = EDGE_WORDS * 4;

/** Per-edge flags, in its color's alpha byte (0: not drawn) */
const EDGE_LIVE = 0x80;
const EDGE_SELECTED = 1;
const EDGE_HIGHLIGHTED = 2;

/** Past this many edges changing highlight, re-upload them all instead of patching */
const MAX_EDGE_FLAG_PATCHES = 1024;

/** GPU buffers never get smaller than this many node / edge slots */
const MIN_NODE_SLOTS = 256;
const MIN_EDGE_SLOTS = 512;

/**
 * From this many nodes, labels of a graph that isn't moving only look
 * at the nodes in view (through a spatial grid) instead of all of them
 */
const LABEL_GRID_MIN = 2048;

/** Edge edits always patched one run at a time, below this many */
const MIN_EDGE_PATCHES = 64;

/** Distinct error messages reported per device (the same error repeats every frame) */
const MAX_REPORTED_ERRORS = 64;

export abstract class BaseRenderer {
    // =========================================================
    // Backend
    // =========================================================

    /**
     * Set up the graphics API on the canvas and allocate (call
     * resizeCanvas(true) and allocateBuffers(), then set
     * `initialized`). False if unavailable here.
     */
    protected abstract setupBackend(recovering?: boolean): Promise<boolean>;
    /** Release everything the backend holds */
    protected abstract destroyBackend(): void;
    /** The canvas changed size (or must be set up again): resize render targets */
    protected abstract resizeTarget(changed: boolean): void;
    /** The background went between opaque and see-through, or changed */
    protected abstract backgroundChanged(): void;

    /** Most node / edge slots the backend's buffers can hold */
    protected abstract maxNodeSlots(): number;
    protected abstract maxEdgeSlots(): number;
    /** The limits that make that so, for messages */
    protected abstract limitDescription(what: 'nodes' | 'edges'): string;

    /** (Re)allocate for this many node slots (gpuNodeCapacity is still the old one) */
    protected abstract allocNodeBuffers(capacity: number): void;
    /** (Re)allocate the edge instances / the curve list (contents don't matter: rewritten) */
    protected abstract allocEdgeBuffer(capacity: number): void;
    protected abstract allocCurveBuffer(capacity: number): void;

    /** Write the first n slots of the graph's positions / colors / sizes */
    protected abstract writePositions(n: number): void;
    protected abstract writeColors(n: number): void;
    protected abstract writeSizes(n: number): void;
    /** Write one node's position */
    protected abstract writePosition(slot: number, x: number, y: number): void;
    /** Write nodeFlags[from, to) */
    protected abstract writeFlags(from: number, to: number): void;
    /** Write the first n nodes' style words (nodeStyleData, 2 per node) */
    protected abstract writeStyles(n: number): void;
    /** (Re)upload the icon atlas: premultiplied RGBA levels, the first one ATLAS_COLUMNS × rows cells */
    protected abstract writeAtlas(levels: AtlasLevel[]): void;
    /** Write edgeData / curveData entries [first, first + count) */
    protected abstract writeEdges(first: number, count: number): void;
    protected abstract writeCurves(first: number, count: number): void;
    /** Write just the color word of an edge / a curve list entry */
    protected abstract writeEdgeColor(slot: number): void;
    protected abstract writeCurveColor(k: number): void;

    /**
     * Draw a frame: clear to clearColor(), then the edges (drawnEdges
     * straight instances, if visibleEdges > 0, + curveCount curves),
     * then `nodes` nodes, with nodeUniforms / edgeUniforms
     */
    protected abstract draw(nodes: number): void;

    /** The largest canvas side the backend can draw to (device px) */
    protected abstract maxTargetSize(): number;

    // CPU edge staging: [src | lane << 26, tgt, packedColor] per edge slot
    protected edgeData: Uint32Array = new Uint32Array(0);

    // Curved edges (parallel ones past the first, self-loops): drawn
    // from their own compact copy, with many more vertices each
    protected gpuCurveCapacity: number = 0;
    protected curveData: Uint32Array = new Uint32Array(0);
    /** Curve list → edge slot */
    protected curveSlots: Int32Array = new Int32Array(0);
    /** Edge slot → its place in the curve list (-1: drawn straight) */
    protected curveOf: Int32Array = new Int32Array(0);
    protected curveCount: number = 0;
    /** Curve list entries changed since the last upload: [from, to) */
    protected curveDirtyFrom: number = Infinity;
    protected curveDirtyTo: number = 0;

    // Edges currently on the GPU (re-uploaded only when edges change)
    /** The GPU edge list is complete (else: next upload is a full one) */
    protected edgesUploaded: boolean = false;
    protected drawnEdges: number = 0;        // instances drawn (edge slots)
    protected visibleEdges: number = 0;      // active ones

    // Config
    protected canvas: HTMLCanvasElement;
    protected camera: Camera;
    protected pixelRatio: number;
    protected nodeScale: number;
    protected edgeOpacity: number;
    /** Draw the edges as density (WebGPU): always, never, or for big graphs */
    protected edgeDensity: boolean | 'auto';
    protected backgroundColor: [number, number, number, number];
    protected antialias: boolean;

    // Stats
    protected frameCount: number = 0;
    protected lastFpsTime: number = 0;
    protected currentFps: number = 0;

    // Buffer capacity tracking
    protected gpuNodeCapacity: number = 0;
    protected gpuEdgeCapacity: number = 0;

    // Selection state (CPU-side, uploaded per frame)
    /**
     * Per node, 2 words: shape (3 bits) | border width × 4 + 1 (13 bits,
     * 0: the default rim) << 3 | icon cell + 1 (14 bits) << 16 | image
     * << 30 | tint << 31; border color (rgba8, 0: default)
     */
    protected nodeStyleData: Uint32Array = new Uint32Array(0);
    /** The graph's node styles / the atlas as last uploaded */
    protected stylesVersion: number = -1;
    protected atlasVersion: number = 0;
    /** Node icons and images */
    protected atlas: IconAtlas;

    /** Per node: NODE_SELECTED | NODE_HIDDEN (uploaded when they change) */
    protected nodeFlags: Uint32Array = new Uint32Array(0);
    selectionDirty: boolean = false;
    /** The graph's visibility the hidden flags reflect */
    protected flagsVisibility: number = -1;
    /** Flags changed since the last upload: [from, to) (all of them after bulk changes) */
    protected flagsFrom: number = Infinity;
    protected flagsTo: number = 0;

    // Label overlay (Canvas2D on top of WebGPU)
    protected labelCanvas: HTMLCanvasElement | null = null;
    protected labelCtx: CanvasRenderingContext2D | null = null;
    /** Where the overlay was put: left, top, width, height (CSS px) */
    protected labelBox: [number, number, number, number] = [NaN, NaN, NaN, NaN];
    /** The parent's inline position before we made it a positioning context */
    protected parentPosition: string | null = null;

    // State
    protected initialized: boolean = false;
    protected destroyed: boolean = false;
    protected resizeObserver: ResizeObserver | null = null;
    protected animationId: number = 0;
    protected labelsVisible: boolean = true;
    protected labelColor: string | null = null;
    protected edgeUniforms = new Float32Array(EDGE_UNIFORM_SIZE / 4);
    protected nodeUniforms = new Float32Array(NODE_UNIFORM_SIZE / 4);
    protected edgeWidth: number = 0; // CSS px, 0 = scale with nodes
    protected arrows: boolean = false;
    /** On-screen node radius limits, CSS px (0: none) */
    protected minNodeSize: number = DEFAULT_MIN_NODE_SIZE;
    protected maxNodeSize: number = 0;

    // Positions owned by the GPU layout (shared buffer, no CPU uploads)
    protected externalPositions: boolean = false;

    // Render on demand: frames are only drawn when something changed
    protected needsRender: boolean = true;
    protected renderedFrames: number = 0;
    protected lastRenderAt: number = -Infinity;
    protected onFontsLoaded = () => this.invalidate();

    constructor(
        protected graph: Graph,
        protected options: GraphGPUOptions,
        camera?: Camera,
    ) {
        // Resolve canvas
        if (typeof options.canvas === 'string') {
            this.canvas = document.querySelector(options.canvas) as HTMLCanvasElement;
        } else {
            this.canvas = options.canvas;
        }

        this.pixelRatio = options.pixelRatio ?? (window.devicePixelRatio || 1);
        this.nodeScale = options.nodeSize ?? 6;
        this.edgeOpacity = options.edgeOpacity ?? 0.12;
        this.edgeDensity = options.edgeDensity ?? false;
        this.edgeWidth = options.edgeWidth ?? 0;
        this.arrows = options.arrows ?? false;
        this.minNodeSize = Math.max(0, options.minNodeSize ?? DEFAULT_MIN_NODE_SIZE);
        this.maxNodeSize = Math.max(0, options.maxNodeSize ?? 0);
        this.labelsVisible = options.labels?.enabled ?? true;
        const labelColor = options.labels?.color;
        this.labelColor = labelColor === undefined ? null
            : typeof labelColor === 'string' ? labelColor
            : rgbaCSS(parseColor(labelColor));
        this.antialias = options.antialias ?? true;

        const bg = options.background
            ? parseColor(options.background)
            : [0.02, 0.02, 0.04, 1.0] as [number, number, number, number];
        this.backgroundColor = bg as [number, number, number, number];

        this.atlas = new IconAtlas(options.iconFont);
        this.atlas.onChange = () => this.invalidate();
        this.atlas.onWarning = (message) => this.reportError('limit', message);

        // (shared, when one renderer takes over from another)
        this.camera = camera ?? new Camera(
            this.canvas.width,
            this.canvas.height,
            options.interaction?.zoomRange ?? [0.01, 100],
        );
    }

    /**
     * Take over the settings and state of another renderer (one that
     * couldn't start): appearance set at runtime, selection, hover,
     * highlight. Before init().
     */
    adoptState(from: BaseRenderer): void {
        this.nodeScale = from.nodeScale;
        this.edgeOpacity = from.edgeOpacity;
        this.edgeDensity = from.edgeDensity;
        this.edgeWidth = from.edgeWidth;
        this.arrows = from.arrows;
        this.minNodeSize = from.minNodeSize;
        this.maxNodeSize = from.maxNodeSize;
        this.labelsVisible = from.labelsVisible;
        this.backgroundColor = from.backgroundColor;
        this.nodeFlags = from.nodeFlags.slice();
        this.selectedCount = from.selectedCount;
        this.selectedEdges = new Set(from.selectedEdges);
        this.highlightedNodes = new Set(from.highlightedNodes);
        this.highlightedEdges = new Set(from.highlightedEdges);
        this.hovered = from.hovered;
        this.focused = from.focused;
        this.allFlagsChanged();
    }

    /** The init() in progress or done (null: not started, or failed) */
    protected initPromise: Promise<boolean> | null = null;

    /**
     * Initialize the backend - must be called before rendering. Calling it
     * again shares the same attempt (one device, one observer); after
     * a failure it tries again; after destroy() it resolves false.
     */
    init(): Promise<boolean> {
        if (this.destroyed) return Promise.resolve(false);
        if (!this.initPromise) {
            this.initPromise = this.initOnce().then((ok) => {
                if (!ok) this.initPromise = null;
                return ok;
            });
        }
        return this.initPromise;
    }

    protected async initOnce(): Promise<boolean> {
        const ok = await this.setupBackend();
        if (ok && this.options.autoResize !== false && typeof ResizeObserver !== 'undefined') {
            this.resizeObserver = new ResizeObserver(() => this.resizeCanvas());
            this.resizeObserver.observe(this.canvas);
        }
        if (ok) this.watchPixelRatio();
        return ok;
    }

    // =========================================================
    // Pixel ratio
    // =========================================================
    // devicePixelRatio changes with browser zoom and when the window
    // moves to a screen with another scale, while the canvas's CSS
    // size (all a ResizeObserver sees) stays the same. Unless the
    // ratio was given explicitly, follow it: a media query for the
    // current resolution fires once it no longer matches.

    protected pixelRatioQuery: MediaQueryList | null = null;
    protected onPixelRatioChange = () => {
        this.pixelRatioQuery = null;
        if (this.destroyed) return;
        this.pixelRatio = window.devicePixelRatio || 1;
        // (without autoResize, the app calls resize() itself)
        if (this.options.autoResize !== false) this.resizeCanvas();
        else this.invalidate();
        this.watchPixelRatio();
    };

    protected watchPixelRatio(): void {
        if (this.options.pixelRatio !== undefined || this.destroyed || this.pixelRatioQuery) return;
        if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
        const query = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
        query.addEventListener?.('change', this.onPixelRatioChange, { once: true });
        this.pixelRatioQuery = query;
    }

    /** Current pixel ratio (canvas pixels per CSS pixel) */
    getPixelRatio(): number {
        return this.pixelRatio;
    }

    /** Called (by the owner) right before recovering from a lost device / context */
    onDeviceLost?: () => void;

    /**
     * Everything on the GPU is gone (device / context lost): forget
     * it, so the next frame after recovery uploads it all again
     */
    protected forgetGPUState(): void {
        if (this.externalPositions) {
            this.externalPositions = false;
            this.graph.trackPositionEdits(false);
        }
        this.gpuTime = undefined;
        this.gpuNodeCapacity = 0;
        this.gpuEdgeCapacity = 0;
        this.gpuCurveCapacity = 0;
        this.edgesUploaded = false;
        this.drawnEdges = 0;
        this.curveCount = 0;
        this.visibleEdges = 0;
        this.graph.dirtyNodes = true;
        this.graph.dirtyNodeAttributes = true;
        this.allFlagsChanged();
    }

    // =========================================================
    // Errors
    // =========================================================

    /** Label text from style rules (undefined: the default label) */
    nodeCaption?: (slot: number) => string | undefined;
    edgeCaption?: (slot: number) => string | undefined;
    /** Edge label texts of this frame's candidates */
    protected labelTexts: string[] = [];

    /** Called on GPU errors (by the owner: options.onError / the error event) */
    onError?: (error: GraphGPUError) => void;

    /** The graph has more of something than the device can hold */
    protected reportLimit(what: 'nodes' | 'edges', count: number, max: number): void {
        this.reportError('limit', `graphGPU: ${count} ${what} don't fit this GPU's buffers (${this.limitDescription(what)}): only the first ${max} are drawn`);
    }

    /** Report an error (once per device), e.g. for layouts on this device */
    report(kind: GraphGPUError['kind'], message: string): void {
        this.reportError(kind, message);
    }

    /** Messages already reported on this device */
    protected reportedErrors = new Set<string>();

    /** Report an error once per device (validation errors repeat every frame) */
    protected reportError(kind: GraphGPUError['kind'], message: string): void {
        if (this.reportedErrors.has(message) || this.reportedErrors.size >= MAX_REPORTED_ERRORS) return;
        this.reportedErrors.add(message);
        if (this.onError) this.onError({ kind, message });
        else console.error(message);
    }

    /** Whether the background lets the page show through (alpha < 1) */
    protected get seeThrough(): boolean {
        return this.backgroundColor[3] < 1;
    }

    /** The clear color: premultiplied if see-through, else opaque */
    protected clearColor(): { r: number; g: number; b: number; a: number } {
        const [r, g, b, a] = this.backgroundColor;
        return this.seeThrough
            ? { r: r * a, g: g * a, b: b * a, a }
            : { r, g, b, a: 1 };
    }

    /** GPU time of the latest measured frame, ms (where the backend measures it) */
    protected gpuTime: number | undefined = undefined;

    // =========================================================
    // Visibility (for stats)
    // =========================================================

    /** Active nodes whose circle is (at least partly) in view */
    countVisibleNodes(): number {
        const [x0, y1] = this.camera.screenToWorld(0, 0);
        const [x1, y0] = this.camera.screenToWorld(this.canvas.width, this.canvas.height);
        const g = this.graph, pos = g.positions, sizes = g.sizes;
        const k = this.nodeScale * 0.01;
        let count = 0;
        for (let i = 0; i < g.nodeSlots; i++) {
            const r = sizes[i] * k;
            const x = pos[i * 2], y = pos[i * 2 + 1];
            if (x + r < x0 || x - r > x1 || y + r < y0 || y - r > y1 || !g.isNodeVisible(i)) continue;
            count++;
        }
        return count;
    }

    /** Active edges whose bounding box is (at least partly) in view */
    countVisibleEdges(): number {
        const [x0, y1] = this.camera.screenToWorld(0, 0);
        const [x1, y0] = this.camera.screenToWorld(this.canvas.width, this.canvas.height);
        const g = this.graph, pos = g.positions, idx = g.edgeIndices;
        let count = 0;
        for (let e = 0; e < g.edgeSlots; e++) {
            const a = idx[e * 2], b = idx[e * 2 + 1];
            const ax = pos[a * 2], ay = pos[a * 2 + 1], bx = pos[b * 2], by = pos[b * 2 + 1];
            if (Math.max(ax, bx) < x0 || Math.min(ax, bx) > x1 || Math.max(ay, by) < y0 || Math.min(ay, by) > y1) continue;
            if (!g.isEdgeVisible(e) || !g.isNodeActive(a) || !g.isNodeActive(b)) continue;
            count++;
        }
        return count;
    }

    /** Get the camera for external manipulation */
    getCamera(): Camera {
        return this.camera;
    }

    /** Resize canvas to match container */
    resizeCanvas(force: boolean = false): void {
        this.invalidate();
        const rect = this.canvas.getBoundingClientRect();
        // At least 1px: hidden containers measure 0, and zero-size
        // textures are invalid
        const width = Math.max(1, Math.round(rect.width * this.pixelRatio));
        const height = Math.max(1, Math.round(rect.height * this.pixelRatio));
        const changed = width !== this.canvas.width || height !== this.canvas.height;
        if (changed) {
            this.canvas.width = width;
            this.canvas.height = height;
        }
        this.camera.resize(width, height);
        this.resizeTarget(changed || force);
    }

    // =========================================================
    // Buffer management
    // =========================================================

    protected allocateBuffers(): void {
        this.reallocNodeBuffers(this.graph.nodeSlots || 256);
        this.reallocEdgeBuffers(this.graph.edgeSlots || 512);
    }

    protected reallocNodeBuffers(capacity: number): void {
        const cap = Math.min(Math.max(capacity, MIN_NODE_SLOTS), this.maxNodeSlots());
        this.allocNodeBuffers(cap);
        this.gpuNodeCapacity = cap;
    }

    protected reallocEdgeBuffers(capacity: number): void {
        const cap = Math.min(Math.max(capacity, MIN_EDGE_SLOTS), this.maxEdgeSlots());
        this.allocEdgeBuffer(cap);
        this.gpuEdgeCapacity = cap;
        this.edgeData = new Uint32Array(cap * EDGE_WORDS);
        this.curveOf = new Int32Array(cap).fill(-1);
        this.curveCount = 0;
        // (rebuilt from scratch with the edges)
        if (this.curveSlots.length > cap) {
            this.curveSlots = new Int32Array(0);
            this.curveData = new Uint32Array(0);
        }
        this.edgesUploaded = false; // a fresh, empty buffer
    }

    /**
     * Upload node data. Moving nodes (layouts, dragging) only marks
     * positions dirty, so usually only 8 bytes per node go up; colors
     * and sizes only when they changed, selection only when it did.
     */
    protected uploadNodeData(): void {
        const slots = this.graph.nodeSlots;
        let all = this.graph.dirtyNodeAttributes;
        if (slots > this.gpuNodeCapacity && this.gpuNodeCapacity < this.maxNodeSlots()) {
            this.reallocNodeBuffers(slots * 2);
            all = true; // fresh buffers
        } else if (slots * SHRINK_RATIO < this.gpuNodeCapacity && this.gpuNodeCapacity > MIN_NODE_SLOTS && !this.externalPositions) {
            // Far too big (the graph was cleared or mostly removed): smaller buffers
            this.reallocNodeBuffers(slots * 2);
            if (this.nodeFlags.length > this.gpuNodeCapacity) this.nodeFlags = this.nodeFlags.slice(0, this.gpuNodeCapacity);
            // Per-frame grids (sized by what's in view, so only ever grown): start over
            this.gridStart = new Int32Array(0);
            this.gridItems = new Int32Array(0);
            all = true;
        }
        // What doesn't fit the device isn't drawn
        const n = Math.min(slots, this.gpuNodeCapacity);
        if (n < slots) this.reportLimit('nodes', this.graph.numNodes, n);

        // Grow the flags if needed
        if (this.nodeFlags.length < n) this.growFlags(n);
        if (this.flagsVisibility !== this.graph.visibilityVersion) this.updateHiddenFlags(n);

        if (this.externalPositions) {
            // The GPU layout writes positions; only send explicit edits
            // (dragged / added / reset nodes)
            this.flushPositionEdits();
        } else if (this.graph.dirtyNodes || all) {
            this.writePositions(n);
        }

        if (all) {
            this.writeColors(n);
            this.writeSizes(n);
            this.packNodeStyles(n);
            this.writeStyles(n);
        }
        // Icons / images drawn (or loaded) since: the atlas goes up again
        if (this.atlas.used && this.atlas.version !== this.atlasVersion) {
            this.atlasVersion = this.atlas.version;
            this.writeAtlas(this.atlas.levels());
        }

        if (this.selectionDirty || all) {
            // Just the range that changed (e.g. one hovered node)
            const from = all ? 0 : Math.min(this.flagsFrom, n);
            const to = all ? n : Math.min(this.flagsTo, n);
            if (to > from) {
                this.writeFlags(from, to);
            }
        }

        this.graph.dirtyNodes = false;
        this.graph.dirtyNodeAttributes = false;
        this.selectionDirty = false;
        this.flagsFrom = Infinity;
        this.flagsTo = 0;
    }

    /**
     * Upload the edge list. Edges only store endpoint ids + color:
     * the vertex shader reads node positions from the GPU, so this
     * only runs when edges are added, removed or recolored — not
     * when nodes move.
     */
    /**
     * Upload edges: just the slots that changed since the last upload
     * (one write per run of consecutive slots), or all of them after a
     * bulk change, a buffer reallocation or a device loss.
     */
    protected uploadEdgeData(): void {
        const edits = this.graph.takeEdgeEdits();
        const slots = this.graph.edgeSlots;
        let full = edits === null || !this.edgesUploaded;
        if (slots > this.gpuEdgeCapacity && this.gpuEdgeCapacity < this.maxEdgeSlots()) {
            this.reallocEdgeBuffers(slots * 2);
            full = true;
        } else if (slots * SHRINK_RATIO < this.gpuEdgeCapacity && this.gpuEdgeCapacity > MIN_EDGE_SLOTS) {
            this.reallocEdgeBuffers(slots * 2);
            full = true;
        }
        // What doesn't fit the device isn't drawn
        const edgeCount = Math.min(slots, this.gpuEdgeCapacity);
        if (edgeCount < slots) this.reportLimit('edges', this.graph.numEdges, edgeCount);
        // Many edits (of a big part of the edges): one big write beats lots of small ones
        if (!full && edits!.length > MIN_EDGE_PATCHES && edits!.length > edgeCount / 8) full = true;

        const data = this.edgeData;
        this.lanes = this.graph.edgeLanes();
        if (full) {
            let visible = 0;
            // The curve list is rebuilt along
            this.curveOf.fill(-1);
            this.curveCount = 0;
            this.curveDirtyFrom = 0;
            this.curveDirtyTo = 0;
            for (let i = 0; i < edgeCount; i++) visible += this.packEdge(i);
            if (edgeCount > 0) this.writeEdges(0, edgeCount);
            this.visibleEdges = visible;
        } else if (edits!.length > 0) {
            let visible = this.visibleEdges;
            const slots: number[] = [];
            for (const i of edits!) {
                if (i < edgeCount) slots.push(i);
                else if (i < this.drawnEdges && data[i * EDGE_WORDS + 2] >>> 24 !== 0) {
                    // Removed from the tail: no longer drawn at all
                    visible--;
                    data.fill(0, i * EDGE_WORDS, (i + 1) * EDGE_WORDS);
                    this.placeCurve(i, false);
                }
            }
            slots.sort((a, b) => a - b);
            for (const i of slots) {
                // Slots past the old extent hold nothing drawn
                const was = i < this.drawnEdges && data[i * EDGE_WORDS + 2] >>> 24 !== 0 ? 1 : 0;
                visible += this.packEdge(i) - was;
            }
            // One write per run of consecutive slots
            for (let k = 0; k < slots.length;) {
                let end = k + 1;
                while (end < slots.length && slots[end] === slots[end - 1] + 1) end++;
                const first = slots[k], count = slots[end - 1] - first + 1;
                this.writeEdges(first, count);
                k = end;
            }
            this.visibleEdges = visible;
        }

        this.uploadCurves();
        this.drawnEdges = edgeCount;
        this.edgesUploaded = true;
    }

    /** The graph's edge lanes, as of the current upload */
    protected lanes: Uint8Array = new Uint8Array(0);

    /** Pack the first n nodes' shape / border / icon into nodeStyleData */
    protected packNodeStyles(n: number): void {
        if (refit(this.nodeStyleData.length, n * 2)) this.nodeStyleData = new Uint32Array(Math.max(n * 2, this.gpuNodeCapacity * 2));
        const data = this.nodeStyleData;
        const g = this.graph;
        this.stylesVersion = g.nodeStyleVersion;
        if (!g.hasNodeStyles) {
            data.fill(0, 0, n * 2);
            return;
        }
        const colors = g.nodeBorderColorsArray()!;
        const to8 = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
        for (let i = 0; i < n; i++) {
            const image = g.nodeImageOf(i);
            const icon = image === undefined ? g.nodeIconOf(i) : undefined;
            const cell = image !== undefined ? this.atlas.image(image)
                : icon !== undefined ? this.atlas.icon(icon) : null;
            let word = (g.nodeShapeOf(i) & 7) | (Math.min(g.nodeBorderOf(i), 0x1FFF) << 3);
            if (cell) {
                word |= (Math.min(cell.index + 1, 0x3FFF) << 16);
                if (cell.image) word |= 1 << 30;
                if (cell.tint) word |= 1 << 31;
            }
            data[i * 2] = word >>> 0;
            const o = i * 4;
            data[i * 2 + 1] = colors[o + 3] < 0 ? 0
                : (to8(colors[o]) | (to8(colors[o + 1]) << 8) | (to8(colors[o + 2]) << 16) | (Math.max(1, to8(colors[o + 3])) << 24)) >>> 0;
        }
    }

    /** Put an edge slot in the curve list (or take it out), with its current data */
    protected placeCurve(i: number, curved: boolean): void {
        let k = this.curveOf[i];
        if (curved) {
            if (k < 0) {
                k = this.curveCount++;
                if (this.curveSlots.length <= k) {
                    this.curveSlots = growInt32(this.curveSlots, Math.max(64, k * 2));
                    const data = new Uint32Array(this.curveSlots.length * EDGE_WORDS);
                    data.set(this.curveData);
                    this.curveData = data;
                }
                this.curveSlots[k] = i;
                this.curveOf[i] = k;
            }
            this.curveData.set(this.edgeData.subarray(i * EDGE_WORDS, (i + 1) * EDGE_WORDS), k * EDGE_WORDS);
            this.markCurve(k);
        } else if (k >= 0) {
            // Swap-remove: the last entry takes its place
            const last = --this.curveCount;
            if (k !== last) {
                const moved = this.curveSlots[last];
                this.curveSlots[k] = moved;
                this.curveOf[moved] = k;
                this.curveData.copyWithin(k * EDGE_WORDS, last * EDGE_WORDS, (last + 1) * EDGE_WORDS);
                this.markCurve(k);
            }
            this.curveOf[i] = -1;
        }
    }

    protected markCurve(k: number): void {
        if (k < this.curveDirtyFrom) this.curveDirtyFrom = k;
        if (k + 1 > this.curveDirtyTo) this.curveDirtyTo = k + 1;
    }

    /** Write the changed part of the curve list (all of it into a new, bigger buffer) */
    protected uploadCurves(): void {
        const count = this.curveCount;
        let from = this.curveDirtyFrom, to = Math.min(this.curveDirtyTo, count);
        this.curveDirtyFrom = Infinity;
        this.curveDirtyTo = 0;
        if (count > this.gpuCurveCapacity || (count * SHRINK_RATIO < this.gpuCurveCapacity && this.gpuCurveCapacity > 64)) {
            const cap = Math.min(Math.max(64, count * 2), this.maxEdgeSlots());
            this.allocCurveBuffer(cap);
            this.gpuCurveCapacity = cap;
            from = 0;
            to = count;
        }
        if (to > from) this.writeCurves(from, to - from);
    }

    /** Pack one edge slot into the staging data; 1 if it's drawn */
    protected packEdge(i: number): number {
        const g = this.graph;
        const src = g.edgeIndices[i * 2];
        const tgt = g.edgeIndices[i * 2 + 1];
        const data = this.edgeData;
        const o = i * EDGE_WORDS;
        if (!g.isEdgeActive(i) || !g.isNodeActive(src) || !g.isNodeActive(tgt) ||
            (g.hasHidden && !g.isEdgeVisible(i))) {
            // Removed (or hidden): alpha 0 makes the shader skip it
            data[o] = 0;
            data[o + 1] = 0;
            data[o + 2] = 0;
            data[o + 3] = 0;
            this.placeCurve(i, false);
            return 0;
        }
        const c = g.edgeColors;
        const lane = this.lanes[i];
        data[o] = (src | (lane << 26)) >>> 0;
        data[o + 1] = tgt;
        data[o + 2] = packColor(c[i * 3], c[i * 3 + 1], c[i * 3 + 2], this.edgeFlags(i));
        data[o + 3] = g.edgeStyleWord(i);
        // Lane 1+ and self-loops are drawn as curves, from the curve list
        this.placeCurve(i, lane !== 0 || src === tgt);
        return 1;
    }

    // =========================================================
    // Render frame
    // =========================================================

    /** Render a single frame */
    /** Called after every drawn frame */
    onFrame?: (stats: RenderStats) => void;

    renderFrame(timestamp: number): RenderStats {
        if (!this.initialized) {
            return this.emptyStats();
        }
        const startedAt = performance.now();

        this.needsRender = false;
        this.renderedFrames++;
        this.lastRenderAt = performance.now();

        const t = timestamp / 1000;

        // Update camera matrix
        this.camera.update();

        // Upload dirty data. Edges follow node positions on the GPU,
        // so moving nodes only uploads node data.
        if (this.graph.dirtyNodes || this.graph.dirtyNodeAttributes || this.selectionDirty ||
            (this.atlas.used && this.atlas.version !== this.atlasVersion) ||
            this.flagsVisibility !== this.graph.visibilityVersion) {
            this.uploadNodeData();
        }
        if (this.graph.hasEdgeEdits || !this.edgesUploaded) {
            this.uploadEdgeData();
        }
        this.graph.dirtyEdges = false;
        this.graph.dirtyLabels = false;

        // Write uniforms
        const uniforms = this.nodeUniforms;

        // Camera matrix (3 × vec4, 12 floats)
        uniforms.set(this.camera.matrix, 0);

        // Viewport
        uniforms[12] = this.canvas.width;
        uniforms[13] = this.canvas.height;

        // Time + nodeScale
        uniforms[14] = t;
        uniforms[15] = this.nodeScale;
        const dim = this.highlighting ? 1 : 0;
        uniforms[16] = dim;
        // On-screen node radius limits, in device px
        uniforms[17] = this.minNodeSize * this.pixelRatio;
        uniforms[18] = this.maxNodeSize * this.pixelRatio;
        // Icon atlas rows; device px per CSS px (border widths are CSS px)
        uniforms[19] = this.atlas.rowCount;
        uniforms[20] = this.pixelRatio;

        // Edge uniforms: same camera/viewport, then edgeOpacity, nodeScale, edgeWidth
        const edgeUniforms = this.edgeUniforms;
        edgeUniforms.set(uniforms.subarray(0, 14), 0);
        edgeUniforms[14] = this.edgeOpacity;
        edgeUniforms[15] = this.nodeScale;
        edgeUniforms[16] = this.edgeWidth * this.pixelRatio; // device pixels
        edgeUniforms[17] = this.arrows ? 1 : 0;
        edgeUniforms[18] = dim;
        edgeUniforms[19] = this.pixelRatio;
        edgeUniforms[20] = uniforms[17];
        edgeUniforms[21] = uniforms[18];

        // Edges first (behind nodes), then nodes
        this.draw(Math.min(this.graph.nodeSlots, this.gpuNodeCapacity));

        // Render edges + labels on Canvas2D overlay
        if (this.labelsVisible) {
            this.renderOverlay();
        } else if (this.labelCtx && this.labelCanvas) {
            // Clear overlay when labels are hidden
            this.labelCtx.clearRect(0, 0, this.labelCanvas.width, this.labelCanvas.height);
        }

        // FPS
        this.frameCount++;
        if (timestamp - this.lastFpsTime >= 500) {
            this.currentFps = Math.round(
                this.frameCount / ((timestamp - this.lastFpsTime) / 1000),
            );
            this.frameCount = 0;
            this.lastFpsTime = timestamp;
        }

        const stats = this.frameStats(performance.now() - startedAt);
        this.onFrame?.(stats);
        return stats;
    }

    /**
     * The current view as an image: one frame drawn at `scale` × the
     * canvas resolution (as large as the backend can draw), with the
     * label overlay on top
     */
    toImage(options: ImageOptions = {}): Promise<Blob> {
        if (!this.initialized || this.destroyed) {
            return Promise.reject(new Error('GraphGPU: the renderer is not ready'));
        }
        const canvas = this.canvas;
        const rect = canvas.getBoundingClientRect();
        const cssW = Math.max(1, rect.width), cssH = Math.max(1, rect.height);
        const scale = options.scale !== undefined && options.scale > 0 ? options.scale : 1;
        const limit = this.maxTargetSize();
        const savedRatio = this.pixelRatio;
        const ratio = Math.min(savedRatio * scale, limit / cssW, limit / cssH);
        const savedLabels = this.labelsVisible;
        const resized = ratio !== savedRatio;
        const style = canvas.style;
        const styleW = style.width, styleH = style.height;

        let out: HTMLCanvasElement;
        try {
            if (resized) {
                // Pin the CSS size: a canvas without one is as big as its pixels
                style.width = `${rect.width}px`;
                style.height = `${rect.height}px`;
                this.pixelRatio = ratio;
                this.resizeCanvas();
            }
            if (options.labels === false) this.labelsVisible = false;
            // Drawn now: without preserveDrawingBuffer, the canvas can only
            // be read back within the task that drew it
            this.renderFrame(performance.now());

            out = document.createElement('canvas');
            out.width = canvas.width;
            out.height = canvas.height;
            const ctx = out.getContext('2d');
            if (!ctx) throw new Error('GraphGPU: no 2D context to compose the image');
            if (options.background !== undefined) {
                const [r, g, b, a] = parseColor(options.background);
                ctx.fillStyle = `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${a})`;
                ctx.fillRect(0, 0, out.width, out.height);
            }
            ctx.drawImage(canvas, 0, 0);
            if (this.labelsVisible && this.labelCanvas && this.labelCanvas.width > 0) {
                ctx.drawImage(this.labelCanvas, 0, 0, out.width, out.height);
            }
        } catch (err) {
            return Promise.reject(err);
        } finally {
            this.labelsVisible = savedLabels;
            if (resized) {
                this.pixelRatio = savedRatio;
                style.width = styleW;
                style.height = styleH;
                this.resizeCanvas();
            }
            // Put the view back as it was (the loop may not be running)
            if (resized || options.labels === false) this.renderFrame(performance.now());
        }
        return new Promise((resolve, reject) => {
            out.toBlob(
                (blob) => blob ? resolve(blob) : reject(new Error('GraphGPU: the image could not be encoded')),
                options.type ?? 'image/png',
                options.quality,
            );
        });
    }

    /** Start the render loop */
    start(): void {
        if (this.animationId || this.destroyed) return; // already running, or gone
        const loop = (ts: number) => {
            // Skip the frame entirely (no GPU work, no label pass)
            // unless something changed since the last one
            if (this.isDirty()) this.renderFrame(ts);
            this.animationId = requestAnimationFrame(loop);
        };
        this.invalidate();
        this.animationId = requestAnimationFrame(loop);
    }

    /** While positions live on the GPU (GPU layout): send just the nodes moved on the CPU */
    protected flushPositionEdits(): void {
        for (const [id, [x, y]] of this.graph.takePositionEdits()) {
            if (id >= this.gpuNodeCapacity) continue; // covered by the next full sync
            this.writePosition(id, x, y);
        }
    }

    /** Force the next frame to be drawn */
    invalidate(): void {
        this.needsRender = true;
    }

    /** Whether anything changed since the last drawn frame */
    isDirty(): boolean {
        return this.needsRender ||
            this.camera.dirty ||
            this.graph.dirtyNodes ||
            this.graph.dirtyNodeAttributes ||
            this.graph.dirtyEdges ||
            this.graph.dirtyLabels ||
            this.selectionDirty;
    }

    /** Whether init() succeeded (and the backend is usable) */
    isReady(): boolean {
        return this.initialized;
    }

    /** Number of frames actually drawn so far */
    getRenderedFrames(): number {
        return this.renderedFrames;
    }

    /** Stop the render loop */
    stop(): void {
        if (this.animationId) {
            cancelAnimationFrame(this.animationId);
            this.animationId = 0;
        }
    }

    /**
     * What's drawn at a point (canvas px), exactly as drawn: a node or
     * edge slot, or null. Backends that can't (WebGL2) resolve null.
     */
    pick(_x: number, _y: number): Promise<{ type: 'node' | 'edge'; slot: number } | null> {
        return Promise.resolve(null);
    }

    /** Whether pick() works here */
    get canPick(): boolean {
        return false;
    }

    /** Bounds / box queries from the GPU's positions (WebGPU); others resolve null / [] */
    nodeBounds(): Promise<[number, number, number, number] | null> {
        return Promise.resolve(null);
    }

    nodesInBox(_minX: number, _minY: number, _maxX: number, _maxY: number): Promise<number[]> {
        return Promise.resolve([]);
    }

    get canQuery(): boolean {
        return false;
    }

    /** The WebGPU device (for the GPU layout); null for other backends */
    getDevice(): GPUDevice | null {
        return null;
    }

    /** Change background color at runtime (alpha < 1: the page shows through) */
    setBackground(color: ColorInput): void {
        this.invalidate();
        this.backgroundColor = parseColor(color);
        if (this.initialized) this.backgroundChanged();
    }

    /** Current node scale (world size = size × scale × 0.01) */
    getNodeScale(): number {
        return this.nodeScale;
    }

    /** Change node scale at runtime */
    setNodeScale(scale: number): void {
        this.invalidate();
        this.nodeScale = scale;
    }

    /** Change edge opacity at runtime */
    /** Fixed edge width in CSS pixels (0 = scale with node size) */
    setEdgeWidth(width: number): void {
        this.invalidate();
        this.edgeWidth = Math.max(0, width);
    }

    /** On-screen node radius limits, CSS px (0: none) */
    setNodeSizeLimits(min: number, max: number): void {
        this.invalidate();
        this.minNodeSize = Math.max(0, min);
        this.maxNodeSize = Math.max(0, max);
    }

    /** On-screen node radius limits, CSS px: [min, max] (0: none) */
    getNodeSizeLimits(): [number, number] {
        return [this.minNodeSize, this.maxNodeSize];
    }

    /** Arrowheads at the target end of every edge */
    setArrows(enabled: boolean): void {
        this.invalidate();
        this.arrows = enabled;
    }

    setEdgeDensity(mode: boolean | 'auto'): void {
        this.edgeDensity = mode;
        this.invalidate();
    }

    setEdgeOpacity(opacity: number): void {
        this.invalidate();
        this.edgeOpacity = opacity;
    }

    /** Bumped when what labels say may have changed (options, captions): GPU labels rebuild */
    labelOptionsVersion = 0;

    /** Label text may have changed beyond the graph's data (captions, a format's inputs) */
    invalidateLabels(): void {
        this.labelOptionsVersion++;
        this.invalidate();
    }

    /** Node labels are drawn on the GPU (not on the overlay) */
    protected get gpuNodeLabels(): boolean {
        return false;
    }

    /** Change label options (merged into the current ones) */
    setLabelOptions(options: LabelOptions): void {
        this.labelOptionsVersion++;
        this.invalidate();
        this.options = { ...this.options, labels: { ...this.options.labels, ...options } };
        if (options.color !== undefined) {
            this.labelColor = typeof options.color === 'string' ? options.color : rgbaCSS(parseColor(options.color));
        }
    }

    /** Show or hide all labels (node + edge) */
    setLabelsVisible(visible: boolean): void {
        this.invalidate();
        this.labelsVisible = visible;
    }

    /**
     * Frames per second actually drawn. Frames are only drawn when
     * something changes, so an idle graph reports 0.
     */
    getFps(): number {
        return performance.now() - this.lastRenderAt > 1000 ? 0 : this.currentFps;
    }

    /** Set selection state for a node (1.0 = selected, 0.0 = not) */
    setSelection(nodeId: number, selected: boolean): void {
        if (this.nodeFlags.length <= nodeId) this.growFlags(Math.max(nodeId + 1, this.graph.nodeSlots));
        this.setFlag(nodeId, NODE_SELECTED, selected);
    }

    /** Set or clear a node's flag (to be uploaded) */
    protected setFlag(slot: number, flag: number, on: boolean): void {
        if (this.nodeFlags.length <= slot) this.growFlags(Math.max(slot + 1, this.graph.nodeSlots));
        const flags = this.nodeFlags;
        const next = on ? flags[slot] | flag : flags[slot] & ~flag;
        if (next === flags[slot]) return;
        if (flag === NODE_SELECTED) this.selectedCount += on ? 1 : -1;
        flags[slot] = next;
        if (slot < this.flagsFrom) this.flagsFrom = slot;
        if (slot + 1 > this.flagsTo) this.flagsTo = slot + 1;
        this.selectionDirty = true;
    }

    /** Every node's flags changed (to be uploaded) */
    protected allFlagsChanged(): void {
        this.flagsFrom = 0;
        this.flagsTo = Infinity;
        this.selectionDirty = true;
    }

    // =========================================================
    // Hover & highlight
    // =========================================================

    protected hovered: number = -1;

    /** Draw a (subtle) ring around the hovered node; -1: none */
    setHovered(slot: number): void {
        if (slot === this.hovered) return;
        if (this.hovered >= 0) this.setFlag(this.hovered, NODE_HOVERED, false);
        this.hovered = slot;
        if (slot >= 0) this.setFlag(slot, NODE_HOVERED, true);
    }

    protected focused: number = -1;

    /** A (stronger) ring around the node with keyboard focus; -1: none */
    setFocused(slot: number): void {
        if (slot === this.focused) return;
        if (this.focused >= 0) this.setFlag(this.focused, NODE_FOCUSED, false);
        this.focused = slot;
        if (slot >= 0) this.setFlag(slot, NODE_FOCUSED, true);
    }

    protected highlightedNodes = new Set<number>();
    protected highlightedEdges = new Set<number>();

    /** Whether a highlight is on (everything else drawn faded) */
    get highlighting(): boolean {
        return this.highlightedNodes.size > 0 || this.highlightedEdges.size > 0;
    }

    /**
     * Highlight these nodes and edges, fading everything else (empty:
     * no highlight). Only what changed gets updated.
     */
    setHighlight(nodes: Iterable<number>, edges: Iterable<number>): void {
        const nextNodes = new Set(nodes);
        const nextEdges = new Set(edges);
        for (const slot of this.highlightedNodes) if (!nextNodes.has(slot)) this.setFlag(slot, NODE_HIGHLIGHTED, false);
        for (const slot of nextNodes) this.setFlag(slot, NODE_HIGHLIGHTED, true);

        const changed: number[] = [];
        for (const e of this.highlightedEdges) if (!nextEdges.has(e)) changed.push(e);
        for (const e of nextEdges) if (!this.highlightedEdges.has(e)) changed.push(e);
        this.highlightedNodes = nextNodes;
        this.highlightedEdges = nextEdges;
        if (changed.length > MAX_EDGE_FLAG_PATCHES) this.graph.invalidateEdges();
        else for (const e of changed) this.patchEdgeColor(e);
        this.invalidate();
    }

    /** A node or edge is going away: it's no longer hovered or highlighted */
    forget(type: 'node' | 'edge', slot: number): void {
        if (type === 'node') {
            if (this.hovered === slot) this.setHovered(-1);
            if (this.focused === slot) this.setFocused(-1);
            if (this.highlightedNodes.delete(slot)) this.setFlag(slot, NODE_HIGHLIGHTED, false);
        } else {
            this.highlightedEdges.delete(slot);
        }
    }

    /** Flags of an edge, for its color's alpha byte */
    protected edgeFlags(id: number): number {
        let flags = EDGE_LIVE;
        if (this.selectedEdges.size > 0 && this.selectedEdges.has(id)) flags |= EDGE_SELECTED;
        if (this.highlightedEdges.size > 0 && this.highlightedEdges.has(id)) flags |= EDGE_HIGHLIGHTED;
        return flags;
    }

    protected growFlags(length: number): void {
        const old = this.nodeFlags;
        this.nodeFlags = new Uint32Array(length);
        this.nodeFlags.set(old);
        this.flagsVisibility = -1; // the new slots' hidden flags
    }

    /** Hidden flags from the graph (after nodes were hidden or shown) */
    protected updateHiddenFlags(n: number): void {
        const flags = this.nodeFlags, g = this.graph;
        if (g.hasHidden) {
            for (let i = 0; i < n; i++) {
                flags[i] = g.isNodeHidden(i) ? flags[i] | NODE_HIDDEN : flags[i] & ~NODE_HIDDEN;
            }
        } else {
            for (let i = 0; i < n; i++) flags[i] &= ~NODE_HIDDEN;
        }
        // Slots past the graph's (e.g. after clear()) start visible
        for (let i = n; i < flags.length; i++) flags[i] &= ~NODE_HIDDEN;
        this.flagsVisibility = g.visibilityVersion;
        this.allFlagsChanged();
    }

    // Selected edges (drawn wider and fully opaque)
    protected selectedEdges = new Set<number>();

    /** Select / deselect an edge */
    setEdgeSelection(edgeId: number, selected: boolean): void {
        if (selected === this.selectedEdges.has(edgeId)) return;
        if (selected) this.selectedEdges.add(edgeId);
        else this.selectedEdges.delete(edgeId);
        this.patchEdgeColor(edgeId);
        this.invalidate();
    }

    /** Deselect all edges */
    clearEdgeSelection(): void {
        const ids = [...this.selectedEdges];
        this.selectedEdges.clear();
        for (const id of ids) this.patchEdgeColor(id);
        this.invalidate();
    }

    /**
     * Update a single edge's color word on the GPU (4 bytes), if the
     * uploaded edge list is current; otherwise the next full upload
     * picks the change up anyway.
     */
    protected patchEdgeColor(id: number): void {
        // Edges not uploaded yet (or this one is new): the upload picks it up
        if (!this.initialized || !this.edgesUploaded || id >= this.drawnEdges) return;
        const word = this.edgeData[id * EDGE_WORDS + 2];
        if (word >>> 24 === 0) return; // removed slot
        const c = this.graph.edgeColors;
        this.edgeData[id * EDGE_WORDS + 2] = packColor(c[id * 3], c[id * 3 + 1], c[id * 3 + 2], this.edgeFlags(id));
        this.writeEdgeColor(id);
        const k = this.curveOf[id];
        if (k >= 0 && k < this.gpuCurveCapacity) {
            this.curveData[k * EDGE_WORDS + 2] = this.edgeData[id * EDGE_WORDS + 2];
            this.writeCurveColor(k);
        }
    }

    /** Clear all selections */
    clearSelection(): void {
        const flags = this.nodeFlags;
        for (let i = 0; i < flags.length; i++) flags[i] &= ~NODE_SELECTED;
        this.selectedCount = 0;
        this.allFlagsChanged();
    }

    /** Initialize overlay canvases */
    initLabelOverlay(): void {
        if (this.labelCanvas || this.destroyed) return; // once, and not after destroy()
        // Labels drawn before a web font loads must be redrawn after
        document.fonts?.addEventListener?.('loadingdone', this.onFontsLoaded);
        // Label canvas: sits IN FRONT of the WebGPU canvas
        // Placed over the canvas itself (not the whole parent: it may
        // have padding, or other things next to the canvas), see placeOverlay()
        this.labelCanvas = document.createElement('canvas');
        this.labelCanvas.style.cssText =
            'position:absolute;left:0;top:0;pointer-events:none;z-index:2;';

        // Append to canvas parent so the overlay is scoped to the graph container,
        // not the whole page. Ensure the parent is a positioning context.
        const parent = this.canvas.parentElement ?? document.body;
        if (parent !== document.body) {
            const pos = getComputedStyle(parent).position;
            if (pos === 'static' || pos === '') {
                this.parentPosition = parent.style.position;
                parent.style.position = 'relative';
            }
        }
        parent.appendChild(this.labelCanvas);
        this.labelCtx = this.labelCanvas.getContext('2d');
    }

    /** Put the label overlay exactly over the canvas (it may have moved or resized) */
    protected placeOverlay(): void {
        const overlay = this.labelCanvas!;
        const parent = overlay.parentElement;
        if (!parent) return;
        const [left, top] = offsetWithin(this.canvas, parent);
        const width = this.canvas.clientWidth, height = this.canvas.clientHeight;
        const box = this.labelBox;
        if (box[0] === left && box[1] === top && box[2] === width && box[3] === height) return;
        box[0] = left; box[1] = top; box[2] = width; box[3] = height;
        const style = overlay.style;
        style.left = `${left}px`;
        style.top = `${top}px`;
        style.width = `${width}px`;
        style.height = `${height}px`;
    }

    // =========================================================
    // Label overlay
    // =========================================================
    // Per frame, allocation-free where it matters:
    //   1. project active nodes to screen (typed arrays)
    //   2. collect edge label candidates (culled & measured)
    //   3. bucket node circles near those labels into a grid, so
    //      each label only tests nearby nodes for overlap
    //   4. draw edge labels, then node labels on top
    // =========================================================

    // Reused per-frame buffers
    // (Float64, so label placement matches plain JS number math exactly)
    protected labelSX: Float64Array = new Float64Array(0);
    protected labelSY: Float64Array = new Float64Array(0);
    protected labelR: Float64Array = new Float64Array(0);
    protected labelCorners: Float64Array = new Float64Array(0); // 8 per candidate
    protected labelInfo: Float64Array = new Float64Array(0);    // sx, sy, angle, offset per candidate
    protected labelEdges: Int32Array = new Int32Array(0);
    protected labelFonts: string[] = [];

    // Text measurement caches (cleared when they grow too big). Widths
    // are keyed font → text, so lookups hash strings that already
    // exist (and cache their hash) instead of a fresh concatenation.
    protected textWidths = new Map<string, Map<string, number>>();
    protected textWidthCount = 0;
    protected truncations = new Map<string, string | null>();

    protected measure(ctx: CanvasRenderingContext2D, font: string, text: string): number {
        let widths = this.textWidths.get(font);
        if (widths === undefined) {
            widths = new Map();
            this.textWidths.set(font, widths);
        }
        let w = widths.get(text);
        if (w === undefined) {
            if (this.textWidthCount > 20000) {
                this.textWidths.clear();
                this.textWidthCount = 0;
                widths = new Map();
                this.textWidths.set(font, widths);
            }
            if (ctx.font !== font) ctx.font = font;
            w = ctx.measureText(text).width;
            widths.set(text, w);
            this.textWidthCount++;
        }
        return w;
    }

    /** Label as displayed within maxW (ellipsized), or null if it can't fit */
    protected fitLabel(ctx: CanvasRenderingContext2D, font: string, label: string, maxW: number): string | null {
        const key = font + '\u0000' + maxW + '\u0000' + label;
        const cached = this.truncations.get(key);
        if (cached !== undefined) return cached;
        if (this.truncations.size > 20000) this.truncations.clear();

        let disp = label;
        if (this.measure(ctx, font, disp) > maxW) {
            let lo = 1, hi = label.length;
            while (lo < hi) {
                const mid = (lo + hi + 1) >> 1;
                if (this.measure(ctx, font, label.slice(0, mid) + '…') <= maxW) lo = mid; else hi = mid - 1;
            }
            disp = label.slice(0, lo) + '…';
        }
        const result = this.measure(ctx, font, disp) > maxW ? null : disp;
        this.truncations.set(key, result);
        return result;
    }

    /** Render labels on Canvas2D overlay */
    protected renderOverlay(): void {
        const lctx = this.labelCtx;
        const labelCanvas = this.labelCanvas;
        if (!lctx || !labelCanvas) return;

        this.placeOverlay();
        const pr = this.pixelRatio;
        const cw = this.canvas.clientWidth;
        const ch = this.canvas.clientHeight;
        const tw = Math.round(cw * pr);
        const th = Math.round(ch * pr);

        if (labelCanvas.width !== tw || labelCanvas.height !== th) {
            labelCanvas.width = tw;
            labelCanvas.height = th;
        }
        lctx.clearRect(0, 0, tw, th);

        const graph = this.graph;
        const slots = graph.nodeSlots;
        const positions = graph.positions;
        const sizes = graph.sizes;
        const m = this.camera.matrix;
        const camZoomGlobal = Math.abs(m[0]);
        // On-screen radius (CSS px), kept within the limits
        const nodeScale = this.nodeScale;
        const minR = this.minNodeSize, maxR = this.maxNodeSize > 0 ? this.maxNodeSize : Infinity;
        const nodeRadius = (size: number) => size <= 0 ? 0
            : Math.min(maxR, Math.max(minR, size * nodeScale * 0.01 * camZoomGlobal * cw * 0.5));

        const labelOpts = this.options.labels;
        const below = labelOpts?.position === 'below';
        const threshold = labelOpts?.minNodeRadius ?? (below ? 4 : 16);

        // Labels only appear on nodes at least `threshold` px in radius
        // (edge labels only alongside 16px ones), and on hovered /
        // selected ones: skip everything otherwise
        // (cached until nodes change: moved, resized, added, hidden...)
        const version = graph.nodesVersion, visibility = graph.visibilityVersion;
        const maxSize = this.maxVisibleNodeSize();
        const maxRadius = nodeRadius(maxSize);
        // Nodes haven't moved since the last labeled frame (panning,
        // zooming a static graph): only look at the ones in view
        const settled = this.labelSeenVersion === version && this.labelSeenVisibility === visibility;
        this.labelSeenVersion = version;
        this.labelSeenVisibility = visibility;
        if (maxRadius < Math.min(threshold, 16) && this.hovered < 0 && this.focused < 0 && !this.anySelected) return;
        // Labels on the GPU: nothing left to draw here
        if (this.gpuNodeLabels) return;
        if (labelOpts?.visibleAtZoom !== undefined && this.camera.getZoom() < labelOpts.visibleAtZoom) return;
        const family = labelOpts?.font ?? DEFAULT_FONT_FAMILY;

        lctx.save();
        lctx.scale(pr, pr);
        lctx.textAlign = 'center';
        lctx.textBaseline = 'middle';

        // ---- 1. Project nodes (world → CSS pixels) ----
        if (refit(this.labelSX.length, slots)) {
            this.labelSX = new Float64Array(slots * 2);
            this.labelSY = new Float64Array(slots * 2);
            this.labelR = new Float64Array(slots * 2);
        }
        const SX = this.labelSX, SY = this.labelSY, R = this.labelR;
        // Which nodes are projected this frame (lazy mode: only those needed)
        if (refit(this.labelStamp.length, slots)) this.labelStamp = new Int32Array(slots * 2);
        const stamp = this.labelStamp;
        const frame = ++this.labelFrame;
        const project = (id: number) => {
            const wx = positions[id * 2];
            const wy = positions[id * 2 + 1];
            SX[id] = (wx * m[0] + wy * m[4] + m[8] + 1) * 0.5 * cw;
            SY[id] = (-(wx * m[1] + wy * m[5] + m[9]) + 1) * 0.5 * ch;
            // (same arithmetic as nodeRadius)
            let r = sizes[id] * nodeScale * 0.01 * camZoomGlobal * cw * 0.5;
            if (r < minR) r = sizes[id] > 0 ? minR : 0;
            else if (r > maxR) r = maxR;
            R[id] = r;
            stamp[id] = frame;
        };
        let lazy = settled && slots >= LABEL_GRID_MIN;
        let inView: Int32Array | null = null;
        let inViewCount = 0;
        if (lazy) {
            // The nodes whose centers are on screen (± 60 px), from a world-space
            // grid; unless the view covers much of the graph (then it's no saving)
            const grid = this.labelGridFor(version, visibility);
            const [x0, y1] = this.camera.screenToWorld(-60 * pr, -60 * pr);
            const [x1, y0] = this.camera.screenToWorld((cw + 60) * pr, (ch + 60) * pr);
            if (grid.coverage(x0, y0, x1, y1) > 0.25) {
                lazy = false;
            } else {
                if (refit(this.labelInView.length, slots)) this.labelInView = new Int32Array(slots);
                inView = this.labelInView;
                inViewCount = grid.inRect(x0, y0, x1, y1, inView);
                for (let k = 0; k < inViewCount; k++) project(inView[k]);
            }
        }
        if (!lazy) {
            for (let id = 0; id < slots; id++) project(id);
        }

        // ---- 2. Edge label candidates ----
        const projectedNodeR = this.nodeScale * 0.01 * camZoomGlobal * cw * 0.5;
        const edgeWidthPx = Math.max(2.5, projectedNodeR * 1.0);
        const edgeIndices = graph.edgeIndices;
        const edgeSlots = graph.edgeSlots;
        const lanes = graph.edgeLanes();
        if (refit(this.labelEdges.length, edgeSlots)) {
            this.labelEdges = new Int32Array(edgeSlots * 2);
            this.labelInfo = new Float64Array(edgeSlots * 2 * 4);
            this.labelCorners = new Float64Array(edgeSlots * 2 * 8);
        }
        const cand = this.labelEdges, info = this.labelInfo, corners = this.labelCorners;
        const fonts = this.labelFonts;
        let count = 0;
        let qMinX = Infinity, qMinY = Infinity, qMaxX = -Infinity, qMaxY = -Infinity;
        // Edge fonts mostly repeat (same node sizes): build each string once
        let lastFontSize = -1;
        let font = '';

        const edgeLabels = labelOpts?.edges ?? true;
        const edgeProperty = typeof edgeLabels === 'object' ? edgeLabels.property : undefined;
        for (let eid = 0; eid < edgeSlots && edgeLabels !== false && maxRadius >= 16; eid++) {
            const tag = this.edgeLabelText(eid, edgeProperty);
            if (tag === null) continue;
            const src = edgeIndices[eid * 2];
            const tgt = edgeIndices[eid * 2 + 1];
            if (!graph.isNodeActive(src) || !graph.isNodeActive(tgt)) continue;
            if (graph.hasHidden && !graph.isEdgeVisible(eid)) continue;

            if (lazy) {
                if (stamp[src] !== frame) project(src);
                if (stamp[tgt] !== frame) project(tgt);
            }
            const sx1 = SX[src], sy1 = SY[src], sx2 = SX[tgt], sy2 = SY[tgt];
            let mx = (positions[src * 2] + positions[tgt * 2]) * 0.5;
            let my = (positions[src * 2 + 1] + positions[tgt * 2 + 1]) * 0.5;
            const lane = lanes[eid];
            if (lane !== 0 && src !== tgt) {
                // Curved: at the curve's middle (halfway to its control
                // point), where it runs parallel to the line
                const [cx, cy] = curveControl(
                    positions[src * 2], positions[src * 2 + 1], positions[tgt * 2], positions[tgt * 2 + 1], src, tgt, lane);
                mx = (mx + cx) * 0.5;
                my = (my + cy) * 0.5;
            }
            const sx = (mx * m[0] + my * m[4] + m[8] + 1) * 0.5 * cw;
            const sy = (-(mx * m[1] + my * m[5] + m[9]) + 1) * 0.5 * ch;
            if (sx < -80 || sx > cw + 80 || sy < -40 || sy > ch + 40) continue;
            const dx = sx2 - sx1, dy = sy2 - sy1;
            if (dx * dx + dy * dy < 40 * 40) continue;

            let angle = Math.atan2(dy, dx);
            if (angle > Math.PI / 2) angle -= Math.PI;
            if (angle < -Math.PI / 2) angle += Math.PI;

            // Edge font = 65% of what the node label would be WITHOUT the 22px cap
            const avgNodeR = (R[src] + R[tgt]) * 0.5;
            const edgeFontSize = Math.max(7, avgNodeR * 0.28 * 0.65);
            if (edgeFontSize !== lastFontSize) {
                font = `500 ${edgeFontSize}px ${family}`;
                lastFontSize = edgeFontSize;
            }

            const labelOffset = edgeWidthPx * 0.5 + edgeFontSize * 0.55 + 3;
            const textW = this.measure(lctx, font, tag) * 0.5 + 4;
            const textH = edgeFontSize * 0.6 + 4;
            const cosA = Math.cos(angle);
            const sinA = Math.sin(angle);
            const offY = -labelOffset;

            // Four corners of the rotated label box
            const c = count * 8;
            corners[c] = sx + cosA * (-textW) - sinA * (offY - textH);
            corners[c + 1] = sy + sinA * (-textW) + cosA * (offY - textH);
            corners[c + 2] = sx + cosA * textW - sinA * (offY - textH);
            corners[c + 3] = sy + sinA * textW + cosA * (offY - textH);
            corners[c + 4] = sx + cosA * textW - sinA * (offY + textH);
            corners[c + 5] = sy + sinA * textW + cosA * (offY + textH);
            corners[c + 6] = sx + cosA * (-textW) - sinA * (offY + textH);
            corners[c + 7] = sy + sinA * (-textW) + cosA * (offY + textH);
            for (let k = 0; k < 8; k += 2) {
                const x = corners[c + k], y = corners[c + k + 1];
                if (x < qMinX) qMinX = x;
                if (x > qMaxX) qMaxX = x;
                if (y < qMinY) qMinY = y;
                if (y > qMaxY) qMaxY = y;
            }

            const o = count * 4;
            info[o] = sx;
            info[o + 1] = sy;
            info[o + 2] = angle;
            info[o + 3] = labelOffset;
            cand[count] = eid;
            fonts[count] = font;
            this.labelTexts[count] = tag;
            count++;
        }

        const dimming = this.highlighting;

        // ---- 3. Drop labels overlapping any node circle ----
        if (count > 0) {
            let near: Int32Array | undefined, nearCount = 0;
            if (lazy) {
                // Only nodes whose circles can reach the labels' area
                const pad = maxRadius;
                const [x0, y1] = this.camera.screenToWorld((qMinX - pad) * pr, (qMinY - pad) * pr);
                const [x1, y0] = this.camera.screenToWorld((qMaxX + pad) * pr, (qMaxY + pad) * pr);
                if (refit(this.labelNear.length, slots)) this.labelNear = new Int32Array(slots);
                near = this.labelNear;
                nearCount = this.labelGridFor(version, visibility).inRect(x0, y0, x1, y1, near);
                for (let k = 0; k < nearCount; k++) if (stamp[near[k]] !== frame) project(near[k]);
            }
            const grid = this.buildNodeGrid(slots, qMinX, qMinY, qMaxX, qMaxY, near, nearCount);

            lctx.fillStyle = typeof edgeLabels === 'object' && edgeLabels.color !== undefined
                ? cssColor(edgeLabels.color) : 'rgba(160,155,175,0.85)';
            for (let i = 0; i < count; i++) {
                const c = i * 8;
                let overlaps = false;
                for (let k = 0; k < 8 && !overlaps; k += 2) {
                    overlaps = grid.hits(corners[c + k], corners[c + k + 1]);
                }
                if (overlaps) continue;

                // ---- 4a. Draw edge label ----
                const o = i * 4;
                const font = fonts[i];
                if (lctx.font !== font) lctx.font = font;
                // Faded with its edge while something else is highlighted
                if (dimming) lctx.globalAlpha = this.highlightedEdges.has(cand[i]) ? 1 : DIM_OPACITY;
                // One transform per label (rotated about its anchor, in
                // device px): cheaper than save / translate / rotate / restore
                const cos = Math.cos(info[o + 2]), sin = Math.sin(info[o + 2]);
                lctx.setTransform(pr * cos, pr * sin, -pr * sin, pr * cos, pr * info[o], pr * info[o + 1]);
                lctx.fillText(this.labelTexts[i], 0, -info[o + 3]);
            }
            lctx.setTransform(pr, 0, 0, pr, 0, 0);
            lctx.globalAlpha = 1;
        }

        // ---- 4b. Node labels (on top of edge labels) ----
        // Inside nodes, drawn as they come (they can't overlap each other
        // more than their nodes do); below nodes (or hovered / selected
        // nodes too small for an inside label) collected, then placed
        // without overlapping, hovered / selected ones first.
        const colors = graph.colors;
        const flags = this.nodeFlags;
        const format = labelOpts?.format;
        const outside: number[] = [];
        const outsideFirst: number[] = [];
        const haloSetting = labelOpts?.halo ?? below;
        const halo = haloSetting === false ? null
            : haloSetting === true ? this.backgroundCSS(0.85) : cssColor(haloSetting);
        const labeled = lazy ? inViewCount : slots;
        for (let k = 0; k < labeled; k++) {
            const id = lazy ? inView![k] : k;
            const nodeScreenR = R[id];
            const priority = id < flags.length && (flags[id] & (NODE_SELECTED | NODE_HOVERED | NODE_FOCUSED)) !== 0;
            if ((nodeScreenR < threshold && !priority) || !graph.isNodeVisible(id)) continue;
            const sx = SX[id], sy = SY[id];
            if (sx < -60 || sx > cw + 60 || sy < -60 || sy > ch + 60) continue;

            if (below || nodeScreenR < threshold) {
                (priority ? outsideFirst : outside).push(id);
                continue;
            }

            const label = this.labelText(id, format);
            if (label === null) continue;

            const fontSize = Math.max(7, Math.min(nodeScreenR * 0.28, 22));
            const font = `600 ${fontSize}px ${family}`;
            if (lctx.font !== font) lctx.font = font;

            const disp = this.fitLabel(lctx, font, label, nodeScreenR * 1.6);
            if (disp === null) continue;

            if (this.labelColor) {
                lctx.fillStyle = this.labelColor;
            } else {
                const lum = colors[id * 4] * 0.2126 + colors[id * 4 + 1] * 0.7152 + colors[id * 4 + 2] * 0.0722;
                lctx.fillStyle = lum > 0.189 ? 'rgba(0,0,0,0.88)' : 'rgba(255,255,255,0.93)';
            }
            // Faded with its node while something else is highlighted
            if (dimming) lctx.globalAlpha = this.highlightedNodes.has(id) ? 1 : DIM_OPACITY;
            if (halo) this.strokeHalo(lctx, disp, sx, sy, halo);
            lctx.fillText(disp, sx, sy);
        }

        if (outside.length > 0 || outsideFirst.length > 0) {
            // Bigger nodes' labels win places over smaller ones'
            outside.sort((a, b) => R[b] - R[a]);
            this.drawLabelsBelow(lctx, [...outsideFirst, ...outside], outsideFirst.length, format, family, halo, dimming, cw, ch);
        }

        lctx.restore();
    }

    /** The biggest visible node's size (cached until nodes change) */
    protected maxVisibleNodeSize(): number {
        const graph = this.graph;
        const version = graph.nodesVersion, visibility = graph.visibilityVersion;
        if (this.labelMaxVersion !== version || this.labelMaxVisibility !== visibility) {
            const sizes = graph.sizes;
            let max = 0;
            for (let id = 0; id < graph.nodeSlots; id++) {
                if (sizes[id] > max && graph.isNodeVisible(id)) max = sizes[id];
            }
            this.labelMaxSize = max;
            this.labelMaxVersion = version;
            this.labelMaxVisibility = visibility;
        }
        return this.labelMaxSize;
    }

    /** An edge's label text (null: none): its caption, a property, or its tag */
    protected edgeLabelText(eid: number, property?: string): string | null {
        const graph = this.graph;
        let tag = graph.getEdgeTag(eid);
        if (!tag) return null; // removed, or untagged
        if (this.edgeCaption) {
            tag = this.edgeCaption(eid) ?? tag;
            if (!tag) return null;
        }
        if (property !== undefined) {
            const value = graph.getEdgeProperties(eid)?.[property];
            if (value === undefined || value === null || value === '') return null;
            tag = String(value);
        }
        return tag;
    }

    /** A node's label text (null: none) */
    protected labelText(id: number, format?: (node: Node) => string | undefined): string | null {
        const graph = this.graph;
        const labelOpts = this.options.labels;
        let value: unknown;
        if (format) {
            value = format(graph.getNode(id)!);
        } else {
            const props = graph.getNodeProperties(id)!;
            const caption = this.nodeCaption?.(id);
            value = caption !== undefined ? caption
                : labelOpts?.property !== undefined
                    ? props[labelOpts.property]
                    : props.name ?? props.title ?? graph.getNodeTag(id);
        }
        if (value === undefined || value === null || value === '') return null;
        let label = String(value);
        const maxLength = labelOpts?.maxLength;
        if (maxLength !== undefined && maxLength > 0 && label.length > maxLength) {
            label = label.slice(0, maxLength) + '…';
        }
        return label;
    }

    /** Selected nodes (labels of selected nodes always show) */
    protected selectedCount: number = 0;

    protected get anySelected(): boolean {
        return this.selectedCount > 0;
    }

    /** Text outline (drawn under the fill) */
    protected strokeHalo(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, color: string): void {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.lineJoin = 'round';
        ctx.strokeText(text, x, y);
        ctx.restore();
    }

    /** The background as a CSS color (for halos), with this alpha at most */
    protected backgroundCSS(alpha: number): string {
        const [r, g, b, a] = this.backgroundColor;
        return rgbaCSS([r, g, b, Math.min(a, alpha)]);
    }

    /**
     * Labels below their nodes, placed in order, each only if it
     * doesn't overlap one placed before (the first `always` are drawn
     * regardless, on top)
     */
    protected drawLabelsBelow(
        ctx: CanvasRenderingContext2D, ids: number[], always: number,
        format: ((node: Node) => string | undefined) | undefined,
        family: string, halo: string | null, dimming: boolean, cw: number, ch: number,
    ): void {
        const SX = this.labelSX, SY = this.labelSY, R = this.labelR;
        // Placed boxes, bucketed into a coarse grid
        const CELL = 64;
        const cols = Math.ceil(cw / CELL) + 2;
        const grid = new Map<number, number[]>();
        const boxes: number[] = [];
        const placed: [number, string, number, number, string][] = [];
        const [br, bg, bb] = this.backgroundColor;
        const darkBackground = br * 0.2126 + bg * 0.7152 + bb * 0.0722 < 0.5 || this.backgroundColor[3] < 0.5;
        const color = this.labelColor ?? (darkBackground ? 'rgba(235,235,245,0.95)' : 'rgba(20,20,30,0.9)');

        const overlaps = (x0: number, y0: number, x1: number, y1: number, insert: boolean): boolean => {
            const c0 = Math.floor(x0 / CELL) + 1, c1 = Math.floor(x1 / CELL) + 1;
            const r0 = Math.floor(y0 / CELL) + 1, r1 = Math.floor(y1 / CELL) + 1;
            for (let r = r0; r <= r1; r++) {
                for (let c = c0; c <= c1; c++) {
                    const key = r * cols + c;
                    const list = grid.get(key);
                    if (insert) {
                        if (list) list.push(boxes.length - 4);
                        else grid.set(key, [boxes.length - 4]);
                        continue;
                    }
                    if (!list) continue;
                    for (const k of list) {
                        if (x0 < boxes[k + 2] && x1 > boxes[k] && y0 < boxes[k + 3] && y1 > boxes[k + 1]) return true;
                    }
                }
            }
            return false;
        };

        ids.forEach((id, i) => {
            const label = this.labelText(id, format);
            if (label === null) return;
            const r = R[id];
            const fontSize = Math.max(10, Math.min(r * 0.35, 15));
            const font = `600 ${fontSize}px ${family}`;
            const disp = this.fitLabel(ctx, font, label, 220);
            if (disp === null) return;
            const w = this.measure(ctx, font, disp);
            const x = SX[id], y = SY[id] + r + 3 + fontSize * 0.6;
            const x0 = x - w / 2 - 2, x1 = x + w / 2 + 2, y0 = y - fontSize * 0.6, y1 = y + fontSize * 0.6;
            if (x1 < 0 || x0 > cw || y1 < 0 || y0 > ch) return;
            if (i >= always && overlaps(x0, y0, x1, y1, false)) return;
            boxes.push(x0, y0, x1, y1);
            overlaps(x0, y0, x1, y1, true);
            placed.push([id, disp, x, y, font]);
        });

        // Drawn in reverse: the first placed (hovered / selected, then the biggest) on top
        for (let k = placed.length - 1; k >= 0; k--) {
            const [id, disp, x, y, font] = placed[k];
            if (ctx.font !== font) ctx.font = font;
            ctx.globalAlpha = dimming && !this.highlightedNodes.has(id) ? DIM_OPACITY : 1;
            if (halo) this.strokeHalo(ctx, disp, x, y, halo);
            ctx.fillStyle = color;
            ctx.fillText(disp, x, y);
        }
    }

    // Label pass state: max node size (cached), lazy projection
    protected labelMaxSize = 0;
    protected labelMaxVersion = -1;
    protected labelMaxVisibility = -1;
    protected labelSeenVersion = -1;
    protected labelSeenVisibility = -1;
    protected labelStamp: Int32Array = new Int32Array(0);
    protected labelFrame = 0;
    protected labelInView: Int32Array = new Int32Array(0);
    protected labelNear: Int32Array = new Int32Array(0);
    protected labelGrid = new NodeGrid();
    protected labelGridVersion = -1;
    protected labelGridVisibility = -1;

    /** The world-space grid of the (visible) nodes, rebuilt when they changed */
    protected labelGridFor(version: number, visibility: number): NodeGrid {
        if (this.labelGridVersion !== version || this.labelGridVisibility !== visibility) {
            this.labelGrid.build(this.graph, this.nodeScale * 0.01);
            this.labelGridVersion = version;
            this.labelGridVisibility = visibility;
        }
        return this.labelGrid;
    }

    // Reused grid storage (cell → node list, CSR layout)
    protected gridIds: Int32Array = new Int32Array(0);
    protected gridStart: Int32Array = new Int32Array(0);
    protected gridItems: Int32Array = new Int32Array(0);
    protected gridSpan: Int32Array = new Int32Array(4);

    /**
     * Uniform grid of the node circles that intersect the given area
     * (in CSS pixels), for "is this point inside any node?" queries.
     * Cells are sized by both node density and node size, so every
     * node only lands in a few cells.
     */
    protected buildNodeGrid(
        slots: number, minX: number, minY: number, maxX: number, maxY: number,
        candidates?: Int32Array, candidateCount: number = 0,
    ) {
        const SX = this.labelSX, SY = this.labelSY, R = this.labelR;
        const graph = this.graph;

        // Nodes whose circle reaches the query area
        if (refit(this.gridIds.length, slots)) this.gridIds = new Int32Array(slots * 2);
        const ids = this.gridIds;
        let n = 0;
        let sumR = 0;
        const count = candidates ? candidateCount : slots;
        for (let k = 0; k < count; k++) {
            const id = candidates ? candidates[k] : k;
            const r = R[id];
            if (r <= 0) continue;
            if (SX[id] + r < minX || SX[id] - r > maxX || SY[id] + r < minY || SY[id] - r > maxY) continue;
            if (!graph.isNodeVisible(id)) continue;
            ids[n++] = id;
            sumR += r;
        }

        const w = Math.max(1, maxX - minX);
        const h = Math.max(1, maxY - minY);
        const byDensity = Math.sqrt((w * h) / Math.max(1, n));
        const byDiameter = n > 0 ? (2 * sumR) / n : 0;
        const cell = Math.min(1024, Math.max(16, byDensity, byDiameter));
        const cols = Math.ceil(w / cell) + 1;
        const rows = Math.ceil(h / cell) + 1;
        const cellCount = cols * rows;

        // Two passes (count, then fill) into flat arrays
        if (this.gridStart.length < cellCount + 1) this.gridStart = new Int32Array((cellCount + 1) * 2);
        const start = this.gridStart;
        start.fill(0, 0, cellCount + 1);

        // Cell range covered by a node: [x0, x1, y0, y1]
        const sp = this.gridSpan;
        const span = (id: number) => {
            const r = R[id];
            sp[0] = Math.max(0, Math.floor((SX[id] - r - minX) / cell));
            sp[1] = Math.min(cols - 1, Math.floor((SX[id] + r - minX) / cell));
            sp[2] = Math.max(0, Math.floor((SY[id] - r - minY) / cell));
            sp[3] = Math.min(rows - 1, Math.floor((SY[id] + r - minY) / cell));
        };

        let total = 0;
        for (let i = 0; i < n; i++) {
            span(ids[i]);
            for (let cy = sp[2]; cy <= sp[3]; cy++) {
                for (let cx = sp[0]; cx <= sp[1]; cx++) start[cy * cols + cx + 1]++;
            }
            total += (sp[1] - sp[0] + 1) * (sp[3] - sp[2] + 1);
        }
        for (let c = 0; c < cellCount; c++) start[c + 1] += start[c];

        if (this.gridItems.length < total) this.gridItems = new Int32Array(total * 2);
        const items = this.gridItems;
        const fill = start.slice(0, cellCount);
        for (let i = 0; i < n; i++) {
            const id = ids[i];
            span(id);
            for (let cy = sp[2]; cy <= sp[3]; cy++) {
                for (let cx = sp[0]; cx <= sp[1]; cx++) items[fill[cy * cols + cx]++] = id;
            }
        }

        return {
            hits: (x: number, y: number): boolean => {
                const cx = Math.floor((x - minX) / cell);
                const cy = Math.floor((y - minY) / cell);
                if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) return false;
                const c = cy * cols + cx;
                for (let k = start[c], end = start[c + 1]; k < end; k++) {
                    const id = items[k];
                    const dx = x - SX[id];
                    const dy = y - SY[id];
                    if (dx * dx + dy * dy < R[id] * R[id]) return true;
                }
                return false;
            },
        };
    }

    /** Stop, and release everything (DOM, GPU) */
    destroy(): void {
        this.destroyed = true;
        this.resizeObserver?.disconnect();
        this.resizeObserver = null;
        this.pixelRatioQuery?.removeEventListener?.('change', this.onPixelRatioChange);
        this.pixelRatioQuery = null;
        this.stop();
        if (typeof document !== 'undefined') {
            document.fonts?.removeEventListener?.('loadingdone', this.onFontsLoaded);
        }
        const parent = this.labelCanvas?.parentElement;
        this.labelCanvas?.remove();
        // Leave the parent as we found it
        if (parent && this.parentPosition !== null) parent.style.position = this.parentPosition;
        this.parentPosition = null;
        this.destroyBackend();
    }

    /**
     * This frame's stats. The in-view counts take a pass over all
     * nodes/edges, so they're only counted if read (and only once).
     */
    protected frameStats(frameTime: number): RenderStats {
        return new FrameStats(this, this.currentFps, frameTime, this.graph.numNodes, this.graph.numEdges, this.gpuTime);
    }

    protected emptyStats(): RenderStats {
        return {
            fps: 0, frameTime: 0,
            nodeCount: 0, edgeCount: 0,
            visibleNodes: 0, visibleEdges: 0,
        };
    }
}

// -----------------------------------------------------------
// Helpers
// -----------------------------------------------------------

/** An Int32Array grown to `length`, contents kept */
function growInt32(a: Int32Array, length: number): Int32Array {
    const b = new Int32Array(length);
    b.set(a);
    return b;
}

/**
 * A frame's stats: the in-view counts are counted when first read.
 * (A class with prototype getters: cheaper per frame than closures.
 * The renderer is a #private field, so logging or JSON doesn't drag it in.)
 */
class FrameStats implements RenderStats {
    readonly #renderer: BaseRenderer;
    #nodes = -1;
    #edges = -1;

    constructor(
        renderer: BaseRenderer,
        readonly fps: number,
        readonly frameTime: number,
        readonly nodeCount: number,
        readonly edgeCount: number,
        readonly gpuTime: number | undefined,
    ) {
        this.#renderer = renderer;
    }

    get visibleNodes(): number {
        if (this.#nodes < 0) this.#nodes = this.#renderer.countVisibleNodes();
        return this.#nodes;
    }

    get visibleEdges(): number {
        if (this.#edges < 0) this.#edges = this.#renderer.countVisibleEdges();
        return this.#edges;
    }

    toJSON(): RenderStats {
        const { fps, frameTime, nodeCount, edgeCount, visibleNodes, visibleEdges, gpuTime } = this;
        return { fps, frameTime, nodeCount, edgeCount, visibleNodes, visibleEdges, gpuTime };
    }
}

/** Pack an RGB color (0-1) into rgba8unorm, the edge's flags (EDGE_LIVE | ...) as alpha */
export function packColor(r: number, g: number, b: number, flags: number): number {
    const to8 = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
    return (to8(r) | (to8(g) << 8) | (to8(b) << 16) | (flags << 24)) >>> 0;
}

/** A CSS color from any color input */
function cssColor(color: ColorInput): string {
    return typeof color === 'string' ? color : rgbaCSS(parseColor(color));
}

/** CSS rgba() string from a 0-1 RGBA tuple */
function rgbaCSS(c: [number, number, number, number]): string {
    const b = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 255);
    return `rgba(${b(c[0])},${b(c[1])},${b(c[2])},${c[3]})`;
}
