// ============================================================
// graphGPU - Type Definitions
// ============================================================
// Compile-time only. Zero runtime cost.
// All data lives in flat typed arrays (SoA layout).
// ============================================================

/**
 * Opaque numeric node handle. Ids of removed nodes never come back:
 * once a node is gone its id is ignored (or rejected), even after
 * its buffer slot is reused by a new node.
 */
export type NodeId = number;

/** Opaque numeric edge handle (like NodeId, never reused) */
export type EdgeId = number;

/** A node by id, or by the external key it was added with */
export type NodeRef = NodeId | string;

/** An edge by id, or by the external key it was added with */
export type EdgeRef = EdgeId | string;

// -----------------------------------------------------------
// Node
// -----------------------------------------------------------

/** Logical view of a node (returned by accessors, never stored) */
export interface Node {
    readonly id: NodeId;
    /** External key it was added with (e.g. its database id), if any */
    readonly key?: string;
    readonly tag: string;
    readonly x: number;
    readonly y: number;
    readonly size: number;
    readonly r: number;
    readonly g: number;
    readonly b: number;
    readonly a: number;
    readonly properties: Record<string, unknown>;
    /** Its own shape, border and icon / image, where set */
    readonly shape?: NodeShape;
    readonly borderWidth?: number;
    readonly borderColor?: [number, number, number, number];
    readonly icon?: string;
    readonly image?: ImageSource;
}

/** Node shapes */
export type NodeShape = 'circle' | 'square' | 'diamond' | 'triangle' | 'hexagon';

/**
 * A node image: a URL (loaded, cross-origin needs CORS), or anything
 * drawable on a canvas (an <img>, <canvas>, ImageBitmap...)
 */
export type ImageSource = string | CanvasImageSource;

/** A node's own appearance besides color and size; null (or left out) goes back to the default */
export interface NodeStyle {
    shape?: NodeShape | null;
    /** Border width, CSS px (0: none; default: a thin darker rim) */
    borderWidth?: number | null;
    borderColor?: ColorInput | null;
    /**
     * A glyph drawn in the middle of the node: a character or emoji
     * (any font: see the iconFont option). Single-color glyphs take
     * a color that stands out on the node; colored ones keep theirs.
     */
    icon?: string | null;
    /** An image filling the node (avatars, logos) */
    image?: ImageSource | null;
}

/** Minimal input to create a node */
export interface NodeInput extends NodeStyle {
    tag: string;
    /** Unique external key (e.g. its database id) to look it up by */
    key?: string;
    properties?: Record<string, unknown>;
    x?: number;
    y?: number;
    size?: number;
    color?: ColorInput;
}

// -----------------------------------------------------------
// Edge
// -----------------------------------------------------------

/** Logical view of an edge */
export interface Edge {
    readonly id: EdgeId;
    /** External key it was added with (e.g. its database id), if any */
    readonly key?: string;
    readonly tag: string;
    readonly source: NodeId;
    readonly target: NodeId;
    readonly weight: number;
    readonly properties: Record<string, unknown>;
    /** Its own width (CSS px), opacity and dash pattern, where set */
    readonly width?: number;
    readonly opacity?: number;
    readonly dash?: EdgeDash;
}

/** Dash patterns (scaled with the line width) */
export type EdgeDash = 'solid' | 'dashed' | 'dotted' | 'dash-dot';

/** An edge's own appearance; null (or left out) goes back to the default */
export interface EdgeStyle {
    /** Line width in CSS px (default: the edgeWidth option / node-scaled) */
    width?: number | null;
    /** 0-1 (default: the edgeOpacity option) */
    opacity?: number | null;
    dash?: EdgeDash | null;
}

/** Minimal input to create an edge */
export interface EdgeInput extends EdgeStyle {
    tag: string;
    /** Unique external key (e.g. its database id) to look it up by */
    key?: string;
    source: NodeId;
    target: NodeId;
    weight?: number;
    properties?: Record<string, unknown>;
}

// -----------------------------------------------------------
// Color
// -----------------------------------------------------------

export type ColorInput =
    | string                          // "#ff6050" or "rgb(255,96,80)"
    | [number, number, number]        // [r, g, b] 0-1
    | [number, number, number, number] // [r, g, b, a] 0-1
    | { r: number; g: number; b: number; a?: number };

// -----------------------------------------------------------
// Palette (inspired by graphGPU's .art palette system)
// -----------------------------------------------------------

export interface Palette {
    name: string;
    colors: string[];  // hex strings
}

// -----------------------------------------------------------
// Graph Configuration
// -----------------------------------------------------------

export interface GraphGPUOptions {
    /** Target canvas element or selector */
    canvas: HTMLCanvasElement | string;

    /** Pre-allocate for this many nodes (auto-grows) */
    maxNodes?: number;

    /** Pre-allocate for this many edges (auto-grows) */
    maxEdges?: number;

    /**
     * Node size scale: a node of size `s` is drawn with a radius of
     * `s × nodeSize × 0.01` world units (so it grows and shrinks with
     * the zoom, within minNodeSize / maxNodeSize). Default: 6
     */
    nodeSize?: number;

    /**
     * Smallest on-screen node radius, CSS px: zoomed far out, nodes
     * stay visible dots instead of flickering away. 0: none. Default: 1.5
     */
    minNodeSize?: number;

    /** Largest on-screen node radius, CSS px (0: none, the default) */
    maxNodeSize?: number;

    /**
     * Seed for the initial positions of nodes added without x/y, so
     * the same graph always gives the same picture. Keyed nodes get a
     * spot from their key (the same in any insertion order). Default: 1
     */
    seed?: number;

    /** Edge base opacity 0-1 */
    edgeOpacity?: number;

    /** Fixed edge width in CSS pixels (default: scales with node size) */
    edgeWidth?: number;

    /** Arrowheads at the target end of edges, for directed graphs. Default: false */
    arrows?: boolean;

    /**
     * Font (CSS font-family) for node icons, e.g. an icon font like
     * '"Material Symbols Outlined"' (loaded by the page). Default:
     * the system emoji fonts, then sans-serif
     */
    iconFont?: string;

    /** Active color palette */
    palette?: Palette | string;

    /** Enable antialiasing (MSAA) */
    antialias?: boolean;

    /** Background color */
    background?: ColorInput;

    /** Pixel ratio (defaults to devicePixelRatio) */
    pixelRatio?: number;

    /** Layout options */
    layout?: LayoutOptions;

    /** Interaction options */
    interaction?: InteractionOptions;

    /** Label rendering options */
    labels?: LabelOptions;

    /**
     * Graphics backend. 'auto' (default): WebGPU where available,
     * else WebGL2 (CPU layouts only); 'webgpu' / 'webgl': only that one.
     */
    renderer?: 'auto' | 'webgpu' | 'webgl';

    /**
     * Called when the graph can't be drawn: no usable backend (with
     * `renderer: 'auto'`, neither WebGPU nor WebGL2). init() resolves false.
     */
    onWebGPUUnavailable?: () => void;

    /**
     * Called when the GPU device is lost (driver reset, GPU switch...).
     * The renderer then re-initializes itself on a new device.
     */
    onDeviceLost?: (info: { reason: string; message: string }) => void;

    /**
     * Called on GPU errors: validation errors, failed allocations, and
     * a lost device that couldn't be recovered. Also sent as the
     * `error` event. With neither, errors go to the console.
     */
    onError?: (error: GraphGPUError) => void;

    /**
     * WebGPU: skip what's off screen (and edges under half a pixel) with
     * a compute pass, drawing only what's left: true, false, or 'auto'
     * (default: from 20 000 nodes + edges)
     */
    culling?: boolean | 'auto';

    /**
     * WebGPU: draw the edges as density instead of one by one: they add
     * up per pixel (in any order) and are tone-mapped, so a zoomed-out
     * hairball keeps its structure instead of filling in. One edge looks
     * as usual; n overlapping ones like 1 + 1.5 ln n of them. true, false
     * (default), or 'auto' (from 100 000 edges). Elsewhere: ignored.
     */
    edgeDensity?: boolean | 'auto';

    /** Track the canvas size automatically (ResizeObserver). Default: true */
    autoResize?: boolean;
}

// -----------------------------------------------------------
// Layout
// -----------------------------------------------------------

export type LayoutType =
    | 'force' | 'force-gpu'
    | 'circular' | 'grid' | 'hierarchical' | 'tree' | 'radial' | 'concentric'
    | 'none';

export interface LayoutOptions {
    /**
     * Layout to run by itself once the graph has nodes after init()
     * (once: later runs are up to you). Default: none.
     */
    type?: LayoutType;

    // ── Repulsion ──
    /** Gravitational constant (negative = repulsive). Default: -0.25 */
    gravitationalConstant?: number;

    // ── Springs (edges) ──
    /** Rest length of edge springs. Default: 0.2 */
    springLength?: number;
    /** Spring stiffness. Default: 0.06 */
    springConstant?: number;
    /**
     * How much edge weights scale their spring's stiffness:
     * weight^influence (0: weights ignored, 1: proportional; capped
     * at 50× for stability). A weight of 0 (or less) means no spring.
     * Default: 1
     */
    edgeWeightInfluence?: number;

    // ── Mass ──
    /**
     * Give nodes a mass of 1 + their degree (relative to a typical
     * node's, 1 + the median degree, so graphs where all nodes have
     * about the same degree look the same): hubs push harder and move slower,
     * spreading out their neighborhood instead of pulling it into a
     * tight ball. Default: true
     */
    degreeMass?: boolean;

    /**
     * Push apart nodes whose circles overlap (taking their sizes into
     * account), so big nodes don't cover their neighbors. Default: true
     */
    preventOverlap?: boolean;
    /**
     * Node radius in layout units per unit of node size (set by
     * GraphGPU from the node size option). Default: 0.06
     */
    radiusScale?: number;

    // ── Central gravity ──
    /** Pull strength toward origin. Default: 0.012 */
    centralGravity?: number;

    // ── Integration ──
    /** Velocity damping coefficient. Default: 0.18 */
    damping?: number;
    /** Integration timestep. Default: 0.35 */
    timestep?: number;
    /** Max velocity clamp. Default: 0.06 */
    maxVelocity?: number;
    /** Stabilization threshold (max node velocity). Default: 0.0005 */
    minVelocity?: number;

    /** Max iterations before auto-stop. Default: 1000 */
    maxIterations?: number;

    /** CPU layout: Barnes-Hut theta (0: exact) */
    barnesHutTheta?: number;

    /**
     * Where startLayout() (and `type: 'force'`) runs the force layout:
     * 'gpu' (WebGPU compute, writing straight into the render buffers),
     * 'cpu' (main thread or a worker, see `useWorker`), or 'auto'
     * (default): the GPU for graphs of 5000+ nodes when WebGPU is
     * there, else the CPU. Live-physics (animated) mode, stabilize()
     * and stepLayout() always use the CPU layout.
     */
    engine?: 'auto' | 'cpu' | 'gpu';

    /**
     * Run the CPU force layout in a Web Worker (falls back to the main
     * thread). 'auto' (default): in a worker for graphs of 2000+ nodes
     * (counted when the layout is created), where main-thread ticks
     * get long enough to stutter the page.
     */
    useWorker?: boolean | 'auto';

    /**
     * CPU layout in a worker, on pages that can share memory with
     * workers (crossOriginIsolated): how many workers split the
     * repulsion pass (the layout worker and helpers; results are the
     * same). 'auto' (default): for graphs of 20 000+ nodes, one per
     * spare CPU core, up to 4; else 1. Elsewhere: always 1.
     */
    workers?: number | 'auto';

    /**
     * CPU layout: time budget per animation frame, in ms. Up to 3
     * ticks run per frame, but no further tick starts once it would
     * go past the budget (at least one always runs). Default: 8
     */
    frameBudget?: number;

    // ── Legacy (mapped, with a warning; removed in 0.6.0) ──
    /** @deprecated Use gravitationalConstant instead */
    repulsion?: number;
    /** @deprecated Use springConstant instead */
    attraction?: number;
    /** @deprecated Use centralGravity instead */
    gravity?: number;
}

// -----------------------------------------------------------
// Interaction
// -----------------------------------------------------------

export interface InteractionOptions {
    /** Enable pan */
    pan?: boolean;

    /** Enable zoom (scroll/pinch) */
    zoom?: boolean;

    /** Zoom range [min, max] */
    zoomRange?: [number, number];

    /** Enable node dragging */
    dragNodes?: boolean;

    /** Enable hover detection */
    hover?: boolean;

    /** Enable node/edge selection */
    selection?: boolean;

    /** Enable multi-select (shift+click) */
    multiSelect?: boolean;

    /** Box selection: shift-drag on empty canvas selects the nodes inside */
    lasso?: boolean;

    /** A subtle ring around the hovered node. Default: true */
    hoverRing?: boolean;

    /**
     * Hovering a node highlights it, its edges and its neighbors, and
     * fades everything else; with nothing hovered, the selection's
     * neighborhood is (if anything is selected). Default: false
     */
    highlightNeighbors?: boolean;

    /**
     * Keyboard: the canvas is focusable; arrows pan (or, once a node
     * has focus, move it to the nearest node that way), +/- zoom, 0
     * fits, Tab / Shift+Tab go through the nodes, Enter / Space select,
     * Esc clears, Ctrl/Cmd+A selects all. Default: true
     */
    keyboard?: boolean;

    /** The canvas's accessible name (aria-label). Default: 'Graph' */
    ariaLabel?: string;

    /**
     * Hover through GPU picking (WebGPU): exactly what's drawn, from the
     * GPU's positions, a frame later. 'auto' (default): while the GPU
     * layout runs (the CPU's copy of positions lags then)
     */
    gpuPicking?: boolean | 'auto';
}

// -----------------------------------------------------------
// Labels
// -----------------------------------------------------------

export interface LabelOptions {
    /** Show node labels */
    enabled?: boolean;

    /** Font family (CSS), e.g. '"Inter", sans-serif' */
    font?: string;

    /** Node label color (auto-contrast against the node if omitted) */
    color?: ColorInput;

    /** Min camera zoom level to show labels at all */
    visibleAtZoom?: number;

    /** Node property to use as label (default: name, then title, then tag) */
    property?: string;

    /** Max characters before truncation (with an ellipsis) */
    maxLength?: number;

    /**
     * Where node labels go: 'inside' the node (default; fitted to its
     * width), or 'below' it (wider, kept from overlapping each other)
     */
    position?: 'inside' | 'below';

    /**
     * Draw labels on the GPU (WebGPU): text from distance-field glyph
     * atlases, placed by the GPU from the positions it draws with, so
     * the CPU does no per-frame label work (and labels follow the GPU
     * layout exactly). Same rules as the Canvas2D labels (sizes,
     * thresholds, fitting, colors, halo, priority; edge labels along
     * their edges), except that an edge label is only kept clear of
     * its own two nodes (not of every node). Glyphs are placed one by
     * one (no kerning or ligatures: scripts that need shaping belong on
     * Canvas2D). With position 'below', and on WebGL2, labels stay on
     * Canvas2D. Default: false
     */
    gpu?: boolean;

    /** Label text of a node (undefined / '': no label); wins over `property` and style captions */
    format?: (node: Node) => string | undefined;

    /** Smallest on-screen node radius (CSS px) that gets a label. Default: 16 inside, 4 below */
    minNodeRadius?: number;

    /**
     * An outline around the text, for legibility over edges: true (the
     * background color) or a color. Default: true for labels below nodes
     */
    halo?: boolean | ColorInput;

    /**
     * Edge labels: false to hide them, or what to show (a property,
     * default: the tag) and in which color
     */
    edges?: boolean | { property?: string; color?: ColorInput };
}

// -----------------------------------------------------------
// Events
// -----------------------------------------------------------

export type GraphGPUEventType =
    | 'node:click'
    | 'node:dblclick'
    | 'node:contextmenu'
    | 'node:focus'
    | 'node:hover'
    | 'node:hoverout'
    | 'node:dragstart'
    | 'node:drag'
    | 'node:dragend'
    | 'node:select'
    | 'node:deselect'
    | 'edge:click'
    | 'edge:dblclick'
    | 'edge:contextmenu'
    | 'edge:hover'
    | 'edge:hoverout'
    | 'edge:select'
    | 'edge:deselect'
    | 'canvas:click'
    | 'canvas:dblclick'
    | 'canvas:contextmenu'
    | 'canvas:pan'
    | 'canvas:zoom'
    | 'layout:start'
    | 'layout:tick'
    | 'layout:stop'
    | 'render:frame'
    | 'error';

export interface GraphGPUEvent<T = unknown> {
    type: GraphGPUEventType;
    target: T;
    /** The DOM event behind it (pointer-driven events) */
    originalEvent?: Event;
    /** Pointer position in CSS pixels from the canvas's top-left corner (pointer-driven events) */
    x?: number;
    y?: number;
    /** Pointer position in world (graph) coordinates (pointer-driven events) */
    worldX?: number;
    worldY?: number;
}

export type GraphGPUEventHandler<T = unknown> = (event: GraphGPUEvent<T>) => void;

// -----------------------------------------------------------
// Image export
// -----------------------------------------------------------

export interface ImageOptions {
    /**
     * Resolution, as a multiple of the canvas's (default 1: as on
     * screen). Capped at the largest size the backend can draw.
     */
    scale?: number;
    /** Image format (default 'image/png') */
    type?: string;
    /** For lossy formats ('image/jpeg', 'image/webp'): 0-1 */
    quality?: number;
    /** Include the labels (default true) */
    labels?: boolean;
    /**
     * Painted under the graph, e.g. for a see-through background
     * (default: none, the image is as see-through as the canvas)
     */
    background?: ColorInput;
}

// -----------------------------------------------------------
// Errors
// -----------------------------------------------------------

export interface GraphGPUError {
    /**
     * - `validation`: the GPU rejected a command (a bug, or a limit hit)
     * - `out-of-memory`: an allocation failed
     * - `internal`: the implementation failed (e.g. a shader too complex)
     * - `device-lost`: the device was lost and couldn't be recovered
     * - `limit`: the graph doesn't fit the device's limits (only part of it is drawn)
     */
    kind: 'validation' | 'out-of-memory' | 'internal' | 'device-lost' | 'limit';
    message: string;
}

// -----------------------------------------------------------
// Render stats (exposed per-frame)
// -----------------------------------------------------------

export interface RenderStats {
    /** Frames drawn per second (0 while idle: frames are drawn on demand) */
    fps: number;
    /** CPU time spent preparing and submitting the frame, ms */
    frameTime: number;
    nodeCount: number;
    edgeCount: number;
    /** Nodes in view (counted when first read: a pass over all nodes) */
    readonly visibleNodes: number;
    /** Edges in view, by bounding box (counted when first read: a pass over all edges) */
    readonly visibleEdges: number;
    /**
     * GPU time of a recent frame's render pass, ms (where the GPU
     * supports timestamp queries; measured in the background, so it
     * lags a frame or so)
     */
    gpuTime?: number;
}

// -----------------------------------------------------------
// Camera state
// -----------------------------------------------------------

export interface CameraState {
    x: number;
    y: number;
    zoom: number;
    rotation: number;
}
