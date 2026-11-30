// ============================================================
// graphGPU - Main Entry Point
// ============================================================

import type {
    GraphGPUOptions, NodeId, EdgeId, NodeRef, EdgeRef,
    Node, Edge,
    GraphGPUEventType, GraphGPUEventHandler,
    CameraState, Palette, LayoutOptions, ColorInput, EdgeDash, EdgeStyle, NodeStyle, LabelOptions, ImageOptions,
} from './types/index.js';
import { Graph, SLOT_SPAN, HIDDEN_BY_USER } from './core/Graph.js';
import { Renderer } from './core/Renderer.js';
import { GLRenderer } from './core/GLRenderer.js';
import type { BaseRenderer } from './core/BaseRenderer.js';
import { Camera } from './core/Camera.js';
import { InteractionController, type PinnableLayout } from './interaction/Controls.js';
import { ForceLayout, type StabilizeOptions } from './layout/ForceLayout.js';
import { GPUForceLayout, type GPUForceConfig } from './layout/GPUForceLayout.js';
import { resolveLayoutOptions } from './layout/options.js';
import { WorkerForceLayout, AUTO_WORKER_NODES } from './layout/WorkerForceLayout.js';
import { circularLayout, gridLayout } from './layout/StaticLayouts.js';
import {
    hierarchicalLayout, treeLayout, radialLayout, concentricLayout,
    type StructuredLayoutOptions,
} from './layout/StructuredLayouts.js';
import { PALETTES } from './utils/palette.js';
import {
    StyleEngine, type StyleRules,
    N_COLOR, N_SIZE, N_SHAPE, N_ICON, N_IMAGE, N_BORDER_WIDTH, N_BORDER_COLOR,
    E_COLOR, E_WIDTH, E_OPACITY, E_DASH,
} from './core/Styles.js';
import { parseColor } from './utils/color.js';
import { Groups, type GroupOptions } from './core/Groups.js';
import { checkGraphData, GRAPH_DATA_VERSION, type GraphData, type NodeData, type EdgeData } from './io/GraphData.js';
import { hashPoint } from './utils/random.js';

/** Default layout transition duration (applyLayout with animate: true), ms */
const DEFAULT_TRANSITION_MS = 500;

/** layout.engine 'auto': the GPU layout from this many nodes (WebGPU) */
const AUTO_GPU_NODES = 5000;

/** Default camera transition duration (fitView & co. with animate: true), ms */
const DEFAULT_CAMERA_MS = 400;

/** Options for camera moves */
export interface ViewOptions {
    /**
     * Move there smoothly instead of jumping: duration in ms (true:
     * 400). Cut short by the user panning or zooming, or by another
     * camera move.
     */
    animate?: boolean | number;
}

/** The user asked for less motion: animations jump instead */
function reducedMotion(): boolean {
    return typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Ease in-out cubic */
const easeInOut = (p: number) => p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;

const now: () => number = typeof performance !== 'undefined'
    ? () => performance.now()
    : () => Date.now();

/** Options for put() (and its own shape, border, icon / image) */
export interface PutOptions extends NodeStyle {
    x?: number;
    y?: number;
    size?: number;
    color?: string;
    /** Unique external key (e.g. its database id): use it in place of the id */
    key?: string;
    /**
     * Start next to this node (when x/y aren't given), e.g. the node
     * that was expanded. Without it, a node added once a layout has
     * run starts next to the first neighbor it gets linked to.
     */
    near?: NodeRef;
}

/** Changes for update(): only what's given changes (shape, border, icon, image: null resets) */
export interface NodeUpdate extends NodeStyle {
    tag?: string;
    /** Merged into the node's properties (or replaces them, see `replaceProperties`) */
    properties?: Record<string, unknown>;
    replaceProperties?: boolean;
    /** null goes back to the tag color */
    color?: ColorInput | null;
    size?: number;
    x?: number;
    y?: number;
}

/** Changes for updateEdge(): only what's given changes */
export interface EdgeUpdate {
    tag?: string;
    /** Merged into the edge's properties (or replaces them, see `replaceProperties`) */
    properties?: Record<string, unknown>;
    replaceProperties?: boolean;
    /** null goes back to the tag color */
    color?: ColorInput | null;
    weight?: number;
    /** Its own line width (CSS px), opacity (0-1) and dash pattern; null: back to the defaults */
    width?: number | null;
    opacity?: number | null;
    dash?: EdgeDash | null;
}

export class GraphGPU {
    private graph: Graph;
    private renderer: BaseRenderer;
    private camera: Camera;
    private controls: InteractionController;
    private layout: ForceLayout | WorkerForceLayout | null = null;
    /** Slots of the nodes pinned with pinNode() (handed to every layout) */
    private pins = new Set<number>();
    private gpuLayout: GPUForceLayout | null = null;

    private canvas: HTMLCanvasElement;
    private options: GraphGPUOptions;
    /** Style rules (setStyle) */
    private styles: StyleEngine;
    /** Nodes collapsed into group nodes */
    private groups: Groups;

    constructor(options: GraphGPUOptions) {
        this.options = options;

        // Resolve canvas
        if (typeof options.canvas === 'string') {
            this.canvas = document.querySelector(options.canvas) as HTMLCanvasElement;
        } else {
            this.canvas = options.canvas;
        }

        if (!this.canvas) {
            throw new Error('graphGPU: canvas element not found');
        }

        // Create graph data structure
        this.graph = new Graph({
            maxNodes: options.maxNodes,
            maxEdges: options.maxEdges,
            nodeSize: options.nodeSize,
            seed: options.seed,
            palette: typeof options.palette === 'string'
                ? options.palette
                : options.palette?.name,
        });

        this.groups = new Groups(this.graph);
        this.styles = new StyleEngine(this.graph, options.nodeSize ?? 6,
            () => this.graph.tagColors.getPalette());

        // Create renderer: WebGPU, unless asked for WebGL2 (init()
        // falls back to WebGL2 by itself, see there)
        this.renderer = options.renderer === 'webgl'
            ? new GLRenderer(this.graph, options)
            : new Renderer(this.graph, options.renderer === 'webgpu' ? options : { ...options, onWebGPUUnavailable: undefined });
        this.wireRenderer();

        // The camera lives on: a fallback renderer gets the same one
        this.camera = this.renderer.getCamera();

        // Controls
        this.controls = new InteractionController(
            this.canvas,
            this.graph,
            this.camera,
            options.interaction,
            options.nodeSize,
        );
        if (options.edgeWidth) this.controls.setEdgeWidth(options.edgeWidth);
        this.controls.setNodeSizeLimits(...this.renderer.getNodeSizeLimits(), () => this.renderer.getPixelRatio());

        // Dragged nodes are held in place by whichever layout runs
        this.controls.setDragPins(this.dragPins);

        // Removed slots get reused: however nodes/edges are removed
        // (here or through getGraph()), don't leave them selected,
        // hovered or dragged
        this.graph.onRemove((type, id) => {
            if (type !== 'clear') this.renderer.forget(type, id);
            if (type === 'clear') this.styles.forgetAll();
            else this.styles.forget(type, id);
            if (type === 'node') {
                this.controls.forget([id], []);
                this.renderer.setSelection(id, false);
                if (this.pins.delete(id)) this.unpinInLayouts(id);
                this.fresh.delete(id);
            } else if (type === 'edge') {
                this.controls.forget([], [id]);
                this.renderer.setEdgeSelection(id, false);
            } else {
                this.controls.forgetAll();
                for (const slot of this.pins) this.unpinInLayouts(slot);
                this.pins.clear();
                this.renderer.clearSelection();
                this.renderer.clearEdgeSelection();
                this.renderer.setHovered(-1);
                this.renderer.setHighlight([], []);
                this.manualHighlight = false;
                this.endTransition();
                // A new graph: its first load isn't laid out yet
                this.fresh.clear();
                this.placing = false;
            }
        });

        // Wire selection → renderer
        this.controls.on('node:select', (e) => {
            const node = e.target as Node | null;
            if (node) this.renderer.setSelection(node.id % SLOT_SPAN, true);
        });
        this.controls.on('node:deselect', (e) => {
            const node = e.target as Node | null;
            if (node) this.renderer.setSelection(node.id % SLOT_SPAN, false);
        });
        this.controls.on('canvas:click', () => {
            this.renderer.clearSelection();
        });
        this.controls.on('edge:select', (e) => {
            const edge = e.target as Edge | null;
            if (edge) this.renderer.setEdgeSelection(edge.id % SLOT_SPAN, true);
        });
        this.controls.on('edge:deselect', (e) => {
            const edge = e.target as { id: number } | null;
            if (edge) this.renderer.setEdgeSelection(edge.id % SLOT_SPAN, false);
        });

        // Hover ring, and (optionally) the hovered/selected neighborhood
        this.controls.on('node:hover', (e) => {
            const slot = (e.target as Node).id % SLOT_SPAN;
            if (options.interaction?.hoverRing !== false) this.renderer.setHovered(slot);
            this.hovered = slot;
            this.autoHighlight();
        });
        this.controls.on('node:hoverout', () => {
            this.renderer.setHovered(-1);
            this.hovered = -1;
            this.autoHighlight();
        });
        for (const type of ['node:select', 'node:deselect'] as const) {
            this.controls.on(type, () => this.autoHighlight());
        }

        // Keyboard focus ring; 0 fits the view; announcements name nodes by their label
        this.controls.on('node:focus', (e) => {
            const node = e.target as Node | null;
            this.renderer.setFocused(node ? node.id % SLOT_SPAN : -1);
        });
        this.controls.onFit = () => void this.fitView(0.1, undefined, { animate: true });

        // Hover through GPU picking: while the GPU layout runs (positions
        // are only current on the GPU then), or always if asked
        this.controls.asyncPick = (x, y) => this.renderer.pick(x, y);
        this.controls.asyncBox = (x0, y0, x1, y1) => this.renderer.nodesInBox(x0, y0, x1, y1);
        this.controls.useAsyncPick = () => {
            const mode = options.interaction?.gpuPicking ?? 'auto';
            if (!this.renderer.canPick || mode === false) return false;
            return mode === true || (this.gpuLayout?.isRunning() ?? false);
        };

        // The user takes the camera over: an animated move stops
        this.controls.on('canvas:pan', () => this.stopCamera());
        this.controls.on('canvas:zoom', () => this.stopCamera());
    }

    // =========================================================
    // Initialization
    // =========================================================

    /** Hook the renderer's frames, device loss and errors up */
    private wireRenderer(): void {
        const options = this.options;
        this.renderer.onFrame = (stats) => {
            this.runAutoLayout();
            this.controls.emit('render:frame', stats);
        };

        // The GPU layout lives on the device: stop it if that's lost
        this.renderer.onDeviceLost = () => this.stopGPULayout();

        // GPU errors: to onError and the error event, else the console
        this.renderer.onError = (error) => {
            options.onError?.(error);
            if (this.controls.listens('error')) this.controls.emit('error', error);
            else if (!options.onError) console.error(error.message);
        };
    }

    /**
     * Initialize rendering (WebGPU, else WebGL2 unless `renderer` says
     * otherwise) and start the render loop. Must be awaited. Resolves
     * false if there's no way to draw here.
     */
    async init(): Promise<boolean> {
        let ok = await this.renderer.init();
        const auto = (this.options.renderer ?? 'auto') === 'auto';
        if (!ok && auto && !(this.renderer instanceof GLRenderer)) {
            // No WebGPU: WebGL2 takes over, with whatever was set meanwhile
            const gl = new GLRenderer(this.graph, this.options, this.camera);
            gl.adoptState(this.renderer);
            this.renderer.destroy();
            this.renderer = gl;
            this.wireRenderer();
            ok = await gl.init();
            if (!ok) this.options.onWebGPUUnavailable?.();
        }
        if (!ok) return false;

        // Initialize label overlay
        this.renderer.initLabelOverlay();

        // Start render loop
        this.renderer.start();

        // The configured layout, once there's something to lay out
        const type = this.options.layout?.type;
        if (type && type !== 'none') {
            this.autoLayoutPending = true;
            this.runAutoLayout();
        }

        return true;
    }

    /** `layout.type` is waiting to run (until nodes exist, or another layout runs) */
    private autoLayoutPending: boolean = false;

    private runAutoLayout(): void {
        if (!this.autoLayoutPending || this.graph.numNodes === 0) return;
        this.autoLayoutPending = false;
        switch (this.options.layout?.type) {
            case 'force': this.startLayout(); break; // GPU or CPU: layout.engine
            case 'force-gpu':
                // Too big for the device: say so (nobody awaits this one)
                this.startGPULayout().catch((err: Error) => this.renderer.report('limit', err.message));
                break;
            case 'circular':
            case 'grid':
            case 'hierarchical':
            case 'tree':
            case 'radial':
            case 'concentric':
                this.applyLayout(this.options.layout.type);
                break;
        }
    }

    // =========================================================
    // Graph operations (graphGPU DSL-inspired)
    // =========================================================

    /**
     * Add a node to the graph.
     * Inspired by Grafito's `put` command.
     *
     * Supports two calling conventions:
     *   g.put('person', 'Alice', { role: 'engineer' })  // tag, label, properties
     *   g.put('person', { name: 'Alice', role: 'engineer' })  // tag, properties
     *
     * @example
     *   const alice = g.put('person', 'Alice', { role: 'engineer' });
     *   const bob   = g.put('person', { name: 'Bob', role: 'designer' });
     */
    put(tag: string, labelOrProps?: string | Record<string, unknown>, propsOrOpts?: Record<string, unknown> | PutOptions, opts?: PutOptions): NodeId {
        let properties: Record<string, unknown> | undefined;
        let renderOpts: PutOptions | undefined;

        if (typeof labelOrProps === 'string') {
            // put(tag, label, properties?, opts?)
            properties = (propsOrOpts as Record<string, unknown>) ?? {};
            properties = { name: labelOrProps, ...properties };
            renderOpts = opts;
        } else {
            // put(tag, properties?, opts?)
            properties = labelOrProps;
            renderOpts = propsOrOpts as PutOptions | undefined;
        }

        const x = renderOpts?.x;
        const y = renderOpts?.y;
        // Resolve before adding: a bad anchor shouldn't leave a node behind
        const near = renderOpts?.near !== undefined ? this.slotOfNode(renderOpts.near) : -1;
        const slot = this.graph.addNode({
            tag,
            key: renderOpts?.key,
            properties,
            x,
            y,
            size: renderOpts?.size,
            color: renderOpts?.color,
            shape: renderOpts?.shape,
            borderWidth: renderOpts?.borderWidth,
            borderColor: renderOpts?.borderColor,
            icon: renderOpts?.icon,
            image: renderOpts?.image,
        });
        if (x === undefined && y === undefined) {
            if (near >= 0) this.placeNear(slot, near, this.trackFresh(slot, true)!);
            else this.trackFresh(slot);
        }
        // Set here: style rules leave it alone
        if (renderOpts) this.styles.markNode(slot, nodeBits(renderOpts, false));
        if (this.styles.active) this.styles.applyNode(slot);
        return this.graph.nodeHandle(slot);
    }

    /**
     * Batch-add nodes.
     *
     * @example
     *   const ids = g.putMany('person', [
     *     { name: 'John' },
     *     { name: 'Mary' },
     *   ]);
     */
    putMany(tag: string, items: Record<string, unknown>[]): NodeId[] {
        return this.graph.addNodes(
            items.map(props => ({ tag, properties: props })),
        ).map(slot => {
            this.trackFresh(slot);
            if (this.styles.active) this.styles.applyNode(slot);
            return this.graph.nodeHandle(slot);
        });
    }

    // =========================================================
    // Placement: new nodes start next to their neighbors
    // =========================================================
    // Before any layout has run, nodes keep their seeded spot (the
    // first load gets laid out as a whole). After that, a node added
    // without x/y is "fresh" until it's linked to a node that has a
    // place: it then moves next to it (between them, for several),
    // instead of starting somewhere random and getting dragged across
    // the graph by the layout. A fresh node that got moved meanwhile
    // (layout, drag, setPosition) has a place: it's left alone.

    /** A layout has run: from now on, new nodes are placed */
    private placing: boolean = false;

    /** Fresh nodes: slot → where it is now, and the sum of its anchors */
    private fresh = new Map<number, { x: number; y: number; ax: number; ay: number; n: number }>();

    /** Ring radius around the anchors: the layout's spring length */
    private placeRadius?: number;

    /** Every node has a place now (a layout is about to arrange them) */
    private layoutStarted(): void {
        this.placing = true;
        this.fresh.clear();
    }

    /** Remember a new node as fresh (once a layout has run, or if `force`) */
    private trackFresh(slot: number, force: boolean = false) {
        if (!this.placing && !force) return undefined;
        const pos = this.graph.positions;
        const entry = { x: pos[slot * 2], y: pos[slot * 2 + 1], ax: 0, ay: 0, n: 0 };
        this.fresh.set(slot, entry);
        return entry;
    }

    /** A fresh node's entry, if it's still where it was put */
    private freshEntry(slot: number) {
        const entry = this.fresh.get(slot);
        if (!entry) return undefined;
        const pos = this.graph.positions;
        if (pos[slot * 2] !== entry.x || pos[slot * 2 + 1] !== entry.y) {
            // Moved by something else: it has a place
            this.fresh.delete(slot);
            return undefined;
        }
        return entry;
    }

    /** An edge was added: place a fresh end next to the other one (if that has a place) */
    private attach(a: number, b: number): void {
        if (a === b) return;
        const ea = this.freshEntry(a);
        const eb = this.freshEntry(b);
        // Placed nodes, and fresh ones that already got placed, are anchors
        if (ea && (!eb || eb.n > 0)) this.placeNear(a, b, ea);
        else if (eb && (!ea || ea.n > 0)) this.placeNear(b, a, eb);
    }

    /** Move a fresh node next to (the centroid of) its anchors so far */
    private placeNear(slot: number, anchor: number, entry: { x: number; y: number; ax: number; ay: number; n: number }): void {
        const pos = this.graph.positions;
        entry.ax += pos[anchor * 2];
        entry.ay += pos[anchor * 2 + 1];
        entry.n++;

        // A small ring around them, the spot on it seeded by the node
        const [u, v] = hashPoint(this.graph.getNodeKey(slot) ?? `#${slot}`, this.options.seed ?? 1);
        const angle = u * Math.PI * 2;
        this.placeRadius ??= resolveLayoutOptions<LayoutOptions>(this.options.layout).springLength ?? 0.2;
        const r = this.placeRadius * (0.5 + 0.5 * v);
        this.graph.setNodePosition(
            slot,
            entry.ax / entry.n + Math.cos(angle) * r,
            entry.ay / entry.n + Math.sin(angle) * r,
        );
        // As stored (float32), to tell later whether it moved
        entry.x = pos[slot * 2];
        entry.y = pos[slot * 2 + 1];
    }

    /**
     * Remove a node and all its edges.
     * Inspired by graphGPU's `unput` command.
     */
    unput(id: NodeRef): void {
        const slot = this.slotOfNode(id);
        if (slot >= 0) this.graph.removeNode(slot);
    }

    /**
     * Create an edge between two nodes.
     * Inspired by graphGPU's `link` / `~>` operator.
     *
     * Endpoints can be ids or keys. `opts.key` gives the edge an
     * external key (a single edge only).
     *
     * @example
     *   g.link(john, 'marriedTo', mary);
     *   g.link('n:42', 'KNOWS', 'n:77', {}, { key: 'r:9' });
     */
    link(
        source: NodeRef | NodeRef[],
        tag: string,
        target: NodeRef | NodeRef[],
        properties?: Record<string, unknown>,
        opts?: { key?: string; weight?: number } & EdgeStyle,
    ): EdgeId[] {
        // All or nothing: don't leave half a batch behind on a bad id
        const slotOf = (id: NodeRef): number => {
            const slot = this.slotOfNode(id);
            if (slot < 0) throw new RangeError(`graphGPU: link() endpoint ${id} is not an existing node`);
            return slot;
        };
        const sources = (Array.isArray(source) ? source : [source]).map(slotOf);
        const targets = (Array.isArray(target) ? target : [target]).map(slotOf);
        const ids: EdgeId[] = [];
        if (opts?.key !== undefined && sources.length * targets.length !== 1) {
            throw new RangeError('graphGPU: link() can only give a key to a single edge');
        }

        for (const src of sources) {
            for (const tgt of targets) {
                ids.push(this.graph.edgeHandle(this.graph.addEdge({
                    tag,
                    source: src,
                    target: tgt,
                    properties,
                    key: opts?.key,
                    weight: opts?.weight,
                    width: opts?.width,
                    opacity: opts?.opacity,
                    dash: opts?.dash,
                })));
                if (this.fresh.size > 0) this.attach(src, tgt);
                if (this.groups.size > 0) this.groups.linked(src, tgt);
                const edge = this.graph.edgeSlot(ids[ids.length - 1]);
                if (opts) this.styles.markEdge(edge, edgeBits(opts, false));
                if (this.styles.active) this.styles.applyEdge(edge);
            }
        }

        return ids;
    }

    /**
     * Remove edge(s) between nodes.
     * Inspired by graphGPU's `unlink` command.
     */
    unlink(edgeId: EdgeRef): void {
        const slot = this.slotOfEdge(edgeId);
        if (slot >= 0) this.graph.removeEdge(slot);
    }

    /**
     * Fetch nodes by tag, optionally filtering properties.
     * Inspired by graphGPU's `fetch` command.
     *
     * @example
     *   const people = g.fetch('person', { surname: 'Doe' });
     */
    fetch(tag: string, filter?: Record<string, unknown>): Node[] {
        return this.graph.fetchByTag(tag, filter);
    }

    /**
     * Get a single node by ID.
     * Inspired by graphGPU's `what` command.
     */
    what(id: NodeRef): Node | null {
        const slot = this.slotOfNode(id);
        return slot >= 0 ? this.graph.getNode(slot) : null;
    }

    /**
     * Get related nodes (neighbors) for a given node.
     * Inspired by graphGPU's `getRelatedNodes`.
     */
    related(id: NodeRef): Node[] {
        const slot = this.slotOfNode(id);
        return slot >= 0 ? this.graph.getRelatedNodes(slot) : [];
    }

    /**
     * Get all edges for a node.
     */
    edges(nodeId: NodeRef): Edge[] {
        const slot = this.slotOfNode(nodeId);
        return slot >= 0 ? this.graph.getNodeEdges(slot) : [];
    }

    /**
     * Change an existing node. Returns false if there's no such node.
     *
     * @example
     *   g.update(alice, { properties: { role: 'manager' }, color: '#f80' });
     */
    update(id: NodeRef, changes: NodeUpdate): boolean {
        const slot = this.slotOfNode(id);
        if (slot < 0) return false;
        const graph = this.graph;
        if (changes.tag !== undefined) graph.setNodeTag(slot, changes.tag);
        if (changes.properties !== undefined) {
            graph.setNodeProperties(slot, changes.properties, changes.replaceProperties);
        }
        if (changes.color === null) graph.resetNodeColor(slot);
        else if (changes.color !== undefined) graph.setNodeColor(slot, parseColor(changes.color));
        if (changes.size !== undefined) graph.setNodeSize(slot, changes.size);
        if (changes.shape !== undefined || changes.borderWidth !== undefined || changes.borderColor !== undefined ||
            changes.icon !== undefined || changes.image !== undefined) {
            graph.setNodeStyle(slot, changes);
        }
        if (changes.x !== undefined || changes.y !== undefined) {
            graph.setNodePosition(slot,
                changes.x ?? graph.positions[slot * 2],
                changes.y ?? graph.positions[slot * 2 + 1]);
        }
        // Set: rules leave it alone; reset (null): rules may set it again
        this.styles.markNode(slot, nodeBits(changes, false));
        this.styles.unmarkNode(slot, nodeBits(changes, true));
        if (this.styles.active) this.styles.applyNode(slot);
        return true;
    }

    /**
     * Change an existing edge. Returns false if there's no such edge.
     */
    updateEdge(id: EdgeRef, changes: EdgeUpdate): boolean {
        const slot = this.slotOfEdge(id);
        if (slot < 0) return false;
        const graph = this.graph;
        if (changes.tag !== undefined) graph.setEdgeTag(slot, changes.tag);
        if (changes.properties !== undefined) {
            graph.setEdgeProperties(slot, changes.properties, changes.replaceProperties);
        }
        if (changes.color !== undefined) {
            graph.setEdgeColor(slot, changes.color === null ? null : parseColor(changes.color));
        }
        if (changes.weight !== undefined) graph.setEdgeWeight(slot, changes.weight);
        if (changes.width !== undefined || changes.opacity !== undefined || changes.dash !== undefined) {
            graph.setEdgeStyle(slot, { width: changes.width, opacity: changes.opacity, dash: changes.dash });
        }
        this.styles.markEdge(slot, edgeBits(changes, false));
        this.styles.unmarkEdge(slot, edgeBits(changes, true));
        if (this.styles.active) this.styles.applyEdge(slot);
        return true;
    }

    /**
     * Add a node with this key, or update the one that has it
     * (tag and merged properties; position, size and color only
     * when given). For merging query results in.
     *
     * @example
     *   for (const row of rows) g.upsert(`n:${row.id}`, row.label, row.props);
     */
    upsert(key: string, tag: string, properties?: Record<string, unknown>, opts?: Omit<PutOptions, 'key'>): NodeId {
        const slot = this.graph.nodeSlotByKey(key);
        if (slot < 0) return this.put(tag, properties, { ...opts, key });
        this.update(key, { tag, properties, ...opts });
        return this.graph.nodeHandle(slot);
    }

    /**
     * Get a single edge by id or key.
     */
    edge(id: EdgeRef): Edge | null {
        const slot = this.slotOfEdge(id);
        return slot >= 0 ? this.graph.getEdge(slot) : null;
    }

    // =========================================================
    // Visibility
    // =========================================================
    // Hidden nodes and edges stay in the graph (ids, positions,
    // properties, selection) but aren't drawn, labeled, picked or
    // box-selected, and fitView() leaves them out. Hiding a node hides
    // its edges. Layouts still move them, so they reappear in place.

    /**
     * Show or hide nodes (and so their edges).
     *
     * @example
     *   g.setVisible(g.fetch('Movie').map((n) => n.id), false);
     */
    setVisible(nodes: NodeRef | NodeRef[], visible: boolean): void {
        for (const slot of this.nodeSlots(nodes)) this.graph.setNodeHidden(slot, !visible);
    }

    /** Show or hide edges */
    setEdgesVisible(edges: EdgeRef | EdgeRef[], visible: boolean): void {
        for (const slot of this.edgeSlots(edges)) this.graph.setEdgeHidden(slot, !visible);
    }

    /**
     * Show only the nodes (and edges) the predicates accept, hide the
     * rest. A predicate left out shows all of its kind.
     *
     * @example
     *   g.filter((n) => n.tag !== 'Movie', (e) => e.tag === 'KNOWS');
     *   g.filter((n) => g.edges(n.id).length >= 2);
     */
    filter(node?: ((node: Node) => boolean) | null, edge?: ((edge: Edge) => boolean) | null): void {
        const g = this.graph;
        for (const slot of g.activeNodeIds()) g.setNodeHidden(slot, node ? !node(g.getNode(slot)!) : false);
        for (const slot of g.activeEdgeIds()) g.setEdgeHidden(slot, edge ? !edge(g.getEdge(slot)!) : false);
    }

    // =========================================================
    // Groups
    // =========================================================
    // A group node stands in for the nodes collapsed into it (a
    // community, a selection, the "+ 1,240 more" of a big node).
    // Their edges to the rest of the graph are drawn as group edges,
    // merged per (end, end, tag) with how many there were
    // (properties.count). Groups can hold groups. Grouped nodes stay
    // in the graph (ids, properties, fetch()), just not drawn, and
    // stay out of sight through filter() / showAll().

    /**
     * Collapse nodes into a new group node; returns its id
     *
     * @example
     *   const movies = g.group(g.fetch('Movie').map((n) => n.id), { label: 'Movies' });
     *   g.ungroup(movies);
     */
    group(nodes: NodeRef[], options: GroupOptions = {}): NodeId {
        const slots = nodes.map((id) => {
            const slot = this.slotOfNode(id);
            if (slot < 0) throw new RangeError(`graphGPU: group() node ${id} is not an existing node`);
            return slot;
        });
        const slot = this.groups.create(slots, options, this.graph.nodeSizeDefault);
        if (options.color) this.styles.markNode(slot, N_COLOR);
        if (options.size !== undefined) this.styles.markNode(slot, N_SIZE);
        if (this.styles.active) this.styles.applyNode(slot);
        return this.graph.nodeHandle(slot);
    }

    /**
     * Expand a group: its nodes come back (moved along if the group
     * was), its node and group edges go. Returns the nodes' ids.
     */
    ungroup(group: NodeRef): NodeId[] {
        const slot = this.slotOfNode(group);
        if (slot < 0 || !this.groups.isGroup(slot)) return [];
        return this.groups.dissolve(slot).map((s) => this.graph.nodeHandle(s));
    }

    /** Whether a node is a group */
    isGroup(id: NodeRef): boolean {
        return this.groups.isGroup(this.slotOfNode(id));
    }

    /** The nodes in a group (empty if it isn't one) */
    getGroupMembers(group: NodeRef): NodeId[] {
        return this.groups.members(this.slotOfNode(group)).map((s) => this.graph.nodeHandle(s));
    }

    /** The group a node is collapsed into, or null */
    getGroupOf(id: NodeRef): NodeId | null {
        const up = this.groups.groupOf(this.slotOfNode(id));
        return up >= 0 ? this.graph.nodeHandle(up) : null;
    }

    /** Whether an edge is a group edge (drawn for edges merged into a group) */
    isGroupEdge(id: EdgeRef): boolean {
        return this.groups.isGroupEdge(this.slotOfEdge(id));
    }

    /** Show every node and edge again */
    showAll(): void {
        this.filter();
    }

    /** Whether a node is shown (false if hidden, or no such node) */
    isVisible(id: NodeRef): boolean {
        const slot = this.slotOfNode(id);
        return slot >= 0 && this.graph.isNodeVisible(slot);
    }

    /** Whether an edge is shown (false if it or one of its nodes is hidden, or no such edge) */
    isEdgeVisible(id: EdgeRef): boolean {
        const slot = this.slotOfEdge(id);
        return slot >= 0 && this.graph.isEdgeVisible(slot);
    }

    // =========================================================
    // Style rules
    // =========================================================

    /**
     * Style nodes and edges by tag ('*': all of them), with constant
     * values or values mapped from a property. Applied to everything
     * now, and to whatever is added or changed later. Anything set
     * explicitly on a node or edge (put, update, link, updateEdge)
     * wins. Calling it again replaces the rules (and refits domains
     * mapped from the data).
     *
     * @example
     *   g.setStyle({
     *       nodes: {
     *           Person: { color: '#4c8eda', caption: 'name', icon: '👤' },
     *           '*': { size: { property: 'score', range: [4, 16] } },
     *       },
     *       edges: { KNOWS: { width: { property: 'weight', range: [1, 6] }, dash: 'dashed' } },
     *   });
     */
    setStyle(rules: StyleRules): void {
        this.styles.setRules(rules);
        this.renderer.nodeCaption = this.styles.hasNodeCaptions ? (slot) => this.styles.nodeCaption(slot) : undefined;
        this.renderer.edgeCaption = this.styles.hasEdgeCaptions ? (slot) => this.styles.edgeCaption(slot) : undefined;
        this.renderer.invalidateLabels();
    }

    /** The current style rules */
    getStyle(): StyleRules {
        return this.styles.getRules();
    }

    /**
     * Get all unique tags in the graph.
     */
    tags(): string[] {
        return this.graph.getAllTags();
    }

    // =========================================================
    // Save / load
    // =========================================================

    /**
     * The graph as plain JSON: nodes (tag, key, properties, position,
     * their own color / size / style, pinned, hidden) and edges. What
     * style rules or tags give isn't saved: it's given again on load.
     * Groups aren't saved either: their members are, ungrouped.
     * `JSON.stringify(g)` uses it too.
     *
     * @example
     *   localStorage.graph = JSON.stringify(g);
     *   g.fromJSON(JSON.parse(localStorage.graph));
     */
    toJSON(): GraphData {
        const graph = this.graph;
        const nodes: NodeData[] = [];
        const ids = new Map<number, number>();
        for (const slot of graph.activeNodeIds()) {
            // Groups aren't saved: their members are, as they are
            if (this.groups.isGroup(slot)) continue;
            const id = nodes.length;
            ids.set(slot, id);
            const ruled = this.styles.styledNodeBits(slot);
            const node: NodeData = {
                id,
                tag: graph.getNodeTag(slot)!,
                x: graph.positions[slot * 2],
                y: graph.positions[slot * 2 + 1],
            };
            const key = graph.getNodeKey(slot);
            if (key !== undefined) node.key = key;
            const properties = graph.getNodeProperties(slot);
            if (properties && Object.keys(properties).length > 0) node.properties = { ...properties };
            const size = graph.sizes[slot];
            if (!(ruled & N_SIZE) && size !== graph.nodeSizeDefault) node.size = size;
            if (!(ruled & N_COLOR) && graph.hasCustomColor(slot)) node.color = hexColor(graph.colors, slot * 4, 4);
            const style = graph.getNodeStyle(slot);
            if (style.shape && !(ruled & N_SHAPE)) node.shape = style.shape;
            if (style.borderWidth !== undefined && !(ruled & N_BORDER_WIDTH)) node.borderWidth = style.borderWidth;
            if (style.borderColor && !(ruled & N_BORDER_COLOR)) node.borderColor = hexColor(style.borderColor, 0, 4);
            if (style.icon !== undefined && !(ruled & N_ICON)) node.icon = style.icon;
            if (typeof style.image === 'string' && !(ruled & N_IMAGE)) node.image = style.image;
            if (this.pins.has(slot)) node.pinned = true;
            if (graph.isNodeHiddenBy(slot, HIDDEN_BY_USER)) node.hidden = true;
            nodes.push(node);
        }
        const edges: EdgeData[] = [];
        for (const slot of graph.activeEdgeIds()) {
            if (this.groups.isGroupEdge(slot)) continue;
            const ruled = this.styles.styledEdgeBits(slot);
            const edge: EdgeData = {
                tag: graph.getEdgeTag(slot)!,
                source: ids.get(graph.edgeIndices[slot * 2])!,
                target: ids.get(graph.edgeIndices[slot * 2 + 1])!,
            };
            const key = graph.getEdgeKey(slot);
            if (key !== undefined) edge.key = key;
            const weight = graph.edgeWeights[slot];
            if (weight !== 1) edge.weight = weight;
            const properties = graph.getEdgeProperties(slot);
            if (properties && Object.keys(properties).length > 0) edge.properties = { ...properties };
            if (!(ruled & E_COLOR) && graph.hasCustomEdgeColor(slot)) edge.color = hexColor(graph.edgeColors, slot * 3, 3);
            const style = graph.getEdgeStyle(slot);
            if (style.width !== undefined && !(ruled & E_WIDTH)) edge.width = style.width;
            if (style.opacity !== undefined && !(ruled & E_OPACITY)) edge.opacity = style.opacity;
            if (style.dash !== undefined && !(ruled & E_DASH)) edge.dash = style.dash;
            if (graph.isEdgeHidden(slot)) edge.hidden = true;
            edges.push(edge);
        }
        return { format: 'graphgpu', version: GRAPH_DATA_VERSION, nodes, edges };
    }

    /**
     * Load graph data (from `toJSON()`, or an importer such as
     * `parseGraphML()`): replaces the graph, or adds to it with
     * `{ merge: true }`. Checked first, so bad data (duplicate ids or
     * keys, edges to missing nodes) throws and changes nothing.
     * Returns the new nodes' and edges' ids, in the data's order.
     *
     * @example
     *   g.fromJSON(await (await fetch('/graph.json')).json());
     *   g.fromJSON(parseGraphML(text), { merge: true });
     */
    fromJSON(data: GraphData, options: { merge?: boolean } = {}): { nodes: NodeId[]; edges: EdgeId[] } {
        checkGraphData(data);
        const graph = this.graph;
        if (options.merge) {
            for (const n of data.nodes) {
                if (n.key !== undefined && graph.nodeSlotByKey(n.key) >= 0) throw new RangeError(`graphGPU: node key '${n.key}' already exists`);
            }
            for (const e of data.edges) {
                if (e.key !== undefined && graph.edgeSlotByKey(e.key) >= 0) throw new RangeError(`graphGPU: edge key '${e.key}' already exists`);
            }
        } else {
            this.clear();
        }

        const slots = new Map<string | number, number>();
        const nodes: NodeId[] = new Array(data.nodes.length);
        data.nodes.forEach((n, i) => {
            const slot = graph.addNode({
                tag: n.tag, key: n.key, properties: n.properties,
                x: n.x, y: n.y, size: n.size, color: n.color,
                shape: n.shape, borderWidth: n.borderWidth, borderColor: n.borderColor, icon: n.icon, image: n.image,
            });
            slots.set(n.id, slot);
            if (n.x === undefined || n.y === undefined) this.trackFresh(slot);
            this.styles.markNode(slot, nodeBits(n, false));
            if (this.styles.active) this.styles.applyNode(slot);
            if (n.pinned) this.pinNode(this.graph.nodeHandle(slot));
            if (n.hidden) graph.setNodeHidden(slot, true);
            nodes[i] = graph.nodeHandle(slot);
        });
        const edges: EdgeId[] = new Array(data.edges.length);
        data.edges.forEach((e, i) => {
            const slot = graph.addEdge({
                tag: e.tag, key: e.key, properties: e.properties,
                source: slots.get(e.source)!, target: slots.get(e.target)!, weight: e.weight,
                width: e.width, opacity: e.opacity, dash: e.dash,
            });
            if (e.color !== undefined) graph.setEdgeColor(slot, parseColor(e.color));
            this.styles.markEdge(slot, edgeBits(e, false));
            if (this.styles.active) this.styles.applyEdge(slot);
            if (e.hidden) graph.setEdgeHidden(slot, true);
            edges[i] = graph.edgeHandle(slot);
        });
        return { nodes, edges };
    }

    /**
     * Clear the entire graph.
     */
    clear(): void {
        this.graph.clear();
    }

    /**
     * Get node/edge counts.
     */
    get nodeCount(): number { return this.graph.numNodes; }
    get edgeCount(): number { return this.graph.numEdges; }

    // =========================================================
    // Layout
    // =========================================================

    /**
     * Start force-directed layout: on the GPU or the CPU, see
     * `layout.engine` (default 'auto': the GPU for 5000+ nodes).
     */
    startLayout(opts?: {
        gravitationalConstant?: number;
        barnesHutTheta?: number;
        springLength?: number;
        springConstant?: number;
        edgeWeightInfluence?: number;
        degreeMass?: boolean;
        preventOverlap?: boolean;
        radiusScale?: number;
        centralGravity?: number;
        damping?: number;
        timestep?: number;
        maxVelocity?: number;
        minVelocity?: number;
        maxIterations?: number;
        /** @deprecated Use gravitationalConstant instead */
        repulsion?: number;
        /** @deprecated Use springConstant instead */
        attraction?: number;
        /** @deprecated Use centralGravity instead */
        gravity?: number;
        /** Run in a Web Worker (default: the `layout.useWorker` option, else 'auto') */
        useWorker?: boolean | 'auto';
        /** Workers splitting the repulsion pass, with shared memory (default: `layout.workers`, else 'auto') */
        workers?: number | 'auto';
        /** Time budget per animation frame, in ms (default: 8) */
        frameBudget?: number;
        /** GPU or CPU (default: the `layout.engine` option, else 'auto') */
        engine?: 'auto' | 'cpu' | 'gpu';
    }): void {
        // Replace (not stack) any running layout, keeping animated mode
        this.autoLayoutPending = false;
        const wasAnimated = this.layout?.isAnimated() ?? false;
        if (!wasAnimated && this.layoutOnGPU(opts)) {
            const { engine: _engine, ...gpuOpts } = opts ?? {};
            // Doesn't fit the device: say so, and lay out on the CPU instead
            this.startGPULayout(gpuOpts).catch((err: Error) => {
                this.renderer.report('limit', err.message);
                this.startLayout({ ...opts, engine: 'cpu' });
            });
            return;
        }
        this.stopLayout();
        this.layout?.destroy();

        this.layout = this.createLayout(opts);

        if (wasAnimated) {
            this.layout.setAnimated(true);
            this.controls.setAnimatedMode(true, this.dragPins);
        } else {
            this.layout.start();
        }
    }

    /** Whether startLayout() goes to the GPU (see `layout.engine`) */
    private layoutOnGPU(opts?: { engine?: 'auto' | 'cpu' | 'gpu'; useWorker?: boolean | 'auto'; barnesHutTheta?: number }): boolean {
        if (!(this.renderer instanceof Renderer) || !this.renderer.getDevice()) return false;
        const engine = opts?.engine ?? this.options.layout?.engine ?? 'auto';
        if (engine !== 'auto') return engine === 'gpu';
        // Asked for CPU-only settings: the CPU layout
        if (opts?.useWorker !== undefined && opts.useWorker !== 'auto') return false;
        if (opts?.barnesHutTheta !== undefined) return false;
        return this.graph.numNodes >= AUTO_GPU_NODES;
    }

    /**
     * Run the CPU force layout until it settles (or for `iterations`
     * ticks), as fast as it goes rather than one frame at a time,
     * yielding to the page in between: e.g. to lay a graph out before
     * showing it. Big graphs run in a worker (see `useWorker`). Stops
     * any running layout; stopLayout() cancels it. Resolves with the
     * ticks run.
     *
     * @example
     *   await g.stabilize({ onProgress: (i) => bar.value = i });
     *   g.fitView();
     */
    async stabilize(opts?: Parameters<GraphGPU['startLayout']>[0] & StabilizeOptions): Promise<number> {
        this.autoLayoutPending = false;
        const wasAnimated = this.layout?.isAnimated() ?? false;
        this.stopLayout();
        this.layout?.destroy();

        const { iterations, onProgress, ...layoutOpts } = opts ?? {};
        const layout = this.createLayout(layoutOpts);
        this.layout = layout;
        const ticks = await layout.stabilize({ iterations, onProgress });

        // Back to live physics, unless another layout took over meanwhile
        if (wasAnimated && this.layout === layout) layout.setAnimated(true);
        return ticks;
    }

    /**
     * A CPU force layout (`opts` over the `layout` options), in a worker
     * if asked for. 'auto' is decided here, by the graph's size now.
     */
    private createLayout(overrides?: object): ForceLayout | WorkerForceLayout {
        this.layoutStarted();
        const opts = resolveLayoutOptions<LayoutOptions>(
            { radiusScale: this.radiusScale() }, this.options.layout, overrides, { type: 'force' },
        );
        const useWorker = opts.useWorker === undefined || opts.useWorker === 'auto'
            ? this.graph.numNodes >= AUTO_WORKER_NODES
            : opts.useWorker;
        const layout = useWorker
            ? new WorkerForceLayout(this.graph, opts)
            : new ForceLayout(this.graph, opts);
        this.wireLayoutEvents(layout);
        // Pins outlive layouts
        for (const slot of this.pins) layout.pin(slot);
        return layout;
    }

    /** Forward a layout's lifecycle to `layout:start` / `layout:tick` / `layout:stop` */
    private wireLayoutEvents(layout: ForceLayout | WorkerForceLayout | GPUForceLayout): void {
        layout.onStart = () => this.controls.emit('layout:start', { gpu: layout instanceof GPUForceLayout });
        layout.onTick = (iteration: number, energy?: number) =>
            this.controls.emit('layout:tick', { iteration, energy });
        layout.onStop = () => this.controls.emit('layout:stop', null);
    }

    /**
     * Stop the current layout (CPU or GPU).
     */
    stopLayout(): void {
        this.endTransition();
        this.layout?.stop();
        this.stopGPULayout();
    }

    /**
     * Run layout for N steps synchronously.
     */
    stepLayout(steps: number = 1): number {
        this.autoLayoutPending = false;
        if (!this.layout) {
            this.layout = this.createLayout();
        }
        return this.layout.step(steps);
    }

    /**
     * Start GPU-accelerated force layout (requires WebGPU).
     * Falls back to CPU layout if GPU compute unavailable.
     */
    async startGPULayout(opts?: {
        gravitationalConstant?: number;
        springLength?: number;
        springConstant?: number;
        edgeWeightInfluence?: number;
        degreeMass?: boolean;
        preventOverlap?: boolean;
        radiusScale?: number;
        centralGravity?: number;
        damping?: number;
        timestep?: number;
        maxVelocity?: number;
        stepsPerFrame?: number;
        maxIterations?: number;
        /** Barnes-Hut ('tree', true) or a uniform grid ('grid') instead of exact; 'auto': the tree above 16k nodes */
        approximateRepulsion?: boolean | 'auto' | 'tree' | 'grid';
        minVelocity?: number;
    }): Promise<void> {
        // Stop any running layout
        this.autoLayoutPending = false;
        this.stopLayout();
        this.stopGPULayout();

        const device = this.renderer.getDevice();
        if (!device || !(this.renderer instanceof Renderer)) {
            // Fallback to CPU
            console.warn('graphGPU: GPU compute not available (no WebGPU), falling back to CPU layout');
            this.startLayout(opts);
            return;
        }

        this.layoutStarted();
        // Shares the renderer's positions buffer: no per-frame copies
        const config = resolveLayoutOptions<Partial<GPUForceConfig>>(
            { radiusScale: this.radiusScale() }, this.options.layout, opts,
        );
        const layout = new GPUForceLayout(device, this.graph, config, this.renderer);
        this.gpuLayout = layout;
        this.wireLayoutEvents(layout);
        layout.onError = (message) => this.renderer.report('limit', message);
        for (const slot of this.pins) layout.pin(slot);
        try {
            await layout.start();
        } catch (err) {
            // Doesn't fit the device (RangeError, with what's too big)
            if (this.gpuLayout === layout) this.stopGPULayout();
            throw err;
        }
    }

    /**
     * Stop the GPU layout.
     */
    stopGPULayout(): void {
        this.gpuLayout?.stop();
        this.gpuLayout?.destroy();
        this.gpuLayout = null;
    }

    // =========================================================
    // Camera
    // =========================================================

    /**
     * Fit the view to show all (visible) nodes, or just the given ones.
     * Resolves once the camera is there (right away unless animated).
     *
     * @example
     *   g.fitView(0.1, g.getSelectedNodes(), { animate: true });
     */
    fitView(padding: number = 0.1, nodes?: Iterable<NodeRef>, opts?: ViewOptions): Promise<void> {
        // While the GPU layout runs, the GPU's positions are the current ones
        if (!nodes && this.renderer.canQuery && (this.gpuLayout?.isRunning() ?? false)) {
            return this.renderer.nodeBounds().then((b) => {
                if (!b) return;
                return this.moveCamera(() => this.camera.fitBounds(b[0], b[1], b[2], b[3], padding), opts);
            });
        }
        let minX = Infinity, minY = Infinity;
        let maxX = -Infinity, maxY = -Infinity;
        const pos = this.graph.positions;
        const sizes = this.graph.sizes;
        // Nodes are drawn size × scale × 0.01 world units wide (radius)
        const radiusScale = this.renderer.getNodeScale() * 0.01;

        const slots = nodes
            ? [...nodes].map(id => this.slotOfNode(id))
            : this.graph.activeNodeIds();
        for (const id of slots) {
            if (id < 0) continue;
            // Hidden nodes only count when asked for
            if (!nodes && this.graph.isNodeHidden(id)) continue;
            const x = pos[id * 2];
            const y = pos[id * 2 + 1];
            const r = sizes[id] * radiusScale;
            minX = Math.min(minX, x - r);
            minY = Math.min(minY, y - r);
            maxX = Math.max(maxX, x + r);
            maxY = Math.max(maxY, y + r);
        }

        if (minX === Infinity) return Promise.resolve(); // no nodes
        return this.moveCamera(() => this.camera.fitBounds(minX, minY, maxX, maxY, padding), opts);
    }

    /**
     * Center the view on a node, optionally zooming to `zoom`.
     *
     * @example
     *   g.focusNode(result, 3, { animate: true });
     */
    focusNode(id: NodeRef, zoom?: number, opts?: ViewOptions): Promise<void> {
        const slot = this.slotOfNode(id);
        if (slot < 0) return Promise.resolve();
        const x = this.graph.positions[slot * 2], y = this.graph.positions[slot * 2 + 1];
        return this.moveCamera(() => {
            this.camera.setPosition(x, y);
            if (zoom !== undefined) this.camera.setZoom(zoom);
        }, opts);
    }

    /**
     * Handle container/window resize. Updates canvas dimensions,
     * MSAA texture, and camera aspect ratio.
     * Call this from your resize handler instead of getGraph().
     */
    resize(): void {
        this.renderer.resizeCanvas();
    }

    /**
     * Set camera position and zoom.
     */
    setView(x: number, y: number, zoom?: number, opts?: ViewOptions): Promise<void> {
        return this.moveCamera(() => {
            this.camera.setPosition(x, y);
            if (zoom !== undefined) this.camera.setZoom(zoom);
        }, opts);
    }

    /**
     * Reset camera to default.
     */
    resetView(opts?: ViewOptions): Promise<void> {
        return this.moveCamera(() => this.camera.reset(), opts);
    }

    // =========================================================
    // Camera transitions
    // =========================================================

    /** The running camera move */
    private cameraMove: {
        from: CameraState;
        to: CameraState;
        start: number;
        duration: number;
        frame: number;
        resolve: () => void;
    } | null = null;

    /**
     * Apply a camera change: right away, or (animate) by moving there
     * smoothly. Any running move stops where it is.
     */
    private moveCamera(apply: () => void, opts?: ViewOptions): Promise<void> {
        this.stopCamera();
        const duration = reducedMotion() ? 0 : opts?.animate === true ? DEFAULT_CAMERA_MS : Number(opts?.animate ?? 0);
        const from = this.camera.getState();
        apply();
        if (!(duration > 0)) return Promise.resolve();
        const to = this.camera.getState();
        if (to.x === from.x && to.y === from.y && to.zoom === from.zoom) return Promise.resolve();
        // Start from where we were
        this.camera.setPosition(from.x, from.y);
        this.camera.setZoom(from.zoom);
        return new Promise<void>((resolve) => {
            const move = { from, to, start: now(), duration, frame: 0, resolve };
            this.cameraMove = move;
            move.frame = requestAnimationFrame(() => this.stepCamera(move));
        });
    }

    private stepCamera(move: NonNullable<GraphGPU['cameraMove']>): void {
        if (this.cameraMove !== move) return;
        const p = Math.min(1, (now() - move.start) / move.duration);
        const e = easeInOut(p);
        const { from, to } = move;
        // Zoom geometrically (each step zooms by the same factor), position linearly
        this.camera.setZoom(from.zoom * Math.pow(to.zoom / from.zoom, e));
        this.camera.setPosition(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * e);
        if (p >= 1) this.stopCamera();
        else move.frame = requestAnimationFrame(() => this.stepCamera(move));
    }

    /** Stop the camera move where it is (resolving it) */
    private stopCamera(): void {
        const move = this.cameraMove;
        if (!move) return;
        this.cameraMove = null;
        if (move.frame) cancelAnimationFrame(move.frame);
        move.resolve();
    }

    /**
     * Arrange the nodes instantly. Stops any running layout.
     *
     * - `'circular'`, `'grid'`: grouped by tag
     * - `'hierarchical'`: layers along edge direction (DAGs: dependencies,
     *   lineage, org charts), `direction` 'TB' | 'BT' | 'LR' | 'RL'
     * - `'tree'`: a tree from `roots` (default: one per component), parents
     *   centered over their children; `'radial'`: the same, on rings
     * - `'concentric'`: rings by `value` (default: degree), highest in the middle
     *
     * @example
     *   g.applyLayout('tree', { roots: [expanded], direction: 'LR' });
     *   g.fitView();
     */
    applyLayout(
        type: 'circular' | 'grid' | 'hierarchical' | 'tree' | 'radial' | 'concentric',
        opts?: Omit<StructuredLayoutOptions, 'roots' | 'value'> & {
            roots?: NodeRef[];
            value?: (node: Node) => number;
            /**
             * Move nodes there smoothly instead of jumping: duration in
             * ms (true: 500). The returned promise resolves once they
             * arrive (or the move is cut short by another layout).
             */
            animate?: boolean | number;
        },
    ): Promise<void> {
        this.autoLayoutPending = false;
        this.stopLayout();
        const duration = reducedMotion() ? 0 : opts?.animate === true ? DEFAULT_TRANSITION_MS : Number(opts?.animate ?? 0);
        const from = duration > 0 ? this.graph.positions.slice(0, this.graph.nodeSlots * 2) : null;
        // Default spacing: 1.5× the biggest node's diameter, so nodes never overlap
        let maxSize = 0;
        for (const id of this.graph.activeNodeIds()) maxSize = Math.max(maxSize, this.graph.sizes[id]);
        const spacing = opts?.spacing ?? Math.max(0.02, maxSize * this.renderer.getNodeScale() * 0.01 * 2 * 1.5);
        const { roots, value, animate: _animate, ...rest } = opts ?? {};
        const options: StructuredLayoutOptions = {
            ...rest,
            spacing,
            roots: roots?.map((r) => this.slotOfNode(r)).filter((s) => s >= 0),
            value: value && ((slot) => value(this.graph.getNode(slot)!)),
        };
        this.layoutStarted();
        switch (type) {
            case 'circular': circularLayout(this.graph, options); break;
            case 'grid': gridLayout(this.graph, options); break;
            case 'hierarchical': hierarchicalLayout(this.graph, options); break;
            case 'tree': treeLayout(this.graph, options); break;
            case 'radial': radialLayout(this.graph, options); break;
            case 'concentric': concentricLayout(this.graph, options); break;
        }
        return from ? this.animateTo(from, duration) : Promise.resolve();
    }

    // =========================================================
    // Layout transitions
    // =========================================================

    /** The running transition: per node, where it started and where it's going */
    private transition: {
        slots: Int32Array;
        from: Float32Array;
        to: Float32Array;
        /** Last written positions: a node moved by anything else drops out */
        last: Float32Array;
        start: number;
        duration: number;
        frame: number;
        resolve: () => void;
    } | null = null;

    /**
     * Move every node from `from` (positions before the layout) to
     * where the layout just put it, over `duration` ms (ease in-out).
     */
    private animateTo(from: Float32Array, duration: number): Promise<void> {
        const g = this.graph;
        const slots: number[] = [];
        for (const slot of g.activeNodeIds()) {
            // Nodes added since `from` was taken have nowhere to come from
            if (slot * 2 + 1 < from.length) slots.push(slot);
        }
        const count = slots.length;
        const t = {
            slots: Int32Array.from(slots),
            from: new Float32Array(count * 2),
            to: new Float32Array(count * 2),
            last: new Float32Array(count * 2),
            start: now(),
            duration,
            frame: 0,
            resolve: () => {},
        };
        for (let k = 0; k < count; k++) {
            const s = slots[k];
            t.from[k * 2] = from[s * 2];
            t.from[k * 2 + 1] = from[s * 2 + 1];
            t.to[k * 2] = g.positions[s * 2];
            t.to[k * 2 + 1] = g.positions[s * 2 + 1];
        }
        const done = new Promise<void>((resolve) => { t.resolve = resolve; });
        this.transition = t;
        this.stepTransition(0); // back to the start, then animate from there
        if (this.transition === t) t.frame = requestAnimationFrame(() => this.tickTransition(t));
        return done;
    }

    private tickTransition(t: NonNullable<GraphGPU['transition']>): void {
        if (this.transition !== t) return;
        const p = Math.min(1, (now() - t.start) / t.duration);
        this.stepTransition(p);
        if (p >= 1) this.endTransition();
        else t.frame = requestAnimationFrame(() => this.tickTransition(t));
    }

    /** Put every node `p` (0..1) of the way, eased */
    private stepTransition(p: number): void {
        const t = this.transition!;
        const g = this.graph;
        const pos = g.positions;
        const e = p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; // ease in-out cubic
        for (let k = 0; k < t.slots.length; k++) {
            const s = t.slots[k];
            if (s < 0) continue;
            // Removed, or moved by something else (a drag...): let go of it
            if (!g.isNodeActive(s) || (p > 0 && (pos[s * 2] !== t.last[k * 2] || pos[s * 2 + 1] !== t.last[k * 2 + 1]))) {
                t.slots[k] = -1;
                continue;
            }
            g.setNodePosition(
                s,
                t.from[k * 2] + (t.to[k * 2] - t.from[k * 2]) * e,
                t.from[k * 2 + 1] + (t.to[k * 2 + 1] - t.from[k * 2 + 1]) * e,
            );
            t.last[k * 2] = pos[s * 2];
            t.last[k * 2 + 1] = pos[s * 2 + 1];
        }
    }

    /** Stop the transition where it is (nodes stay put) and resolve it */
    private endTransition(): void {
        const t = this.transition;
        if (!t) return;
        this.transition = null;
        if (t.frame) cancelAnimationFrame(t.frame);
        t.resolve();
    }

    /**
     * Re-randomize all node positions and restart layout.
     * Use this for a full "reset to initial state" effect.
     */
    resetPositions(): void {
        this.graph.resetPositions();
    }

    /**
     * Get current camera state.
     */
    getView(): CameraState {
        return this.camera.getState();
    }

    /** Canvas pixels per CSS pixel (the camera works in canvas pixels) */
    private canvasScale(): number {
        const width = this.canvas.getBoundingClientRect().width;
        return width > 0 ? this.canvas.width / width : this.renderer.getPixelRatio();
    }

    /**
     * World (graph) coordinates → CSS pixels from the canvas's
     * top-left corner, e.g. to put a DOM element over a spot.
     */
    worldToScreen(x: number, y: number): [number, number] {
        const k = this.canvasScale();
        const [sx, sy] = this.camera.worldToScreen(x, y);
        return [sx / k, sy / k];
    }

    /** CSS pixels from the canvas's top-left corner → world (graph) coordinates */
    screenToWorld(x: number, y: number): [number, number] {
        const k = this.canvasScale();
        return this.camera.screenToWorld(x * k, y * k);
    }

    /**
     * The current view as an image (a PNG `Blob` by default): the graph
     * and its labels, drawn once more at `scale` × the canvas resolution
     *
     * @example
     *   const blob = await g.toImage({ scale: 2 });
     *   link.href = URL.createObjectURL(blob);
     */
    toImage(options?: ImageOptions): Promise<Blob> {
        return this.renderer.toImage(options);
    }

    /**
     * What's at a point (CSS px from the canvas's top-left corner):
     * `{ node }`, `{ edge }` or null. On WebGPU it's picked on the GPU,
     * exactly as drawn (shapes, curves, arrowheads, widths) and from the
     * GPU's positions; elsewhere, by the CPU picking.
     *
     * @example
     *   const hit = await g.pickAt(e.offsetX, e.offsetY);
     */
    async pickAt(x: number, y: number): Promise<{ node: NodeId } | { edge: EdgeId } | null> {
        const k = this.canvasScale();
        if (this.renderer.canPick) {
            const hit = await this.renderer.pick(x * k, y * k);
            if (!hit) return null;
            return hit.type === 'node'
                ? { node: this.graph.nodeHandle(hit.slot) }
                : { edge: this.graph.edgeHandle(hit.slot) };
        }
        const node = this.controls.hitTest(x * k, y * k);
        if (node !== null) return { node: this.graph.nodeHandle(node) };
        const edge = this.controls.hitTestEdge(x * k, y * k);
        return edge !== null ? { edge: this.graph.edgeHandle(edge) } : null;
    }

    /**
     * Where a node is on screen (CSS pixels from the canvas's top-left
     * corner), e.g. to anchor a tooltip; null if there's no such node
     *
     * @example
     *   const [x, y] = g.getNodeScreenPosition(id)!;
     *   tip.style.transform = `translate(${x}px, ${y}px)`;
     */
    getNodeScreenPosition(id: NodeRef): [number, number] | null {
        const slot = this.slotOfNode(id);
        if (slot < 0) return null;
        return this.worldToScreen(this.graph.positions[slot * 2], this.graph.positions[slot * 2 + 1]);
    }

    // =========================================================
    // Palette
    // =========================================================

    /**
     * Switch color palette.
     * Inspired by graphGPU's `.palette` attribute.
     */
    setPalette(palette: string | Palette): void {
        this.graph.tagColors.setPalette(palette);
        // Re-color existing nodes & edges (explicit node colors are kept)
        this.graph.applyTagColors();
        // Colors picked from the palette by style rules too
        if (this.styles.active) this.setStyle(this.styles.getRules());
    }

    /**
     * Get available built-in palettes.
     */
    static get palettes(): Record<string, Palette> {
        return PALETTES;
    }

    /**
     * Get current tag→color assignments (useful for building legends).
     */
    getTagColors(): Map<string, { bg: [number, number, number, number] }> {
        const result = new Map<string, { bg: [number, number, number, number] }>();
        for (const [tag, assignment] of this.graph.tagColors.getAll()) {
            result.set(tag, { bg: assignment.bg });
        }
        return result;
    }

    // =========================================================
    // Appearance
    // =========================================================

    /**
     * Change background color at runtime. With alpha < 1 (e.g.
     * 'transparent' or [0, 0, 0, 0]) the page shows through.
     */
    setBackground(color: ColorInput): void {
        this.renderer.setBackground(color);
    }

    /**
     * Change node size at runtime.
     */
    setNodeSize(size: number): void {
        this.renderer.setNodeScale(size);
        this.controls.setNodeScale(size);
        // Layouts keep nodes from overlapping: tell them the new radii
        // (unless the app set its own radiusScale)
        if (this.options.layout?.radiusScale === undefined) {
            this.layout?.setRadiusScale(this.radiusScale());
            this.gpuLayout?.setRadiusScale(this.radiusScale());
        }
    }

    /**
     * Keep nodes within these on-screen radii, CSS px (0: no limit),
     * whatever the zoom: e.g. `setNodeSizeLimits(2, 40)`
     */
    setNodeSizeLimits(min: number, max: number = 0): void {
        this.renderer.setNodeSizeLimits(min, max);
        this.controls.setNodeSizeLimits(min, max);
    }

    /** Node radius in world units per unit of node size, as drawn */
    private radiusScale(): number {
        return this.renderer.getNodeScale() * 0.01;
    }

    /**
     * Set a fixed edge width in CSS pixels (0 = scale with node size).
     */
    setEdgeWidth(width: number): void {
        this.renderer.setEdgeWidth(width);
        this.controls.setEdgeWidth(width);
    }

    /**
     * Show or hide arrowheads at the target end of edges (their tip on
     * the target node's circle).
     */
    setArrows(enabled: boolean): void {
        this.renderer.setArrows(enabled);
    }

    /**
     * Change edge opacity at runtime.
     */
    setEdgeOpacity(opacity: number): void {
        this.renderer.setEdgeOpacity(opacity);
    }

    /**
     * Draw the edges as density (WebGPU): true, false or 'auto' (from
     * 100 000 edges); see the `edgeDensity` option
     */
    setEdgeDensity(mode: boolean | 'auto'): void {
        this.renderer.setEdgeDensity(mode);
    }

    /**
     * Change label options (merged into the current ones), e.g.
     * `setLabelOptions({ position: 'below', format: (n) => n.properties.title })`
     */
    setLabelOptions(options: LabelOptions): void {
        this.renderer.setLabelOptions(options);
    }

    /** Show or hide edge labels (node labels stay) */
    setEdgeLabelsVisible(visible: boolean): void {
        this.renderer.setLabelOptions({ edges: visible });
    }

    /**
     * Show or hide all labels (node + edge).
     */
    setLabelsVisible(visible: boolean): void {
        this.renderer.setLabelsVisible(visible);
    }

    /** The backend drawing the graph: 'webgpu', 'webgl', or null before init() (or if none works) */
    getBackend(): 'webgpu' | 'webgl' | null {
        if (!this.renderer.isReady()) return null;
        return this.renderer instanceof GLRenderer ? 'webgl' : 'webgpu';
    }

    /**
     * Get current frames per second.
     */
    getFps(): number {
        return this.renderer.getFps();
    }

    // =========================================================
    // Highlight
    // =========================================================

    /** Hovered node slot (-1: none) */
    private hovered: number = -1;
    /** The app set a highlight itself: hover/selection don't touch it */
    private manualHighlight: boolean = false;

    /**
     * Highlight nodes (and edges), fading everything else. Without
     * `edges`, the edges between the given nodes are highlighted.
     * Replaces any highlight; clearHighlight() ends it.
     *
     * @example
     *   g.highlight(path.nodes, path.edges);
     */
    highlight(nodes: NodeRef | NodeRef[], edges?: EdgeRef | EdgeRef[]): void {
        this.manualHighlight = true;
        const slots = this.nodeSlots(nodes);
        this.renderer.setHighlight(slots, edges !== undefined ? this.edgeSlots(edges) : this.edgesAmong(slots));
    }

    /** Highlight nodes with their neighbors and the edges in between, fading everything else */
    highlightNeighbors(nodes: NodeRef | NodeRef[]): void {
        this.manualHighlight = true;
        this.highlightNeighborhood(this.nodeSlots(nodes));
    }

    /** End the highlight: everything is drawn normally again */
    clearHighlight(): void {
        this.manualHighlight = false;
        this.renderer.setHighlight([], []);
        this.autoHighlight();
    }

    /** Highlight what hover/selection call for (interaction.highlightNeighbors) */
    private autoHighlight(): void {
        if (this.manualHighlight || !this.options.interaction?.highlightNeighbors) return;
        if (this.hovered >= 0) this.highlightNeighborhood([this.hovered]);
        else this.highlightNeighborhood(this.controls.getSelectedNodes());
    }

    /** These nodes, their (visible) neighbors and the edges to them */
    private highlightNeighborhood(slots: Iterable<number>): void {
        const g = this.graph;
        const nodes = new Set<number>();
        const edges: number[] = [];
        for (const slot of slots) {
            if (!g.isNodeActive(slot)) continue;
            nodes.add(slot);
            for (const e of g.getNodeEdgeIds(slot)) {
                if (!g.isEdgeVisible(e)) continue;
                edges.push(e);
                const a = g.edgeIndices[e * 2], b = g.edgeIndices[e * 2 + 1];
                nodes.add(a === slot ? b : a);
            }
        }
        this.renderer.setHighlight(nodes, edges);
    }

    /** The edges whose both ends are among `slots` */
    private edgesAmong(slots: number[]): number[] {
        const g = this.graph;
        const set = new Set(slots);
        const edges: number[] = [];
        for (const slot of set) {
            for (const e of g.getNodeEdgeIds(slot)) {
                const a = g.edgeIndices[e * 2], b = g.edgeIndices[e * 2 + 1];
                // Each edge once: from its source's side
                if (a === slot && set.has(b)) edges.push(e);
            }
        }
        return edges;
    }

    // =========================================================
    // Selection
    // =========================================================

    /**
     * Enable or disable node selection.
     */
    setSelectionEnabled(enabled: boolean): void {
        this.controls.setSelectionEnabled(enabled);
        if (!enabled) {
            this.renderer.clearSelection();
            this.renderer.clearEdgeSelection();
        }
    }

    /**
     * Select nodes (replacing the selection, or adding to it with
     * `additive`). Fires `node:select` / `node:deselect` like clicks.
     */
    selectNodes(ids: NodeRef | NodeRef[], additive: boolean = false): void {
        this.controls.selectNodes(this.nodeSlots(ids), additive);
    }

    /** Select edges (replacing the selection, or adding to it) */
    selectEdges(ids: EdgeRef | EdgeRef[], additive: boolean = false): void {
        this.controls.selectEdges(this.edgeSlots(ids), additive);
    }

    /** Remove nodes and/or edges from the selection */
    deselect(nodes: NodeRef[] = [], edges: EdgeRef[] = []): void {
        this.controls.deselectNodes(this.nodeSlots(nodes));
        this.controls.deselectEdgeIds(this.edgeSlots(edges));
    }

    /** Deselect everything */
    clearSelection(): void {
        this.controls.clearSelection();
    }

    /** Ids of the selected nodes */
    getSelectedNodes(): NodeId[] {
        return [...this.controls.getSelectedNodes()].map(slot => this.graph.nodeHandle(slot));
    }

    /** Ids of the selected edges */
    getSelectedEdges(): EdgeId[] {
        return [...this.controls.getSelectedEdges()].map(slot => this.graph.edgeHandle(slot));
    }

    /** The slot of a node id or key, or -1 if there's no such node */
    private slotOfNode(ref: NodeRef): number {
        return typeof ref === 'string' ? this.graph.nodeSlotByKey(ref) : this.graph.nodeSlot(ref);
    }

    /** The slot of an edge id or key, or -1 if there's no such edge */
    private slotOfEdge(ref: EdgeRef): number {
        return typeof ref === 'string' ? this.graph.edgeSlotByKey(ref) : this.graph.edgeSlot(ref);
    }

    /** Slots of the current nodes among ids (stale ids are dropped) */
    private nodeSlots(ids: NodeRef | NodeRef[]): number[] {
        const slots: number[] = [];
        for (const id of Array.isArray(ids) ? ids : [ids]) {
            const slot = this.slotOfNode(id);
            if (slot >= 0) slots.push(slot);
        }
        return slots;
    }

    /** Slots of the current edges among ids (stale ids are dropped) */
    private edgeSlots(ids: EdgeRef | EdgeRef[]): number[] {
        const slots: number[] = [];
        for (const id of Array.isArray(ids) ? ids : [ids]) {
            const slot = this.slotOfEdge(id);
            if (slot >= 0) slots.push(slot);
        }
        return slots;
    }

    /** Give a node keyboard focus (a ring; arrow keys move it), or none (null) */
    setKeyboardFocus(id: NodeRef | null): void {
        this.controls.setFocus(id === null ? null : this.slotOfNode(id) >= 0 ? this.slotOfNode(id) : null);
    }

    /** The node with keyboard focus, if any */
    getKeyboardFocus(): NodeId | null {
        const slot = this.controls.getFocusedNode();
        return slot === null ? null : this.graph.nodeHandle(slot);
    }

    /**
     * Enable or disable multi-select (shift+click or always-on).
     */
    setMultiSelectEnabled(enabled: boolean): void {
        this.controls.setMultiSelectEnabled(enabled);
    }

    /**
     * Enable animated mode: live physics simulation that never auto-stops.
     * Dragging a node pins it while the rest of the graph reacts with
     * spring-like elasticity (vis.js-style "wobbly" physics).
     */
    setAnimated(enabled: boolean): void {
        this.autoLayoutPending = false;
        if (!this.layout) {
            // Create layout if not yet started
            this.layout = this.createLayout();
        }
        // The CPU layout drives animated mode: don't run both
        if (enabled) this.stopGPULayout();
        this.layout.setAnimated(enabled);
        this.controls.setAnimatedMode(enabled, this.dragPins);
    }

    /**
     * What dragging pins in animated mode: the current layout, except
     * that letting go doesn't unpin nodes pinned with pinNode()
     */
    private readonly dragPins: PinnableLayout = {
        pin: (slot) => this.pinInLayouts(slot),
        unpin: (slot) => { if (!this.pins.has(slot)) this.unpinInLayouts(slot); },
    };

    /** Pin a slot in the CPU and GPU layouts (whichever exist) */
    private pinInLayouts(slot: number): void {
        this.layout?.pin(slot);
        this.gpuLayout?.pin(slot);
    }

    private unpinInLayouts(slot: number): void {
        this.layout?.unpin(slot);
        this.gpuLayout?.unpin(slot);
    }

    /**
     * Pin a node: its position is fixed, physics won't move it.
     * Pins last until unpinned or the node is removed, across layout
     * restarts (and before any layout exists).
     */
    pinNode(nodeId: NodeRef): void {
        const slot = this.slotOfNode(nodeId);
        if (slot < 0) return;
        this.pins.add(slot);
        this.pinInLayouts(slot);
    }

    /**
     * Unpin a node: rejoin the physics simulation.
     */
    unpinNode(nodeId: NodeRef): void {
        const slot = this.slotOfNode(nodeId);
        if (slot < 0 || !this.pins.delete(slot)) return;
        this.unpinInLayouts(slot);
    }

    /** Whether a node is pinned */
    isPinned(nodeId: NodeRef): boolean {
        return this.pins.has(this.slotOfNode(nodeId));
    }

    /** Ids of the pinned nodes */
    getPinnedNodes(): NodeId[] {
        return [...this.pins].map(slot => this.graph.nodeHandle(slot));
    }

    // =========================================================
    // Events
    // =========================================================

    /**
     * Listen for graph/interaction events.
     *
     * @example
     *   g.on('node:click', (e) => console.log(e.target));
     */
    on<T = unknown>(type: GraphGPUEventType, handler: GraphGPUEventHandler<T>): void {
        this.controls.on(type, handler);
    }

    /**
     * Remove an event listener.
     */
    off<T = unknown>(type: GraphGPUEventType, handler: GraphGPUEventHandler<T>): void {
        this.controls.off(type, handler);
    }

    // =========================================================
    // Direct buffer access (for power users)
    // =========================================================

    /**
     * Get raw position buffer. Modify and call markDirty().
     */
    get positions(): Float32Array {
        return this.graph.positions;
    }

    /**
     * Get raw color buffer.
     */
    get colors(): Float32Array {
        return this.graph.colors;
    }

    /**
     * Mark node data as dirty (triggers GPU re-upload).
     */
    markDirty(): void {
        this.graph.dirtyNodes = true;
        this.graph.dirtyNodeAttributes = true; // colors/sizes may have been edited too
        this.graph.dirtyEdges = true;
        this.graph.invalidateEdges(); // edge buffers may have been edited too
    }

    /**
     * Request a redraw. Frames are only drawn when something changed;
     * call this after changing anything the library can't detect.
     */
    requestRender(): void {
        this.renderer.invalidate();
    }

    /**
     * Access the underlying Graph object.
     *
     * Graph methods work with slot indices (into the raw buffers), not
     * with the ids GraphGPU hands out: convert with
     * `graph.nodeSlot(id)` / `graph.nodeHandle(slot)` (and the edge
     * equivalents). They're the same until a removed slot is reused.
     */
    getGraph(): Graph {
        return this.graph;
    }

    // =========================================================
    // Lifecycle
    // =========================================================

    /**
     * Pause rendering.
     */
    pause(): void {
        this.renderer.stop();
    }

    /**
     * Resume rendering.
     */
    resume(): void {
        this.renderer.start();
    }

    /**
     * Destroy everything - GPU resources, event listeners, etc.
     */
    destroy(): void {
        this.endTransition();
        this.stopCamera();
        this.layout?.destroy();
        this.gpuLayout?.stop();
        this.gpuLayout?.destroy();
        this.gpuLayout = null;
        this.controls.destroy();
        this.renderer.destroy();
    }
}

/** `#rrggbb`, or `#rrggbbaa` when not opaque, from 3 or 4 channels (0-1) at `at` */
function hexColor(values: ArrayLike<number>, at: number, channels: 3 | 4): string {
    const hex = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, '0');
    const rgb = `#${hex(values[at])}${hex(values[at + 1])}${hex(values[at + 2])}`;
    return channels === 4 && values[at + 3] < 1 ? rgb + hex(values[at + 3]) : rgb;
}

/** Style attribute bits of node changes: those set (or, with `reset`, those set to null) */
function nodeBits(c: { color?: unknown; size?: unknown; shape?: unknown; icon?: unknown; image?: unknown; borderWidth?: unknown; borderColor?: unknown }, reset: boolean): number {
    const has = (v: unknown) => reset ? v === null : v !== undefined && v !== null;
    return (has(c.color) ? N_COLOR : 0) | (has(c.size) ? N_SIZE : 0) | (has(c.shape) ? N_SHAPE : 0) |
        (has(c.icon) ? N_ICON : 0) | (has(c.image) ? N_IMAGE : 0) |
        (has(c.borderWidth) ? N_BORDER_WIDTH : 0) | (has(c.borderColor) ? N_BORDER_COLOR : 0);
}

/** Style attribute bits of edge changes */
function edgeBits(c: { color?: unknown; width?: unknown; opacity?: unknown; dash?: unknown }, reset: boolean): number {
    const has = (v: unknown) => reset ? v === null : v !== undefined && v !== null;
    return (has(c.color) ? E_COLOR : 0) | (has(c.width) ? E_WIDTH : 0) | (has(c.opacity) ? E_OPACITY : 0) | (has(c.dash) ? E_DASH : 0);
}

// =========================================================
// Re-exports
// =========================================================

export { Graph } from './core/Graph.js';
export type { GraphRemovalListener } from './core/Graph.js';
export { Camera } from './core/Camera.js';
export { Renderer } from './core/Renderer.js';
export { BaseRenderer } from './core/BaseRenderer.js';
export { GLRenderer } from './core/GLRenderer.js';
export { ForceLayout } from './layout/ForceLayout.js';
export type { StabilizeOptions, LayoutGraph } from './layout/ForceLayout.js';
export { GPUForceLayout } from './layout/GPUForceLayout.js';
export type { GPUForceConfig, PositionTarget } from './layout/GPUForceLayout.js';
export { WorkerForceLayout } from './layout/WorkerForceLayout.js';
export type { WorkerLike } from './layout/WorkerForceLayout.js';
export type { ForceWorkerRequest, ForceWorkerFrame } from './layout/ForceWorker.js';
export { circularLayout, gridLayout } from './layout/StaticLayouts.js';
export type { StaticLayoutOptions } from './layout/StaticLayouts.js';
export { hierarchicalLayout, treeLayout, radialLayout, concentricLayout } from './layout/StructuredLayouts.js';
export type { StructuredLayoutOptions, LayoutDirection } from './layout/StructuredLayouts.js';
export { InteractionController } from './interaction/Controls.js';
export type { PinnableLayout } from './interaction/Controls.js';
export type { StyleRules, NodeRule, EdgeRule, NumberMapping, ColorMapping, PropertyRef } from './core/Styles.js';
export { TagColorMap, PALETTES } from './utils/palette.js';
export type { TagColorAssignment } from './utils/palette.js';
export { parseColor, idealForeground, darken, lighten } from './utils/color.js';
export type { RGBA } from './utils/color.js';
export type { GroupOptions } from './core/Groups.js';
export { parseEdgeList, parseGraphML, parseGEXF, toGraphML, GRAPH_DATA_VERSION } from './io/GraphData.js';
export type { GraphData, NodeData, EdgeData, EdgeListOptions, XMLGraphOptions } from './io/GraphData.js';
export * from './types/index.js';
