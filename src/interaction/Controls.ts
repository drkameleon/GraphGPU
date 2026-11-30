// ============================================================
// graphGPU - Interaction Controller
// ============================================================
// Handles pointer input (mouse, touch, pen) for pan, zoom,
// node/edge picking, dragging, and selection. Node picking goes
// through a spatial grid (rebuilt only when nodes change); edges
// are only picked when someone listens to edge events.
//
// Uses Pointer Events with pointer capture, so a drag keeps
// tracking (and ends properly) even when released outside
// the canvas.
// ============================================================

import type { NodeId, EdgeId, InteractionOptions, GraphGPUEvent, GraphGPUEventType, GraphGPUEventHandler } from '../types/index.js';
import type { Graph } from '../core/Graph.js';
import { Camera } from '../core/Camera.js';

/** A layout that can hold dragged nodes in place */
export interface PinnableLayout {
    pin(nodeId: number): void;
    unpin(nodeId: number): void;
}
import { NodeGrid, EdgeGrid } from './SpatialIndex.js';
import { offsetWithin } from '../utils/dom.js';
import { CURVE_SEGMENTS, curveControl, curvePoint, loopGeometry, loopPoint } from '../core/EdgeCurves.js';

interface DragState {
    active: boolean;
    pointerId: number;
    nodeId: NodeId | null;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    isPan: boolean;
    isBox: boolean;   // box selection (interaction.lasso + shift-drag)
    moved: boolean;
    /** Dragging a node of a multi-selection moves all of it: the others */
    group: NodeId[];
}

/** Movement (in canvas pixels) before a press counts as a drag */
const DRAG_THRESHOLD = 3;

/** A touch held this long (without moving) is a long press: a context menu, ms */
const LONG_PRESS_MS = 500;

/** Movement (in canvas pixels) that cancels a long press */
const LONG_PRESS_SLOP = 10;

/** Zoom speed per wheel pixel: one ~100px mouse notch ≈ 1.16× */
const WHEEL_ZOOM_SPEED = 0.0015;

/** Trackpad pinch (wheel + ctrlKey) sends much smaller deltas */
const PINCH_WHEEL_BOOST = 8;

/** Per-event zoom factor limits, against huge jumps */
const MAX_WHEEL_FACTOR = 2;

export class InteractionController {
    private canvas: HTMLCanvasElement;
    private graph: Graph;
    private camera: Camera;
    private opts: Required<InteractionOptions>;
    private nodeScale: number;

    // State
    private drag: DragState = {
        active: false,
        pointerId: -1,
        nodeId: null,
        startX: 0, startY: 0,
        lastX: 0, lastY: 0,
        isPan: false,
        isBox: false,
        moved: false,
        group: [],
    };

    /** Box selection rectangle (a DOM overlay while dragging) */
    private boxElement: HTMLDivElement | null = null;

    private hoveredNode: NodeId | null = null;
    private hoveredEdge: EdgeId | null = null;

    // Picking grid (rebuilt when nodes or node scale change)
    private grid = new NodeGrid();
    private gridVersion = -1;
    private gridVisibility = -1;
    private gridScale = -1;
    private selectedNodes: Set<NodeId> = new Set();
    private selectedEdges: Set<EdgeId> = new Set();

    /**
     * The DOM event being handled and its position (canvas pixels,
     * and canvas pixels per CSS pixel), so that every event emitted
     * meanwhile carries the pointer's position
     */
    private pointer: { event: Event; sx: number; sy: number; scale: number } | null = null;

    /** Active pointers (canvas coords), for pinch-zoom */
    private pointers = new Map<number, { x: number; y: number }>();
    private lastPinchDist: number = 0;

    // Event listeners
    private listeners = new Map<GraphGPUEventType, Set<GraphGPUEventHandler>>();

    // Bound handlers (for cleanup)
    private boundPointerDown: (e: PointerEvent) => void;
    private boundPointerMove: (e: PointerEvent) => void;
    private boundPointerUp: (e: PointerEvent) => void;
    private boundPointerCancel: (e: PointerEvent) => void;
    private boundPointerLeave: (e: PointerEvent) => void;
    private boundWheel: (e: WheelEvent) => void;
    private boundDblClick: (e: MouseEvent) => void;
    private boundContextMenu: (e: MouseEvent) => void;
    private boundKeyDown: (e: KeyboardEvent) => void;

    /** A touch being held, to become a long press */
    private longPress: { timer: ReturnType<typeof setTimeout>; pointerId: number; x: number; y: number; event: PointerEvent } | null = null;
    /** When the last long press fired (the browser may send its own contextmenu right after) */
    private longPressAt: number = -Infinity;

    constructor(
        canvas: HTMLCanvasElement,
        graph: Graph,
        camera: Camera,
        opts?: InteractionOptions,
        nodeScale?: number,
    ) {
        this.canvas = canvas;
        this.graph = graph;
        this.camera = camera;
        this.nodeScale = nodeScale ?? 6;

        this.opts = {
            pan: opts?.pan ?? true,
            zoom: opts?.zoom ?? true,
            zoomRange: opts?.zoomRange ?? [0.01, 100],
            dragNodes: opts?.dragNodes ?? true,
            hover: opts?.hover ?? true,
            selection: opts?.selection ?? true,
            multiSelect: opts?.multiSelect ?? true,
            lasso: opts?.lasso ?? false,
            hoverRing: opts?.hoverRing ?? true,
            highlightNeighbors: opts?.highlightNeighbors ?? false,
            keyboard: opts?.keyboard ?? true,
            ariaLabel: opts?.ariaLabel ?? 'Graph',
            gpuPicking: opts?.gpuPicking ?? 'auto',
        };

        // Bind handlers
        this.boundPointerDown = this.handle(this.onPointerDown);
        this.boundPointerMove = this.handle(this.onPointerMove);
        this.boundPointerUp = this.handle(this.onPointerUp);
        this.boundPointerCancel = this.handle(this.onPointerCancel);
        this.boundPointerLeave = this.handle(this.onPointerLeave);
        this.boundWheel = this.handle(this.onWheel);
        this.boundDblClick = this.handle(this.onDblClick);
        this.boundContextMenu = this.handle(this.onContextMenu);
        this.boundKeyDown = this.onKeyDown.bind(this);

        this.attach();
    }

    /** Attach event listeners to canvas */
    attach(): void {
        this.canvas.addEventListener('pointerdown', this.boundPointerDown);
        this.canvas.addEventListener('pointermove', this.boundPointerMove);
        this.canvas.addEventListener('pointerup', this.boundPointerUp);
        this.canvas.addEventListener('pointercancel', this.boundPointerCancel);
        this.canvas.addEventListener('pointerleave', this.boundPointerLeave);
        this.canvas.addEventListener('wheel', this.boundWheel, { passive: false });
        this.canvas.addEventListener('dblclick', this.boundDblClick);
        this.canvas.addEventListener('contextmenu', this.boundContextMenu);

        this.canvas.style.cursor = 'grab';
        // Prevent browser's default touch behaviors (scroll, zoom)
        this.canvas.style.touchAction = 'none';

        if (this.opts.keyboard) this.attachKeyboard();
    }

    /** Detach event listeners */
    detach(): void {
        this.canvas.removeEventListener('pointerdown', this.boundPointerDown);
        this.canvas.removeEventListener('pointermove', this.boundPointerMove);
        this.canvas.removeEventListener('pointerup', this.boundPointerUp);
        this.canvas.removeEventListener('pointercancel', this.boundPointerCancel);
        this.canvas.removeEventListener('pointerleave', this.boundPointerLeave);
        this.canvas.removeEventListener('wheel', this.boundWheel);
        this.canvas.removeEventListener('dblclick', this.boundDblClick);
        this.canvas.removeEventListener('contextmenu', this.boundContextMenu);
        this.cancelLongPress();
        this.canvas.removeEventListener('keydown', this.boundKeyDown);
        this.liveRegion?.remove();
        this.liveRegion = null;
    }

    /** Register an event handler */
    on<T = unknown>(type: GraphGPUEventType, handler: GraphGPUEventHandler<T>): void {
        if (!this.listeners.has(type)) {
            this.listeners.set(type, new Set());
        }
        this.listeners.get(type)!.add(handler as GraphGPUEventHandler);
    }

    /** Remove an event handler */
    off<T = unknown>(type: GraphGPUEventType, handler: GraphGPUEventHandler<T>): void {
        this.listeners.get(type)?.delete(handler as GraphGPUEventHandler);
    }

    /** Get currently selected nodes */
    getSelectedNodes(): Set<NodeId> {
        return new Set(this.selectedNodes);
    }

    /** Get currently selected edges */
    getSelectedEdges(): Set<EdgeId> {
        return new Set(this.selectedEdges);
    }

    /**
     * Select nodes, replacing the selection (nodes and edges) or adding
     * to it. Fires node:select / node:deselect as clicks do.
     */
    selectNodes(ids: Iterable<NodeId>, additive: boolean = false): void {
        const wanted = new Set<NodeId>();
        for (const id of ids) if (this.graph.isNodeActive(id)) wanted.add(id);
        if (!additive) {
            this.deselectEdges();
            for (const id of [...this.selectedNodes]) {
                if (wanted.has(id)) continue;
                this.selectedNodes.delete(id);
                this.emit('node:deselect', this.graph.getNode(id));
            }
        }
        for (const id of wanted) {
            if (this.selectedNodes.has(id)) continue;
            this.selectedNodes.add(id);
            this.emit('node:select', this.graph.getNode(id));
        }
    }

    /** Select edges, replacing the selection or adding to it */
    selectEdges(ids: Iterable<EdgeId>, additive: boolean = false): void {
        const wanted = new Set<EdgeId>();
        for (const id of ids) if (this.graph.isEdgeActive(id)) wanted.add(id);
        if (!additive) {
            this.deselectNodes([...this.selectedNodes]);
            for (const id of [...this.selectedEdges]) {
                if (wanted.has(id)) continue;
                this.selectedEdges.delete(id);
                this.emit('edge:deselect', this.graph.getEdge(id) ?? { id });
            }
        }
        for (const id of wanted) {
            if (this.selectedEdges.has(id)) continue;
            this.selectedEdges.add(id);
            this.emit('edge:select', this.graph.getEdge(id));
        }
    }

    /** Remove nodes from the selection */
    deselectNodes(ids: Iterable<NodeId>): void {
        for (const id of ids) {
            if (this.selectedNodes.delete(id)) this.emit('node:deselect', this.graph.getNode(id));
        }
    }

    /** Remove edges from the selection */
    deselectEdgeIds(ids: Iterable<EdgeId>): void {
        for (const id of ids) {
            if (this.selectedEdges.delete(id)) this.emit('edge:deselect', this.graph.getEdge(id) ?? { id });
        }
    }

    /** Deselect everything */
    clearSelection(): void {
        this.deselectNodes([...this.selectedNodes]);
        this.deselectEdges();
    }

    /**
     * Drop nodes/edges that are about to be removed from the graph:
     * deselect them (with events), stop hovering or dragging them.
     * Call before removing, while they can still be looked up.
     */
    forget(nodes: Iterable<NodeId>, edges: Iterable<EdgeId>): void {
        for (const id of nodes) {
            if (this.drag.active && this.drag.nodeId === id) this.cancelDrag();
            if (this.focusedNode === id) this.setFocus(null, false);
            // Dragged along with the selection: not anymore (its slot may get reused)
            const k = this.drag.group.indexOf(id);
            if (k >= 0) {
                this.drag.group.splice(k, 1);
                this.pinTarget?.unpin(id);
            }
            if (this.hoveredNode === id) this.updateHover(null);
            if (this.selectedNodes.delete(id)) this.emit('node:deselect', this.graph.getNode(id));
        }
        for (const id of edges) {
            if (this.hoveredEdge === id) this.updateEdgeHover(null);
            if (this.selectedEdges.delete(id)) this.emit('edge:deselect', this.graph.getEdge(id) ?? { id });
        }
    }

    /** forget() everything (the graph is being cleared) */
    forgetAll(): void {
        const nodes = [...this.selectedNodes];
        if (this.hoveredNode !== null) nodes.push(this.hoveredNode);
        if (this.drag.nodeId !== null) nodes.push(this.drag.nodeId);
        const edges = [...this.selectedEdges];
        if (this.hoveredEdge !== null) edges.push(this.hoveredEdge);
        this.forget(nodes, edges);
    }

    /** Toggle selection on/off */
    setSelectionEnabled(enabled: boolean): void {
        this.opts.selection = enabled;
        if (!enabled) {
            this.selectedNodes.clear();
            this.selectedEdges.clear();
        }
    }

    // Multi-select always active (without needing shift)
    private alwaysMultiSelect: boolean = false;

    // Animated mode: layout ref for pin/unpin during drag
    private animatedMode: boolean = false;
    private animatedLayout: PinnableLayout | null = null;

    /** Toggle multi-select always-on mode */
    setMultiSelectEnabled(enabled: boolean): void {
        this.alwaysMultiSelect = enabled;
    }

    /** Set animated mode + provide layout reference for pin/unpin */
    setAnimatedMode(enabled: boolean, layout: PinnableLayout | null): void {
        this.animatedMode = enabled;
        this.animatedLayout = layout;
    }

    /** Pins dragged nodes in any mode (so a running layout doesn't fight the cursor) */
    private dragPinTarget: PinnableLayout | null = null;

    /** Pin dragged nodes here while they're dragged, animated mode or not */
    setDragPins(target: PinnableLayout | null): void {
        this.dragPinTarget = target;
    }

    private get pinTarget(): PinnableLayout | null {
        return this.dragPinTarget ?? (this.animatedMode ? this.animatedLayout : null);
    }

    private edgeWidth = 0; // CSS px, 0 = scale with nodes

    /** Fixed edge width in CSS pixels (must match the renderer's, for edge picking) */
    setEdgeWidth(width: number): void {
        this.edgeWidth = Math.max(0, width);
    }

    /** Update node scale (must match the renderer's, for hit testing) */
    setNodeScale(scale: number): void {
        this.nodeScale = scale;
    }

    /** Get currently hovered node */
    getHoveredNode(): NodeId | null {
        return this.hoveredNode;
    }

    // =========================================================
    // Hit testing
    // =========================================================

    /** Find the node at screen position (closest one if several) */
    hitTest(screenX: number, screenY: number): NodeId | null {
        // World-space hit radius matching shader: size * nodeScale * 0.01, +20% forgiveness
        const radiusScale = this.nodeScale * 0.01 * 1.2;
        if (this.gridVersion !== this.graph.nodesVersion || this.gridScale !== radiusScale ||
            this.gridVisibility !== this.graph.visibilityVersion) {
            this.grid.build(this.graph, radiusScale);
            this.gridVersion = this.graph.nodesVersion;
            this.gridVisibility = this.graph.visibilityVersion;
            this.gridScale = radiusScale;
        }
        const [wx, wy] = this.camera.screenToWorld(screenX, screenY);
        // Nodes are drawn within on-screen size limits: so are their hit
        // circles (CSS px → canvas px → world; +20% like the radius)
        if (this.minNodeSize === 0 && this.maxNodeSize === 0) return this.grid.query(wx, wy);
        const worldPerCss = this.camera.worldPerPixel() * this.pixelRatio() * 1.2;
        return this.grid.query(wx, wy, this.minNodeSize * worldPerCss,
            this.maxNodeSize > 0 ? this.maxNodeSize * worldPerCss : Infinity);
    }

    /** On-screen node radius limits, CSS px (0: none; must match the renderer's) */
    private minNodeSize = 0;
    private maxNodeSize = 0;
    /** Canvas pixels per CSS pixel (the renderer's; it follows devicePixelRatio) */
    private pixelRatio: () => number = () => this.pixelScale();

    setNodeSizeLimits(min: number, max: number, pixelRatio?: () => number): void {
        this.minNodeSize = Math.max(0, min);
        this.maxNodeSize = Math.max(0, max);
        if (pixelRatio) this.pixelRatio = pixelRatio;
    }

    /**
     * Find the edge at screen position (closest one within its drawn
     * width plus a few pixels), or null.
     */
    hitTestEdge(screenX: number, screenY: number): EdgeId | null {
        const [wx, wy] = this.camera.screenToWorld(screenX, screenY);
        const [, wy1] = this.camera.screenToWorld(screenX, screenY + 1);
        const worldPerPx = Math.abs(wy1 - wy);

        // Same width as the edge shader (half-width ≥ 1.25px, or the fixed
        // edgeWidth in CSS px), + 3px slack
        const rect = this.canvas.getBoundingClientRect();
        const pxRatio = rect.width > 0 ? this.canvas.width / rect.width : 1;
        const halfWidth = this.edgeWidth > 0
            ? this.edgeWidth * 0.5 * pxRatio * worldPerPx
            : Math.max(1.25 * worldPerPx, this.nodeScale * 0.01);
        const graph = this.graph;
        const slack = 3 * worldPerPx;
        // Edges with their own width are picked by it (the widest one
        // set decides the quick reject)
        const ownHalf = (e: number) => graph.edgeWidthOf(e) * 0.5 * pxRatio * worldPerPx;
        const maxHalf = Math.max(halfWidth, graph.maxEdgeWidth * 0.5 * pxRatio * worldPerPx);
        const tolerance = maxHalf + slack;

        const pos = graph.positions;
        const idx = graph.edgeIndices;
        const lanes = graph.edgeLanes();
        const baseWidth = this.nodeScale * 0.01;
        let best: EdgeId | null = null;
        let bestDist = tolerance;

        // Only the edges near the point (an index, rebuilt when edges or nodes changed)
        const candidates = this.edgeCandidates(wx, wy, tolerance, baseWidth);
        for (let k = 0; k < candidates.count; k++) {
            const e = candidates.ids[k];
            const a = idx[e * 2], b = idx[e * 2 + 1];

            const ax = pos[a * 2], ay = pos[a * 2 + 1];
            const bx = pos[b * 2], by = pos[b * 2 + 1];
            const lane = lanes[e];
            let dist: number;
            if (a === b) {
                // Self-loop: the arc of its circle outside the node
                const loop = loopGeometry(ax, ay, graph.sizes[a] * baseWidth, baseWidth, lane);
                if (Math.abs(wx - loop.cx) > loop.radius + tolerance || Math.abs(wy - loop.cy) > loop.radius + tolerance) continue;
                dist = this.distanceToCurve(wx, wy, (t, out) => loopPoint(loop, t, out));
            } else if (lane > 0) {
                // Curved: the curve lies within the triangle of its control points
                const [cx, cy] = curveControl(ax, ay, bx, by, a, b, lane);
                if (wx < Math.min(ax, bx, cx) - tolerance || wx > Math.max(ax, bx, cx) + tolerance ||
                    wy < Math.min(ay, by, cy) - tolerance || wy > Math.max(ay, by, cy) + tolerance) continue;
                dist = this.distanceToCurve(wx, wy, (t, out) => curvePoint(ax, ay, bx, by, cx, cy, t, out));
            } else {
                // Quick reject on the segment's bounding box
                if (wx < Math.min(ax, bx) - tolerance || wx > Math.max(ax, bx) + tolerance ||
                    wy < Math.min(ay, by) - tolerance || wy > Math.max(ay, by) + tolerance) continue;
                dist = distanceToSegment(wx, wy, ax, ay, bx, by);
            }
            // Within its own width (if it has one), or the common one
            const own = graph.hasEdgeWidths ? ownHalf(e) : 0;
            if (dist > (own > 0 ? own : halfWidth) + slack) continue;
            // (ties: the lowest id, whatever order the candidates come in)
            if (dist < bestDist || (dist === bestDist && best !== null && e < best)) {
                bestDist = dist;
                best = e;
            }
        }
        return best;
    }

    private edgeGrid = new EdgeGrid();
    /** What the edge index was built from: nodes, edges, visibility, node scale */
    private edgeGridKey: [number, number, number, number] = [-1, -1, -1, -1];
    private edgeCandidateIds: Int32Array = new Int32Array(0);

    /** Edges whose boxes come within `tolerance` of a world point */
    private edgeCandidates(x: number, y: number, tolerance: number, baseWidth: number): { ids: Int32Array; count: number } {
        const g = this.graph;
        const key = this.edgeGridKey;
        if (key[0] !== g.nodesVersion || key[1] !== g.structureVersion || key[2] !== g.visibilityVersion || key[3] !== baseWidth) {
            this.edgeGrid.build(g, baseWidth);
            key[0] = g.nodesVersion; key[1] = g.structureVersion; key[2] = g.visibilityVersion; key[3] = baseWidth;
        }
        if (this.edgeCandidateIds.length < g.edgeSlots) this.edgeCandidateIds = new Int32Array(g.edgeSlots * 2);
        const count = this.edgeGrid.near(x, y, tolerance, this.edgeCandidateIds);
        return { ids: this.edgeCandidateIds, count };
    }

    private curvePt: [number, number] = [0, 0];

    /** Distance to a curve, as drawn: CURVE_SEGMENTS straight segments */
    private distanceToCurve(x: number, y: number, at: (t: number, out: [number, number]) => [number, number]): number {
        const p = this.curvePt;
        at(0, p);
        let px = p[0], py = p[1];
        let min = Infinity;
        for (let i = 1; i <= CURVE_SEGMENTS; i++) {
            at(i / CURVE_SEGMENTS, p);
            min = Math.min(min, distanceToSegment(x, y, px, py, p[0], p[1]));
            px = p[0];
            py = p[1];
        }
        return min;
    }

    /** Whether anyone listens to an event */
    listens(type: GraphGPUEventType): boolean {
        return (this.listeners.get(type)?.size ?? 0) > 0;
    }

    /** Edge picking on click: for selection, or edge click listeners */
    private wantsEdgeClicks(): boolean {
        return this.opts.selection || this.listens('edge:click');
    }

    /** Edge picking on hover only runs when someone listens to it */
    private wantsEdgeHover(): boolean {
        return this.listens('edge:hover') || this.listens('edge:hoverout');
    }

    // =========================================================
    // Pointer handlers
    // =========================================================

    /**
     * Event position in canvas pixels. The scale comes from the canvas
     * itself (backing size / CSS size), so it always matches what the
     * renderer draws, whatever pixel ratio was configured.
     */
    private getCanvasCoords(e: MouseEvent): [number, number] {
        const rect = this.canvas.getBoundingClientRect();
        const scaleX = rect.width > 0 ? this.canvas.width / rect.width : 1;
        const scaleY = rect.height > 0 ? this.canvas.height / rect.height : 1;
        const sx = (e.clientX - rect.left) * scaleX;
        const sy = (e.clientY - rect.top) * scaleY;
        // Events emitted while handling this one are at this position
        this.pointer = { event: e, sx, sy, scale: scaleX };
        return [sx, sy];
    }

    /** Handle a DOM event: events emitted meanwhile carry its position */
    private handle<E extends Event>(handler: (e: E) => void): (e: E) => void {
        return (e: E) => {
            try {
                handler.call(this, e);
            } finally {
                this.pointer = null;
            }
        };
    }

    private onPointerDown(e: PointerEvent): void {
        // Only the primary (left) mouse button; touch & pen report 0 too
        if (e.button !== 0) return;
        e.preventDefault();

        const [sx, sy] = this.getCanvasCoords(e);
        this.pointers.set(e.pointerId, { x: sx, y: sy });

        // Keep receiving this pointer's events outside the canvas
        try {
            this.canvas.setPointerCapture(e.pointerId);
        } catch {
            // Synthetic events have no active pointer to capture
        }

        if (this.pointers.size === 2) {
            // Second finger: switch to pinch-zoom, cancel any drag
            this.lastPinchDist = this.pinchDistance();
            this.cancelLongPress();
            this.cancelDrag();
            return;
        }
        if (this.pointers.size > 2) return;

        // Touch has no right button: holding still opens context menus
        if (e.pointerType === 'touch' && this.wantsContextMenus()) {
            this.cancelLongPress();
            this.longPress = {
                timer: setTimeout(() => this.onLongPress(), LONG_PRESS_MS),
                pointerId: e.pointerId, x: sx, y: sy, event: e,
            };
        }

        const hitNode = this.opts.dragNodes ? this.hitTest(sx, sy) : null;

        this.drag.active = true;
        this.drag.pointerId = e.pointerId;
        this.drag.startX = sx;
        this.drag.startY = sy;
        this.drag.lastX = sx;
        this.drag.lastY = sy;
        this.drag.moved = false;

        if (hitNode !== null) {
            this.drag.nodeId = hitNode;
            this.drag.isPan = false;
            // Grabbing a node of a multi-selection drags all of it
            this.drag.group = this.selectedNodes.size > 1 && this.selectedNodes.has(hitNode)
                ? [...this.selectedNodes].filter((id) => id !== hitNode && this.graph.isNodeVisible(id))
                : [];
            // Pin the dragged node(s) so physics doesn't fight the cursor
            this.pinTarget?.pin(hitNode);
            for (const id of this.drag.group) this.pinTarget?.pin(id);
            // Don't change cursor yet - keep pointer until movement starts
        } else if (this.opts.lasso && this.opts.selection && e.shiftKey) {
            this.drag.nodeId = null;
            this.drag.isPan = false;
            this.drag.isBox = true;
        } else {
            this.drag.nodeId = null;
            this.drag.isPan = true;
        }
    }

    private onPointerMove(e: PointerEvent): void {
        const [sx, sy] = this.getCanvasCoords(e);
        this.pointerOutside = false;

        if (this.pointers.has(e.pointerId)) {
            this.pointers.set(e.pointerId, { x: sx, y: sy });
        }

        // Pinch-zoom
        if (this.pointers.size === 2) {
            if (this.opts.zoom) this.onPinch();
            return;
        }

        const lp = this.longPress;
        if (lp && lp.pointerId === e.pointerId && Math.hypot(sx - lp.x, sy - lp.y) > LONG_PRESS_SLOP) {
            this.cancelLongPress();
        }

        if (this.drag.active && e.pointerId === this.drag.pointerId) {
            this.onDrag(sx, sy);
        } else if (!this.drag.active && this.opts.hover && e.pointerType !== 'touch') {
            // Positions only current on the GPU (GPU layout): ask it
            if (this.asyncPick && this.useAsyncPick?.()) {
                this.hoverAsync(sx, sy, e);
                return;
            }
            const node = this.hitTest(sx, sy);
            this.updateHover(node);
            // Edges under nodes don't count
            this.updateEdgeHover(node === null && this.wantsEdgeHover() ? this.hitTestEdge(sx, sy) : null);
        }
    }

    private onPointerUp(e: PointerEvent): void {
        this.getCanvasCoords(e);
        this.cancelLongPress();
        this.releasePointer(e);

        if (!this.drag.active || e.pointerId !== this.drag.pointerId) return;

        if (this.drag.isBox && this.drag.moved) {
            this.selectInBox(e);
            this.resetDrag();
            return;
        }

        const isClick = !this.drag.moved;

        if (this.drag.nodeId !== null) {
            const id = this.drag.nodeId;
            this.unpinDragged();
            if (this.drag.moved) {
                this.emit('node:dragend', this.graph.getNode(id), e);
            }

            // Selection happens on release (click without drag)
            if (isClick && this.opts.selection) {
                const isMulti = this.alwaysMultiSelect || e.shiftKey || e.metaKey || e.ctrlKey;

                if (isMulti) {
                    if (this.selectedNodes.has(id)) {
                        this.selectedNodes.delete(id);
                        this.emit('node:deselect', this.graph.getNode(id), e);
                    } else {
                        this.selectedNodes.add(id);
                        this.emit('node:select', this.graph.getNode(id), e);
                    }
                } else {
                    // Deselect all others (edges too)
                    this.deselectEdges(e);
                    for (const prev of this.selectedNodes) {
                        if (prev !== id) this.emit('node:deselect', this.graph.getNode(prev), e);
                    }
                    this.selectedNodes.clear();
                    this.selectedNodes.add(id);
                    this.emit('node:select', this.graph.getNode(id), e);
                }
            }

            if (isClick) this.emit('node:click', this.graph.getNode(id), e);
        } else if (isClick) {
            // Clicked away from nodes - deselect all
            if (this.opts.selection) {
                for (const id of this.selectedNodes) {
                    this.emit('node:deselect', this.graph.getNode(id), e);
                }
                this.selectedNodes.clear();
            }
            const edge = this.wantsEdgeClicks() ? this.hitTestEdge(this.drag.startX, this.drag.startY) : null;
            if (edge !== null && this.opts.selection) this.selectEdge(edge, this.alwaysMultiSelect || e.shiftKey || e.metaKey || e.ctrlKey, e);
            else if (this.opts.selection) this.deselectEdges(e);
            if (edge !== null) this.emit('edge:click', this.graph.getEdge(edge), e);
            else this.emit('canvas:click', null, e);
        }

        this.resetDrag();
    }

    private onPointerCancel(e: PointerEvent): void {
        this.getCanvasCoords(e);
        this.cancelLongPress();
        this.releasePointer(e);
        if (this.drag.active && e.pointerId === this.drag.pointerId) {
            this.cancelDrag();
        }
    }

    /** The pointer left the canvas (pending GPU hovers are dropped) */
    private pointerOutside = false;

    private onPointerLeave(e: PointerEvent): void {
        this.getCanvasCoords(e);
        this.pointerOutside = true;
        this.hoverPending = null;
        // Captured pointers keep reporting; only clear plain hover
        if (!this.drag.active && e.pointerType !== 'touch') {
            this.updateHover(null);
            this.updateEdgeHover(null);
        }
    }

    // =========================================================
    // Gestures
    // =========================================================

    private onDrag(sx: number, sy: number): void {
        const dx = sx - this.drag.lastX;
        const dy = sy - this.drag.lastY;

        if (!this.drag.moved &&
            (Math.abs(sx - this.drag.startX) > DRAG_THRESHOLD ||
             Math.abs(sy - this.drag.startY) > DRAG_THRESHOLD)) {
            this.drag.moved = true;
            if (this.drag.nodeId !== null) {
                this.emit('node:dragstart', this.graph.getNode(this.drag.nodeId));
            }
        }

        if (this.drag.isBox) {
            if (this.drag.moved) this.updateBox(sx, sy);
        } else if (this.drag.isPan && this.opts.pan) {
            if (this.drag.moved) this.canvas.style.cursor = 'grabbing';
            this.camera.pan(dx, dy);
            this.emit('canvas:pan', this.camera.getState());
        } else if (this.drag.nodeId !== null && this.opts.dragNodes && this.drag.moved) {
            this.canvas.style.cursor = 'grabbing';
            // Move node in world space
            const [wx1, wy1] = this.camera.screenToWorld(this.drag.lastX, this.drag.lastY);
            const [wx2, wy2] = this.camera.screenToWorld(sx, sy);
            const id = this.drag.nodeId;
            const pos = this.graph.positions;
            const dx = wx2 - wx1, dy = wy2 - wy1;
            this.graph.setNodePosition(id, pos[id * 2] + dx, pos[id * 2 + 1] + dy);
            // The rest of the selection keeps its arrangement
            for (const other of this.drag.group) {
                if (this.graph.isNodeActive(other)) {
                    this.graph.setNodePosition(other, pos[other * 2] + dx, pos[other * 2 + 1] + dy);
                }
            }

            this.emit('node:drag', this.graph.getNode(id));
        }

        this.drag.lastX = sx;
        this.drag.lastY = sy;
    }

    private onPinch(): void {
        const dist = this.pinchDistance();
        if (this.lastPinchDist > 0) {
            const [a, b] = [...this.pointers.values()];
            // Zoom by the change in finger distance, toward their midpoint
            this.camera.zoomBy(dist / this.lastPinchDist, (a.x + b.x) / 2, (a.y + b.y) / 2);
            if (this.pointer) {
                this.pointer.sx = (a.x + b.x) / 2;
                this.pointer.sy = (a.y + b.y) / 2;
            }
            this.emit('canvas:zoom', this.camera.getState());
        }
        this.lastPinchDist = dist;
    }

    private pinchDistance(): number {
        const [a, b] = [...this.pointers.values()];
        return Math.hypot(b.x - a.x, b.y - a.y);
    }

    private updateHover(hitNode: NodeId | null): void {
        if (hitNode === this.hoveredNode) return;

        if (this.hoveredNode !== null) {
            this.emit('node:hoverout', this.graph.getNode(this.hoveredNode));
        }
        this.hoveredNode = hitNode;
        if (hitNode !== null) {
            this.emit('node:hover', this.graph.getNode(hitNode));
            this.canvas.style.cursor = 'pointer';
        } else {
            this.canvas.style.cursor = 'grab';
        }
    }

    /** Select an edge: alone, or toggled into the selection (multi) */
    private selectEdge(edge: EdgeId, multi: boolean, e: Event): void {
        if (multi) {
            if (this.selectedEdges.delete(edge)) {
                this.emit('edge:deselect', this.graph.getEdge(edge), e);
            } else {
                this.selectedEdges.add(edge);
                this.emit('edge:select', this.graph.getEdge(edge), e);
            }
            return;
        }
        for (const other of [...this.selectedEdges]) {
            if (other !== edge) {
                this.selectedEdges.delete(other);
                this.emit('edge:deselect', this.graph.getEdge(other) ?? { id: other }, e);
            }
        }
        if (!this.selectedEdges.has(edge)) {
            this.selectedEdges.add(edge);
            this.emit('edge:select', this.graph.getEdge(edge), e);
        }
    }

    private deselectEdges(e?: Event): void {
        for (const edge of [...this.selectedEdges]) {
            this.selectedEdges.delete(edge);
            this.emit('edge:deselect', this.graph.getEdge(edge) ?? { id: edge }, e);
        }
    }

    private updateEdgeHover(edge: EdgeId | null): void {
        if (edge === this.hoveredEdge) return;
        if (this.hoveredEdge !== null) {
            this.emit('edge:hoverout', this.graph.getEdge(this.hoveredEdge));
        }
        this.hoveredEdge = edge;
        if (edge !== null) {
            this.emit('edge:hover', this.graph.getEdge(edge));
            this.canvas.style.cursor = 'pointer';
        } else if (this.hoveredNode === null) {
            this.canvas.style.cursor = 'grab';
        }
    }

    private releasePointer(e: PointerEvent): void {
        this.pointers.delete(e.pointerId);
        if (this.pointers.size < 2) this.lastPinchDist = 0;
        try {
            if (this.canvas.hasPointerCapture(e.pointerId)) {
                this.canvas.releasePointerCapture(e.pointerId);
            }
        } catch {
            // Already released
        }
    }

    /** Abort a drag without click/select semantics */
    private cancelDrag(): void {
        if (!this.drag.active) return;
        if (this.drag.nodeId !== null) {
            const id = this.drag.nodeId;
            this.unpinDragged();
            if (this.drag.moved) this.emit('node:dragend', this.graph.getNode(id));
        }
        this.resetDrag();
    }

    // =========================================================
    // Box selection
    // =========================================================

    /** Canvas pixels per CSS pixel */
    private pixelScale(): number {
        const rect = this.canvas.getBoundingClientRect();
        return rect.width > 0 ? this.canvas.width / rect.width : 1;
    }

    private updateBox(sx: number, sy: number): void {
        if (!this.boxElement) {
            const box = document.createElement('div');
            box.style.cssText =
                'position:absolute;pointer-events:none;z-index:3;box-sizing:border-box;' +
                'border:1px solid rgba(100,140,255,0.9);background:rgba(100,140,255,0.15);';
            (this.canvas.parentElement ?? document.body).appendChild(box);
            this.boxElement = box;
        }
        const k = this.pixelScale();
        const box = this.boxElement.style;
        // Relative to where the canvas is in the box's container (not
        // offsetLeft/Top: those are from the offsetParent, maybe another element)
        const [left, top] = offsetWithin(this.canvas, this.boxElement.parentElement!);
        box.left = `${left + Math.min(this.drag.startX, sx) / k}px`;
        box.top = `${top + Math.min(this.drag.startY, sy) / k}px`;
        box.width = `${Math.abs(sx - this.drag.startX) / k}px`;
        box.height = `${Math.abs(sy - this.drag.startY) / k}px`;
    }

    private removeBox(): void {
        this.boxElement?.remove();
        this.boxElement = null;
    }

    /** Add every node whose center is inside the box to the selection */
    private selectInBox(e: PointerEvent): void {
        const [ax, ay] = this.camera.screenToWorld(this.drag.startX, this.drag.startY);
        const [bx, by] = this.camera.screenToWorld(this.drag.lastX, this.drag.lastY);
        const minX = Math.min(ax, bx), maxX = Math.max(ax, bx);
        const minY = Math.min(ay, by), maxY = Math.max(ay, by);
        // Positions only current on the GPU (GPU layout): ask it
        if (this.asyncBox && this.useAsyncPick?.()) {
            void this.asyncBox(minX, minY, maxX, maxY).then((ids) => {
                for (const id of ids) {
                    if (!this.graph.isNodeVisible(id) || this.selectedNodes.has(id)) continue;
                    this.selectedNodes.add(id);
                    this.emit('node:select', this.graph.getNode(id), e);
                }
            }, () => undefined);
            return;
        }
        const pos = this.graph.positions;
        for (let id = 0; id < this.graph.nodeSlots; id++) {
            if (!this.graph.isNodeVisible(id) || this.selectedNodes.has(id)) continue;
            const x = pos[id * 2], y = pos[id * 2 + 1];
            if (x < minX || x > maxX || y < minY || y > maxY) continue;
            this.selectedNodes.add(id);
            this.emit('node:select', this.graph.getNode(id), e);
        }
    }

    private unpinDragged(): void {
        // Unpin the node(s) so they rejoin physics
        if (this.drag.nodeId !== null) this.pinTarget?.unpin(this.drag.nodeId);
        for (const id of this.drag.group) this.pinTarget?.unpin(id);
    }

    private resetDrag(): void {
        this.removeBox();
        this.drag.isBox = false;
        this.drag.active = false;
        this.drag.pointerId = -1;
        this.drag.nodeId = null;
        this.drag.group = [];
        this.canvas.style.cursor = this.hoveredNode !== null ? 'pointer' : 'grab';
    }

    // =========================================================
    // Wheel & double click
    // =========================================================

    private onWheel(e: WheelEvent): void {
        if (!this.opts.zoom) return;
        e.preventDefault();

        // Normalize to pixels (some mice report lines or pages)
        let dy = e.deltaY;
        if (e.deltaMode === 1) dy *= 16;
        else if (e.deltaMode === 2) dy *= this.canvas.clientHeight || 800;
        if (e.ctrlKey) dy *= PINCH_WHEEL_BOOST;

        // Proportional to the scroll amount, so trackpads (many tiny
        // events) and mouse wheels (few big ones) zoom at similar speeds
        const factor = Math.min(
            MAX_WHEEL_FACTOR,
            Math.max(1 / MAX_WHEEL_FACTOR, Math.exp(-dy * WHEEL_ZOOM_SPEED)),
        );

        const [sx, sy] = this.getCanvasCoords(e);
        this.camera.zoomBy(factor, sx, sy);
        this.emit('canvas:zoom', this.camera.getState());
    }

    private onDblClick(e: MouseEvent): void {
        const [sx, sy] = this.getCanvasCoords(e);
        const hitNode = this.hitTest(sx, sy);
        if (hitNode !== null) {
            this.emit('node:dblclick', this.graph.getNode(hitNode), e);
            return;
        }
        // Edges are only picked if someone wants to know
        const edge = this.listens('edge:dblclick') ? this.hitTestEdge(sx, sy) : null;
        if (edge !== null) this.emit('edge:dblclick', this.graph.getEdge(edge), e);
        else this.emit('canvas:dblclick', null, e);
    }

    // =========================================================
    // Context menus (right click, long press)
    // =========================================================

    private wantsContextMenus(): boolean {
        return this.listens('node:contextmenu') || this.listens('edge:contextmenu') || this.listens('canvas:contextmenu');
    }

    /**
     * Emit the context menu event for whatever is at (sx, sy). The
     * browser's own menu is suppressed only if someone listens to it.
     */
    private contextMenuAt(sx: number, sy: number, e: Event): void {
        const node = this.hitTest(sx, sy);
        const edge = node === null && this.listens('edge:contextmenu') ? this.hitTestEdge(sx, sy) : null;
        const type: GraphGPUEventType = node !== null ? 'node:contextmenu'
            : edge !== null ? 'edge:contextmenu' : 'canvas:contextmenu';
        if (!this.listens(type)) return;
        e.preventDefault();
        this.emit(type, node !== null ? this.graph.getNode(node) : edge !== null ? this.graph.getEdge(edge) : null, e);
    }

    private onContextMenu(e: MouseEvent): void {
        // Right after a long press: the browser's version of the same thing
        if (performance.now() - this.longPressAt < 1000) {
            e.preventDefault();
            return;
        }
        const [sx, sy] = this.getCanvasCoords(e);
        // The browser's long press came first: it's the context menu
        if (this.longPress) {
            this.cancelLongPress();
            this.longPressAt = performance.now();
            this.cancelDrag();
        }
        this.contextMenuAt(sx, sy, e);
    }

    /** A touch held still long enough */
    private onLongPress(): void {
        const lp = this.longPress;
        this.longPress = null;
        if (!lp) return;
        this.longPressAt = performance.now();
        // It's not a click, drag or pan anymore
        this.cancelDrag();
        this.pointer = { event: lp.event, sx: lp.x, sy: lp.y, scale: this.pixelScale() };
        try {
            this.contextMenuAt(lp.x, lp.y, lp.event);
        } finally {
            this.pointer = null;
        }
    }

    private cancelLongPress(): void {
        if (!this.longPress) return;
        clearTimeout(this.longPress.timer);
        this.longPress = null;
    }

    // =========================================================
    // GPU picking (hover)
    // =========================================================

    /** Pick on the GPU (set by the owner): exactly what's drawn, from the GPU's positions */
    asyncPick?: (x: number, y: number) => Promise<{ type: 'node' | 'edge'; slot: number } | null>;
    /** Box selection on the GPU (set by the owner): visible nodes with centers in a world box */
    asyncBox?: (minX: number, minY: number, maxX: number, maxY: number) => Promise<number[]>;
    /** Whether hover and box selection go through the GPU right now (e.g. while the GPU layout runs) */
    useAsyncPick?: () => boolean;

    /** The latest hover point waiting for a pick (one pick in flight at a time) */
    private hoverPending: { sx: number; sy: number; event: PointerEvent; scale: number } | null = null;
    private hoverPicking = false;

    private hoverAsync(sx: number, sy: number, event: PointerEvent): void {
        this.hoverPending = { sx, sy, event, scale: this.pointer?.scale ?? 1 };
        if (this.hoverPicking) return;
        this.hoverPicking = true;
        void (async () => {
            while (this.hoverPending) {
                const point = this.hoverPending;
                this.hoverPending = null;
                const hit = await this.asyncPick!(point.sx, point.sy).catch(() => null);
                // Moved on (a drag started, the pointer left): don't hover
                if (this.drag.active || this.pointerOutside) continue;
                this.pointer = point;
                try {
                    this.updateHover(hit?.type === 'node' && this.graph.isNodeVisible(hit.slot) ? hit.slot : null);
                    this.updateEdgeHover(hit?.type === 'edge' && this.wantsEdgeHover() && this.graph.isEdgeActive(hit.slot) ? hit.slot : null);
                } finally {
                    this.pointer = null;
                }
            }
            this.hoverPicking = false;
        })();
    }

    // =========================================================
    // Keyboard & accessibility
    // =========================================================

    /** The node with keyboard focus (a ring; arrows move it) */
    private focusedNode: NodeId | null = null;
    /** Polite announcements for screen readers (focus, selection) */
    private liveRegion: HTMLDivElement | null = null;

    /** Fit the view (the 0 key): set by the owner */
    onFit?: () => void;
    /** How a node is announced: set by the owner (default: its name and tag) */
    describeNode?: (id: NodeId) => string;

    private attachKeyboard(): void {
        const c = this.canvas;
        if (!c.hasAttribute('tabindex')) c.tabIndex = 0;
        if (!c.hasAttribute('role')) c.setAttribute('role', 'application');
        if (!c.hasAttribute('aria-label')) c.setAttribute('aria-label', this.opts.ariaLabel);
        if (!c.hasAttribute('aria-roledescription')) c.setAttribute('aria-roledescription', 'graph');
        c.addEventListener('keydown', this.boundKeyDown);
        // Visually hidden, read out when it changes
        const live = document.createElement('div');
        live.setAttribute('aria-live', 'polite');
        live.setAttribute('role', 'status');
        live.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;';
        (c.parentElement ?? document.body).appendChild(live);
        this.liveRegion = live;
    }

    /** Read something out (screen readers) */
    announce(text: string): void {
        if (this.liveRegion) this.liveRegion.textContent = text;
    }

    getFocusedNode(): NodeId | null {
        return this.focusedNode;
    }

    /** Give a node keyboard focus (null: none); brings it into view */
    setFocus(id: NodeId | null, announce: boolean = true): void {
        if (id !== null && !this.graph.isNodeVisible(id)) return;
        if (id === this.focusedNode) return;
        this.focusedNode = id;
        this.emit('node:focus', id === null ? null : this.graph.getNode(id));
        if (id === null) return;
        // Off screen: center on it
        const [sx, sy] = this.camera.worldToScreen(this.graph.positions[id * 2], this.graph.positions[id * 2 + 1]);
        if (sx < 0 || sy < 0 || sx > this.canvas.width || sy > this.canvas.height) {
            this.camera.setPosition(this.graph.positions[id * 2], this.graph.positions[id * 2 + 1]);
            this.emit('canvas:pan', this.camera.getState());
        }
        if (announce) this.announce(this.describe(id));
    }

    private describe(id: NodeId): string {
        const text = this.describeNode?.(id) ?? this.defaultDescription(id);
        return this.selectedNodes.has(id) ? `${text}, selected` : text;
    }

    private defaultDescription(id: NodeId): string {
        const props = this.graph.getNodeProperties(id) ?? {};
        const tag = this.graph.getNodeTag(id) ?? '';
        const name = props.name ?? props.title;
        return name !== undefined ? `${String(name)} (${tag})` : tag;
    }

    private onKeyDown(e: KeyboardEvent): void {
        if (e.defaultPrevented || e.altKey) return;
        const focused = this.focusedNode;
        const step = 50 * this.pixelScale();
        const center = (): [number, number] => [this.canvas.width / 2, this.canvas.height / 2];
        switch (e.key) {
            case 'ArrowLeft': case 'ArrowRight': case 'ArrowUp': case 'ArrowDown': {
                const dx = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0;
                const dy = e.key === 'ArrowUp' ? -1 : e.key === 'ArrowDown' ? 1 : 0;
                if (focused !== null && !e.shiftKey) {
                    const next = this.nearestInDirection(focused, dx, -dy);
                    if (next !== null) this.setFocus(next);
                } else if (this.opts.pan) {
                    // The view moves the way the arrow points
                    this.camera.pan(-dx * step, -dy * step);
                    this.emit('canvas:pan', this.camera.getState());
                }
                break;
            }
            case '+': case '=':
                if (!this.opts.zoom) return;
                this.camera.zoomBy(1.25, ...center());
                this.emit('canvas:zoom', this.camera.getState());
                break;
            case '-': case '_':
                if (!this.opts.zoom) return;
                this.camera.zoomBy(1 / 1.25, ...center());
                this.emit('canvas:zoom', this.camera.getState());
                break;
            case '0':
                this.onFit?.();
                break;
            case 'Tab': {
                const next = this.nextInTabOrder(focused, e.shiftKey ? -1 : 1);
                // Past the last (or before the first) node: leave the canvas
                if (next === null) {
                    if (focused !== null) this.setFocus(null, false);
                    return;
                }
                this.setFocus(next);
                break;
            }
            case 'Enter': case ' ': {
                if (focused === null || !this.opts.selection) return;
                const multi = this.alwaysMultiSelect || e.shiftKey || e.metaKey || e.ctrlKey;
                if (this.selectedNodes.has(focused) && multi) this.deselectNodes([focused]);
                else this.selectNodes([focused], multi);
                this.emit('node:click', this.graph.getNode(focused), e);
                this.announce(this.describe(focused));
                break;
            }
            case 'Escape':
                if (focused !== null) this.setFocus(null, false);
                else if (this.selectedNodes.size > 0 || this.selectedEdges.size > 0) {
                    this.clearSelection();
                    this.announce('Selection cleared');
                } else return;
                break;
            case 'a': case 'A': {
                if (!(e.metaKey || e.ctrlKey) || !this.opts.selection) return;
                const all: NodeId[] = [];
                for (let id = 0; id < this.graph.nodeSlots; id++) if (this.graph.isNodeVisible(id)) all.push(id);
                this.selectNodes(all, true);
                this.announce(`${all.length} nodes selected`);
                break;
            }
            default:
                return;
        }
        e.preventDefault();
    }

    /**
     * The next visible node in tab order (by id), from `from` (null:
     * the one nearest the middle of the view, going forward), or null
     * past the ends
     */
    private nextInTabOrder(from: NodeId | null, direction: 1 | -1): NodeId | null {
        const g = this.graph;
        if (from === null) {
            if (direction < 0) return null;
            const [cx, cy] = this.camera.screenToWorld(this.canvas.width / 2, this.canvas.height / 2);
            let best: NodeId | null = null, bestDist = Infinity;
            for (let id = 0; id < g.nodeSlots; id++) {
                if (!g.isNodeVisible(id)) continue;
                const d = Math.hypot(g.positions[id * 2] - cx, g.positions[id * 2 + 1] - cy);
                if (d < bestDist) { bestDist = d; best = id; }
            }
            return best;
        }
        for (let id = from + direction; id >= 0 && id < g.nodeSlots; id += direction) {
            if (g.isNodeVisible(id)) return id;
        }
        return null;
    }

    /** The visible node nearest to `from` in a direction (world: y up), favoring straight ahead */
    private nearestInDirection(from: NodeId, dx: number, dy: number): NodeId | null {
        const g = this.graph, pos = g.positions;
        const x0 = pos[from * 2], y0 = pos[from * 2 + 1];
        let best: NodeId | null = null, bestScore = Infinity;
        for (let id = 0; id < g.nodeSlots; id++) {
            if (id === from || !g.isNodeVisible(id)) continue;
            const vx = pos[id * 2] - x0, vy = pos[id * 2 + 1] - y0;
            const ahead = vx * dx + vy * dy;
            if (ahead <= 0) continue;
            const aside = Math.abs(vx * dy - vy * dx);
            // Within 45° either side; then the closest, sideways counting double
            if (aside > ahead) continue;
            const score = ahead + 2 * aside;
            if (score < bestScore) { bestScore = score; best = id; }
        }
        return best;
    }

    // =========================================================
    // Event emission
    // =========================================================

    /** Dispatch an event to its listeners (also used for layout/render events) */
    emit(type: GraphGPUEventType, target: unknown, originalEvent?: Event): void {
        const handlers = this.listeners.get(type);
        if (!handlers || handlers.size === 0) return;
        const event: GraphGPUEvent = { type, target, originalEvent };
        // Pointer-driven: where (CSS px from the canvas's corner, and world)
        const p = this.pointer;
        if (p) {
            event.originalEvent ??= p.event;
            event.x = p.sx / p.scale;
            event.y = p.sy / p.scale;
            [event.worldX, event.worldY] = this.camera.screenToWorld(p.sx, p.sy);
        }
        for (const handler of handlers) {
            // A throwing handler must neither skip the other handlers
            // nor break off whatever emitted the event (e.g. leaving
            // a drag active after pointerup)
            try {
                handler(event);
            } catch (err) {
                reportHandlerError(err);
            }
        }
    }

    /** Clean up */
    destroy(): void {
        this.detach();
        this.listeners.clear();
    }
}

/** Distance from (x, y) to the segment (ax, ay)-(bx, by) */
function distanceToSegment(x: number, y: number, ax: number, ay: number, bx: number, by: number): number {
    const dx = bx - ax, dy = by - ay;
    const lenSq = dx * dx + dy * dy;
    const t = lenSq > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / lenSq)) : 0;
    return Math.hypot(x - (ax + t * dx), y - (ay + t * dy));
}

/**
 * Report an error thrown by an event handler without throwing it:
 * as an uncaught error where supported (window.onerror, devtools),
 * otherwise on the console.
 */
function reportHandlerError(err: unknown): void {
    const report = (globalThis as { reportError?: (e: unknown) => void }).reportError;
    if (typeof report === 'function') report(err);
    else console.error(err);
}
