// ============================================================
// graphGPU - Spatial Index (node picking)
// ============================================================
// Uniform grid over node centers in world space. Cells are at
// least one node diameter wide, so a point can only hit nodes
// whose centers lie in its own or the 8 neighboring cells.
//
// Rebuilt from scratch (O(n), allocation-free once warm) only
// when nodes changed; queries are O(1) on average.
// ============================================================

import type { Graph } from '../core/Graph.js';
import type { NodeId } from '../types/index.js';
import { curveControl, loopGeometry } from '../core/EdgeCurves.js';
import { refit } from '../utils/buffers.js';

/** Upper bound on grid cells, relative to node count */
const CELLS_PER_NODE = 2;

export class NodeGrid {
    private cellStart: Int32Array = new Int32Array(0);
    private items: Int32Array = new Int32Array(0);
    private cellOf: Int32Array = new Int32Array(0);
    private cols = 0;
    private rows = 0;
    private cell = 1;
    private minX = 0;
    private minY = 0;
    private radiusScale = 0;
    private graph: Graph | null = null;

    /**
     * Index the visible nodes of `graph`. A node's hit radius is
     * `size * radiusScale` (world units).
     */
    build(graph: Graph, radiusScale: number): void {
        this.graph = graph;
        this.radiusScale = radiusScale;

        const slots = graph.nodeSlots;
        const pos = graph.positions;
        const sizes = graph.sizes;

        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        let maxSize = 0;
        let count = 0;
        for (let id = 0; id < slots; id++) {
            if (!graph.isNodeVisible(id)) continue;
            const x = pos[id * 2], y = pos[id * 2 + 1];
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (sizes[id] > maxSize) maxSize = sizes[id];
            count++;
        }

        if (count === 0) {
            this.cols = this.rows = 0;
            return;
        }

        // At least one diameter per cell, and not more cells than needed
        const w = Math.max(maxX - minX, 1e-9);
        const h = Math.max(maxY - minY, 1e-9);
        let cell = Math.max(2 * maxSize * radiusScale, 1e-9);
        const maxCells = Math.max(1, count * CELLS_PER_NODE);
        if ((w / cell + 1) * (h / cell + 1) > maxCells) {
            cell = Math.max(cell, Math.sqrt((w * h) / maxCells));
            while ((Math.floor(w / cell) + 1) * (Math.floor(h / cell) + 1) > maxCells) cell *= 1.5;
        }

        const cols = Math.floor(w / cell) + 1;
        const rows = Math.floor(h / cell) + 1;
        const cells = cols * rows;
        this.cols = cols;
        this.rows = rows;
        this.cell = cell;
        this.minX = minX;
        this.minY = minY;

        if (refit(this.cellStart.length, cells + 1)) this.cellStart = new Int32Array((cells + 1) * 2);
        if (refit(this.items.length, count)) this.items = new Int32Array(count * 2);
        if (refit(this.cellOf.length, slots)) this.cellOf = new Int32Array(slots * 2);
        const start = this.cellStart;
        const cellOf = this.cellOf;
        start.fill(0, 0, cells + 1);

        // Count per cell, prefix-sum, then fill (CSR)
        for (let id = 0; id < slots; id++) {
            cellOf[id] = -1;
            if (!graph.isNodeVisible(id)) continue;
            const x = pos[id * 2], y = pos[id * 2 + 1];
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            const c = Math.floor((y - minY) / cell) * cols + Math.floor((x - minX) / cell);
            cellOf[id] = c;
            start[c + 1]++;
        }
        for (let c = 0; c < cells; c++) start[c + 1] += start[c];
        const fill = start.slice(0, cells);
        for (let id = 0; id < slots; id++) {
            const c = cellOf[id];
            if (c >= 0) this.items[fill[c]++] = id;
        }
    }

    /** How much of the indexed area a rectangle (world units) covers, 0-1 */
    coverage(minX: number, minY: number, maxX: number, maxY: number): number {
        if (this.cols === 0) return 0;
        const x1 = this.minX + this.cols * this.cell, y1 = this.minY + this.rows * this.cell;
        const w = Math.max(0, Math.min(maxX, x1) - Math.max(minX, this.minX));
        const h = Math.max(0, Math.min(maxY, y1) - Math.max(minY, this.minY));
        return (w * h) / ((x1 - this.minX) * (y1 - this.minY));
    }

    /**
     * Ids of the nodes whose centers are in a rectangle (world units),
     * in ascending order, into `out` (returns how many)
     */
    inRect(minX: number, minY: number, maxX: number, maxY: number, out: Int32Array): number {
        if (this.cols === 0) return 0;
        const c0 = Math.max(0, Math.floor((minX - this.minX) / this.cell));
        const c1 = Math.min(this.cols - 1, Math.floor((maxX - this.minX) / this.cell));
        const r0 = Math.max(0, Math.floor((minY - this.minY) / this.cell));
        const r1 = Math.min(this.rows - 1, Math.floor((maxY - this.minY) / this.cell));
        const pos = this.graph!.positions;
        let n = 0;
        for (let r = r0; r <= r1; r++) {
            for (let c = c0; c <= c1; c++) {
                const cell = r * this.cols + c;
                for (let k = this.cellStart[cell], end = this.cellStart[cell + 1]; k < end; k++) {
                    const id = this.items[k];
                    const x = pos[id * 2], y = pos[id * 2 + 1];
                    if (x < minX || x > maxX || y < minY || y > maxY) continue;
                    out[n++] = id;
                }
            }
        }
        out.subarray(0, n).sort();
        return n;
    }

    /**
     * The node whose hit circle contains (x, y), closest center first
     * (lowest id on ties), or null. Hit radii are kept within
     * [minRadius, maxRadius] (world units), like drawn sizes are.
     */
    query(x: number, y: number, minRadius: number = 0, maxRadius: number = Infinity): NodeId | null {
        const graph = this.graph;
        if (!graph || this.cols === 0) return null;

        const pos = graph.positions;
        const sizes = graph.sizes;
        const cx = Math.floor((x - this.minX) / this.cell);
        const cy = Math.floor((y - this.minY) / this.cell);
        // Cells are at least a diameter wide; a bigger minimum radius reaches further
        const reach = minRadius > this.cell ? Math.ceil(minRadius / this.cell) : 1;
        const limited = minRadius > 0 || maxRadius !== Infinity;
        const radiusScale = this.radiusScale;

        let best: NodeId | null = null;
        let bestDist = Infinity;

        for (let gy = Math.max(0, cy - reach); gy <= Math.min(this.rows - 1, cy + reach); gy++) {
            for (let gx = Math.max(0, cx - reach); gx <= Math.min(this.cols - 1, cx + reach); gx++) {
                const c = gy * this.cols + gx;
                for (let k = this.cellStart[c], end = this.cellStart[c + 1]; k < end; k++) {
                    const id = this.items[k];
                    const dx = x - pos[id * 2];
                    const dy = y - pos[id * 2 + 1];
                    const dist = Math.sqrt(dx * dx + dy * dy);
                    let r = sizes[id] * radiusScale;
                    if (limited) r = r < minRadius ? minRadius : r > maxRadius ? maxRadius : r;
                    if (dist >= r) continue;
                    if (dist < bestDist || (dist === bestDist && best !== null && id < best)) {
                        bestDist = dist;
                        best = id;
                    }
                }
            }
        }
        return best;
    }
}

// ============================================================
// Edge index (edge picking)
// ============================================================
// Uniform grid over edge bounding boxes (curves: with their control
// point; self-loops: their circle), each edge in every cell its box
// covers. Edges covering too many cells (very long ones) go in a
// short list that's always checked instead. A query returns the
// edges whose boxes may be within a distance of a point; the exact
// test is the caller's.
// ============================================================

/** Edges covering more cells than this are kept apart */
const MAX_CELLS_PER_EDGE = 64;

export class EdgeGrid {
    private cellStart: Int32Array = new Int32Array(0);
    private items: Int32Array = new Int32Array(0);
    private boxes: Float64Array = new Float64Array(0);
    private wide: Int32Array = new Int32Array(0);
    private wideCount = 0;
    private stamp: Int32Array = new Int32Array(0);
    private query = 0;
    private cols = 0;
    private rows = 0;
    private cell = 1;
    private minX = 0;
    private minY = 0;

    /** Index the visible edges of `graph`; `baseWidth` sizes self-loops (nodeScale × 0.01) */
    build(graph: Graph, baseWidth: number): void {
        const slots = graph.edgeSlots;
        const pos = graph.positions, idx = graph.edgeIndices;
        const lanes = graph.edgeLanes();
        if (refit(this.boxes.length, slots * 4)) this.boxes = new Float64Array(slots * 8);
        if (refit(this.stamp.length, slots)) this.stamp = new Int32Array(slots * 2);
        const boxes = this.boxes;

        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        let count = 0;
        for (let e = 0; e < slots; e++) {
            boxes[e * 4] = NaN;
            if (!graph.isEdgeActive(e)) continue;
            const a = idx[e * 2], b = idx[e * 2 + 1];
            if (!graph.isNodeActive(a) || !graph.isNodeActive(b)) continue;
            if (graph.hasHidden && !graph.isEdgeVisible(e)) continue;
            const ax = pos[a * 2], ay = pos[a * 2 + 1], bx = pos[b * 2], by = pos[b * 2 + 1];
            let x0 = Math.min(ax, bx), x1 = Math.max(ax, bx), y0 = Math.min(ay, by), y1 = Math.max(ay, by);
            if (a === b) {
                const loop = loopGeometry(ax, ay, graph.sizes[a] * baseWidth, baseWidth, lanes[e]);
                x0 = loop.cx - loop.radius; x1 = loop.cx + loop.radius;
                y0 = loop.cy - loop.radius; y1 = loop.cy + loop.radius;
            } else if (lanes[e] > 0) {
                const [cx, cy] = curveControl(ax, ay, bx, by, a, b, lanes[e]);
                x0 = Math.min(x0, cx); x1 = Math.max(x1, cx); y0 = Math.min(y0, cy); y1 = Math.max(y1, cy);
            }
            if (!Number.isFinite(x0 + x1 + y0 + y1)) continue;
            boxes[e * 4] = x0; boxes[e * 4 + 1] = y0; boxes[e * 4 + 2] = x1; boxes[e * 4 + 3] = y1;
            if (x0 < minX) minX = x0;
            if (y0 < minY) minY = y0;
            if (x1 > maxX) maxX = x1;
            if (y1 > maxY) maxY = y1;
            count++;
        }
        this.wideCount = 0;
        if (count === 0) {
            this.cols = this.rows = 0;
            return;
        }

        // About two cells per edge, square
        const w = Math.max(maxX - minX, 1e-9), h = Math.max(maxY - minY, 1e-9);
        const cell = Math.max(Math.sqrt((w * h) / (count * 2)), 1e-9);
        const cols = Math.min(Math.floor(w / cell) + 1, 4096);
        const rows = Math.min(Math.floor(h / cell) + 1, 4096);
        this.cell = Math.max(cell, w / (cols - 0.5), h / (rows - 0.5));
        this.cols = cols;
        this.rows = rows;
        this.minX = minX;
        this.minY = minY;

        const cells = cols * rows;
        if (refit(this.cellStart.length, cells + 1)) this.cellStart = new Int32Array((cells + 1) * 2);
        const start = this.cellStart;
        start.fill(0, 0, cells + 1);
        if (refit(this.wide.length, slots)) this.wide = new Int32Array(slots);

        const span = (e: number, visit: ((c: number) => void) | null): number => {
            const c0 = this.col(boxes[e * 4]), c1 = this.col(boxes[e * 4 + 2]);
            const r0 = this.row(boxes[e * 4 + 1]), r1 = this.row(boxes[e * 4 + 3]);
            const n = (c1 - c0 + 1) * (r1 - r0 + 1);
            if (visit && n <= MAX_CELLS_PER_EDGE) {
                for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) visit(r * cols + c);
            }
            return n;
        };

        let total = 0;
        for (let e = 0; e < slots; e++) {
            if (Number.isNaN(boxes[e * 4])) continue;
            const n = span(e, null);
            if (n > MAX_CELLS_PER_EDGE) {
                this.wide[this.wideCount++] = e;
                continue;
            }
            span(e, (c) => { start[c + 1]++; });
            total += n;
        }
        for (let c = 0; c < cells; c++) start[c + 1] += start[c];
        if (refit(this.items.length, total)) this.items = new Int32Array(total * 2);
        const fill = start.slice(0, cells);
        for (let e = 0; e < slots; e++) {
            if (Number.isNaN(boxes[e * 4]) || span(e, null) > MAX_CELLS_PER_EDGE) continue;
            span(e, (c) => { this.items[fill[c]++] = e; });
        }
    }

    private col(x: number): number {
        return Math.min(this.cols - 1, Math.max(0, Math.floor((x - this.minX) / this.cell)));
    }

    private row(y: number): number {
        return Math.min(this.rows - 1, Math.max(0, Math.floor((y - this.minY) / this.cell)));
    }

    /**
     * The edges whose boxes come within `tolerance` of (x, y), each once,
     * into `out` (returns how many; `out` must hold all edge slots)
     */
    near(x: number, y: number, tolerance: number, out: Int32Array): number {
        let n = 0;
        const q = ++this.query;
        const stamp = this.stamp, boxes = this.boxes;
        const take = (e: number) => {
            if (stamp[e] === q) return;
            stamp[e] = q;
            if (x < boxes[e * 4] - tolerance || x > boxes[e * 4 + 2] + tolerance ||
                y < boxes[e * 4 + 1] - tolerance || y > boxes[e * 4 + 3] + tolerance) return;
            out[n++] = e;
        };
        for (let k = 0; k < this.wideCount; k++) take(this.wide[k]);
        if (this.cols === 0) return n;
        if (x < this.minX - tolerance || y < this.minY - tolerance ||
            x > this.minX + this.cols * this.cell + tolerance || y > this.minY + this.rows * this.cell + tolerance) return n;
        const c0 = this.col(x - tolerance), c1 = this.col(x + tolerance);
        const r0 = this.row(y - tolerance), r1 = this.row(y + tolerance);
        for (let r = r0; r <= r1; r++) {
            for (let c = c0; c <= c1; c++) {
                const cell = r * this.cols + c;
                for (let k = this.cellStart[cell], end = this.cellStart[cell + 1]; k < end; k++) take(this.items[k]);
            }
        }
        return n;
    }
}
