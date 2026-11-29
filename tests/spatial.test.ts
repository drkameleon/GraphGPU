// ============================================================
// graphGPU - Spatial index tests
// ============================================================

import { describe, it, expect } from 'vitest';
import { Graph } from '../src/core/Graph';
import { NodeGrid, EdgeGrid } from '../src/interaction/SpatialIndex';
import { seededRandom } from './helpers';

/** Reference: the old brute-force hit test */
function bruteForce(g: Graph, x: number, y: number, radiusScale: number): number | null {
    let best: number | null = null;
    let bestDist = Infinity;
    for (const id of g.activeNodeIds()) {
        const dist = Math.hypot(x - g.positions[id * 2], y - g.positions[id * 2 + 1]);
        if (dist < g.sizes[id] * radiusScale && dist < bestDist) {
            bestDist = dist;
            best = id;
        }
    }
    return best;
}

function randomGraph(n: number, seed: number, spread: number) {
    const rand = seededRandom(seed);
    const g = new Graph();
    for (let i = 0; i < n; i++) {
        g.addNode({ tag: 'n', x: (rand() * 2 - 1) * spread, y: (rand() * 2 - 1) * spread, size: 1 + rand() * 9 });
    }
    return { g, rand };
}

describe('NodeGrid', () => {
    for (const [n, spread, scale] of [[2000, 1, 0.012], [500, 50, 0.05], [3000, 0.2, 0.002], [50, 1, 1]]) {
        it(`matches brute force (${n} nodes, spread ${spread}, radius scale ${scale})`, () => {
            const { g, rand } = randomGraph(n, n, spread);
            for (let i = 0; i < n; i += 7) g.removeNode(i);
            const grid = new NodeGrid();
            grid.build(g, scale);

            let hits = 0;
            for (let q = 0; q < 3000; q++) {
                const x = (rand() * 2.2 - 1.1) * spread;
                const y = (rand() * 2.2 - 1.1) * spread;
                const expected = bruteForce(g, x, y, scale);
                expect(grid.query(x, y)).toBe(expected);
                if (expected !== null) hits++;
            }
            expect(hits).toBeGreaterThan(0);
        });
    }

    it('hits nodes exactly at their centers, even when stacked', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', x: 0.5, y: 0.5 });
        g.addNode({ tag: 'n', x: 0.5, y: 0.5 });
        const grid = new NodeGrid();
        grid.build(g, 0.01);
        expect(grid.query(0.5, 0.5)).toBe(a); // lowest id on ties
    });

    it('handles empty graphs and far outliers', () => {
        const grid = new NodeGrid();
        grid.build(new Graph(), 0.01);
        expect(grid.query(0, 0)).toBeNull();

        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0 });
        const far = g.addNode({ tag: 'n', x: 1e6, y: -1e6 });
        grid.build(g, 0.01);
        expect(grid.query(1e6, -1e6)).toBe(far);
        expect(grid.query(0, 0)).toBe(0);
    });

    it('skips non-finite positions', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: NaN, y: 0 });
        const b = g.addNode({ tag: 'n', x: 0.2, y: 0.2 });
        const grid = new NodeGrid();
        grid.build(g, 0.01);
        expect(grid.query(0.2, 0.2)).toBe(b);
    });
});

describe('NodeGrid: radius limits', () => {
    it('hits within the minimum radius, even for tiny nodes', () => {
        const g = new Graph();
        g.addNode({ tag: 'n', x: 0, y: 0, size: 1 });
        g.addNode({ tag: 'n', x: 10, y: 0, size: 1 });
        const grid = new NodeGrid();
        grid.build(g, 0.01); // radius 0.01
        expect(grid.query(0.5, 0)).toBeNull();
        expect(grid.query(0.5, 0, 1)).toBe(0);
        expect(grid.query(9.2, 0, 1)).toBe(1);
        // ...and only up to the maximum
        grid.build(g, 1); // radius 1
        expect(grid.query(0.5, 0, 0, 0.4)).toBeNull();
        expect(grid.query(0.3, 0, 0, 0.4)).toBe(0);
    });
});

describe('EdgeGrid', () => {
    it('finds exactly the edges whose boxes are near a point (vs brute force)', () => {
        const rand = seededRandom(9);
        const g = new Graph();
        for (let i = 0; i < 300; i++) g.addNode({ tag: 'n', x: rand() * 20 - 10, y: rand() * 10 - 5 });
        for (let i = 0; i < 900; i++) {
            const a = Math.floor(rand() * 300);
            // Some loops, some parallel edges, some very long ones
            const b = i % 50 === 0 ? a : i % 7 === 0 ? (a + 1) % 300 : Math.floor(rand() * 300);
            g.addEdge({ tag: 'e', source: a, target: b });
            if (i % 9 === 0) g.addEdge({ tag: 'e', source: b, target: a });
        }
        g.removeEdge(5);
        g.setNodeHidden(7, true);

        const grid = new EdgeGrid();
        grid.build(g, 0.06);
        // The boxes, as the grid computes them, by brute force
        const boxes = (grid as unknown as { boxes: Float64Array }).boxes;
        const out = new Int32Array(g.edgeSlots);
        for (let q = 0; q < 300; q++) {
            const x = rand() * 24 - 12, y = rand() * 14 - 7, tol = rand() * 0.5;
            const n = grid.near(x, y, tol, out);
            const found = [...out.subarray(0, n)].sort((p, r) => p - r);
            const expected: number[] = [];
            for (let e = 0; e < g.edgeSlots; e++) {
                if (Number.isNaN(boxes[e * 4])) continue;
                if (x < boxes[e * 4] - tol || x > boxes[e * 4 + 2] + tol || y < boxes[e * 4 + 1] - tol || y > boxes[e * 4 + 3] + tol) continue;
                expected.push(e);
            }
            expect(found).toEqual(expected);
        }
        // Removed and hidden edges aren't in it
        expect(Number.isNaN(boxes[5 * 4])).toBe(true);
    });
});
