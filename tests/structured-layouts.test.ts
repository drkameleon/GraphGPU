// ============================================================
// graphGPU - Structured layouts tests
// ============================================================

import { describe, it, expect } from 'vitest';
import { Graph } from '../src/core/Graph';
import {
    hierarchicalLayout, treeLayout, radialLayout, concentricLayout,
} from '../src/layout/StructuredLayouts';
import { nodeDistance, seededRandom } from './helpers';

const xy = (g: Graph, id: number): [number, number] => [g.positions[id * 2], g.positions[id * 2 + 1]];

function graphOf(n: number, edges: [number, number][]): Graph {
    const g = new Graph();
    for (let i = 0; i < n; i++) g.addNode({ tag: 'n' });
    for (const [a, b] of edges) g.addEdge({ tag: 'e', source: a, target: b });
    return g;
}

function minDistance(g: Graph): number {
    let min = Infinity;
    const ids = [...g.activeNodeIds()];
    for (let i = 0; i < ids.length; i++) {
        for (let j = i + 1; j < ids.length; j++) min = Math.min(min, nodeDistance(g, ids[i], ids[j]));
    }
    return min;
}

/** Edge crossings between consecutive layers (by y), for a TB hierarchical layout */
function crossings(g: Graph): number {
    const edges = [...g.activeEdgeIds()].map((e) => [g.edgeIndices[e * 2], g.edgeIndices[e * 2 + 1]]);
    let count = 0;
    for (let i = 0; i < edges.length; i++) {
        for (let j = i + 1; j < edges.length; j++) {
            const [a, b] = edges[i], [c, d] = edges[j];
            if (xy(g, a)[1] !== xy(g, c)[1] || xy(g, b)[1] !== xy(g, d)[1]) continue;
            if ((xy(g, a)[0] - xy(g, c)[0]) * (xy(g, b)[0] - xy(g, d)[0]) < 0) count++;
        }
    }
    return count;
}

describe('hierarchicalLayout', () => {
    it('puts every edge of a DAG downward, one layer apart at least', () => {
        const rand = seededRandom(3);
        const edges: [number, number][] = [];
        for (let i = 0; i < 120; i++) {
            const a = Math.floor(rand() * 40), b = Math.floor(rand() * 40);
            if (a !== b) edges.push([Math.min(a, b), Math.max(a, b)]);
        }
        const g = graphOf(40, edges);
        hierarchicalLayout(g, { spacing: 1, levelSpacing: 2 });
        for (const [a, b] of edges) expect(xy(g, a)[1] - xy(g, b)[1]).toBeGreaterThanOrEqual(2 - 1e-9);
        expect(minDistance(g)).toBeGreaterThanOrEqual(1 - 1e-9);
    });

    it('lays a chain out straight down, centered', () => {
        const g = graphOf(3, [[0, 1], [1, 2]]);
        hierarchicalLayout(g, { center: [5, 5], levelSpacing: 1 });
        expect(xy(g, 0)).toEqual([5, 6]);
        expect(xy(g, 1)).toEqual([5, 5]);
        expect(xy(g, 2)).toEqual([5, 4]);
    });

    it('survives cycles', () => {
        const g = graphOf(4, [[0, 1], [1, 2], [2, 0], [2, 3]]);
        hierarchicalLayout(g);
        const ys = [0, 1, 2, 3].map((i) => xy(g, i)[1]);
        expect(ys.every(Number.isFinite)).toBe(true);
        expect(new Set(ys).size).toBe(4);
        // Only the edge closing the cycle points up
        const up = [[0, 1], [1, 2], [2, 0], [2, 3]].filter(([a, b]) => ys[a] < ys[b]);
        expect(up).toHaveLength(1);
    });

    it('orders layers to avoid crossings', () => {
        // Sources 0..3, targets 4..7, wired in reverse: a naive order crosses every pair
        const g = graphOf(8, [[0, 7], [1, 6], [2, 5], [3, 4], [0, 6]]);
        hierarchicalLayout(g);
        expect(crossings(g)).toBe(0);
    });

    it('follows the direction', () => {
        const dirs = { TB: [0, -1], BT: [0, 1], LR: [1, 0], RL: [-1, 0] } as const;
        for (const [direction, [dx, dy]] of Object.entries(dirs)) {
            const g = graphOf(2, [[0, 1]]);
            hierarchicalLayout(g, { direction: direction as keyof typeof dirs, levelSpacing: 1 });
            expect(xy(g, 1)[0] - xy(g, 0)[0]).toBeCloseTo(dx);
            expect(xy(g, 1)[1] - xy(g, 0)[1]).toBeCloseTo(dy);
        }
    });

    it('lays components side by side, and handles isolated nodes and removed ones', () => {
        const g = graphOf(7, [[0, 1], [1, 2], [3, 4], [4, 5]]);
        const gone = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: gone, target: 0 });
        g.removeNode(gone);
        hierarchicalLayout(g, { spacing: 1 });
        const xs = (ids: number[]) => ids.map((i) => xy(g, i)[0]);
        expect(Math.max(...xs([0, 1, 2]))).toBeLessThan(Math.min(...xs([3, 4, 5])));
        expect(Math.max(...xs([3, 4, 5]))).toBeLessThan(xy(g, 6)[0]);
        expect(minDistance(g)).toBeGreaterThanOrEqual(1 - 1e-9);
    });

    it('handles an empty graph', () => {
        expect(() => hierarchicalLayout(new Graph())).not.toThrow();
    });
});

describe('treeLayout', () => {
    // 0 → 1, 2;  1 → 3, 4;  2 → 5
    const tree: [number, number][] = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5]];

    it('puts the root on top and every level below its parent', () => {
        const g = graphOf(6, tree);
        treeLayout(g, { levelSpacing: 1, spacing: 1 });
        expect(xy(g, 0)[1]).toBeGreaterThan(xy(g, 1)[1]);
        for (const [p, c] of tree) expect(xy(g, p)[1] - xy(g, c)[1]).toBeCloseTo(1);
    });

    it('centers parents over their children, subtrees side by side', () => {
        const g = graphOf(6, tree);
        treeLayout(g, { spacing: 1 });
        expect(xy(g, 1)[0]).toBeCloseTo((xy(g, 3)[0] + xy(g, 4)[0]) / 2);
        expect(xy(g, 2)[0]).toBeCloseTo(xy(g, 5)[0]);
        // Subtree of 1 (3, 4) entirely left of subtree of 2 (5)
        expect(Math.max(xy(g, 3)[0], xy(g, 4)[0])).toBeLessThan(xy(g, 5)[0]);
        expect(minDistance(g)).toBeGreaterThanOrEqual(1 - 1e-9);
    });

    it('starts from the given root, following edges either way', () => {
        const g = graphOf(6, tree);
        treeLayout(g, { roots: [4], levelSpacing: 1 });
        const top = Math.max(...[0, 1, 2, 3, 4, 5].map((i) => xy(g, i)[1]));
        expect(xy(g, 4)[1]).toBe(top);
        expect(xy(g, 4)[1] - xy(g, 1)[1]).toBeCloseTo(1); // its parent, one level down
    });

    it('picks a source as the default root, one tree per component', () => {
        // 9 → 8 → 7: 9 is the source; 6 is alone
        const g = graphOf(10, [[9, 8], [8, 7], ...tree]);
        treeLayout(g, { levelSpacing: 1 });
        expect(xy(g, 9)[1]).toBeCloseTo(xy(g, 0)[1]);
        expect(xy(g, 7)[1]).toBeCloseTo(xy(g, 9)[1] - 2);
        expect(minDistance(g)).toBeGreaterThan(0);
    });

    it('works on graphs with cycles (a BFS tree)', () => {
        const g = graphOf(5, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [4, 4]]);
        treeLayout(g, { roots: [0] });
        expect(minDistance(g)).toBeGreaterThan(0);
        expect([0, 1, 2, 3, 4].every((i) => xy(g, i).every(Number.isFinite))).toBe(true);
    });
});

describe('radialLayout', () => {
    it('puts the root in the middle and each level on its own ring', () => {
        const edges: [number, number][] = [];
        for (let i = 1; i < 31; i++) edges.push([Math.floor((i - 1) / 3), i]); // ternary tree
        const g = graphOf(31, edges);
        radialLayout(g, { center: [2, 3], spacing: 0.1, levelSpacing: 1 });
        expect(xy(g, 0)).toEqual([2, 3]);
        const r = (i: number) => Math.hypot(xy(g, i)[0] - 2, xy(g, i)[1] - 3);
        for (let i = 2; i <= 3; i++) expect(r(i)).toBeCloseTo(r(1));
        for (let i = 5; i <= 12; i++) expect(r(i)).toBeCloseTo(r(4));
        for (let i = 14; i <= 30; i++) expect(r(i)).toBeCloseTo(r(13));
        expect(r(4) - r(1)).toBeGreaterThanOrEqual(1 - 1e-6);
        expect(r(13) - r(4)).toBeGreaterThanOrEqual(1 - 1e-6);
        expect(minDistance(g)).toBeGreaterThanOrEqual(0.1 * 0.99);
    });

    it('spreads rings out so the outer leaves keep their spacing', () => {
        const edges: [number, number][] = [];
        for (let i = 1; i <= 400; i++) edges.push([0, i]); // star
        const g = graphOf(401, edges);
        radialLayout(g, { spacing: 0.1, levelSpacing: 0.2 });
        expect(minDistance(g)).toBeGreaterThanOrEqual(0.1 * 0.99);
    });

    it('keeps the spacing on inner rings of unbalanced trees too', () => {
        // Many shallow leaves next to a deep chain with its own leaves
        const edges: [number, number][] = [];
        for (let i = 1; i <= 30; i++) edges.push([0, i]);
        let last = 0;
        for (let i = 31; i < 40; i++) { edges.push([last, i]); last = i; }
        for (let i = 40; i < 100; i++) edges.push([31 + (i % 9), i]);
        const g = graphOf(100, edges);
        radialLayout(g, { roots: [0], spacing: 0.1, levelSpacing: 0.25 });
        expect(minDistance(g)).toBeGreaterThanOrEqual(0.1 * 0.99);
    });

    it('keeps rings at least levelSpacing apart', () => {
        const g = graphOf(4, [[0, 1], [1, 2], [2, 3]]);
        radialLayout(g, { levelSpacing: 1 });
        expect(Math.hypot(...xy(g, 3))).toBeCloseTo(3);
    });

    it('puts several trees around an empty middle', () => {
        const g = graphOf(6, [[0, 1], [0, 2], [3, 4], [3, 5]]);
        radialLayout(g, { levelSpacing: 1 });
        expect(Math.hypot(...xy(g, 0))).toBeGreaterThan(0.5);
        expect(minDistance(g)).toBeGreaterThan(0);
    });
});

describe('concentricLayout', () => {
    it('puts the highest degree in the middle, lower ones further out', () => {
        const g = graphOf(20, [
            ...Array.from({ length: 12 }, (_, i) => [0, i + 1] as [number, number]),
            [1, 2], [1, 3], [1, 4], [2, 3],
        ]);
        concentricLayout(g);
        const r = (i: number) => Math.hypot(...xy(g, i));
        expect(r(0)).toBe(0);
        const degree = (i: number) => g.getNodeEdges(i).length;
        const ids = [...g.activeNodeIds()];
        for (const a of ids) for (const b of ids) {
            if (degree(a) > degree(b)) expect(r(a)).toBeLessThanOrEqual(r(b) + 1e-6); // float32 positions
        }
        expect(minDistance(g)).toBeGreaterThan(0);
    });

    it('takes the ring value from the caller', () => {
        const g = graphOf(10, []);
        concentricLayout(g, { value: (id) => id }); // 9 is the highest
        expect(Math.hypot(...xy(g, 9))).toBe(0);
        expect(Math.hypot(...xy(g, 0))).toBeGreaterThan(Math.hypot(...xy(g, 8)));
    });

    it('spills a crowded level onto more rings, keeping the spacing', () => {
        const g = graphOf(300, []);
        concentricLayout(g, { spacing: 0.1 });
        expect(minDistance(g)).toBeGreaterThanOrEqual(0.1 * 0.99);
    });
});
