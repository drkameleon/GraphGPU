// ============================================================
// graphGPU - Graph tests
// ============================================================

import { describe, it, expect } from 'vitest';
import { Graph } from '../src/core/Graph';
import { parseColor } from '../src/utils/color';
import { seededRandom } from './helpers';
import { ForceLayout } from '../src/layout/ForceLayout';
import { hashPoint } from '../src/utils/random';

describe('Graph: nodes', () => {
    it('assigns sequential ids', () => {
        const g = new Graph();
        expect(g.addNode({ tag: 'a' })).toBe(0);
        expect(g.addNode({ tag: 'a' })).toBe(1);
        expect(g.addNode({ tag: 'b' })).toBe(2);
        expect(g.numNodes).toBe(3);
    });

    it('stores tag, properties, position, size and color', () => {
        const g = new Graph();
        const id = g.addNode({
            tag: 'person',
            properties: { name: 'Alice', age: 30 },
            x: 0.25, y: -0.5,
            size: 12,
            color: '#ff0000',
        });

        const node = g.getNode(id)!;
        expect(node.tag).toBe('person');
        expect(node.properties).toEqual({ name: 'Alice', age: 30 });
        expect(node.x).toBeCloseTo(0.25);
        expect(node.y).toBeCloseTo(-0.5);
        expect(node.size).toBe(12);
        expect([node.r, node.g, node.b, node.a]).toEqual([1, 0, 0, 1]);
    });

    it('uses the configured default node size', () => {
        const g = new Graph({ nodeSize: 9 });
        const id = g.addNode({ tag: 'a' });
        expect(g.sizes[id]).toBe(9);
    });

    it('places nodes without explicit position inside [-1, 1]', () => {
        const g = new Graph();
        for (let i = 0; i < 100; i++) g.addNode({ tag: 'a' });
        for (const v of g.positions.subarray(0, 200)) {
            expect(v).toBeGreaterThanOrEqual(-1);
            expect(v).toBeLessThanOrEqual(1);
        }
    });

    it('auto-colors nodes by tag', () => {
        const g = new Graph();
        const a1 = g.getNode(g.addNode({ tag: 'a' }))!;
        const a2 = g.getNode(g.addNode({ tag: 'a' }))!;
        const b = g.getNode(g.addNode({ tag: 'b' }))!;

        expect([a1.r, a1.g, a1.b]).toEqual([a2.r, a2.g, a2.b]);
        expect([a1.r, a1.g, a1.b]).not.toEqual([b.r, b.g, b.b]);
    });

    it('grows buffers past initial capacity, preserving data', () => {
        const g = new Graph({ maxNodes: 2 });
        for (let i = 0; i < 50; i++) {
            g.addNode({ tag: 'a', x: i / 100, y: -i / 100, size: i + 1 });
        }
        expect(g.numNodes).toBe(50);
        for (let i = 0; i < 50; i++) {
            const n = g.getNode(i)!;
            expect(n.x).toBeCloseTo(i / 100);
            expect(n.y).toBeCloseTo(-i / 100);
            expect(n.size).toBe(i + 1);
        }
    });

    it('updates position, color, size and properties', () => {
        const g = new Graph();
        const id = g.addNode({ tag: 'a', properties: { k: 1 } });

        g.dirtyNodes = false;
        g.dirtyEdges = false;
        g.setNodePosition(id, 0.1, 0.2);
        expect(g.dirtyNodes).toBe(true);
        expect(g.dirtyEdges).toBe(true);
        expect(g.positions[id * 2]).toBeCloseTo(0.1);
        expect(g.positions[id * 2 + 1]).toBeCloseTo(0.2);

        g.setNodeColor(id, parseColor('#00ff00'));
        expect(Array.from(g.colors.subarray(id * 4, id * 4 + 4))).toEqual([0, 1, 0, 1]);

        g.setNodeSize(id, 3);
        expect(g.sizes[id]).toBe(3);

        g.setNodeProperty(id, 'k', 2);
        expect(g.getNode(id)!.properties.k).toBe(2);
    });

    it('removes nodes and reuses their slots', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'a' });
        const b = g.addNode({ tag: 'a' });
        g.addNode({ tag: 'a' });

        g.removeNode(b);
        expect(g.isNodeActive(b)).toBe(false);
        expect(g.getNode(b)).toBeNull();
        expect(g.sizes[b]).toBe(0);
        expect(g.isNodeActive(a)).toBe(true);

        expect(g.addNode({ tag: 'a' })).toBe(b);
        expect(g.isNodeActive(b)).toBe(true);
    });

    it('ignores removal of invalid or already removed nodes', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'a' });
        g.addNode({ tag: 'a' });
        g.removeNode(a);
        expect(() => g.removeNode(a)).not.toThrow();
        expect(() => g.removeNode(-1)).not.toThrow();
        expect(() => g.removeNode(999)).not.toThrow();
    });

    it('returns null for out-of-range node ids', () => {
        const g = new Graph();
        expect(g.getNode(0)).toBeNull();
        expect(g.getNode(-1)).toBeNull();
        expect(g.isNodeActive(0)).toBe(false);
    });
});

describe('Graph: edges', () => {
    it('rejects edges to nodes that don\'t exist', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.removeNode(b);
        for (const bad of [b, 5, -1, NaN, 0.5]) {
            expect(() => g.addEdge({ tag: 'e', source: a, target: bad })).toThrow(RangeError);
            expect(() => g.addEdge({ tag: 'e', source: bad, target: a })).toThrow(RangeError);
        }
        expect(g.numEdges).toBe(0);
        expect(g.edgeSlots).toBe(0);

        // A node landing in slot 5 later doesn't get a stray edge
        for (let i = 0; i < 6; i++) g.addNode({ tag: 'n' });
        expect(g.getNodeEdgeIds(5)).toEqual([]);
    });

    it('keeps its own copy of properties', () => {
        const g = new Graph();
        const props = { name: 'a' };
        const a = g.addNode({ tag: 'n', properties: props });
        const b = g.addNode({ tag: 'n', properties: props });
        g.getNode(a)!.properties.name = 'changed';
        expect(g.getNode(b)!.properties.name).toBe('a');
        expect(props.name).toBe('a');

        const shared = { since: 2020 };
        const e1 = g.addEdge({ tag: 'e', source: a, target: b, properties: shared });
        const e2 = g.addEdge({ tag: 'e', source: b, target: a, properties: shared });
        g.getEdge(e1)!.properties.since = 2024;
        expect(g.getEdge(e2)!.properties.since).toBe(2020);
        expect(shared.since).toBe(2020);
    });

    it('stores source, target, tag, weight and properties', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'knows', source: a, target: b, properties: { since: 2020 } });

        expect(g.numEdges).toBe(1);
        expect(g.getEdge(e)).toEqual({
            id: e,
            tag: 'knows',
            source: a,
            target: b,
            weight: 1,
            properties: { since: 2020 },
        });
    });

    it('honors explicit weight', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'w', source: a, target: b, weight: 2.5 });
        expect(g.getEdge(e)!.weight).toBe(2.5);
    });

    it('colors edges by tag', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'knows', source: a, target: b });
        const expected = g.tagColors.getColor('knows').bg;
        expect(g.edgeColors[e * 3]).toBeCloseTo(expected[0]);
        expect(g.edgeColors[e * 3 + 1]).toBeCloseTo(expected[1]);
        expect(g.edgeColors[e * 3 + 2]).toBeCloseTo(expected[2]);
    });

    it('grows edge buffers past initial capacity', () => {
        const g = new Graph({ maxEdges: 2 });
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        for (let i = 0; i < 40; i++) {
            g.addEdge({ tag: 'e', source: a, target: b, weight: i });
        }
        expect(g.numEdges).toBe(40);
        expect(g.getEdge(39)!.weight).toBe(39);
    });

    it('removes edges and reuses their slots', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e0 = g.addEdge({ tag: 'e', source: a, target: b });
        g.addEdge({ tag: 'e', source: b, target: a });

        g.removeEdge(e0);
        expect(g.isEdgeActive(e0)).toBe(false);
        expect(g.getEdge(e0)).toBeNull();
        expect(g.addEdge({ tag: 'e', source: a, target: b })).toBe(e0);
    });

    it('removing a node removes all its edges', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const c = g.addNode({ tag: 'n' });
        const ab = g.addEdge({ tag: 'e', source: a, target: b });
        const bc = g.addEdge({ tag: 'e', source: b, target: c });
        const ca = g.addEdge({ tag: 'e', source: c, target: a });

        g.removeNode(b);
        expect(g.isEdgeActive(ab)).toBe(false);
        expect(g.isEdgeActive(bc)).toBe(false);
        expect(g.isEdgeActive(ca)).toBe(true);
    });
});

describe('Graph: empty tags', () => {
    it('treats a node with an empty tag as a normal node', () => {
        const g = new Graph();
        const a = g.addNode({ tag: '', properties: { name: 'x' } });
        expect(g.isNodeActive(a)).toBe(true);
        expect(g.getNode(a)).not.toBeNull();
        expect(g.getNode(a)!.tag).toBe('');
        expect(g.fetchByTag('')).toHaveLength(1);
        expect(g.getAllTags()).toEqual(['']);
        expect(g.getRelatedNodes(a)).toEqual([]);
    });

    it('treats an edge with an empty tag as a normal edge', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: '', source: a, target: b });
        expect(g.isEdgeActive(e)).toBe(true);
        expect(g.getEdge(e)).not.toBeNull();
        expect(g.getNodeEdges(a)).toHaveLength(1);
        expect(g.getRelatedNodes(a).map(n => n.id)).toEqual([b]);
    });
});

describe('Graph: counts', () => {
    it('counts only live nodes and edges', () => {
        const g = new Graph();
        const ids = [0, 1, 2, 3].map(() => g.addNode({ tag: 'n' }));
        const e01 = g.addEdge({ tag: 'e', source: ids[0], target: ids[1] });
        g.addEdge({ tag: 'e', source: ids[2], target: ids[3] });
        g.addEdge({ tag: 'e', source: ids[1], target: ids[2] });

        g.removeNode(ids[1]); // middle node, takes 2 edges with it
        expect(g.numNodes).toBe(3);
        expect(g.numEdges).toBe(1);
        expect(g.nodeSlots).toBe(4);

        g.removeEdge(e01); // already gone with its node
        expect(g.numEdges).toBe(1);
    });

    it('does not double-count repeated removals', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        g.addNode({ tag: 'n' });
        g.removeNode(a);
        g.removeNode(a);
        g.removeNode(-1);
        expect(g.numNodes).toBe(1);
    });

    it('counts reused slots once', () => {
        const g = new Graph();
        g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.addNode({ tag: 'n' });
        g.removeNode(b);
        g.addNode({ tag: 'n' });
        expect(g.numNodes).toBe(3);
        expect(g.nodeSlots).toBe(3);
    });

    it('shrinks slots when the tail is removed', () => {
        const g = new Graph();
        g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.removeNode(b);
        expect(g.numNodes).toBe(1);
        expect(g.nodeSlots).toBe(1);
    });

    it('reuses freed slots without duplicates, in any removal order', () => {
        const g = new Graph();
        const rand = seededRandom(3);
        for (let i = 0; i < 500; i++) g.addNode({ tag: 'n' });

        // Remove a random half, in random order
        const order = [...Array(500).keys()].sort(() => rand() - 0.5);
        for (const id of order.slice(0, 250)) g.removeNode(id);
        expect(g.numNodes).toBe(250);

        // Re-add: every new id must be distinct and fit the old slots
        const added = new Set<number>();
        for (let i = 0; i < 250; i++) added.add(g.addNode({ tag: 'm' }));
        expect(added.size).toBe(250);
        expect(g.numNodes).toBe(500);
        expect(g.nodeSlots).toBe(500);
        for (let i = 0; i < 500; i++) expect(g.isNodeActive(i)).toBe(true);
    });

    it('reuses ids sequentially after removing everything', () => {
        const g = new Graph();
        const rand = seededRandom(4);
        for (let i = 0; i < 100; i++) g.addNode({ tag: 'n' });
        const order = [...Array(100).keys()].sort(() => rand() - 0.5);
        for (const id of order) g.removeNode(id);
        expect(g.nodeSlots).toBe(0);

        // Stale free-list entries must not cause duplicates
        const ids = Array.from({ length: 100 }, () => g.addNode({ tag: 'n' }));
        expect(new Set(ids).size).toBe(100);
        expect(Math.max(...ids)).toBe(99);
    });

    it('survives interleaved removals and additions', () => {
        const g = new Graph();
        const rand = seededRandom(5);
        const live = new Set<number>();
        for (let step = 0; step < 3000; step++) {
            if (live.size > 0 && rand() < 0.45) {
                const ids = [...live];
                const id = ids[Math.floor(rand() * ids.length)];
                g.removeNode(id);
                live.delete(id);
            } else {
                const id = g.addNode({ tag: 'n' });
                expect(live.has(id)).toBe(false);
                live.add(id);
            }
        }
        expect(g.numNodes).toBe(live.size);
        for (const id of live) expect(g.isNodeActive(id)).toBe(true);
    });

    it('reuses edge slots without duplicates', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const edges = Array.from({ length: 50 }, () => g.addEdge({ tag: 'e', source: a, target: b }));
        for (const e of edges.filter((_, i) => i % 3 === 0)) g.removeEdge(e);
        const again = Array.from({ length: 17 }, () => g.addEdge({ tag: 'e', source: b, target: a }));
        expect(new Set(again).size).toBe(17);
        expect(g.numEdges).toBe(50);
    });

    it('resets counts on clear', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: a, target: b });
        g.clear();
        expect(g.numNodes).toBe(0);
        expect(g.numEdges).toBe(0);
        expect(g.nodeSlots).toBe(0);
        expect(g.edgeSlots).toBe(0);
    });
});

describe('Graph: tag colors', () => {
    const rgb = (g: Graph, id: number) => Array.from(g.colors.subarray(id * 4, id * 4 + 3));

    it('re-applies tag colors after a palette change', () => {
        const g = new Graph({ palette: 'pastel' });
        const a = g.addNode({ tag: 'person' });
        const b = g.addNode({ tag: 'person' });
        const e = g.addEdge({ tag: 'knows', source: a, target: b });
        const before = rgb(g, a);

        g.tagColors.setPalette('vibrant');
        g.applyTagColors();

        expect(rgb(g, a)).not.toEqual(before);
        expect(rgb(g, a)).toEqual(rgb(g, b));
        const bg = g.tagColors.getColor('knows').bg;
        expect(Array.from(g.edgeColors.subarray(e * 3, e * 3 + 3))).toEqual(
            Array.from(new Float32Array(bg.slice(0, 3))),
        );
    });

    it('keeps explicit node colors', () => {
        const g = new Graph({ palette: 'pastel' });
        const a = g.addNode({ tag: 'person', color: '#ff0000' });
        const b = g.addNode({ tag: 'person' });
        g.setNodeColor(b, [0, 0, 1, 1]);

        g.tagColors.setPalette('vibrant');
        g.applyTagColors();
        expect(rgb(g, a)).toEqual([1, 0, 0]);
        expect(rgb(g, b)).toEqual([0, 0, 1]);
    });

    it('forgets a custom color when its slot is reused', () => {
        const g = new Graph({ palette: 'pastel' });
        g.addNode({ tag: 'x' });
        const a = g.addNode({ tag: 'person', color: '#ff0000' });
        g.addNode({ tag: 'x' });
        g.removeNode(a);
        const b = g.addNode({ tag: 'person' });
        expect(b).toBe(a);

        g.tagColors.setPalette('vibrant');
        g.applyTagColors();
        expect(rgb(g, b)).not.toEqual([1, 0, 0]);
    });

    it('keeps untagged edges gray', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: '', source: a, target: b });
        const gray = Array.from(g.edgeColors.subarray(e * 3, e * 3 + 3));
        g.tagColors.setPalette('vibrant');
        g.applyTagColors();
        expect(Array.from(g.edgeColors.subarray(e * 3, e * 3 + 3))).toEqual(gray);
    });
});

describe('Graph: queries', () => {
    function sample() {
        const g = new Graph();
        const john = g.addNode({ tag: 'person', properties: { name: 'John', surname: 'Doe' } });
        const mary = g.addNode({ tag: 'person', properties: { name: 'Mary', surname: 'Doe' } });
        const tom = g.addNode({ tag: 'person', properties: { name: 'Tom', surname: 'Smith' } });
        const acme = g.addNode({ tag: 'company', properties: { name: 'Acme' } });
        g.addEdge({ tag: 'marriedTo', source: john, target: mary });
        g.addEdge({ tag: 'worksAt', source: john, target: acme });
        g.addEdge({ tag: 'worksAt', source: tom, target: acme });
        return { g, john, mary, tom, acme };
    }

    it('fetches nodes by tag', () => {
        const { g } = sample();
        expect(g.fetchByTag('person').map(n => n.properties.name)).toEqual(['John', 'Mary', 'Tom']);
        expect(g.fetchByTag('company')).toHaveLength(1);
        expect(g.fetchByTag('missing')).toEqual([]);
    });

    it('fetches nodes by tag and property filter', () => {
        const { g } = sample();
        const does = g.fetchByTag('person', { surname: 'Doe' });
        expect(does.map(n => n.properties.name)).toEqual(['John', 'Mary']);
        expect(g.fetchByTag('person', { surname: 'Doe', name: 'Mary' })).toHaveLength(1);
    });

    it('returns the edges of a node', () => {
        const { g, john, acme } = sample();
        expect(g.getNodeEdges(john).map(e => e.tag).sort()).toEqual(['marriedTo', 'worksAt']);
        expect(g.getNodeEdges(acme)).toHaveLength(2);
    });

    it('returns related nodes in both directions', () => {
        const { g, john, mary, acme, tom } = sample();
        expect(g.getRelatedNodes(john).map(n => n.id).sort()).toEqual([mary, acme].sort());
        expect(g.getRelatedNodes(acme).map(n => n.id).sort()).toEqual([john, tom].sort());
    });

    it('lists unique tags', () => {
        const { g } = sample();
        expect(g.getAllTags().sort()).toEqual(['company', 'person']);
    });

    it('iterates only active ids', () => {
        const { g, mary } = sample();
        g.removeNode(mary);
        expect([...g.activeNodeIds()]).not.toContain(mary);
        expect([...g.activeNodeIds()]).toHaveLength(3);
        expect([...g.activeEdgeIds()]).toHaveLength(2);
    });
});

describe('Graph: adjacency index', () => {
    /** Reference: scan every edge */
    const scan = (g: Graph, node: number) => {
        const ids: number[] = [];
        for (const id of g.activeEdgeIds()) {
            if (g.edgeIndices[id * 2] === node || g.edgeIndices[id * 2 + 1] === node) ids.push(id);
        }
        return ids;
    };

    it('stays consistent through random adds and removals, before and after it is built', () => {
        const g = new Graph();
        const rand = seededRandom(11);
        for (let i = 0; i < 200; i++) g.addNode({ tag: 'n' });

        for (let round = 0; round < 6; round++) {
            for (let i = 0; i < 300; i++) {
                const a = Math.floor(rand() * 200), b = Math.floor(rand() * 200);
                if (g.isNodeActive(a) && g.isNodeActive(b)) g.addEdge({ tag: 'e', source: a, target: b });
            }
            if (round % 2 === 1) {
                // Querying builds the index; later rounds maintain it
                for (let n = 0; n < 200; n += 13) expect(g.getNodeEdgeIds(n)).toEqual(scan(g, n));
            }
            for (let i = 0; i < 20; i++) g.removeNode(Math.floor(rand() * 200));
            for (let i = 0; i < 30; i++) g.removeEdge(Math.floor(rand() * g.edgeSlots));
            for (let i = 0; i < 20; i++) g.addNode({ tag: 'n' });
        }
        for (let n = 0; n < 200; n++) expect(g.getNodeEdgeIds(n)).toEqual(scan(g, n));
    });

    it('removes a hub and all its edges, keeping the others', () => {
        const g = new Graph();
        const hub = g.addNode({ tag: 'hub' });
        const leaves = Array.from({ length: 5000 }, () => g.addNode({ tag: 'leaf' }));
        for (const l of leaves) g.addEdge({ tag: 'e', source: hub, target: l });
        for (let i = 1; i < leaves.length; i++) g.addEdge({ tag: 'chain', source: leaves[i - 1], target: leaves[i] });
        expect(g.getNodeEdges(leaves[10])).toHaveLength(3);

        g.removeNode(hub);
        expect(g.numEdges).toBe(leaves.length - 1);
        expect(g.getNodeEdges(leaves[10]).map(e => e.tag)).toEqual(['chain', 'chain']);
        expect(g.getNodeEdges(hub)).toEqual([]);
    });

    it('lists self-loops once', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'loop', source: a, target: a });
        expect(g.getNodeEdges(a)).toHaveLength(1);
        expect(g.getRelatedNodes(a).map(n => n.id)).toEqual([a]);
    });

    it('removing a node after a bulk load removes exactly its edges', () => {
        const g = new Graph();
        for (let i = 0; i < 100; i++) g.addNode({ tag: 'n' });
        for (let i = 0; i < 1000; i++) g.addEdge({ tag: 'e', source: i % 100, target: (i * 7 + 3) % 100 });
        const before = g.numEdges;
        const own = scan(g, 42).length;
        g.removeNode(42);
        expect(g.numEdges).toBe(before - own);
        expect(scan(g, 42)).toEqual([]);
    });
});

describe('Graph: lifecycle', () => {
    it('notifies removal listeners before removing', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'e', source: a, target: b });
        const log: string[] = [];
        const off = g.onRemove((type, id) => {
            // Still there to look up
            if (type === 'node') expect(g.isNodeActive(id)).toBe(true);
            if (type === 'edge') expect(g.isEdgeActive(id)).toBe(true);
            log.push(`${type}:${id}`);
        });
        g.removeNode(a);
        g.removeNode(a);
        g.clear();
        off();
        g.clear();
        expect(log).toEqual([`node:${a}`, `edge:${e}`, 'clear:-1']);
    });

    it('clears everything', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'e', source: a, target: b });

        g.clear();
        expect(g.numNodes).toBe(0);
        expect(g.numEdges).toBe(0);
        expect(g.getNode(a)).toBeNull();
        expect(g.getEdge(0)).toBeNull();
        expect([...g.activeNodeIds()]).toEqual([]);
        expect(g.tagColors.getAll().size).toBe(0);
    });

    it('forgets old edges after clear', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        g.addEdge({ tag: 'old', source: a, target: b });
        g.clear();

        // Same ids get reused: node 0 must not still "own" edge 0
        const c = g.addNode({ tag: 'n' });
        const d = g.addNode({ tag: 'n' });
        const e = g.addNode({ tag: 'n' });
        const de = g.addEdge({ tag: 'new', source: d, target: e });

        g.removeNode(c);
        expect(g.isEdgeActive(de)).toBe(true);
        expect(g.getEdge(de)!.tag).toBe('new');
        expect(g.getNodeEdges(d)).toHaveLength(1);
    });

    it('starts fresh ids after clear', () => {
        const g = new Graph();
        g.addNode({ tag: 'n' });
        g.addNode({ tag: 'n' });
        g.clear();
        expect(g.addNode({ tag: 'n' })).toBe(0);
    });

    it('re-randomizes positions inside [-1, 1]', () => {
        const g = new Graph();
        for (let i = 0; i < 50; i++) g.addNode({ tag: 'n', x: 5, y: 5 });
        g.resetPositions();
        for (const v of g.positions.subarray(0, 100)) {
            expect(Math.abs(v)).toBeLessThanOrEqual(1);
        }
        expect(g.dirtyNodes).toBe(true);
        expect(g.dirtyEdges).toBe(true);
    });
});

describe('Graph: handles', () => {
    it('maps ids to slots and back, rejecting stale ones', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        expect(g.nodeHandle(a)).toBe(a);           // first use: id = slot
        expect(g.nodeSlot(a)).toBe(a);
        g.removeNode(a);
        expect(g.nodeSlot(a)).toBe(-1);
        const b = g.addNode({ tag: 'n' });
        expect(b).toBe(a);                          // slot reused
        expect(g.nodeHandle(b)).not.toBe(a);        // under a new id
        expect(g.nodeSlot(g.nodeHandle(b))).toBe(b);
        expect(g.getNode(b)!.id).toBe(g.nodeHandle(b));
        for (const bad of [-1, 1.5, NaN, Infinity]) expect(g.nodeSlot(bad)).toBe(-1);
    });
});

describe('Graph: seeded positions', () => {
    const positionsOf = (g: Graph) => Array.from(g.positions.subarray(0, g.nodeSlots * 2));

    function build(seed?: number, keys: string[] = []): Graph {
        const g = new Graph({ seed });
        for (let i = 0; i < 20; i++) g.addNode({ tag: 't' });
        for (const key of keys) g.addNode({ tag: 't', key });
        return g;
    }

    it('gives the same positions on every run', () => {
        expect(positionsOf(build())).toEqual(positionsOf(build()));
        expect(positionsOf(build(42))).toEqual(positionsOf(build(42)));
    });

    it('gives different positions for different seeds', () => {
        expect(positionsOf(build(1))).not.toEqual(positionsOf(build(2)));
    });

    it('keeps positions in [-1, 1]', () => {
        const g = build(7, ['a', 'b', 'c']);
        for (const v of positionsOf(g)) {
            expect(v).toBeGreaterThanOrEqual(-1);
            expect(v).toBeLessThan(1);
        }
    });

    it('places a keyed node by its key, whatever the insertion order', () => {
        const a = new Graph({ seed: 3 });
        const b = new Graph({ seed: 3 });
        const keys = ['n:1', 'n:2', 'n:3', 'n:4'];
        for (const key of keys) a.addNode({ tag: 't', key });
        b.addNode({ tag: 't' }); // an unkeyed node first shifts nothing
        for (const key of [...keys].reverse()) b.addNode({ tag: 't', key });
        for (const key of keys) {
            const na = a.getNode(a.nodeSlotByKey(key)!)!;
            const nb = b.getNode(b.nodeSlotByKey(key)!)!;
            expect([nb.x, nb.y]).toEqual([na.x, na.y]);
        }
    });

    it('keeps a given coordinate and seeds only the missing one', () => {
        const g = new Graph();
        const id = g.addNode({ tag: 't', x: 5 });
        expect(g.getNode(id)!.x).toBe(5);
        expect(Math.abs(g.getNode(id)!.y)).toBeLessThanOrEqual(1);
    });

    it('starts over after clear()', () => {
        const g = build(9);
        const before = positionsOf(g);
        g.clear();
        for (let i = 0; i < 20; i++) g.addNode({ tag: 't' });
        expect(positionsOf(g)).toEqual(before);
    });

    it('resetPositions() gives a new but reproducible arrangement', () => {
        const a = build(5);
        const b = build(5);
        const before = positionsOf(a);
        a.resetPositions();
        b.resetPositions();
        expect(positionsOf(a)).not.toEqual(before);
        expect(positionsOf(a)).toEqual(positionsOf(b));
    });

    it('spreads hashed keys evenly', () => {
        // 4×4 buckets over 4000 keys: each should get ~250
        const buckets = new Array(16).fill(0);
        for (let i = 0; i < 4000; i++) {
            const [u, v] = hashPoint(`node-${i}`, 1);
            buckets[Math.floor(u * 4) * 4 + Math.floor(v * 4)]++;
        }
        for (const count of buckets) {
            expect(count).toBeGreaterThan(180);
            expect(count).toBeLessThan(320);
        }
    });

    it('runs the force layout deterministically, coincident nodes included', () => {
        const run = () => {
            const g = new Graph();
            for (let i = 0; i < 30; i++) g.addNode({ tag: 't' });
            // Two pairs on the very same spot
            g.addNode({ tag: 't', x: 0, y: 0 });
            g.addNode({ tag: 't', x: 0, y: 0 });
            for (let i = 0; i < 29; i++) g.addEdge({ tag: 'e', source: i, target: i + 1 });
            for (const theta of [0, 0.5]) {
                const layout = new ForceLayout(g, { barnesHutTheta: theta });
                layout.step(50);
            }
            return positionsOf(g);
        };
        const first = run();
        expect(first.every(Number.isFinite)).toBe(true);
        expect(run()).toEqual(first);
    });
});

describe('Graph: edge lanes (parallel edges, self-loops)', () => {
    function graphWith(n: number): Graph {
        const g = new Graph();
        for (let i = 0; i < n; i++) g.addNode({ tag: 'n' });
        return g;
    }
    const link = (g: Graph, a: number, b: number) => g.addEdge({ tag: 'e', source: a, target: b });

    it('gives each edge of a pair its own lane, either direction', () => {
        const g = graphWith(3);
        const e = [link(g, 0, 1), link(g, 1, 0), link(g, 0, 1), link(g, 1, 2), link(g, 2, 2), link(g, 2, 2)];
        const lanes = g.edgeLanes();
        expect(e.map((id) => lanes[id])).toEqual([0, 1, 2, 0, 0, 1]);
    });

    it('keeps lanes stable on removal, and reuses the lowest free one', () => {
        const g = graphWith(2);
        g.edgeLanes(); // built: maintained incrementally from here
        const a = link(g, 0, 1), b = link(g, 0, 1), c = link(g, 1, 0);
        g.removeEdge(a);
        expect([g.edgeLanes()[b], g.edgeLanes()[c]]).toEqual([1, 2]); // untouched
        const d = link(g, 0, 1);
        expect(g.edgeLanes()[d]).toBe(0);
        g.removeNode(0);
        const e = link(g, 1, g.addNode({ tag: 'n' }));
        expect(g.edgeLanes()[e]).toBe(0);
    });

    it('builds the same lanes lazily as incrementally', () => {
        const rand = seededRandom(5);
        const lazy = graphWith(40), eager = graphWith(40);
        eager.edgeLanes();
        const ids: number[] = [];
        for (let i = 0; i < 3000; i++) {
            const a = Math.floor(rand() * 40), b = Math.floor(rand() * 40);
            ids.push(link(lazy, a, b));
            link(eager, a, b);
        }
        // Reference: lowest free lane per unordered pair, in insertion order
        const taken = new Map<string, number>();
        const expected = ids.map((id) => {
            const a = lazy.edgeIndices[id * 2], b = lazy.edgeIndices[id * 2 + 1];
            const key = `${Math.min(a, b)}-${Math.max(a, b)}`;
            const mask = taken.get(key) ?? 0;
            let lane = 0;
            while (lane < 31 && mask & (1 << lane)) lane++;
            taken.set(key, mask | (1 << lane));
            return lane;
        });
        expect(ids.map((id) => lazy.edgeLanes()[id])).toEqual(expected);
        expect(ids.map((id) => eager.edgeLanes()[id])).toEqual(expected);
    });

    it('survives many pairs (index growth) and clear()', () => {
        const g = graphWith(2000);
        g.edgeLanes();
        for (let i = 0; i < 1999; i++) link(g, i, i + 1);
        const again = link(g, 1000, 999);
        expect(g.edgeLanes()[again]).toBe(1);
        g.clear();
        for (let i = 0; i < 2; i++) g.addNode({ tag: 'n' });
        expect(g.edgeLanes()[link(g, 0, 1)]).toBe(0);
    });

    it('shares the last lane past 32 edges', () => {
        const g = graphWith(2);
        const ids = Array.from({ length: 40 }, () => link(g, 0, 1));
        const lanes = ids.map((id) => g.edgeLanes()[id]);
        expect(lanes.slice(0, 32)).toEqual(Array.from({ length: 32 }, (_, i) => i));
        expect(new Set(lanes.slice(32))).toEqual(new Set([31]));
    });
});

describe('Graph: visibility', () => {
    it('hides nodes, and with them their edges', () => {
        const g = new Graph();
        const [a, b, c] = [0, 1, 2].map(() => g.addNode({ tag: 'n' }));
        const ab = g.addEdge({ tag: 'e', source: a, target: b });
        const bc = g.addEdge({ tag: 'e', source: b, target: c });
        const v = g.visibilityVersion;
        g.setNodeHidden(a, true);
        expect(g.visibilityVersion).toBeGreaterThan(v);
        expect([g.isNodeVisible(a), g.isNodeVisible(b)]).toEqual([false, true]);
        expect([g.isEdgeVisible(ab), g.isEdgeVisible(bc)]).toEqual([false, true]);
        expect(g.isEdgeHidden(ab)).toBe(false); // hidden through its node only
        g.setEdgeHidden(bc, true);
        expect(g.isEdgeVisible(bc)).toBe(false);
        g.setNodeHidden(a, false);
        g.setEdgeHidden(bc, false);
        expect(g.hasHidden).toBe(false);
        expect([g.isEdgeVisible(ab), g.isEdgeVisible(bc)]).toEqual([true, true]);
    });

    it('marks the edges of a hidden node for re-upload', () => {
        const g = new Graph();
        const [a, b, c] = [0, 1, 2].map(() => g.addNode({ tag: 'n' }));
        const ab = g.addEdge({ tag: 'e', source: a, target: b });
        g.addEdge({ tag: 'e', source: b, target: c });
        g.takeEdgeEdits();
        g.setNodeHidden(a, true);
        expect(g.takeEdgeEdits()).toEqual([ab]);
    });

    it("doesn't pass hidden state on to the next node or edge in a slot", () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        const b = g.addNode({ tag: 'n' });
        const e = g.addEdge({ tag: 'e', source: a, target: b });
        g.setNodeHidden(a, true);
        g.setEdgeHidden(e, true);
        g.removeNode(a); // its edge goes too
        expect(g.hasHidden).toBe(false);
        const a2 = g.addNode({ tag: 'n' });
        expect(a2).toBe(a);
        expect(g.isNodeVisible(a2)).toBe(true);
        g.setNodeHidden(b, true);
        g.clear();
        expect(g.hasHidden).toBe(false);
        expect(g.isNodeVisible(g.addNode({ tag: 'n' }))).toBe(true);
    });

    it('ignores removed nodes and edges', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        g.removeNode(a);
        g.setNodeHidden(a, true);
        g.setEdgeHidden(7, true);
        expect(g.hasHidden).toBe(false);
    });
});

describe('Graph: edge styles', () => {
    function pair() {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' }), b = g.addNode({ tag: 'n' });
        return { g, a, b };
    }

    it('packs width, opacity and dash, and reads them back', () => {
        const { g, a, b } = pair();
        const e = g.addEdge({ tag: 'e', source: a, target: b, width: 2.5, opacity: 0.4, dash: 'dotted' });
        expect(g.getEdgeStyle(e)).toEqual({ width: 2.5, opacity: expect.closeTo(0.4, 2), dash: 'dotted' });
        expect(g.edgeStyleWord(e)).toBe((40 | (Math.round(0.4 * 254 + 1) << 16) | (2 << 24)) >>> 0);
        expect(g.getEdge(e)).toMatchObject({ width: 2.5, dash: 'dotted' });
    });

    it('changes parts of it, and null goes back to the default', () => {
        const { g, a, b } = pair();
        const e = g.addEdge({ tag: 'e', source: a, target: b });
        expect(g.getEdgeStyle(e)).toEqual({});
        g.takeEdgeEdits();
        g.setEdgeStyle(e, { width: 3 });
        g.setEdgeStyle(e, { dash: 'dashed' });
        expect(g.getEdgeStyle(e)).toEqual({ width: 3, dash: 'dashed' });
        expect(g.takeEdgeEdits()).toEqual([e]);
        g.setEdgeStyle(e, { width: null, dash: null });
        expect(g.getEdgeStyle(e)).toEqual({});
        expect(g.maxEdgeWidth).toBe(3); // an upper bound
    });

    it("doesn't pass a style on to the next edge in a slot, and costs nothing until used", () => {
        const { g, a, b } = pair();
        const plain = g.addEdge({ tag: 'e', source: a, target: b });
        expect(g.hasEdgeWidths).toBe(false);
        const e = g.addEdge({ tag: 'e', source: a, target: b, width: 4 });
        g.removeEdge(e);
        const again = g.addEdge({ tag: 'e', source: a, target: b });
        expect(again).toBe(e);
        expect(g.getEdgeStyle(again)).toEqual({});
        expect(g.edgeStyleWord(plain)).toBe(0);
    });
});

describe('Graph: node styles', () => {
    it('sets, reads back and resets shape, border and icon / image', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n', shape: 'hexagon', borderWidth: 2.5, borderColor: '#ff0000', icon: '★' });
        expect(g.getNodeStyle(a)).toEqual({ shape: 'hexagon', borderWidth: 2.5, borderColor: [1, 0, 0, 1], icon: '★' });
        expect(g.getNode(a)).toMatchObject({ shape: 'hexagon', icon: '★' });
        const v = g.nodeStyleVersion;
        g.setNodeStyle(a, { shape: null, icon: null, image: 'avatar.png' });
        expect(g.nodeStyleVersion).toBeGreaterThan(v);
        expect(g.getNodeStyle(a)).toEqual({ borderWidth: 2.5, borderColor: [1, 0, 0, 1], image: 'avatar.png' });
    });

    it('costs nothing until used, and starts plain in a reused slot', () => {
        const g = new Graph();
        const a = g.addNode({ tag: 'n' });
        expect(g.hasNodeStyles).toBe(false);
        expect(g.getNodeStyle(a)).toEqual({});
        const b = g.addNode({ tag: 'n', shape: 'square', icon: 'x' });
        g.removeNode(b);
        const c = g.addNode({ tag: 'n' });
        expect(c).toBe(b);
        expect(g.getNodeStyle(c)).toEqual({});
        // Growth keeps them (and new slots plain)
        for (let i = 0; i < 5000; i++) g.addNode({ tag: 'n' });
        g.setNodeStyle(a, { shape: 'diamond' });
        expect(g.getNodeStyle(a)).toEqual({ shape: 'diamond' });
        expect(g.getNodeStyle(4000)).toEqual({});
    });
});
