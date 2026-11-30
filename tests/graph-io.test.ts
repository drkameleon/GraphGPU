// @vitest-environment happy-dom
// ============================================================
// graphGPU - Save / load (toJSON / fromJSON) and other formats
// ============================================================

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { GraphGPU, parseEdgeList, parseGraphML, parseGEXF, type GraphData } from '../src/index';

let canvas: HTMLCanvasElement;
let g: GraphGPU;

beforeEach(() => {
    canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    g = new GraphGPU({ canvas });
});

afterEach(() => {
    g.destroy();
    canvas.remove();
});

/** A graph with a bit of everything */
function sample(on: GraphGPU) {
    const a = on.put('Person', { name: 'Alice', age: 30 }, { key: 'p:1', x: 1, y: 2, color: '#ff000080', size: 9, shape: 'square' });
    const b = on.put('Person', { name: 'Bob' }, { x: -1, y: 0.5, borderWidth: 2, borderColor: '#00ff00', icon: '★' });
    const c = on.put('Movie', { title: 'Heat' }, { x: 0, y: -1 });
    on.link(a, 'KNOWS', b, { since: 2001 }, { key: 'r:1', weight: 2, dash: 'dashed', width: 3 });
    on.link(a, 'ACTED_IN', c, {}, { opacity: 0.5 });
    on.link(b, 'ACTED_IN', c);
    on.updateEdge(on.edge('r:1')!.id, { color: '#0000ff' });
    on.pinNode(b);
    on.setVisible(c, false);
    return { a, b, c };
}

describe('toJSON / fromJSON', () => {
    it('saves nodes and edges with what was set on them', () => {
        sample(g);
        const data = g.toJSON();
        expect(data).toMatchObject({ format: 'graphgpu', version: 1 });
        expect(data.nodes).toEqual([
            { id: 0, key: 'p:1', tag: 'Person', properties: { name: 'Alice', age: 30 }, x: 1, y: 2, size: 9, color: '#ff000080', shape: 'square' },
            { id: 1, tag: 'Person', properties: { name: 'Bob' }, x: -1, y: 0.5, borderWidth: 2, borderColor: '#00ff00', icon: '★', pinned: true },
            { id: 2, tag: 'Movie', properties: { title: 'Heat' }, x: 0, y: -1, hidden: true },
        ]);
        expect(data.edges).toEqual([
            { key: 'r:1', tag: 'KNOWS', source: 0, target: 1, weight: 2, properties: { since: 2001 }, color: '#0000ff', width: 3, dash: 'dashed' },
            { tag: 'ACTED_IN', source: 0, target: 2, opacity: expect.closeTo(0.5, 2) },
            { tag: 'ACTED_IN', source: 1, target: 2 },
        ]);
        // JSON.stringify goes through it
        expect(JSON.parse(JSON.stringify(g))).toEqual(JSON.parse(JSON.stringify(data)));
    });

    it('loads back the same graph', () => {
        sample(g);
        const data = JSON.parse(JSON.stringify(g)) as GraphData;
        const canvas2 = document.createElement('canvas');
        const h = new GraphGPU({ canvas: canvas2 });
        h.put('Old', {});
        const { nodes, edges } = h.fromJSON(data);
        expect(nodes).toHaveLength(3);
        expect(edges).toHaveLength(3);
        expect(h.nodeCount).toBe(3); // replaced, not added
        expect(h.toJSON()).toEqual(data);
        expect(h.what('p:1')?.properties).toEqual({ name: 'Alice', age: 30 });
        expect(h.isPinned(nodes[1])).toBe(true);
        h.destroy();
    });

    it('adds to the graph with merge, and says the new ids', () => {
        g.put('Old', {});
        const { nodes, edges } = g.fromJSON({
            format: 'graphgpu', version: 1,
            nodes: [{ id: 'a', tag: 'X' }, { id: 'b', tag: 'X' }],
            edges: [{ tag: 'E', source: 'a', target: 'b' }],
        }, { merge: true });
        expect(g.nodeCount).toBe(3);
        expect(g.edge(edges[0])).toMatchObject({ source: nodes[0], target: nodes[1] });
    });

    it("leaves the graph alone when the data is bad", () => {
        sample(g);
        const before = g.toJSON();
        const bad = (data: object, options?: { merge?: boolean }) => expect(() => g.fromJSON(data as GraphData, options)).toThrow();
        bad({ nodes: 'no' });
        bad({ format: 'other', nodes: [], edges: [] });
        bad({ version: 99, nodes: [], edges: [] });
        bad({ nodes: [{ id: 1, tag: 'a' }, { id: 1, tag: 'b' }], edges: [] });
        bad({ nodes: [{ id: 1, tag: 'a' }], edges: [{ tag: 'e', source: 1, target: 2 }] });
        bad({ nodes: [{ id: 1, tag: 'a', key: 'p:1' }], edges: [] }, { merge: true }); // key already there
        expect(g.toJSON()).toEqual(before);
    });

    it("doesn't save what style rules set", () => {
        const h = new GraphGPU({ canvas });
        h.setStyle({ nodes: { Person: { color: '#123456', size: 20 } } });
        const ruledId = h.put('Person', {}, { x: 0, y: 0 });
        h.put('Person', {}, { x: 0, y: 0, color: '#ff0000' });
        // (the rule did apply)
        const graph = h.getGraph();
        const slot = graph.nodeSlot(ruledId);
        expect(graph.sizes[slot]).toBe(20);
        expect(Math.round(graph.colors[slot * 4 + 2] * 255)).toBe(0x56);
        const [ruled, own] = h.toJSON().nodes;
        expect(ruled.color).toBeUndefined();
        expect(ruled.size).toBeUndefined();
        expect(own.color).toBe('#ff0000');
        h.destroy();
    });
});

describe('parseEdgeList', () => {
    it('reads "source target [weight]" lines, skipping comments', () => {
        const data = parseEdgeList('# a comment\na b\nb,c,2.5\n\n% another\nc\ta\nd\n', { tag: 'city', edgeTag: 'road' });
        expect(data.nodes.map((n) => n.id)).toEqual(['a', 'b', 'c', 'd']);
        expect(data.nodes[0]).toEqual({ id: 'a', tag: 'city', properties: { name: 'a' } });
        expect(data.edges).toEqual([
            { tag: 'road', source: 'a', target: 'b' },
            { tag: 'road', source: 'b', target: 'c', weight: 2.5 },
            { tag: 'road', source: 'c', target: 'a' },
        ]);
        g.fromJSON(data);
        expect(g.nodeCount).toBe(4);
        expect(g.edgeCount).toBe(3);
    });
});

// GraphML: in the browser tests (happy-dom's XML parser rejects attr.name)
describe('GraphML', () => {
    it('rejects broken XML', () => {
        expect(() => parseGraphML('<graphml><node></graphml>')).toThrow(/invalid GraphML/);
    });
});

describe('GEXF', () => {
    it('reads attributes, labels and viz data', () => {
        const data = parseGEXF(`<?xml version="1.0"?>
<gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz" version="1.3">
  <graph defaultedgetype="directed">
    <attributes class="node"><attribute id="0" title="type" type="string"/><attribute id="1" title="score" type="float"/></attributes>
    <nodes>
      <node id="a" label="Alice"><attvalues><attvalue for="0" value="Person"/><attvalue for="1" value="0.5"/></attvalues>
        <viz:position x="10" y="-4" z="0"/><viz:color r="255" g="0" b="0"/><viz:size value="12"/></node>
      <node id="b" label="Bob"/>
    </nodes>
    <edges><edge id="0" source="a" target="b" weight="2"/></edges>
  </graph>
</gexf>`);
        expect(data.nodes).toEqual([
            { id: 'a', tag: 'Person', x: 10, y: -4, color: 'rgb(255, 0, 0)', size: 12, properties: { name: 'Alice', score: 0.5 } },
            { id: 'b', tag: 'node', properties: { name: 'Bob' } },
        ]);
        expect(data.edges).toEqual([{ tag: 'edge', source: 'a', target: 'b', weight: 2, properties: {} }]);
        g.fromJSON(data);
        expect(g.nodeCount).toBe(2);
    });
});
