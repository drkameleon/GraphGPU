// @vitest-environment happy-dom
// ============================================================
// graphGPU - Groups: collapse nodes into one and back (#104)
// ============================================================

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { GraphGPU, type NodeId } from '../src/index';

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

/** The drawn edges: "source→target tag ×count", sorted */
function drawn(): string[] {
    const graph = g.getGraph();
    const out: string[] = [];
    for (const slot of graph.activeEdgeIds()) {
        if (!graph.isEdgeVisible(slot)) continue;
        const e = graph.getEdge(slot)!;
        const name = (id: NodeId) => String(g.what(id)!.properties.name);
        out.push(`${name(e.source)}→${name(e.target)} ${e.tag}${e.properties.count ? ` ×${e.properties.count}` : ''}`);
    }
    return out.sort();
}

/** A director with movies, actors in them */
function cast() {
    const nolan = g.put('Person', { name: 'Nolan' }, { x: 0, y: 0 });
    const movies = ['Heat', 'Memento', 'Tenet'].map((name, i) => g.put('Movie', { name }, { x: i, y: 1 }));
    const ann = g.put('Person', { name: 'Ann' }, { x: 5, y: 5 });
    for (const m of movies) g.link(nolan, 'DIRECTED', m);
    g.link(ann, 'ACTED_IN', movies[0]);
    g.link(ann, 'ACTED_IN', movies[1]);
    g.link(movies[0], 'SEQUEL', movies[1]);
    return { nolan, movies, ann };
}

describe('group / ungroup', () => {
    it('collapses nodes into one, with their outside edges merged and counted', () => {
        const { movies } = cast();
        const group = g.group(movies, { label: 'Movies' });
        expect(g.isGroup(group)).toBe(true);
        expect(g.what(group)).toMatchObject({ tag: 'group', properties: { name: 'Movies', count: 3 } });
        expect(movies.every((m) => !g.isVisible(m) && g.getGroupOf(m) === group)).toBe(true);
        // In the middle of its members
        expect(g.getNodeScreenPosition(group)).not.toBeNull();
        const graph = g.getGraph();
        const slot = graph.nodeSlot(group);
        expect([graph.positions[slot * 2], graph.positions[slot * 2 + 1]]).toEqual([1, 1]);
        // Edges inside the group (SEQUEL) drop out
        expect(drawn()).toEqual(['Ann→Movies ACTED_IN ×2', 'Nolan→Movies DIRECTED ×3']);
    });

    it('ungroups back to the same graph, members moved along with the group', () => {
        const { movies } = cast();
        const before = drawn();
        const group = g.group(movies);
        g.update(group, { x: 11, y: 1 }); // dragged 10 to the right
        expect(g.ungroup(group).sort()).toEqual([...movies].sort());
        expect(g.what(group)).toBeNull();
        expect(drawn()).toEqual(before);
        expect(movies.every((m) => g.isVisible(m) && g.getGroupOf(m) === null)).toBe(true);
        const graph = g.getGraph();
        expect(graph.positions[graph.nodeSlot(movies[0]) * 2]).toBe(10);
    });

    it('nests: groups of groups, edges between groups', () => {
        const { nolan, movies, ann } = cast();
        const films = g.group(movies, { label: 'Films' });
        const people = g.group([nolan, ann], { label: 'People' });
        expect(drawn()).toEqual(['People→Films ACTED_IN ×2', 'People→Films DIRECTED ×3']);
        const all = g.group([films, people], { label: 'All' });
        expect(drawn()).toEqual([]);
        expect(g.getGroupMembers(all).sort()).toEqual([films, people].sort());

        // Dissolving an inner group: its members join the outer one
        g.ungroup(films);
        expect(drawn()).toEqual([]);
        expect(movies.every((m) => g.getGroupOf(m) === all && !g.isVisible(m))).toBe(true);

        g.ungroup(all);
        expect(drawn()).toEqual([
            'Heat→Memento SEQUEL',
            'People→Heat ACTED_IN ×1', 'People→Heat DIRECTED ×1',
            'People→Memento ACTED_IN ×1', 'People→Memento DIRECTED ×1',
            'People→Tenet DIRECTED ×1',
        ]);
        g.ungroup(people);
        expect(drawn()).toEqual([
            'Ann→Heat ACTED_IN', 'Ann→Memento ACTED_IN', 'Heat→Memento SEQUEL',
            'Nolan→Heat DIRECTED', 'Nolan→Memento DIRECTED', 'Nolan→Tenet DIRECTED',
        ]);
    });

    it("keeps grouped nodes hidden through filter() and showAll(), and the user's own hiding through ungroup", () => {
        const { nolan, movies } = cast();
        g.setVisible(movies[2], false);
        const group = g.group(movies);
        g.showAll();
        expect(movies.some((m) => g.isVisible(m))).toBe(false);
        g.filter((n) => n.tag !== 'Person');
        expect(g.isVisible(nolan)).toBe(false);
        expect(g.isVisible(group)).toBe(true);
        g.showAll();
        g.setVisible(movies[2], false);
        g.ungroup(group);
        expect([g.isVisible(movies[0]), g.isVisible(movies[2])]).toEqual([true, false]);
    });

    it('follows edges added to grouped nodes, and nodes removed', async () => {
        const { movies, ann } = cast();
        const group = g.group(movies, { label: 'Movies' });
        g.link(ann, 'ACTED_IN', movies[2]);
        expect(drawn()).toContain('Ann→Movies ACTED_IN ×3');
        g.unput(ann);
        await Promise.resolve();
        expect(drawn()).toEqual(['Nolan→Movies DIRECTED ×3']);
        // A member removed: the group goes on without it
        g.unput(movies[0]);
        await Promise.resolve();
        expect(g.getGroupMembers(group)).toHaveLength(2);
        expect(drawn()).toEqual(['Nolan→Movies DIRECTED ×2']);
        // The group node removed: its members come back
        g.unput(group);
        await Promise.resolve();
        expect(drawn()).toEqual(['Nolan→Memento DIRECTED', 'Nolan→Tenet DIRECTED']);
        expect(g.getGroupOf(movies[1])).toBeNull();
    });

    it('rejects nodes that are missing or already grouped', () => {
        const { movies } = cast();
        expect(() => g.group([])).toThrow();
        expect(() => g.group([12345])).toThrow(/not an existing node/);
        g.group(movies.slice(0, 2));
        expect(() => g.group([movies[1], movies[2]])).toThrow(/already in a group/);
        expect(g.ungroup(movies[2])).toEqual([]); // not a group
    });

    it('saves the members, not the groups (toJSON)', () => {
        const { movies } = cast();
        g.setVisible(movies[2], false);
        const before = g.toJSON();
        g.group(movies, { label: 'Movies' });
        expect(g.toJSON()).toEqual(before);
    });

    it('starts over on clear()', () => {
        const { movies } = cast();
        g.group(movies);
        g.clear();
        const a = g.put('X', { name: 'a' });
        const b = g.put('X', { name: 'b' });
        g.link(a, 'E', b);
        expect(drawn()).toEqual(['a→b E']);
    });
});
