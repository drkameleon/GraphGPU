// @vitest-environment happy-dom
// ============================================================
// graphGPU - Style rules tests
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GraphGPU } from '../src/index';
import { parseColor } from '../src/utils/color';

let canvas: HTMLCanvasElement;
let g: GraphGPU;

beforeEach(() => {
    vi.stubGlobal('requestAnimationFrame', () => 1);
    vi.stubGlobal('cancelAnimationFrame', () => {});
    canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    g = new GraphGPU({ canvas });
});

afterEach(() => {
    canvas.remove();
    vi.unstubAllGlobals();
});

const color = (id: number) => { const n = g.what(id)!; return [n.r, n.g, n.b]; };
const near = (a: number[], b: number[]) => a.every((v, i) => Math.abs(v - b[i]) < 0.01);

describe('setStyle', () => {
    it('styles nodes by tag, with "*" for all', () => {
        const ann = g.put('Person', { name: 'Ann' });
        const heat = g.put('Movie', { title: 'Heat' });
        g.setStyle({ nodes: { '*': { size: 4, shape: 'square' }, Person: { color: '#4c8eda', size: 9, icon: '👤' } } });
        expect(g.what(ann)).toMatchObject({ size: 9, shape: 'square', icon: '👤' });
        expect(near(color(ann), parseColor('#4c8eda').slice(0, 3))).toBe(true);
        expect(g.what(heat)).toMatchObject({ size: 4, shape: 'square' });
    });

    it('maps properties: numbers linearly over the data, colors by value or gradient', () => {
        const ids = [0, 5, 10].map((score) => g.put('n', { score, community: score > 4 ? 'b' : 'a' }));
        g.setStyle({ nodes: { '*': {
            size: { property: 'score', range: [2, 12] },
            borderColor: { property: 'community', map: { a: '#ff0000', b: '#0000ff' } },
            color: { property: 'score', range: ['#000000', '#ffffff'] },
        } } });
        expect(ids.map((id) => g.what(id)!.size)).toEqual([2, 7, 12]);
        expect(g.what(ids[0])!.borderColor).toEqual([1, 0, 0, 1]);
        expect(g.what(ids[2])!.borderColor).toEqual([0, 0, 1, 1]);
        expect(near(color(ids[1]), [0.5, 0.5, 0.5])).toBe(true);
        // Outside the fitted domain: clamped
        const big = g.put('n', { score: 100 });
        expect(g.what(big)!.size).toBe(12);
    });

    it('gives each value its own palette color when there is no map', () => {
        const ids = ['x', 'y', 'x'].map((c) => g.put('n', { c }));
        g.setStyle({ nodes: { '*': { color: { property: 'c' } } } });
        expect(near(color(ids[0]), color(ids[2]))).toBe(true);
        expect(near(color(ids[0]), color(ids[1]))).toBe(false);
    });

    it('applies to nodes added or changed later', () => {
        g.setStyle({ nodes: { Person: { size: 9 }, Movie: { size: 3 } } });
        const id = g.put('Person', { name: 'Bob' });
        expect(g.what(id)!.size).toBe(9);
        g.update(id, { tag: 'Movie' });
        expect(g.what(id)!.size).toBe(3);
        const [many] = g.putMany('Person', [{ name: 'Cy' }]);
        expect(g.what(many)!.size).toBe(9);
    });

    it('lets explicit settings win, until reset', () => {
        g.setStyle({ nodes: { '*': { size: 9, shape: 'diamond' } } });
        const id = g.put('n', {}, { size: 2 });
        expect(g.what(id)).toMatchObject({ size: 2, shape: 'diamond' });
        g.update(id, { shape: 'hexagon' });
        g.setStyle({ nodes: { '*': { size: 7, shape: 'square' } } });
        expect(g.what(id)).toMatchObject({ size: 2, shape: 'hexagon' });
        g.update(id, { shape: null }); // back to the rules
        expect(g.what(id)!.shape).toBe('square');
    });

    it('puts things back to the default when a rule goes away', () => {
        const id = g.put('n', {});
        const before = color(id);
        g.setStyle({ nodes: { '*': { color: '#ff0000', size: 20, icon: '★' } } });
        expect(g.what(id)).toMatchObject({ size: 20, icon: '★' });
        g.setStyle({});
        expect(g.what(id)!.size).toBe(6);
        expect(g.what(id)!.icon).toBeUndefined();
        expect(near(color(id), before)).toBe(true);
    });

    it('styles edges, and keeps explicit edge settings', () => {
        const a = g.put('n'), b = g.put('n');
        const [knows] = g.link(a, 'KNOWS', b, { weight: 1 });
        const [likes] = g.link(a, 'LIKES', b, { weight: 3 }, { width: 1 });
        g.setStyle({ edges: { '*': { width: { property: 'weight', range: [2, 6] }, dash: 'dotted' } } });
        expect(g.edge(knows)).toMatchObject({ width: 2, dash: 'dotted' });
        expect(g.edge(likes)).toMatchObject({ width: 1, dash: 'dotted' });
    });

    it('sets captions for labels', () => {
        const id = g.put('Person', { name: 'Ann', handle: '@ann' });
        g.setStyle({ nodes: { Person: { caption: 'handle' } }, edges: { '*': { caption: (e) => `w=${e.weight}` } } });
        const r = (g as unknown as { renderer: { nodeCaption?: (s: number) => string; edgeCaption?: (s: number) => string } }).renderer;
        expect(r.nodeCaption?.(id)).toBe('@ann');
        const [e] = g.link(id, 'x', g.put('n'), {}, { weight: 2 });
        expect(r.edgeCaption?.(e)).toBe('w=2');
        g.setStyle({});
        expect(r.nodeCaption).toBeUndefined();
    });

    it("doesn't carry marks over to the next node in a slot", () => {
        g.setStyle({ nodes: { '*': { size: 9 } } });
        const id = g.put('n', {}, { size: 2 });
        g.unput(id);
        const next = g.put('n');
        expect(next % 2 ** 26).toBe(id % 2 ** 26);
        expect(g.what(next)!.size).toBe(9);
    });
});
