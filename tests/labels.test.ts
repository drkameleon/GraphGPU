// @vitest-environment happy-dom
// ============================================================
// graphGPU - Label overlay tests
// ============================================================
// Records every label the overlay draws (text, position, angle,
// font, color) and compares against a snapshot, so performance
// work on the overlay can't change what ends up on screen.
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { Graph } from '../src/core/Graph';
import { Renderer } from '../src/core/Renderer';
import { installFakeWebGPU } from './fake-gpu';
import { seededRandom } from './helpers';

// -----------------------------------------------------------
// A 2D context that records drawn text
// -----------------------------------------------------------

interface DrawnText {
    text: string;
    x: number;
    y: number;
    angle: number;
    font: string;
    fill: string;
}

let drawn: DrawnText[] = [];
let stroked: string[] = [];

function recordingContext() {
    let tx = 0, ty = 0, angle = 0;
    const stack: [number, number, number][] = [];
    const ctx = {
        font: '10px sans-serif',
        fillStyle: '#000',
        textAlign: 'start',
        textBaseline: 'alphabetic',
        save() { stack.push([tx, ty, angle]); },
        restore() { [tx, ty, angle] = stack.pop() ?? [0, 0, 0]; },
        scale() {},
        clearRect() {},
        strokeStyle: '',
        lineWidth: 1,
        lineJoin: 'miter',
        globalAlpha: 1,
        strokeText(text: string) { stroked.push(text); },
        translate(x: number, y: number) {
            tx += x * Math.cos(angle) - y * Math.sin(angle);
            ty += x * Math.sin(angle) + y * Math.cos(angle);
        },
        rotate(a: number) { angle += a; },
        // (scale isn't tracked: tests run at pixel ratio 1)
        setTransform(a: number, b: number, _c: number, _d: number, e: number, f: number) {
            const k = Math.hypot(a, b) || 1;
            tx = e / k;
            ty = f / k;
            angle = Math.atan2(b, a);
        },
        measureText(text: string) {
            const size = parseFloat(/([\d.]+)px/.exec(ctx.font)?.[1] ?? '10');
            return { width: text.length * size * 0.55 };
        },
        fillText(text: string, x: number, y: number) {
            const r = (v: number) => Math.round(v * 100) / 100;
            drawn.push({
                text,
                x: r(tx + x * Math.cos(angle) - y * Math.sin(angle)),
                y: r(ty + x * Math.sin(angle) + y * Math.cos(angle)),
                angle: r(angle),
                font: ctx.font,
                fill: String(ctx.fillStyle),
            });
        },
    };
    return ctx;
}

// -----------------------------------------------------------
// Scenes
// -----------------------------------------------------------

const W = 1000;
const H = 700;

async function scene(
    nodes: number, edges: number, seed: number, nodeSize: number,
    labels?: import('../src/types').LabelOptions,
) {
    const rand = seededRandom(seed);
    const graph = new Graph();
    const words = ['alpha', 'beta', 'gamma', 'a fairly long node label', 'δέλτα', 'x'];
    for (let i = 0; i < nodes; i++) {
        graph.addNode({
            tag: `t${i % 4}`,
            properties: i % 7 === 0 ? {} : { name: `${words[i % words.length]} ${i}` },
            x: rand() * 2 - 1,
            y: rand() * 2 - 1,
            size: 3 + (i % 5) * 2,
        });
    }
    for (let i = 0; i < edges; i++) {
        graph.addEdge({
            tag: i % 9 === 0 ? '' : ['knows', 'works with', 'r'][i % 3],
            source: Math.floor(rand() * nodes),
            target: Math.floor(rand() * nodes),
        });
    }

    const canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
        left: 0, top: 0, right: W, bottom: H, width: W, height: H, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    Object.defineProperty(canvas, 'clientWidth', { value: W });
    Object.defineProperty(canvas, 'clientHeight', { value: H });

    installFakeWebGPU(canvas);
    const renderer = new Renderer(graph, { canvas, pixelRatio: 1, nodeSize, labels });
    await renderer.init();
    renderer.initLabelOverlay();
    return { graph, renderer };
}

beforeEach(() => {
    drawn = [];
    stroked = [];
    const original = HTMLCanvasElement.prototype.getContext;
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (
        this: HTMLCanvasElement, type: string, ...args: unknown[]
    ) {
        if (type === '2d') return recordingContext() as unknown as CanvasRenderingContext2D;
        return (original as (...a: unknown[]) => unknown).call(this, type, ...args) as RenderingContext;
    } as typeof HTMLCanvasElement.prototype.getContext);
});

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    document.body.innerHTML = '';
});

// -----------------------------------------------------------
// Tests
// -----------------------------------------------------------

describe('Label overlay', () => {
    const cases: [string, number, number, number, number, number][] = [
        // name, nodes, edges, seed, nodeSize, zoom
        ['default zoom', 120, 200, 1, 1, 1],
        ['zoomed in', 120, 200, 2, 1, 4],
        ['zoomed in more, off-center', 200, 300, 3, 1, 9],
        ['big nodes', 60, 90, 4, 6, 1],
        ['zoomed out (no labels)', 120, 200, 5, 1, 0.2],
    ];

    for (const [name, nodes, edges, seed, nodeSize, zoom] of cases) {
        it(`draws the same labels: ${name}`, async () => {
            const { renderer } = await scene(nodes, edges, seed, nodeSize);
            const cam = renderer.getCamera();
            cam.setZoom(zoom);
            if (name.includes('off-center')) cam.setPosition(0.3, -0.2);
            renderer.renderFrame(16);
            expect(drawn).toMatchSnapshot();
            renderer.destroy();
        });
    }

    it('draws nothing when labels are hidden', async () => {
        const { renderer } = await scene(50, 80, 6, 1);
        renderer.setLabelsVisible(false);
        renderer.renderFrame(16);
        expect(drawn).toEqual([]);
        renderer.destroy();
    });

    it('follows node movement and removal', async () => {
        const { graph, renderer } = await scene(40, 60, 7, 1);
        renderer.getCamera().setZoom(4);
        renderer.renderFrame(16);
        const first = drawn.length;
        expect(first).toBeGreaterThan(0);

        drawn = [];
        for (let i = 0; i < 20; i++) graph.removeNode(i);
        graph.setNodePosition(25, 0, 0);
        renderer.renderFrame(32);
        expect(drawn).toMatchSnapshot();
        renderer.destroy();
    });
});

describe('Label options', () => {
    async function nodeLabels(labels: import('../src/types').LabelOptions, zoom = 4) {
        drawn = [];
        const { renderer } = await scene(60, 0, 8, 1, labels);
        renderer.getCamera().setZoom(zoom);
        renderer.renderFrame(16);
        renderer.destroy();
        return [...drawn];
    }

    it('uses the given property as label', async () => {
        const texts = (await nodeLabels({ property: 'name' })).map(d => d.text);
        const byTag = (await nodeLabels({ property: 'nope' })).map(d => d.text);
        expect(texts.length).toBeGreaterThan(0);
        expect(byTag).toEqual([]); // no such property: no labels
    });

    it('truncates to maxLength', async () => {
        const texts = (await nodeLabels({ maxLength: 4 })).map(d => d.text);
        expect(texts.length).toBeGreaterThan(0);
        for (const t of texts) expect(t.replace('…', '').length).toBeLessThanOrEqual(4);
    });

    it('uses the given font family and color', async () => {
        const labels = await nodeLabels({ font: 'Inter, sans-serif', color: '#ff0000' });
        expect(labels.length).toBeGreaterThan(0);
        for (const l of labels) {
            expect(l.font).toMatch(/px Inter, sans-serif$/);
            expect(l.fill).toBe('#ff0000');
        }
        const rgb = await nodeLabels({ color: [0, 0.5, 1] });
        expect(rgb[0].fill).toBe('rgba(0,128,255,1)');
    });

    it('starts hidden with enabled: false', async () => {
        expect(await nodeLabels({ enabled: false })).toEqual([]);
    });

    it('hides labels below visibleAtZoom', async () => {
        expect(await nodeLabels({ visibleAtZoom: 5 }, 4)).toEqual([]);
        expect((await nodeLabels({ visibleAtZoom: 5 }, 6)).length).toBeGreaterThan(0);
    });
});

describe('Label overlay placement', () => {
    /** A canvas at (canvasLeft, canvasTop) on the page, in a container at (10, 5) */
    async function placed(canvasLeft: number, canvasTop: number, containerStyle = '') {
        const container = document.createElement('div');
        container.style.cssText = containerStyle;
        document.body.appendChild(container);
        vi.spyOn(container, 'getBoundingClientRect').mockReturnValue({
            left: 10, top: 5, right: 1010, bottom: 805, width: 1000, height: 800, x: 10, y: 5, toJSON: () => ({}),
        } as DOMRect);
        const graph = new Graph();
        graph.addNode({ tag: 'n', properties: { name: 'a' }, size: 30 });
        const canvas = document.createElement('canvas');
        container.appendChild(canvas);
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: canvasLeft, top: canvasTop, right: canvasLeft + 400, bottom: canvasTop + 300,
            width: 400, height: 300, x: canvasLeft, y: canvasTop, toJSON: () => ({}),
        } as DOMRect);
        Object.defineProperty(canvas, 'clientWidth', { value: 400 });
        Object.defineProperty(canvas, 'clientHeight', { value: 300 });
        installFakeWebGPU(canvas);
        const renderer = new Renderer(graph, { canvas, pixelRatio: 1, nodeSize: 6 });
        await renderer.init();
        renderer.initLabelOverlay();
        renderer.renderFrame(0);
        const overlay = container.querySelectorAll('canvas')[1];
        return { container, canvas, renderer, overlay };
    }

    it('covers the canvas, not the whole container', async () => {
        // e.g. a toolbar left of the canvas, padding on the container
        const { overlay } = await placed(130, 25);
        expect([overlay.style.left, overlay.style.top]).toEqual(['120px', '20px']);
        expect([overlay.style.width, overlay.style.height]).toEqual(['400px', '300px']);
    });

    it('follows the canvas when it moves', async () => {
        const { canvas, renderer, overlay } = await placed(130, 25);
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 60, top: 45, right: 460, bottom: 345, width: 400, height: 300, x: 60, y: 45, toJSON: () => ({}),
        } as DOMRect);
        renderer.renderFrame(16);
        expect([overlay.style.left, overlay.style.top]).toEqual(['50px', '40px']);
    });

    it("restores the container's position on destroy()", async () => {
        const { container, renderer } = await placed(10, 5);
        expect(container.style.position).toBe('relative');
        renderer.destroy();
        expect(container.style.position).toBe('');

        // ...and leaves one it didn't set alone
        const other = await placed(10, 5, 'position: absolute');
        expect(other.container.style.position).toBe('absolute');
        other.renderer.destroy();
        expect(other.container.style.position).toBe('absolute');
    });
});

describe('Label options', () => {
    /** Three labeled nodes in a row, `gap` apart (a node of size s: ~21 × s px radius here) */
    async function row(labels: import('../src/types').LabelOptions, sizes = [5, 5, 5], gap = 0.4) {
        const graph = new Graph();
        const ids = sizes.map((size, i) => graph.addNode({ tag: 't', properties: { name: `node ${i}`, title: `T${i}` }, x: (i - 1) * gap, y: 0, size }));
        const canvas = document.createElement('canvas');
        document.body.appendChild(canvas);
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: W, bottom: H, width: W, height: H, x: 0, y: 0, toJSON: () => ({}),
        } as DOMRect);
        Object.defineProperty(canvas, 'clientWidth', { value: W });
        Object.defineProperty(canvas, 'clientHeight', { value: H });
        installFakeWebGPU(canvas);
        const renderer = new Renderer(graph, { canvas, pixelRatio: 1, nodeSize: 6, labels });
        await renderer.init();
        renderer.initLabelOverlay();
        return { graph, renderer, ids };
    }

    it('puts labels below small nodes, with a halo', async () => {
        const { renderer } = await row({ position: 'below' });
        renderer.renderFrame(0);
        expect(drawn.map((d) => d.text).sort()).toEqual(['node 0', 'node 1', 'node 2']);
        const node = drawn.find((d) => d.text === 'node 1')!;
        expect(node.x).toBeCloseTo(W / 2);
        expect(node.y).toBeGreaterThan(H / 2 + 10); // below the node's center
        expect(stroked).toHaveLength(3);
        renderer.destroy();
    });

    it("doesn't let labels below nodes overlap", async () => {
        const { renderer } = await row({ position: 'below' }, [5, 5, 5], 0.05);
        renderer.renderFrame(0);
        expect(drawn.length).toBeLessThan(3);
        renderer.destroy();
    });

    it('labels hovered and selected nodes, even small ones, first', async () => {
        // ~6 px radius: too small for labels inside
        const { renderer, ids } = await row({}, [0.3, 0.3, 0.3], 0.05);
        renderer.renderFrame(0);
        expect(drawn).toHaveLength(0); // too small for labels inside
        renderer.setSelection(ids[0], true);
        renderer.setHovered(ids[2]);
        renderer.renderFrame(16);
        expect(drawn.map((d) => d.text).sort()).toEqual(['node 0', 'node 2']);
        renderer.destroy();
    });

    it('formats labels', async () => {
        const { renderer } = await row({ position: 'below', format: (n) => n.properties.title === 'T1' ? '' : `#${n.properties.title}` });
        renderer.renderFrame(0);
        expect(drawn.map((d) => d.text).sort()).toEqual(['#T0', '#T2']);
        renderer.destroy();
    });

    it('takes edge label options: off, a property, a color', async () => {
        // ~84 px radius, 350 px apart: room for an edge label in between
        const { graph, renderer, ids } = await row({}, [4, 4, 4], 1);
        graph.addEdge({ tag: 'KNOWS', source: ids[0], target: ids[1], properties: { since: 1999 } });
        renderer.renderFrame(0);
        expect(drawn.some((d) => d.text === 'KNOWS')).toBe(true);
        drawn = [];
        renderer.setLabelOptions({ edges: { property: 'since', color: '#ff0000' } });
        renderer.renderFrame(16);
        const label = drawn.find((d) => d.text === '1999')!;
        expect(label.fill).toBe('#ff0000');
        drawn = [];
        renderer.setLabelOptions({ edges: false });
        renderer.renderFrame(32);
        expect(drawn.some((d) => d.text === '1999' || d.text === 'KNOWS')).toBe(false);
        expect(drawn.some((d) => d.text === 'node 0')).toBe(true); // node labels stay
        renderer.destroy();
    });
});

describe('Label overlay on big graphs', () => {
    it('draws the same labels looking only at the nodes in view (static graph)', async () => {
        const { graph, renderer } = await scene(6000, 9000, 11, 6);
        const camera = renderer.getCamera();
        const labelsAt = (x: number, y: number, zoom: number, full: boolean) => {
            camera.setPosition(x, y);
            camera.setZoom(zoom);
            if (full) graph.dirtyNodes = true; // nodes "changed": the full pass
            drawn = [];
            renderer.renderFrame(16);
            return drawn.map((d) => JSON.stringify(d)).sort();
        };
        renderer.renderFrame(0);
        for (const [x, y, zoom] of [[0.3, -0.2, 4], [-0.5, 0.5, 8], [0, 0, 2]]) {
            labelsAt(x, y, zoom, false); // settle
            const lazy = labelsAt(x, y, zoom, false);
            const full = labelsAt(x, y, zoom, true);
            expect(lazy.length).toBeGreaterThan(5);
            expect(lazy).toEqual(full);
        }
        renderer.destroy();
    });
});
