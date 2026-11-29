// @vitest-environment happy-dom
// ============================================================
// graphGPU - InteractionController tests
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { Graph } from '../src/core/Graph';
import { Camera } from '../src/core/Camera';
import { InteractionController } from '../src/interaction/Controls';
import type { ForceLayout } from '../src/layout/ForceLayout';
import type { GraphGPUEventType } from '../src/types';

const W = 800;
const H = 600;

// World (0,0) → screen (400,300); one world unit = 300px
let canvas: HTMLCanvasElement;
let graph: Graph;
let camera: Camera;
let controls: InteractionController;
let a: number;
let b: number;

function fire(
    type: string,
    x: number,
    y: number,
    opts: { pointerId?: number; pointerType?: string; button?: number; shiftKey?: boolean; metaKey?: boolean } = {},
): void {
    canvas.dispatchEvent(new PointerEvent(type, {
        clientX: x,
        clientY: y,
        pointerId: opts.pointerId ?? 1,
        pointerType: opts.pointerType ?? 'mouse',
        button: opts.button ?? 0,
        shiftKey: opts.shiftKey ?? false,
        metaKey: opts.metaKey ?? false,
        bubbles: true,
        cancelable: true,
    }));
}

function click(x: number, y: number, opts: { shiftKey?: boolean; metaKey?: boolean } = {}): void {
    fire('pointerdown', x, y, opts);
    fire('pointerup', x, y, opts);
}

function record(...types: GraphGPUEventType[]): GraphGPUEventType[] {
    const log: GraphGPUEventType[] = [];
    for (const t of types) controls.on(t, () => log.push(t));
    return log;
}

beforeEach(() => {
    Object.defineProperty(window, 'devicePixelRatio', { value: 1, configurable: true });
    canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    document.body.appendChild(canvas);

    graph = new Graph();
    a = graph.addNode({ tag: 'n', x: 0, y: 0 });
    b = graph.addNode({ tag: 'n', x: 1, y: 0 });
    camera = new Camera(W, H);
    controls = new InteractionController(canvas, graph, camera);
});

afterEach(() => {
    controls.destroy();
    canvas.remove();
});

// -----------------------------------------------------------
// Selection
// -----------------------------------------------------------

describe('InteractionController: selection', () => {
    it('selects a node on click', () => {
        const log = record('node:select', 'node:click');
        click(400, 300);
        expect(log).toEqual(['node:select', 'node:click']);
        expect([...controls.getSelectedNodes()]).toEqual([a]);
    });

    it('replaces the selection on a plain click', () => {
        click(400, 300);
        const log = record('node:select', 'node:deselect');
        click(700, 300);
        expect(log).toEqual(['node:deselect', 'node:select']);
        expect([...controls.getSelectedNodes()]).toEqual([b]);
    });

    it('toggles nodes with shift-click', () => {
        click(400, 300);
        click(700, 300, { shiftKey: true });
        expect([...controls.getSelectedNodes()].sort()).toEqual([a, b]);
        click(400, 300, { shiftKey: true });
        expect([...controls.getSelectedNodes()]).toEqual([b]);
    });

    it('deselects everything when clicking empty canvas', () => {
        click(400, 300);
        const log = record('node:deselect', 'canvas:click');
        click(50, 50);
        expect(log).toEqual(['node:deselect', 'canvas:click']);
        expect(controls.getSelectedNodes().size).toBe(0);
    });

    it('ignores non-primary mouse buttons', () => {
        const log = record('node:select', 'node:click', 'canvas:click');
        fire('pointerdown', 400, 300, { button: 2 });
        fire('pointerup', 400, 300, { button: 2 });
        expect(log).toEqual([]);
    });
});

// -----------------------------------------------------------
// Dragging & panning
// -----------------------------------------------------------

describe('InteractionController: forgetting removed items', () => {
    it('deselects a node being removed', () => {
        click(400, 300);
        const log = record('node:deselect');
        controls.forget([a], []);
        expect(log).toEqual(['node:deselect']);
        expect(controls.getSelectedNodes().size).toBe(0);
    });

    it('deselects edges being removed', () => {
        graph.addEdge({ tag: 'e', source: a, target: b });
        click(550, 300);
        expect(controls.getSelectedEdges().size).toBe(1);
        const log = record('edge:deselect');
        controls.forget([], [0]);
        expect(log).toEqual(['edge:deselect']);
        expect(controls.getSelectedEdges().size).toBe(0);
    });

    it('leaves everything else alone', () => {
        click(400, 300);
        const log = record('node:deselect', 'edge:deselect');
        controls.forget([b], [5]);
        expect(log).toEqual([]);
        expect([...controls.getSelectedNodes()]).toEqual([a]);
    });

    it('forgets everything on forgetAll', () => {
        click(400, 300);
        click(700, 300, { shiftKey: true });
        controls.forgetAll();
        expect(controls.getSelectedNodes().size).toBe(0);
    });
});

describe('InteractionController: dragging', () => {
    it('drags a node with the cursor', () => {
        const log = record('node:dragstart', 'node:drag', 'node:dragend', 'node:click', 'node:select');
        fire('pointerdown', 400, 300);
        fire('pointermove', 430, 300);
        fire('pointermove', 460, 240);
        fire('pointerup', 460, 240);

        // 60px right, 60px up = 0.2 world units each
        expect(graph.positions[a * 2]).toBeCloseTo(0.2);
        expect(graph.positions[a * 2 + 1]).toBeCloseTo(0.2);
        expect(log).toEqual(['node:dragstart', 'node:drag', 'node:drag', 'node:dragend']);
    });

    it('treats tiny movements as a click, without moving the node', () => {
        const log = record('node:drag', 'node:click');
        fire('pointerdown', 400, 300);
        fire('pointermove', 402, 301);
        fire('pointerup', 402, 301);
        expect(graph.positions[a * 2]).toBe(0);
        expect(log).toEqual(['node:click']);
    });

    it('pans the camera when dragging empty space', () => {
        const log = record('canvas:pan', 'canvas:click');
        fire('pointerdown', 100, 100);
        fire('pointermove', 150, 100);
        fire('pointerup', 150, 100);

        const [sx, sy] = camera.worldToScreen(0, 0);
        expect(sx).toBeCloseTo(450);
        expect(sy).toBeCloseTo(300);
        expect(log).toContain('canvas:pan');
        expect(log).not.toContain('canvas:click');
    });

    it('captures the pointer, so releasing outside the canvas still ends the drag', () => {
        const capture = vi.spyOn(canvas, 'setPointerCapture');
        fire('pointerdown', 400, 300, { pointerId: 7 });
        expect(capture).toHaveBeenCalledWith(7);
    });

    it('ends a drag on pointercancel, without clicking', () => {
        const log = record('node:dragend', 'node:click');
        fire('pointerdown', 400, 300);
        fire('pointermove', 450, 300);
        fire('pointercancel', 450, 300);
        const x = graph.positions[a * 2];

        fire('pointermove', 500, 300);
        expect(graph.positions[a * 2]).toBe(x);
        expect(log).toEqual(['node:dragend']);
    });

    it('pins the dragged node in animated mode and unpins it after', () => {
        const layout = { pin: vi.fn(), unpin: vi.fn() };
        controls.setAnimatedMode(true, layout as unknown as ForceLayout);
        fire('pointerdown', 400, 300);
        expect(layout.pin).toHaveBeenCalledWith(a);
        fire('pointermove', 450, 300);
        fire('pointerup', 450, 300);
        expect(layout.unpin).toHaveBeenCalledWith(a);
    });

    it('pins the dragged node in the drag pin target, animated or not', () => {
        const pins = { pin: vi.fn(), unpin: vi.fn() };
        controls.setDragPins(pins);
        fire('pointerdown', 400, 300);
        expect(pins.pin).toHaveBeenCalledWith(a);
        fire('pointermove', 450, 300);
        fire('pointerup', 450, 300);
        expect(pins.unpin).toHaveBeenCalledWith(a);
    });

    it('ignores moves from other pointers during a drag', () => {
        fire('pointerdown', 400, 300, { pointerId: 1 });
        fire('pointermove', 450, 300, { pointerId: 5, pointerType: 'pen' });
        fire('pointerup', 400, 300, { pointerId: 1 });
        expect(graph.positions[a * 2]).toBe(0);
    });
});

// -----------------------------------------------------------
// Hover
// -----------------------------------------------------------

describe('InteractionController: hover', () => {
    it('emits hover and hoverout', () => {
        const log = record('node:hover', 'node:hoverout');
        fire('pointermove', 400, 300);
        fire('pointermove', 405, 300);
        fire('pointermove', 50, 50);
        expect(log).toEqual(['node:hover', 'node:hoverout']);
        expect(controls.getHoveredNode()).toBeNull();
    });

    it('emits hoverout when the pointer leaves the canvas', () => {
        const log = record('node:hoverout');
        fire('pointermove', 400, 300);
        fire('pointerleave', 400, 300);
        expect(log).toEqual(['node:hoverout']);
    });

    it('does not hover with touch', () => {
        const log = record('node:hover');
        fire('pointermove', 400, 300, { pointerType: 'touch' });
        expect(log).toEqual([]);
    });
});

// -----------------------------------------------------------
// Pinch-zoom
// -----------------------------------------------------------

describe('InteractionController: pinch', () => {
    it('zooms in when two fingers spread apart', () => {
        const touch = { pointerType: 'touch' };
        fire('pointerdown', 300, 300, { ...touch, pointerId: 1 });
        fire('pointerdown', 500, 300, { ...touch, pointerId: 2 });
        fire('pointermove', 250, 300, { ...touch, pointerId: 1 });
        fire('pointermove', 550, 300, { ...touch, pointerId: 2 });
        expect(camera.getZoom()).toBeGreaterThan(1);

        fire('pointerup', 250, 300, { ...touch, pointerId: 1 });
        fire('pointerup', 550, 300, { ...touch, pointerId: 2 });
    });

    it('cancels a node drag (and unpins it) when a second finger lands', () => {
        const layout = { pin: vi.fn(), unpin: vi.fn() };
        controls.setAnimatedMode(true, layout as unknown as ForceLayout);
        const log = record('node:click', 'node:select');

        const touch = { pointerType: 'touch' };
        fire('pointerdown', 400, 300, { ...touch, pointerId: 1 });
        fire('pointerdown', 600, 300, { ...touch, pointerId: 2 });
        expect(layout.unpin).toHaveBeenCalledWith(a);

        fire('pointerup', 400, 300, { ...touch, pointerId: 1 });
        fire('pointerup', 600, 300, { ...touch, pointerId: 2 });
        expect(log).toEqual([]);
    });
});

// -----------------------------------------------------------
// Lifecycle
// -----------------------------------------------------------

describe('InteractionController: handler errors', () => {
    it('keeps going when a handler throws', () => {
        const report = vi.fn();
        vi.stubGlobal('reportError', report);
        const error = new Error('boom');
        controls.on('node:click', () => { throw error; });
        const log = record('node:click');

        click(400, 300);
        expect(log).toEqual(['node:click']);
        expect(report).toHaveBeenCalledWith(error);

        // The drag ended: moving the pointer no longer drags the node
        fire('pointermove', 450, 300);
        expect(graph.positions[a * 2]).toBe(0);
        vi.unstubAllGlobals();
    });
});

describe('InteractionController: lifecycle', () => {
    it('stops reacting after destroy', () => {
        const log = record('node:click');
        controls.destroy();
        click(400, 300);
        expect(log).toEqual([]);
    });
});

// -----------------------------------------------------------
// Coordinate scale & node size
// -----------------------------------------------------------

describe('InteractionController: hit testing scale', () => {
    function layoutCanvas(cssW: number, cssH: number, pixelW: number, pixelH: number): void {
        canvas.width = pixelW;
        canvas.height = pixelH;
        camera.resize(pixelW, pixelH);
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: cssW, bottom: cssH,
            width: cssW, height: cssH, x: 0, y: 0,
            toJSON: () => ({}),
        } as DOMRect);
    }

    it('maps CSS pixels to canvas pixels using the canvas size, not devicePixelRatio', () => {
        // Rendered at 2x while the window reports 1x (e.g. options.pixelRatio = 2)
        layoutCanvas(400, 300, 800, 600);
        const log = record('node:select');

        // Node b sits at canvas pixel (700, 300) → CSS pixel (350, 150)
        click(350, 150);
        expect(log).toEqual(['node:select']);
        expect([...controls.getSelectedNodes()]).toEqual([b]);
    });

    it('pans by the right amount on a high-density canvas', () => {
        layoutCanvas(400, 300, 800, 600);
        fire('pointerdown', 20, 20);
        fire('pointermove', 70, 20);
        fire('pointerup', 70, 20);
        // 50 CSS px = 100 canvas px
        const [sx] = camera.worldToScreen(0, 0);
        expect(sx).toBeCloseTo(500);
    });

    it('uses the current node scale for hit testing', () => {
        // ~60px from node a: inside the default radius (~130px)
        click(460, 300);
        expect([...controls.getSelectedNodes()]).toEqual([a]);

        // Shrink nodes: radius ~22px, now it's a miss
        controls.setNodeScale(1);
        const log = record('canvas:click');
        click(460, 300);
        expect(log).toEqual(['canvas:click']);
    });
});

// -----------------------------------------------------------
// Wheel zoom
// -----------------------------------------------------------

describe('InteractionController: wheel zoom', () => {
    // happy-dom's WheelEvent drops the MouseEvent fields, so set them by hand
    function wheel(
        deltaY: number,
        opts: { deltaMode?: number; ctrlKey?: boolean; x?: number; y?: number } = {},
    ): void {
        const e = new WheelEvent('wheel', {
            deltaY,
            deltaMode: opts.deltaMode ?? 0,
            bubbles: true,
            cancelable: true,
        });
        Object.defineProperties(e, {
            clientX: { value: opts.x ?? 400 },
            clientY: { value: opts.y ?? 300 },
            ctrlKey: { value: opts.ctrlKey ?? false },
        });
        canvas.dispatchEvent(e);
    }

    it('zooms in on scroll up and out on scroll down', () => {
        wheel(-100);
        expect(camera.getZoom()).toBeGreaterThan(1);
        camera.reset();
        wheel(100);
        expect(camera.getZoom()).toBeLessThan(1);
    });

    it('zooms proportionally to the scroll amount', () => {
        // Many tiny trackpad events ≈ one big mouse-wheel event
        for (let i = 0; i < 50; i++) wheel(-2);
        const trackpad = camera.getZoom();
        camera.reset();
        wheel(-100);
        expect(trackpad).toBeCloseTo(camera.getZoom(), 5);

        // ...and a tiny event zooms only a tiny bit
        camera.reset();
        wheel(-2);
        expect(camera.getZoom()).toBeLessThan(1.01);
    });

    it('normalizes line-based deltas', () => {
        wheel(-3, { deltaMode: 1 });
        const lines = camera.getZoom();
        camera.reset();
        wheel(-48);
        expect(lines).toBeCloseTo(camera.getZoom(), 5);
    });

    it('zooms faster for trackpad pinch (ctrl + wheel)', () => {
        wheel(-10, { ctrlKey: true });
        const pinch = camera.getZoom();
        camera.reset();
        wheel(-10);
        expect(pinch).toBeGreaterThan(camera.getZoom());
    });

    it('caps the zoom of a single huge event', () => {
        wheel(-100000);
        expect(camera.getZoom()).toBeLessThanOrEqual(2);
    });

    it('zooms toward the cursor', () => {
        wheel(-200, { x: 700, y: 300 });
        const [sx, sy] = camera.worldToScreen(1, 0);
        expect(sx).toBeCloseTo(700);
        expect(sy).toBeCloseTo(300);
    });

    it('pinches by the actual finger distance ratio', () => {
        const touch = { pointerType: 'touch' };
        fire('pointerdown', 300, 300, { ...touch, pointerId: 1 });
        fire('pointerdown', 500, 300, { ...touch, pointerId: 2 });
        fire('pointermove', 200, 300, { ...touch, pointerId: 1 });
        fire('pointermove', 600, 300, { ...touch, pointerId: 2 });
        // 200px → 300px → 400px apart: 2× in total
        expect(camera.getZoom()).toBeCloseTo(2);
    });
});

// -----------------------------------------------------------
// Picking after changes & edge events
// -----------------------------------------------------------

describe('InteractionController: picking', () => {
    it('picks nodes at their new position after they move', () => {
        graph.setNodePosition(a, -1, -0.5); // screen (100, 450)
        const log = record('node:select');
        click(100, 450);
        expect(log).toEqual(['node:select']);
        expect([...controls.getSelectedNodes()]).toEqual([a]);
    });

    it('picks newly added nodes and ignores removed ones', () => {
        const c = graph.addNode({ tag: 'n', x: -1, y: 0.5 }); // screen (100, 150)
        click(100, 150);
        expect([...controls.getSelectedNodes()]).toEqual([c]);

        graph.removeNode(c);
        const log = record('canvas:click');
        click(100, 150);
        expect(log).toEqual(['canvas:click']);
    });
});

describe('InteractionController: edge events', () => {
    // Edge from a (400,300) to b (700,300); its midpoint (550,300) is
    // outside both node circles once nodes are small
    beforeEach(() => {
        controls.setNodeScale(1);
        graph.addEdge({ tag: 'link', source: a, target: b });
    });

    it('emits edge:click instead of canvas:click when clicking an edge', () => {
        const edges: unknown[] = [];
        controls.on('edge:click', (e) => edges.push(e.target));
        const log = record('canvas:click');
        click(550, 301);
        expect(edges).toHaveLength(1);
        expect((edges[0] as { tag: string }).tag).toBe('link');
        expect(log).toEqual([]);

        click(550, 340); // well off the edge
        expect(log).toEqual(['canvas:click']);
    });

    it('emits edge:hover and edge:hoverout', () => {
        const log = record('edge:hover', 'edge:hoverout', 'node:hover');
        fire('pointermove', 550, 300);
        fire('pointermove', 560, 301);
        fire('pointermove', 550, 360);
        expect(log).toEqual(['edge:hover', 'edge:hoverout']);
    });

    it('prefers nodes over the edges under them', () => {
        const log = record('edge:hover', 'node:hover');
        fire('pointermove', 400, 300);
        expect(log).toEqual(['node:hover']);
    });

    it('picks edges within a fixed edgeWidth', () => {
        const edges: unknown[] = [];
        controls.on('edge:click', (e) => edges.push(e.target));
        click(550, 309); // ~9px off: only within a wide edge
        expect(edges).toHaveLength(0);
        controls.setEdgeWidth(16);
        click(550, 309);
        expect(edges).toHaveLength(1);
    });

    it('only picks edges on hover when someone listens', () => {
        const spy = vi.spyOn(controls, 'hitTestEdge');
        fire('pointermove', 550, 300);
        expect(spy).not.toHaveBeenCalled();
    });

    it('does not pick edges on click without selection or listeners', () => {
        controls.setSelectionEnabled(false);
        const spy = vi.spyOn(controls, 'hitTestEdge');
        click(550, 300);
        expect(spy).not.toHaveBeenCalled();
    });

    it('selects edges: alone, toggled with shift, cleared on empty clicks', () => {
        const log: string[] = [];
        controls.on('edge:select', () => log.push('select'));
        controls.on('edge:deselect', () => log.push('deselect'));
        const c = graph.addNode({ tag: 'n', x: 0, y: -0.8 }); // screen (400, 540)
        const e2 = graph.addEdge({ tag: 'down', source: a, target: c });

        click(550, 300);
        expect([...controls.getSelectedEdges()]).toEqual([0]);
        click(400, 420); // the second edge, plain click: replaces
        expect([...controls.getSelectedEdges()]).toEqual([e2]);
        click(550, 300, { shiftKey: true }); // toggled in
        expect([...controls.getSelectedEdges()].sort()).toEqual([0, e2]);
        click(550, 300, { shiftKey: true }); // toggled out
        expect([...controls.getSelectedEdges()]).toEqual([e2]);
        click(250, 500); // empty: clears
        expect(controls.getSelectedEdges().size).toBe(0);
        expect(log).toEqual(['select', 'deselect', 'select', 'select', 'deselect', 'deselect']);
    });

    it('a plain node click deselects edges', () => {
        click(550, 300);
        expect(controls.getSelectedEdges().size).toBe(1);
        click(700, 300);
        expect(controls.getSelectedEdges().size).toBe(0);
    });
});

// -----------------------------------------------------------
// Box selection (interaction.lasso)
// -----------------------------------------------------------

describe('InteractionController: box selection', () => {
    function withLasso(): void {
        controls.destroy();
        controls = new InteractionController(canvas, graph, camera, { lasso: true });
    }

    it('selects the nodes inside a shift-dragged box', () => {
        withLasso();
        const log = record('node:select', 'canvas:pan');
        // Box around node a (400,300), not b (700,300); starts off any node
        fire('pointerdown', 240, 140, { shiftKey: true });
        fire('pointermove', 280, 180, { shiftKey: true });
        expect(document.querySelectorAll('div:not([aria-live])').length).toBe(1); // the box overlay
        fire('pointermove', 460, 360, { shiftKey: true });
        fire('pointerup', 460, 360, { shiftKey: true });

        expect(log).toEqual(['node:select']);
        expect([...controls.getSelectedNodes()]).toEqual([a]);
        expect(document.querySelectorAll('div:not([aria-live])').length).toBe(0);
        // The camera didn't pan
        const [sx] = camera.worldToScreen(0, 0);
        expect(sx).toBeCloseTo(400);
    });

    it('adds to the current selection', () => {
        withLasso();
        click(700, 300);
        fire('pointerdown', 240, 140, { shiftKey: true });
        fire('pointermove', 460, 360, { shiftKey: true });
        fire('pointerup', 460, 360, { shiftKey: true });
        expect([...controls.getSelectedNodes()].sort()).toEqual([a, b].sort());
    });

    it('removes the box when cancelled', () => {
        withLasso();
        fire('pointerdown', 240, 140, { shiftKey: true });
        fire('pointermove', 460, 360, { shiftKey: true });
        fire('pointercancel', 460, 360);
        expect(document.querySelectorAll('div:not([aria-live])').length).toBe(0);
        expect(controls.getSelectedNodes().size).toBe(0);
    });

    it('lines the box up with the canvas inside its container', () => {
        const container = document.createElement('div');
        container.style.position = 'relative';
        document.body.appendChild(container);
        container.appendChild(canvas);
        const rect = (left: number, top: number, width: number, height: number) => ({
            left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}),
        } as DOMRect);
        vi.spyOn(container, 'getBoundingClientRect').mockReturnValue(rect(10, 5, 1000, 800));
        // A toolbar left of the canvas: it starts 120px into the container
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue(rect(130, 25, W, H));
        withLasso();
        fire('pointerdown', 130 + 240, 25 + 140, { shiftKey: true });
        fire('pointermove', 130 + 280, 25 + 200, { shiftKey: true });
        const box = container.querySelector<HTMLDivElement>('div:not([aria-live])')!;
        expect([box.style.left, box.style.top]).toEqual([`${120 + 240}px`, `${20 + 140}px`]);
        expect([box.style.width, box.style.height]).toEqual(['40px', '60px']);
        fire('pointerup', 130 + 280, 25 + 200, { shiftKey: true });
        container.remove();
    });

    it('pans as usual when lasso is off', () => {
        const log = record('canvas:pan', 'node:select');
        fire('pointerdown', 100, 100, { shiftKey: true });
        fire('pointermove', 150, 100, { shiftKey: true });
        fire('pointerup', 150, 100, { shiftKey: true });
        expect(log).toContain('canvas:pan');
        expect(log).not.toContain('node:select');
    });
});

// -----------------------------------------------------------
// Event positions
// -----------------------------------------------------------

describe('InteractionController: event positions', () => {
    type Seen = { type: string; x?: number; y?: number; worldX?: number; worldY?: number; originalEvent?: Event };
    function seen(...types: GraphGPUEventType[]): Seen[] {
        const log: Seen[] = [];
        for (const t of types) controls.on(t, (e) => log.push({ ...e }));
        return log;
    }

    it('gives pointer events the position in CSS px and world coordinates', () => {
        const log = seen('node:hover', 'node:click', 'node:select', 'canvas:click', 'node:hoverout');
        fire('pointermove', 400, 300);
        click(405, 300);
        fire('pointermove', 50, 60);
        click(50, 60);
        for (const e of log) expect(e.originalEvent).toBeInstanceOf(PointerEvent);
        expect(log.map((e) => [e.type, e.x, e.y])).toEqual([
            ['node:hover', 400, 300],
            ['node:select', 405, 300],
            ['node:click', 405, 300],
            ['node:hoverout', 50, 60],
            ['canvas:click', 50, 60],
        ]);
        // World (0,0) is at (400,300), 300px per unit
        expect(log[0].worldX).toBeCloseTo(0);
        expect(log[0].worldY).toBeCloseTo(0);
        expect(log[1].worldX).toBeCloseTo(5 / 300);
        expect(log[4].worldX).toBeCloseTo(-350 / 300);
        expect(log[4].worldY).toBeCloseTo(240 / 300);
    });

    it('converts from canvas pixels when the canvas is scaled (HiDPI)', () => {
        // CSS size is half the backing size: 2 canvas px per CSS px
        vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
            left: 0, top: 0, right: W / 2, bottom: H / 2, width: W / 2, height: H / 2, x: 0, y: 0, toJSON: () => ({}),
        } as DOMRect);
        const log = seen('node:hover');
        fire('pointermove', 200, 150); // CSS px: the center
        expect([log[0].x, log[0].y]).toEqual([200, 150]);
        expect(log[0].worldX).toBeCloseTo(0);
    });

    it('positions drags', () => {
        const log = seen('node:dragstart', 'node:drag', 'node:dragend');
        fire('pointerdown', 400, 300);
        fire('pointermove', 430, 300);
        fire('pointermove', 460, 330);
        fire('pointerup', 460, 330);
        expect(log.map((e) => [e.type, e.x, e.y])).toEqual([
            ['node:dragstart', 430, 300],
            ['node:drag', 430, 300],
            ['node:drag', 460, 330],
            ['node:dragend', 460, 330],
        ]);
        expect(log.every((e) => e.originalEvent instanceof PointerEvent)).toBe(true);
    });

    it("leaves programmatic events without a position", () => {
        const log = seen('node:select');
        controls.selectNodes([a]);
        expect(log).toHaveLength(1);
        expect(log[0].x).toBeUndefined();
        expect(log[0].originalEvent).toBeUndefined();
    });
});

// -----------------------------------------------------------
// Curved edges
// -----------------------------------------------------------

describe('InteractionController: curved edges', () => {
    it('picks parallel edges by their curve', () => {
        const straight = graph.addEdge({ tag: 'e', source: a, target: b });
        const back = graph.addEdge({ tag: 'e', source: b, target: a }); // lane 1: bulges up
        // Straight line through (550, 300); the curve's middle is 0.15 up (45px)
        expect(controls.hitTestEdge(550, 300)).toBe(straight);
        expect(controls.hitTestEdge(550, 255)).toBe(back);
        expect(controls.hitTestEdge(550, 345)).toBeNull(); // nothing below
    });

    it('picks self-loops', () => {
        const loop = graph.addEdge({ tag: 'e', source: b, target: b });
        // Lane 0: up-right of the node, its far side ~0.66 from the center
        const far = 0.36 + 0.216 * 1.4;
        const [x, y] = camera.worldToScreen(1 + far * Math.SQRT1_2, far * Math.SQRT1_2);
        expect(controls.hitTestEdge(x, y)).toBe(loop);
        // ...and nothing on the other side of the node
        const [ox, oy] = camera.worldToScreen(1 - far * Math.SQRT1_2, -far * Math.SQRT1_2);
        expect(controls.hitTestEdge(ox, oy)).toBeNull();
    });
});

// -----------------------------------------------------------
// Context menus & double clicks
// -----------------------------------------------------------

describe('InteractionController: context menus', () => {
    function rightClick(x: number, y: number): MouseEvent {
        const e = new MouseEvent('contextmenu', { clientX: x, clientY: y, button: 2, bubbles: true, cancelable: true });
        canvas.dispatchEvent(e);
        return e;
    }

    it('fires node, edge and canvas context menus, with the position', () => {
        const edge = graph.addEdge({ tag: 'e', source: a, target: b });
        const log: [string, unknown, number | undefined][] = [];
        for (const t of ['node:contextmenu', 'edge:contextmenu', 'canvas:contextmenu'] as const) {
            controls.on(t, (e) => log.push([t, (e.target as { id?: number } | null)?.id, e.x]));
        }
        expect(rightClick(400, 300).defaultPrevented).toBe(true);
        expect(rightClick(550, 300).defaultPrevented).toBe(true);
        expect(rightClick(100, 100).defaultPrevented).toBe(true);
        expect(log).toEqual([['node:contextmenu', a, 400], ['edge:contextmenu', edge, 550], ['canvas:contextmenu', undefined, 100]]);
    });

    it("leaves the browser's menu alone where nobody listens", () => {
        controls.on('node:contextmenu', () => {});
        expect(rightClick(100, 100).defaultPrevented).toBe(false);
        expect(rightClick(400, 300).defaultPrevented).toBe(true);
    });

    it("doesn't drag, pan or select with the right button", () => {
        const log = record('node:select', 'node:click', 'canvas:pan', 'node:dragstart');
        fire('pointerdown', 400, 300, { button: 2 });
        fire('pointermove', 450, 300, { button: 2 });
        fire('pointerup', 450, 300, { button: 2 });
        expect(log).toEqual([]);
    });

    describe('long press (touch)', () => {
        beforeEach(() => vi.useFakeTimers());
        afterEach(() => vi.useRealTimers());

        it('opens the context menu instead of clicking', () => {
            const log = record('node:contextmenu', 'node:click', 'node:select');
            fire('pointerdown', 400, 300, { pointerType: 'touch' });
            vi.advanceTimersByTime(499);
            expect(log).toEqual([]);
            vi.advanceTimersByTime(1);
            expect(log).toEqual(['node:contextmenu']);
            fire('pointerup', 400, 300, { pointerType: 'touch' });
            expect(log).toEqual(['node:contextmenu']);
            // ...and the browser's own contextmenu that may follow is swallowed
            const native = new MouseEvent('contextmenu', { clientX: 400, clientY: 300, cancelable: true });
            canvas.dispatchEvent(native);
            expect(native.defaultPrevented).toBe(true);
            expect(log).toEqual(['node:contextmenu']);
        });

        it('is cancelled by moving, lifting the finger, or a second finger', () => {
            const log = record('node:contextmenu', 'canvas:contextmenu');
            fire('pointerdown', 400, 300, { pointerType: 'touch' });
            fire('pointermove', 420, 300, { pointerType: 'touch' });
            vi.advanceTimersByTime(600);
            fire('pointerup', 420, 300, { pointerType: 'touch' });
            fire('pointerdown', 100, 100, { pointerType: 'touch' });
            fire('pointerup', 100, 100, { pointerType: 'touch' });
            vi.advanceTimersByTime(600);
            fire('pointerdown', 100, 100, { pointerType: 'touch', pointerId: 1 });
            fire('pointerdown', 200, 100, { pointerType: 'touch', pointerId: 2 });
            vi.advanceTimersByTime(600);
            expect(log).toEqual([]);
        });

        it('only starts when someone listens', () => {
            const log = record('node:click');
            fire('pointerdown', 400, 300, { pointerType: 'touch' });
            vi.advanceTimersByTime(600);
            fire('pointerup', 400, 300, { pointerType: 'touch' });
            expect(log).toEqual(['node:click']); // still a (slow) tap
        });
    });
});

describe('InteractionController: double clicks', () => {
    function dblclick(x: number, y: number): void {
        canvas.dispatchEvent(new MouseEvent('dblclick', { clientX: x, clientY: y, bubbles: true }));
    }

    it('fires node, edge and canvas double clicks', () => {
        const edge = graph.addEdge({ tag: 'e', source: a, target: b });
        const log: [string, unknown][] = [];
        for (const t of ['node:dblclick', 'edge:dblclick', 'canvas:dblclick'] as const) {
            controls.on(t, (e) => log.push([t, (e.target as { id?: number } | null)?.id]));
        }
        dblclick(400, 300);
        dblclick(550, 300);
        dblclick(100, 100);
        expect(log).toEqual([['node:dblclick', a], ['edge:dblclick', edge], ['canvas:dblclick', undefined]]);
    });
});

// -----------------------------------------------------------
// Dragging the selection
// -----------------------------------------------------------

describe('InteractionController: dragging the selection', () => {
    let c: number;
    beforeEach(() => {
        c = graph.addNode({ tag: 'n', x: 0, y: 1 }); // (400, 0) on screen
    });

    const at = (id: number) => [graph.positions[id * 2], graph.positions[id * 2 + 1]];

    it('moves every selected node along, keeping their arrangement', () => {
        controls.selectNodes([a, b]);
        fire('pointerdown', 400, 300);
        fire('pointermove', 460, 300);
        fire('pointermove', 460, 330);
        fire('pointerup', 460, 330);
        // 60px right, 30px down = (0.2, -0.1)
        expect(at(a)[0]).toBeCloseTo(0.2);
        expect(at(a)[1]).toBeCloseTo(-0.1);
        expect(at(b)[0]).toBeCloseTo(1.2);
        expect(at(b)[1]).toBeCloseTo(-0.1);
        expect(at(c)).toEqual([0, 1]); // not selected: stays
        // Still both selected (a drag isn't a click)
        expect([...controls.getSelectedNodes()].sort()).toEqual([a, b].sort());
    });

    it('drags just the node when it is not part of the selection', () => {
        controls.selectNodes([b, c]);
        fire('pointerdown', 400, 300);
        fire('pointermove', 460, 300);
        fire('pointerup', 460, 300);
        expect(at(a)[0]).toBeCloseTo(0.2);
        expect(at(b)).toEqual([1, 0]);
    });

    it('pins the whole group while dragging, and unpins it after', () => {
        const pins: string[] = [];
        controls.setDragPins({ pin: (id) => pins.push(`+${id}`), unpin: (id) => pins.push(`-${id}`) });
        controls.selectNodes([a, b, c]);
        fire('pointerdown', 400, 300);
        fire('pointermove', 460, 300);
        expect(pins.sort()).toEqual([`+${a}`, `+${b}`, `+${c}`].sort());
        pins.length = 0;
        fire('pointerup', 460, 300);
        expect(pins.sort()).toEqual([`-${a}`, `-${b}`, `-${c}`].sort());
    });

    it('drops nodes removed mid-drag from the group', () => {
        controls.selectNodes([a, b]);
        fire('pointerdown', 400, 300);
        fire('pointermove', 430, 300);
        controls.forget([b], []);
        graph.removeNode(b);
        const reused = graph.addNode({ tag: 'n', x: 5, y: 5 });
        expect(reused).toBe(b); // same slot
        fire('pointermove', 460, 300);
        fire('pointerup', 460, 300);
        expect(at(reused)).toEqual([5, 5]);
    });
});

// -----------------------------------------------------------
// On-screen size limits
// -----------------------------------------------------------

describe('InteractionController: node size limits', () => {
    it('picks tiny (zoomed-out) nodes within the minimum on-screen radius', () => {
        camera.setZoom(0.001); // node a: 0.36 × 0.001 × 300 ≈ 0.1 px
        const [x, y] = camera.worldToScreen(0, 0);
        // (left: node b is just 0.3 px to the right)
        expect(controls.hitTest(x - 3, y)).toBeNull();
        controls.setNodeSizeLimits(4, 0);
        expect(controls.hitTest(x - 3, y)).toBe(a);
        expect(controls.hitTest(x - 6, y)).toBeNull(); // 4 px × 1.2 slack
    });
});

describe('InteractionController: edge widths', () => {
    it('picks an edge within its own width', () => {
        const e = graph.addEdge({ tag: 'e', source: a, target: b });
        // Default: ~1.8 world-px (node-scaled) + 3 px slack around (550, 300)
        expect(controls.hitTestEdge(550, 300 + 30)).toBeNull();
        graph.setEdgeStyle(e, { width: 60 }); // 30 px each side
        expect(controls.hitTestEdge(550, 300 + 30)).toBe(e);
        expect(controls.hitTestEdge(550, 300 + 40)).toBeNull();
    });
});

// -----------------------------------------------------------
// Keyboard & accessibility
// -----------------------------------------------------------

describe('InteractionController: keyboard', () => {
    const key = (k: string, opts: KeyboardEventInit = {}) => {
        const e = new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true, ...opts });
        canvas.dispatchEvent(e);
        return e;
    };
    const live = () => document.querySelector('[aria-live]')!.textContent;

    it('makes the canvas focusable and labeled', () => {
        expect(canvas.tabIndex).toBe(0);
        expect(canvas.getAttribute('role')).toBe('application');
        expect(canvas.getAttribute('aria-label')).toBe('Graph');
        expect(document.querySelector('[aria-live="polite"]')).not.toBeNull();
    });

    it('pans with the arrows and zooms with +/-', () => {
        const pans = record('canvas:pan', 'canvas:zoom');
        const before = camera.getState();
        expect(key('ArrowRight').defaultPrevented).toBe(true);
        expect(camera.getState().x).toBeGreaterThan(before.x);
        key('+');
        expect(camera.getState().zoom).toBeCloseTo(before.zoom * 1.25);
        key('-');
        expect(camera.getState().zoom).toBeCloseTo(before.zoom);
        expect(pans).toEqual(['canvas:pan', 'canvas:zoom', 'canvas:zoom']);
    });

    it('tabs through the nodes, then out of the canvas', () => {
        const c = graph.addNode({ tag: 'n', x: 0, y: 1, properties: { name: 'Cee' } });
        const focus: (number | null)[] = [];
        controls.on('node:focus', (e) => focus.push((e.target as { id: number } | null)?.id ?? null));
        expect(key('Tab').defaultPrevented).toBe(true);   // nearest the middle: a
        expect(key('Tab').defaultPrevented).toBe(true);   // b
        key('Tab');                                       // c
        expect(live()).toBe('Cee (n)');
        expect(key('Tab').defaultPrevented).toBe(false);  // past the last: leaves
        expect(focus).toEqual([a, b, c, null]);
        expect(key('Tab', { shiftKey: true }).defaultPrevented).toBe(false); // nothing focused: leaves backwards
    });

    it('moves focus to the nearest node in an arrow direction, and selects with Enter', () => {
        const up = graph.addNode({ tag: 'n', x: 0.1, y: 1 });
        controls.setFocus(a);
        key('ArrowRight');
        expect(controls.getFocusedNode()).toBe(b);
        key('ArrowLeft');
        key('ArrowUp');
        expect(controls.getFocusedNode()).toBe(up);
        const log = record('node:select', 'node:click');
        key('Enter');
        expect([...controls.getSelectedNodes()]).toEqual([up]);
        expect(log).toEqual(['node:select', 'node:click']);
        expect(live()).toMatch(/selected$/);
    });

    it('selects all with Ctrl/Cmd+A and clears with Escape', () => {
        key('a', { metaKey: true });
        expect(controls.getSelectedNodes().size).toBe(2);
        controls.setFocus(a);
        key('Escape'); // first: drops the focus
        expect(controls.getFocusedNode()).toBeNull();
        expect(controls.getSelectedNodes().size).toBe(2);
        key('Escape'); // then: the selection
        expect(controls.getSelectedNodes().size).toBe(0);
    });

    it('fits the view with 0 (via the owner)', () => {
        const fit = vi.fn();
        controls.onFit = fit;
        key('0');
        expect(fit).toHaveBeenCalledOnce();
    });

    it('adds to the selection with Cmd / Ctrl+click too', () => {
        click(400, 300);
        click(700, 300, { metaKey: true });
        expect(controls.getSelectedNodes().size).toBe(2);
    });

    it('can be turned off', () => {
        controls.destroy();
        canvas.remove();
        canvas = document.createElement('canvas');
        canvas.width = W; canvas.height = H;
        document.body.appendChild(canvas);
        controls = new InteractionController(canvas, graph, camera, { keyboard: false });
        expect(canvas.hasAttribute('tabindex')).toBe(false);
        expect(key('ArrowRight').defaultPrevented).toBe(false);
    });
});
