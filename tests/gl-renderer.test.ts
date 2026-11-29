// @vitest-environment happy-dom
// ============================================================
// graphGPU - WebGL2 backend & fallback tests (fake WebGL2)
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GraphGPU } from '../src/index';
import { installFakeFrames, flushFrames, installFakeWebGPU, gpu } from './fake-gpu';
import { gl, installFakeWebGL } from './fake-webgl';

let canvas: HTMLCanvasElement;

beforeEach(() => {
    canvas = document.createElement('canvas');
    document.body.appendChild(canvas);
    vi.spyOn(canvas, 'getBoundingClientRect').mockReturnValue({
        left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600, x: 0, y: 0, toJSON: () => ({}),
    } as DOMRect);
    installFakeFrames();
    installFakeWebGL(canvas);
    // No WebGPU
    vi.stubGlobal('navigator', { ...globalThis.navigator, gpu: undefined });
});

afterEach(() => {
    canvas.remove();
    vi.unstubAllGlobals();
});

/** A chain of 10 nodes, 9 edges */
function chain(g: GraphGPU): void {
    for (let i = 0; i < 10; i++) g.put('n', { name: `n${i}` });
    for (let i = 1; i < 10; i++) g.link(i - 1, 'e', i);
}

describe('GLRenderer: fallback', () => {
    it('takes over without WebGPU, and draws', async () => {
        const onWebGPUUnavailable = vi.fn();
        const g = new GraphGPU({ canvas, pixelRatio: 1, onWebGPUUnavailable });
        chain(g);
        expect(g.getBackend()).toBeNull();
        expect(await g.init()).toBe(true);
        expect(g.getBackend()).toBe('webgl');
        expect(onWebGPUUnavailable).not.toHaveBeenCalled();
        await flushFrames(1);
        // 6 vertices per quad: 9 edges, 10 nodes
        expect(gl.draws).toEqual([[6, 9], [6, 10]]);
        // Positions and sizes went into one texture row each
        expect(gl.textureWrites).toEqual([[2048, 1], [2048, 1]]);
        g.destroy();
    });

    it("doesn't fall back when asked for WebGPU only", async () => {
        const onWebGPUUnavailable = vi.fn();
        const g = new GraphGPU({ canvas, renderer: 'webgpu', onWebGPUUnavailable });
        expect(await g.init()).toBe(false);
        expect(onWebGPUUnavailable).toHaveBeenCalledOnce();
        expect(gl.contexts).toHaveLength(0);
        g.destroy();
    });

    it('uses WebGL2 when asked, even with WebGPU around', async () => {
        installFakeWebGPU(canvas);
        installFakeWebGL(canvas);
        const g = new GraphGPU({ canvas, renderer: 'webgl' });
        chain(g);
        expect(await g.init()).toBe(true);
        expect(g.getBackend()).toBe('webgl');
        expect(gpu.devices).toHaveLength(0);
        g.destroy();
    });

    it('reports no way to draw when WebGL2 fails too', async () => {
        vi.stubGlobal('WebGL2RenderingContext', undefined);
        const onWebGPUUnavailable = vi.fn();
        const g = new GraphGPU({ canvas, onWebGPUUnavailable });
        expect(await g.init()).toBe(false);
        expect(onWebGPUUnavailable).toHaveBeenCalledOnce();
        expect(g.getBackend()).toBeNull();
        g.destroy();
    });

    it('keeps what was set before init()', async () => {
        const g = new GraphGPU({ canvas, pixelRatio: 1 });
        chain(g);
        g.setArrows(true);
        g.link(3, 'self', 3);
        g.selectNodes([2]);
        expect(await g.init()).toBe(true);
        await flushFrames(1);
        // Arrowheads (+3 vertices), the loop as a curve
        expect(gl.draws).toEqual([[9, 10], [6 * 16 + 3, 1], [6, 10]]);
        const flags = (g as unknown as { renderer: { nodeFlags: Uint32Array } }).renderer.nodeFlags;
        expect(flags[2] & 1).toBe(1);
        g.destroy();
    });

    it('runs CPU layouts (no GPU layout here)', async () => {
        const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
        const g = new GraphGPU({ canvas });
        chain(g);
        await g.init();
        const before = g.positions.slice(0, 20);
        await g.startGPULayout({ maxIterations: 5 });
        expect(warn).toHaveBeenCalledWith(expect.stringContaining('falling back to CPU layout'));
        await flushFrames(5);
        expect(g.positions.subarray(0, 20)).not.toEqual(before);
        g.stopLayout();
        warn.mockRestore();
        g.destroy();
    });
});

describe('GLRenderer: picking', () => {
    it('falls back to the CPU picking', async () => {
        const g = new GraphGPU({ canvas, pixelRatio: 1 });
        const id = g.put('n', {}, { x: 0, y: 0 });
        await g.init();
        // The middle of the 800 × 600 canvas is world (0, 0)
        expect(await g.pickAt(400, 300)).toEqual({ node: id });
        expect(await g.pickAt(5, 5)).toBeNull();
        g.destroy();
    });
});

describe('GLRenderer: uploads', () => {
    async function ready() {
        const g = new GraphGPU({ canvas, pixelRatio: 1 });
        chain(g);
        await g.init();
        await flushFrames(1);
        gl.bufferWrites = [];
        gl.textureWrites = [];
        return g;
    }

    it('only uploads positions when nodes move', async () => {
        const g = await ready();
        g.update(3, { x: 0.5 });
        await flushFrames(1);
        expect(gl.textureWrites).toEqual([[2048, 1]]);
        expect(gl.bufferWrites).toEqual([]);
        g.destroy();
    });

    it('patches just the edges that changed, and 4 bytes for selection', async () => {
        const g = await ready();
        g.link(0, 'e', 5);
        await flushFrames(1);
        expect(gl.bufferWrites).toEqual([16]);
        gl.bufferWrites = [];
        g.selectEdges(g.getGraph().edgeHandle(2));
        await flushFrames(1);
        expect(gl.bufferWrites).toEqual([4]);
        g.destroy();
    });

    it('uploads just the hovered node flag', async () => {
        const g = await ready();
        const controls = (g as unknown as { controls: { emit(type: string, target: unknown): void } }).controls;
        controls.emit('node:hover', g.what(4));
        await flushFrames(1);
        expect(gl.bufferWrites).toEqual([4]);
        g.destroy();
    });
});

describe('GLRenderer: context loss', () => {
    it('sets everything up again when the context comes back', async () => {
        const onDeviceLost = vi.fn();
        const g = new GraphGPU({ canvas, pixelRatio: 1, onDeviceLost });
        chain(g);
        await g.init();
        await flushFrames(1);

        const lost = new Event('webglcontextlost', { cancelable: true });
        canvas.dispatchEvent(lost);
        expect(lost.defaultPrevented).toBe(true); // asks for it back
        expect(onDeviceLost).toHaveBeenCalledWith(expect.objectContaining({ reason: 'context lost' }));
        gl.draws = [];
        g.requestRender();
        await flushFrames(1);
        expect(gl.draws).toEqual([]); // nothing to draw on meanwhile

        gl.shaders = [];
        canvas.dispatchEvent(new Event('webglcontextrestored'));
        expect(gl.shaders.length).toBe(6); // 3 programs, recompiled
        await flushFrames(1);
        expect(gl.draws).toEqual([[6, 9], [6, 10]]); // all re-uploaded and drawn
        g.destroy();
    });
});
