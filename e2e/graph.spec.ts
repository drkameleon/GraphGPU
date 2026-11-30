// ============================================================
// graphGPU - browser tests: rendering, interaction, layout
// ============================================================

import { test as base, expect, type Page } from '@playwright/test';

/**
 * The backend under test (the 'webgl' project runs these tests on
 * WebGL2), and the library: the sources, or a bundle in dist (the
 * 'min' / 'esm-min' projects)
 */
const test = base.extend<{ backend: 'webgpu' | 'webgl'; build: string | null }>({
    backend: ['webgpu', { option: true }],
    build: [null, { option: true }],
});

let backend: 'webgpu' | 'webgl' = 'webgpu';
let build: string | null = null;
test.beforeEach(({ backend: b, build: file }) => { backend = b; build = file; });

/** Open the fixture and wait for the first frame */
async function open(page: Page, query: string = ''): Promise<void> {
    if (process.env.E2E_DEBUG) page.on('console', m => console.log(`[browser] ${m.type()}: ${m.text()}`));
    await page.goto(`/?renderer=${backend}${build ? `&build=${build}` : ''}${query}`);
    if (process.env.E2E_DEBUG) {
        console.log(await page.evaluate(async () => {
            const a = await navigator.gpu?.requestAdapter();
            const d = (window.g as unknown as { renderer: { device?: GPUDevice } }).renderer.device;
            d?.addEventListener('uncapturederror', (e) => console.error('GPU error', (e as GPUUncapturedErrorEvent).error.message));
            return `adapter ${JSON.stringify(a?.info)} format ${navigator.gpu?.getPreferredCanvasFormat()}`;
        }));
    }
    const ok = await page.evaluate(() => window.ready);
    if (!ok) {
        const why = await page.evaluate(async () => {
            if (!navigator.gpu) return 'no navigator.gpu';
            try {
                const adapter = await navigator.gpu.requestAdapter();
                return adapter ? `adapter: ${JSON.stringify(adapter.info)}` : 'no adapter';
            } catch (e) { return String(e); }
        });
        expect(ok, `${backend} initializes (${why})`).toBe(true);
    }
    expect(await page.evaluate(() => window.g.getBackend())).toBe(backend);
    await frames(page, 3);
}

/** Wait for a few animation frames */
async function frames(page: Page, n: number): Promise<void> {
    await page.evaluate((n) => new Promise<void>((resolve) => {
        const tick = (left: number) => left === 0 ? resolve() : requestAnimationFrame(() => tick(left - 1));
        tick(n);
    }), n);
}

/**
 * Color of the WebGPU canvas at a page position: the canvas copied
 * onto a 2D canvas in the page (screenshots don't always include
 * WebGPU canvases on software adapters). Labels aren't included.
 */
async function pixel(page: Page, x: number, y: number): Promise<[number, number, number]> {
    return page.evaluate(([x, y]) => new Promise<[number, number, number]>((resolve) => {
        // Right after the renderer's frame, while its texture is current
        requestAnimationFrame(() => {
            window.g.requestRender();
            requestAnimationFrame(() => {
                const c = document.getElementById('c') as HTMLCanvasElement;
                const r = c.getBoundingClientRect();
                const copy = new OffscreenCanvas(c.width, c.height);
                const ctx = copy.getContext('2d')!;
                ctx.drawImage(c, 0, 0);
                const px = Math.round((x - r.left) * c.width / r.width);
                const py = Math.round((y - r.top) * c.height / r.height);
                const d = ctx.getImageData(px, py, 1, 1).data;
                resolve([d[0], d[1], d[2]]);
            });
        });
    }), [x, y] as const);
}

/** Below the node's center, clear of its label */
const LABEL_CLEAR = 25;

const nodeAt = (page: Page, id: number) => page.evaluate((id) => window.toScreen(id), id);

test.describe('rendering', () => {
    test('runs the library under test (the sources, or the bundle)', async ({ page }) => {
        await open(page);
        const loaded = await page.evaluate(() => ({
            bundles: performance.getEntriesByType('resource').map((e) => new URL(e.name).pathname).filter((p) => p.startsWith('/bundle/')),
            global: typeof window.GraphGPU,
        }));
        expect(loaded.bundles).toEqual(build ? [`/bundle/${build}`] : []);
        // Only the standalone script sets a global
        expect(loaded.global).toBe(build?.includes('standalone') ? 'object' : 'undefined');
    });

    test('draws nodes in their colors on the right spots', async ({ page }) => {
        await open(page);
        const [rx, ry] = await nodeAt(page, 0);
        const [gx, gy] = await nodeAt(page, 1);
        const red = await pixel(page, rx, ry + LABEL_CLEAR);
        const green = await pixel(page, gx, gy + LABEL_CLEAR);
        expect(red[0]).toBeGreaterThan(180);
        expect(red[1]).toBeLessThan(80);
        expect(green[1]).toBeGreaterThan(180);
        expect(green[0]).toBeLessThan(80);
        // Empty space stays background
        expect(await pixel(page, 5, 595)).toEqual([0, 0, 0]);
    });

    test('sizes the canvas to its element, and follows resizes', async ({ page }) => {
        await open(page);
        const size = () => page.evaluate(() => {
            const c = document.getElementById('c') as HTMLCanvasElement;
            const labels = c.parentElement!.querySelectorAll('canvas');
            return { w: c.width, h: c.height, overlays: labels.length };
        });
        expect(await size()).toMatchObject({ w: 800, h: 600 });

        await page.evaluate(() => { document.getElementById('wrap')!.style.width = '500px'; });
        await frames(page, 5);
        expect(await size()).toMatchObject({ w: 500, h: 600 });
    });

    test('draws labels on an overlay aligned with the canvas', async ({ page }) => {
        await open(page);
        const layout = await page.evaluate(() => {
            const c = document.getElementById('c')!;
            const overlay = [...document.querySelectorAll('canvas')].find(x => x !== c)!;
            const a = c.getBoundingClientRect(), b = overlay.getBoundingClientRect();
            return { a: [a.left, a.top, a.width, a.height], b: [b.left, b.top, b.width, b.height] };
        });
        expect(layout.b).toEqual(layout.a);
    });

    test('exports the view as an image, labels included', async ({ page }) => {
        await open(page);
        const [rx, ry] = await nodeAt(page, 0);
        const result = await page.evaluate(async ([rx, ry]) => {
            const c = document.getElementById('c') as HTMLCanvasElement;
            const r = c.getBoundingClientRect();
            const read = async (options: Parameters<typeof window.g.toImage>[0]) => {
                const blob = await window.g.toImage(options);
                const bitmap = await createImageBitmap(blob);
                const k = bitmap.width / r.width;
                const copy = new OffscreenCanvas(bitmap.width, bitmap.height);
                const ctx = copy.getContext('2d')!;
                ctx.drawImage(bitmap, 0, 0);
                const at = (x: number, y: number) =>
                    [...ctx.getImageData(Math.round((x - r.left) * k), Math.round((y - r.top) * k), 1, 1).data.slice(0, 3)];
                // Light pixels (label text) anywhere in the image
                const all = ctx.getImageData(0, 0, bitmap.width, bitmap.height).data;
                let light = 0;
                for (let i = 0; i < all.length; i += 4) if (all[i] > 200 && all[i + 1] > 200 && all[i + 2] > 200) light++;
                return { type: blob.type, w: bitmap.width, h: bitmap.height, red: at(rx, ry + 25), corner: at(5, 595), light: light / (k * k) };
            };
            const plain = await read(undefined);
            const big = await read({ scale: 2 });
            const bare = await read({ labels: false });
            return { plain, big, bare, after: [c.width, c.height] };
        }, [rx, ry] as const);
        expect(result.plain).toMatchObject({ type: 'image/png', w: 800, h: 600, corner: [0, 0, 0] });
        expect(result.plain.red[0]).toBeGreaterThan(180);
        expect(result.plain.red[1]).toBeLessThan(80);
        expect(result.big).toMatchObject({ w: 1600, h: 1200, corner: [0, 0, 0] });
        expect(result.big.red[0]).toBeGreaterThan(180);
        // Labels are drawn into the image, and only when asked
        expect(result.plain.light).toBeGreaterThan(20);
        expect(result.big.light).toBeGreaterThan(20);
        expect(result.bare.light).toBeLessThan(result.plain.light / 4);
        // The canvas is back to its size
        expect(result.after).toEqual([800, 600]);
    });
});

test.describe('interaction', () => {
    test('clicking a node selects it', async ({ page }) => {
        await open(page);
        const [x, y] = await nodeAt(page, 1);
        await page.mouse.click(x, y);
        const events = await page.evaluate(() => window.events);
        expect(events).toContainEqual({ type: 'node:click', id: 1 });
        expect(events).toContainEqual({ type: 'node:select', id: 1 });
        expect(await page.evaluate(() => window.g.getSelectedNodes())).toEqual([1]);

        // Clicking empty space deselects
        await page.mouse.click(20, 580);
        expect(await page.evaluate(() => window.g.getSelectedNodes())).toEqual([]);
    });

    test('dragging a node moves it, and the pixels follow', async ({ page }) => {
        await open(page);
        const [x, y] = await nodeAt(page, 0);
        await page.mouse.move(x, y);
        await page.mouse.down();
        await page.mouse.move(x, y + 60, { steps: 6 });
        await page.mouse.up();
        await frames(page, 3);

        const [nx, ny] = await nodeAt(page, 0);
        expect(nx).toBeCloseTo(x, 0);
        expect(ny).toBeCloseTo(y + 60, 0);
        expect((await pixel(page, nx, ny + LABEL_CLEAR))[0]).toBeGreaterThan(180);
        expect(await pixel(page, x, y)).toEqual([0, 0, 0]);
        expect(await page.evaluate(() => window.events.map(e => e.type))).toContain('node:dragend');
    });

    test('wheel zooms and dragging the background pans', async ({ page }) => {
        await open(page);
        const view = () => page.evaluate(() => window.g.getView());
        const before = await view();

        await page.mouse.move(400, 300);
        await page.mouse.wheel(0, -300);
        await frames(page, 2);
        expect((await view()).zoom).toBeGreaterThan(before.zoom);

        const zoomed = await view();
        await page.mouse.move(100, 550);
        await page.mouse.down();
        await page.mouse.move(200, 550, { steps: 5 });
        await page.mouse.up();
        expect((await view()).x).toBeLessThan(zoomed.x);
    });
});

test.describe('layout', () => {
    test('runs the CPU layout in a Web Worker', async ({ page }) => {
        await open(page);
        const moved = await page.evaluate(async () => {
            const g = window.g;
            for (let i = 0; i < 200; i++) g.put('n', {}, { x: Math.random(), y: Math.random() });
            for (let i = 3; i < 200; i++) g.link(i, 'e', i - 1);
            const before = g.positions.slice(0, 400);
            const stopped = new Promise<void>(r => g.on('layout:stop', () => r()));
            g.startLayout({ useWorker: true, maxIterations: 60 } as Parameters<typeof g.startLayout>[0]);
            await stopped;
            let n = 0;
            for (let i = 0; i < 400; i++) if (g.positions[i] !== before[i]) n++;
            const layout = (g as unknown as { layout: { fallback?: boolean } }).layout;
            return { n, inWorker: layout.fallback === false };
        });
        expect(moved.inWorker, 'ran in the worker, not the main-thread fallback').toBe(true);
        expect(moved.n).toBeGreaterThan(300);
    });

    test('moves the nodes in shared memory where the page is cross-origin isolated', async ({ page }) => {
        await open(page, '&coi=1');
        const result = await page.evaluate(async () => {
            const g = window.g;
            for (let i = 0; i < 200; i++) g.put('n', {}, { x: Math.random(), y: Math.random() });
            for (let i = 3; i < 200; i++) g.link(i, 'e', i - 1);
            const before = g.positions.slice(0, 400);
            const stopped = new Promise<void>(r => g.on('layout:stop', () => r()));
            g.startLayout({ useWorker: true, maxIterations: 60 } as Parameters<typeof g.startLayout>[0]);
            await stopped;
            let n = 0;
            for (let i = 0; i < 400; i++) if (g.positions[i] !== before[i]) n++;
            const layout = (g as unknown as { layout: { sharedMemory: boolean } }).layout;
            g.fitView();
            return {
                last: g.fetch('n').at(-1)!.id,
                isolated: crossOriginIsolated,
                shared: layout.sharedMemory,
                buffer: g.positions.buffer.constructor.name,
                n,
            };
        });
        expect(result).toMatchObject({ isolated: true, shared: true, buffer: 'SharedArrayBuffer' });
        expect(result.n).toBeGreaterThan(300);
        // Drawn from the shared positions (both backends upload from them):
        // the last node (on top) where they say it is
        const [x, y] = await nodeAt(page, result.last);
        const [r, g, b] = await pixel(page, x, y + 12);
        expect(r + g + b, `rgb(${r},${g},${b})`).toBeGreaterThan(60);
    });

    test('splits the repulsion over several workers, with the same result', async ({ page }) => {
        test.setTimeout(60_000);
        await open(page, '&coi=1');
        const result = await page.evaluate(async () => {
            const g = window.g;
            let seed = 3;
            const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
            const ids: number[] = [];
            for (let i = 0; i < 8000; i++) ids.push(g.put('n', {}, { x: rnd() * 4 - 2, y: rnd() * 4 - 2 }));
            for (let i = 1; i < ids.length; i++) g.link(ids[i], 'e', ids[Math.floor(rnd() * i)]);
            const start = g.positions.slice();
            const run = async (workers: number) => {
                g.positions.set(start);
                const t = performance.now();
                await g.stabilize({ useWorker: true, workers, iterations: 30 });
                const layout = (g as unknown as { layout: { helpers: unknown[]; sharedMemory: boolean } }).layout;
                return { positions: g.positions.slice(), ms: performance.now() - t, helpers: layout.helpers.length, shared: layout.sharedMemory };
            };
            const one = await run(1);
            const three = await run(3);
            let differ = 0;
            for (let i = 0; i < one.positions.length; i++) if (one.positions[i] !== three.positions[i]) differ++;
            let moved = 0;
            for (let i = 0; i < start.length; i++) if (start[i] !== one.positions[i]) moved++;
            return { differ, moved, helpers: [one.helpers, three.helpers], shared: three.shared, ms: [Math.round(one.ms), Math.round(three.ms)] };
        });
        console.log(`1 worker: ${result.ms[0]} ms, 3 workers: ${result.ms[1]} ms`);
        expect(result.shared).toBe(true);
        expect(result.helpers).toEqual([0, 2]);
        expect(result.moved).toBeGreaterThan(10_000);
        expect(result.differ).toBe(0);
    });

    test('runs the GPU layout and hands positions back', async ({ page, backend }) => {
        test.skip(backend === 'webgl', 'no GPU layout on WebGL2');
        await open(page);
        const result = await page.evaluate(async () => {
            const g = window.g;
            for (let i = 0; i < 500; i++) g.put('n', {}, { x: Math.random(), y: Math.random() });
            for (let i = 3; i < 500; i++) g.link(i, 'e', i - 1);
            g.pinNode(0);
            const pinned = [g.positions[0], g.positions[1]];
            const before = g.positions.slice(0, 1000);
            const stopped = new Promise<void>(r => g.on('layout:stop', () => r()));
            await g.startGPULayout({ maxIterations: 100 });
            await stopped;
            await new Promise(r => setTimeout(r, 200)); // final readback
            let n = 0;
            for (let i = 0; i < 1000; i++) if (g.positions[i] !== before[i]) n++;
            const finite = g.positions.subarray(0, 1000).every(Number.isFinite);
            return { n, finite, pinnedStill: g.positions[0] === pinned[0] && g.positions[1] === pinned[1] };
        });
        expect(result.finite).toBe(true);
        expect(result.n).toBeGreaterThan(800);
        expect(result.pinnedStill).toBe(true);
    });
});

test.describe('import / export', () => {
    test('reads GraphML (a real XML parser), and reads back what it writes', async ({ page }) => {
        await open(page);
        const result = await page.evaluate(() => {
            const { parseGraphML, toGraphML } = window.lib;
            const data = parseGraphML(`<?xml version="1.0"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns">
  <key id="d0" for="node" attr.name="labels" attr.type="string"/>
  <key id="d1" for="node" attr.name="name" attr.type="string"/>
  <key id="d2" for="node" attr.name="age" attr.type="int"><default>0</default></key>
  <key id="d3" for="edge" attr.name="label" attr.type="string"/>
  <key id="d4" for="edge" attr.name="weight" attr.type="double"/>
  <key id="d5" for="node" attr.name="x" attr.type="double"/>
  <key id="d6" for="node" attr.name="y" attr.type="double"/>
  <graph edgedefault="directed">
    <node id="n0"><data key="d0">:Person:Actor</data><data key="d1">Al &amp; Co</data><data key="d2">41</data><data key="d5">1.5</data><data key="d6">-2</data></node>
    <node id="n1"><data key="d0">:Movie</data><data key="d1">Heat</data></node>
    <edge source="n0" target="n1"><data key="d3">ACTED_IN</data><data key="d4">3</data></edge>
  </graph>
</graphml>`);
            const g = window.g;
            g.link(0, 'e', 2, { note: 'a <b> & "c"', tags: ['x', 'y'] }, { weight: 4 });
            const saved = g.toJSON();
            const back = parseGraphML(toGraphML(saved));
            g.fromJSON(data, { merge: true });
            return { data, saved, back, nodes: g.nodeCount };
        });
        expect(result.data.nodes).toEqual([
            { id: 'n0', tag: 'Person', x: 1.5, y: -2, properties: { name: 'Al & Co', age: 41 } },
            { id: 'n1', tag: 'Movie', properties: { name: 'Heat', age: 0 } },
        ]);
        expect(result.data.edges).toEqual([{ tag: 'ACTED_IN', source: 'n0', target: 'n1', weight: 3, properties: {} }]);
        // Round trip: tags, positions, weights, properties (objects as JSON text)
        const same = (n: { tag: string; x?: number; y?: number }) => [n.tag, n.x, n.y];
        expect(result.back.nodes.map(same)).toEqual(result.saved.nodes.map(same));
        expect(result.back.edges.map((e) => [e.tag, e.weight ?? 1])).toEqual(result.saved.edges.map((e) => [e.tag, e.weight ?? 1]));
        expect(result.back.edges.at(-1)!.properties).toEqual({ note: 'a <b> & "c"', tags: '["x","y"]' });
        expect(result.nodes).toBe(5);
    });
});
