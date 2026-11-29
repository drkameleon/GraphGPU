// ============================================================
// graphGPU - browser tests: no WebGPU
// ============================================================

import { test, expect } from '@playwright/test';

test('falls back to WebGL2 without WebGPU, and draws', async ({ page }) => {
    await page.addInitScript(() => {
        Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });
    });
    const errors: string[] = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto('/');
    expect(await page.evaluate(() => window.ready)).toBe(true);
    expect(await page.evaluate(() => window.unavailable)).toBe(false);
    expect(await page.evaluate(() => window.g.getBackend())).toBe('webgl');
    // The red node is drawn: read back right after a frame
    const red = await page.evaluate(() => new Promise<number[]>((resolve) => {
        window.g.requestRender();
        requestAnimationFrame(() => {
            const c = document.getElementById('c') as HTMLCanvasElement;
            const copy = new OffscreenCanvas(c.width, c.height);
            const ctx = copy.getContext('2d')!;
            ctx.drawImage(c, 0, 0);
            const [x, y] = window.toScreen(0);
            const r = c.getBoundingClientRect();
            resolve([...ctx.getImageData(Math.round(x - r.left), Math.round(y - r.top + 25), 1, 1).data].slice(0, 3));
        });
    }));
    expect(red[0]).toBeGreaterThan(180);
    expect(red[1]).toBeLessThan(80);
    expect(errors).toEqual([]);
});

test('reports no way to draw instead of throwing (no WebGPU, no WebGL2)', async ({ page }) => {
    await page.addInitScript(() => {
        Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });
        const getContext = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...args: unknown[]) {
            return type === 'webgl2' ? null : (getContext as (...a: unknown[]) => unknown).call(this, type, ...args);
        } as typeof getContext;
    });
    const errors: string[] = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto('/');
    expect(await page.evaluate(() => window.ready)).toBe(false);
    expect(await page.evaluate(() => window.unavailable)).toBe(true);
    expect(await page.evaluate(() => window.g.getBackend())).toBeNull();
    // The graph API keeps working without a renderer
    expect(await page.evaluate(() => window.g.nodeCount)).toBe(3);
    expect(errors).toEqual([]);
});
