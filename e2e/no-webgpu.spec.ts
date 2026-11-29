// ============================================================
// graphGPU - browser tests: no WebGPU
// ============================================================

import { test, expect } from '@playwright/test';

test('reports WebGPU as unavailable instead of throwing', async ({ page }) => {
    await page.addInitScript(() => {
        Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined });
    });
    const errors: string[] = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto('/');
    expect(await page.evaluate(() => window.ready)).toBe(false);
    expect(await page.evaluate(() => window.unavailable)).toBe(true);
    // The graph API keeps working without a renderer
    expect(await page.evaluate(() => window.g.nodeCount)).toBe(3);
    expect(errors).toEqual([]);
});
