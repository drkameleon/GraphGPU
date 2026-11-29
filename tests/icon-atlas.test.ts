// @vitest-environment happy-dom
// ============================================================
// graphGPU - Icon atlas tests (mock 2D canvas)
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { IconAtlas, ICON_CELL, ATLAS_COLUMNS, ATLAS_LEVELS } from '../src/core/IconAtlas';

/** A 2D context whose glyphs are white, except "🎨" (colored) and "🎬" (black & white) */
function mockContext(canvas: HTMLCanvasElement) {
    let lastText = '';
    return {
        canvas, font: '', textAlign: '', textBaseline: '', fillStyle: '',
        save() {}, restore() {}, beginPath() {}, rect() {}, clip() {}, clearRect() {}, drawImage() {},
        fillText(text: string) { lastText = text; },
        getImageData(_x: number, _y: number, w: number, h: number) {
            const data = new Uint8ClampedArray(w * h * 4);
            for (let i = 0; i < data.length; i += 4) {
                const colored = lastText === '🎨', gray = lastText === '🎬';
                data[i] = gray ? 20 : 255; data[i + 1] = colored || gray ? 20 : 255; data[i + 2] = colored || gray ? 20 : 255;
                data[i + 3] = 128;
            }
            return { data };
        },
    };
}

beforeEach(() => {
    vi.stubGlobal('OffscreenCanvas', undefined);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(function (this: HTMLCanvasElement) {
        return mockContext(this) as unknown as CanvasRenderingContext2D;
    } as unknown as typeof HTMLCanvasElement.prototype.getContext);
});

afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
});

describe('IconAtlas', () => {
    it('gives each icon a cell once, and tints single-color glyphs only', () => {
        const atlas = new IconAtlas();
        const star = atlas.icon('★')!;
        expect(star).toEqual({ index: 0, image: false, tint: true });
        expect(atlas.icon('★')).toBe(star);
        expect(atlas.icon('🎨')).toEqual({ index: 1, image: false, tint: false });
        expect(atlas.icon('🎬')).toEqual({ index: 2, image: false, tint: false });
        expect(atlas.version).toBeGreaterThan(0);
    });

    it('grows by whole rows, keeping cells where they are', () => {
        const atlas = new IconAtlas();
        expect(atlas.rowCount).toBe(1);
        for (let i = 0; i < ATLAS_COLUMNS + 1; i++) atlas.icon(`#${i}`);
        expect(atlas.rowCount).toBe(2);
        expect(atlas.width).toBe(ATLAS_COLUMNS * ICON_CELL);
        expect(atlas.icon('#0')!.index).toBe(0);
    });

    it('takes images (drawn right away when they have a size)', () => {
        const atlas = new IconAtlas();
        const changed = vi.fn();
        atlas.onChange = changed;
        const canvas = Object.assign(document.createElement('canvas'), { width: 40, height: 20 });
        const cell = atlas.image(canvas)!;
        expect(cell).toMatchObject({ index: 0, image: true, tint: false });
        expect(atlas.image(canvas)).toBe(cell);
        expect(changed).toHaveBeenCalledOnce();
    });

    it('uploads premultiplied levels, down to 8 px cells', () => {
        const atlas = new IconAtlas();
        atlas.icon('★');
        const levels = atlas.levels();
        expect(levels).toHaveLength(ATLAS_LEVELS);
        expect(levels[0]).toMatchObject({ width: 2048, height: 128 });
        expect(levels.at(-1)).toMatchObject({ width: 128, height: 8 });
        // White at alpha 128: premultiplied to ~128
        expect([...levels[0].data.slice(0, 4)]).toEqual([128, 128, 128, 128]);
    });

    it('does without a 2D canvas (icons are just not drawn)', () => {
        vi.restoreAllMocks();
        vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
        const atlas = new IconAtlas();
        const warn = vi.fn();
        atlas.onWarning = warn;
        expect(atlas.icon('★')).toBeNull();
        expect(atlas.icon('★')).toBeNull();
        expect(warn).toHaveBeenCalledOnce();
        expect(atlas.used).toBe(false);
    });
});
