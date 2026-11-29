// ============================================================
// graphGPU - Glyph atlas tests (mock 2D canvas)
// ============================================================

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { GlyphAtlas, GLYPH_PAD, GLYPH_CELL, GLYPH_RADIUS } from '../src/core/GlyphAtlas';

/** Every glyph: a solid block `advance` wide, rows 20 .. CELL - 20 */
const ADVANCE = 30;
let fills = 0;

beforeEach(() => {
    fills = 0;
    vi.stubGlobal('OffscreenCanvas', class {
        getContext() {
            return {
                font: '', fillStyle: '', textAlign: '', textBaseline: '',
                measureText: (text: string) => ({ width: /^[A-Z]$/.test(text) ? 4 * ADVANCE : ADVANCE }),
                clearRect() {},
                fillText() { fills++; },
                getImageData: (_x: number, _y: number, w: number, h: number) => {
                    const data = new Uint8ClampedArray(w * h * 4);
                    for (let y = 20; y < GLYPH_CELL - 20; y++) {
                        for (let x = GLYPH_PAD; x < w - GLYPH_PAD; x++) data[(y * w + x) * 4 + 3] = 255;
                    }
                    return { data };
                },
            };
        }
    });
});

afterEach(() => vi.unstubAllGlobals());

describe('GlyphAtlas', () => {
    it('stores a distance field: 0.5 at the edge, more inside, less outside', () => {
        const atlas = new GlyphAtlas('sans-serif');
        const glyph = atlas.glyph('a')!;
        expect(glyph).toMatchObject({ index: 0, x: 0, y: 0, width: ADVANCE + 2 * GLYPH_PAD, advance: ADVANCE, empty: false });
        const at = (x: number, y: number) => atlas.data[y * atlas.width + x] / 255;
        const mid = GLYPH_CELL / 2;
        // The block's left edge is at x = GLYPH_PAD (between pixels PAD - 1 and PAD)
        expect(at(GLYPH_PAD + 6, mid)).toBeCloseTo(0.5 + 6.5 / (2 * GLYPH_RADIUS), 1);
        expect(at(GLYPH_PAD - 6, mid)).toBeCloseTo(0.5 - 5.5 / (2 * GLYPH_RADIUS), 1);
        expect(at(0, 0)).toBeLessThan(0.1);
        expect([...atlas.metrics.subarray(0, 4)]).toEqual([0, 0, ADVANCE + 2 * GLYPH_PAD, ADVANCE]);
    });

    it('draws each character once', () => {
        const atlas = new GlyphAtlas('sans-serif');
        const a = atlas.glyph('a');
        expect(atlas.glyph('a')).toBe(a);
        atlas.glyph('b');
        expect(fills).toBe(2);
        expect(atlas.glyphCount).toBe(2);
        expect(atlas.glyph('b')!.x).toBe(ADVANCE + 2 * GLYPH_PAD);
    });

    it("doesn't draw whitespace, but keeps its advance", () => {
        const atlas = new GlyphAtlas('sans-serif');
        const space = atlas.glyph(' ')!;
        expect(space.empty).toBe(true);
        expect(space.advance).toBe(ADVANCE);
        expect(fills).toBe(0);
        expect(atlas.dirtyTo).toBeGreaterThan(atlas.dirtyFrom); // its metrics still need uploading
    });

    it('fills rows, then grows (keeping what was drawn)', () => {
        const atlas = new GlyphAtlas('sans-serif');
        const first = atlas.glyph('W')!;
        const firstPixel = atlas.data[(GLYPH_CELL / 2) * atlas.width + GLYPH_PAD + 10];
        // Capitals are 144 px: 7 per 1024 px row, 3 rows in 256 px
        const chars = [...'ABCDEFGHIJKLMNOPQRSTUVXYZ'];
        for (const c of chars) atlas.glyph(c);
        expect(atlas.height).toBe(512);
        expect(atlas.grown).toBe(true);
        expect(atlas.data[(GLYPH_CELL / 2) * atlas.width + GLYPH_PAD + 10]).toBe(firstPixel);
        expect(first.y).toBe(0);
        const last = atlas.glyph('Z')!;
        expect(last.y).toBeGreaterThan(0);
        atlas.clean();
        expect(atlas.grown).toBe(false);
        expect(atlas.dirtyTo).toBe(0);
    });

    it('without a 2D canvas, has no glyphs (labels just stay off)', () => {
        vi.stubGlobal('OffscreenCanvas', undefined);
        vi.stubGlobal('document', undefined);
        const atlas = new GlyphAtlas('sans-serif');
        expect(atlas.glyph('a')).toBeNull();
    });
});
