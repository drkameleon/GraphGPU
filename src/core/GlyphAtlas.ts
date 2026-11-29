// ============================================================
// graphGPU - Glyph atlas (signed distance fields, for GPU labels)
// ============================================================
// Each character is drawn once with Canvas2D at GLYPH_SIZE px, in
// the label font, and turned into a signed distance field (exact
// Euclidean distance transform, Felzenszwalb & Huttenlocher), so the
// GPU can draw it sharp at any size, with an outline (halo) for free.
// Any font the page has works, and any script that needs no shaping
// (glyphs are placed one by one, by their advance: no kerning, no
// ligatures).
//
// Glyphs sit in rows (shelves) of GLYPH_CELL px, left to right; the
// atlas is ATLAS_WIDTH wide and doubles its height when full (up to
// MAX_HEIGHT). Each glyph's box is its advance plus GLYPH_PAD px on
// every side, and its vertical middle is the text's middle line.
// ============================================================

/** Glyphs are rasterized at this font size (px) */
export const GLYPH_SIZE = 48;
/** Room around each glyph for the distance field to fall off (px) */
export const GLYPH_PAD = 12;
/** Distance field reach (px at GLYPH_SIZE): 0.5 at the edge, 0 / 1 this far out / in */
export const GLYPH_RADIUS = 12;
/** A row's height */
export const GLYPH_CELL = GLYPH_SIZE + 2 * GLYPH_PAD;

const ATLAS_WIDTH = 1024;
const MIN_HEIGHT = 256;
const MAX_HEIGHT = 4096;

/** A glyph's box in the atlas (px) and its advance (px at GLYPH_SIZE) */
export interface Glyph {
    index: number;
    x: number;
    y: number;
    width: number;
    advance: number;
    /** Nothing to draw (whitespace) */
    empty: boolean;
}

type Context2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export class GlyphAtlas {
    width = ATLAS_WIDTH;
    height = MIN_HEIGHT;
    /** One byte per pixel: the distance field (0.5: the glyph's edge) */
    data = new Uint8Array(ATLAS_WIDTH * MIN_HEIGHT);
    /** Per glyph: x, y, width (atlas px), advance (px at GLYPH_SIZE) */
    metrics = new Float32Array(256 * 4);
    /** Bumped when pixels change; `grown` when the size changed too */
    version = 0;
    grown = false;

    private glyphs = new Map<string, Glyph>();
    private list: Glyph[] = [];
    private penX = 0;
    private penY = 0;
    private ctx: Context2D | null = null;
    private canvas: HTMLCanvasElement | OffscreenCanvas | null = null;
    private unavailable = false;
    private font: string;
    /** Rows of the atlas that changed since the last upload: [first, last) */
    dirtyFrom = Infinity;
    dirtyTo = 0;

    // Distance transform scratch
    private gridOuter = new Float64Array(0);
    private gridInner = new Float64Array(0);
    private f = new Float64Array(0);
    private z = new Float64Array(0);
    private v = new Uint16Array(0);

    constructor(family: string, weight: string | number = 600) {
        this.font = `${weight} ${GLYPH_SIZE}px ${family}`;
    }

    get glyphCount(): number {
        return this.list.length;
    }

    /** A character's glyph (drawn on first use); null if it can't be (atlas full, no canvas) */
    glyph(char: string): Glyph | null {
        const known = this.glyphs.get(char);
        if (known) return known;
        const ctx = this.context();
        if (!ctx) return null;
        if (ctx.font !== this.font) ctx.font = this.font;
        const advance = ctx.measureText(char).width;
        const width = Math.ceil(advance) + 2 * GLYPH_PAD;
        if (width > ATLAS_WIDTH) return null;
        if (this.penX + width > ATLAS_WIDTH) {
            this.penX = 0;
            this.penY += GLYPH_CELL;
        }
        if (this.penY + GLYPH_CELL > this.height && !this.grow()) return null;

        const empty = char.trim() === '';
        const glyph: Glyph = { index: this.list.length, x: this.penX, y: this.penY, width, advance, empty };
        if (!empty) this.rasterize(ctx, char, glyph);
        else {
            // Nothing to draw, but its metrics need uploading
            this.dirtyFrom = Math.min(this.dirtyFrom, glyph.y);
            this.dirtyTo = Math.max(this.dirtyTo, glyph.y + 1);
        }
        this.penX += width;
        this.glyphs.set(char, glyph);
        this.list.push(glyph);
        if (this.metrics.length < this.list.length * 4) {
            const grown = new Float32Array(this.metrics.length * 2);
            grown.set(this.metrics);
            this.metrics = grown;
        }
        this.metrics.set([glyph.x, glyph.y, width, advance], glyph.index * 4);
        return glyph;
    }

    private grow(): boolean {
        if (this.height >= MAX_HEIGHT) return false;
        const data = new Uint8Array(ATLAS_WIDTH * this.height * 2);
        data.set(this.data);
        this.data = data;
        this.height *= 2;
        this.grown = true;
        this.dirtyFrom = 0;
        this.dirtyTo = this.height;
        return true;
    }

    private context(): Context2D | null {
        if (this.ctx || this.unavailable) return this.ctx;
        try {
            if (typeof OffscreenCanvas !== 'undefined') {
                this.canvas = new OffscreenCanvas(ATLAS_WIDTH, GLYPH_CELL);
            } else if (typeof document !== 'undefined') {
                const canvas = document.createElement('canvas');
                canvas.width = ATLAS_WIDTH;
                canvas.height = GLYPH_CELL;
                this.canvas = canvas;
            }
            this.ctx = (this.canvas?.getContext('2d', { willReadFrequently: true }) ?? null) as Context2D | null;
        } catch {
            this.ctx = null;
        }
        if (!this.ctx) this.unavailable = true;
        return this.ctx;
    }

    /** Draw a glyph and write its distance field into the atlas */
    private rasterize(ctx: Context2D, char: string, glyph: Glyph): void {
        const w = glyph.width, h = GLYPH_CELL;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = 'white';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(char, GLYPH_PAD, h / 2);
        const pixels = ctx.getImageData(0, 0, w, h).data;

        const n = w * h;
        if (this.gridOuter.length < n) {
            this.gridOuter = new Float64Array(n);
            this.gridInner = new Float64Array(n);
        }
        const size = Math.max(w, h);
        if (this.f.length < size) {
            this.f = new Float64Array(size);
            this.z = new Float64Array(size + 1);
            this.v = new Uint16Array(size);
        }
        const outer = this.gridOuter, inner = this.gridInner;
        // Squared distances: 0 inside / outside, ∞ elsewhere; partly
        // covered pixels start at their coverage's offset from the edge
        for (let i = 0; i < n; i++) {
            const a = pixels[i * 4 + 3] / 255;
            if (a === 1) {
                outer[i] = 0;
                inner[i] = INF;
            } else if (a === 0) {
                outer[i] = INF;
                inner[i] = 0;
            } else {
                const d = 0.5 - a;
                outer[i] = d > 0 ? d * d : 0;
                inner[i] = d < 0 ? d * d : 0;
            }
        }
        this.edt(outer, w, h);
        this.edt(inner, w, h);

        const out = this.data, stride = this.width;
        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                const i = y * w + x;
                const d = Math.sqrt(outer[i]) - Math.sqrt(inner[i]);   // > 0 outside
                const value = 0.5 - d / (2 * GLYPH_RADIUS);
                out[(glyph.y + y) * stride + glyph.x + x] = Math.round(255 * Math.min(1, Math.max(0, value)));
            }
        }
        this.dirtyFrom = Math.min(this.dirtyFrom, glyph.y);
        this.dirtyTo = Math.max(this.dirtyTo, glyph.y + h);
        this.version++;
    }

    /** 2D squared Euclidean distance transform, in place: columns, then rows */
    private edt(grid: Float64Array, w: number, h: number): void {
        const f = this.f;
        for (let x = 0; x < w; x++) {
            for (let y = 0; y < h; y++) f[y] = grid[y * w + x];
            this.edt1d(h);
            for (let y = 0; y < h; y++) grid[y * w + x] = this.d[y];
        }
        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) f[x] = grid[y * w + x];
            this.edt1d(w);
            for (let x = 0; x < w; x++) grid[y * w + x] = this.d[x];
        }
    }

    private d = new Float64Array(0);

    /** 1D: the lower envelope of parabolas rooted at f */
    private edt1d(n: number): void {
        const f = this.f, z = this.z, v = this.v;
        if (this.d.length < n) this.d = new Float64Array(this.f.length);
        const d = this.d;
        let k = 0;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;
        for (let q = 1; q < n; q++) {
            let s: number;
            do {
                const r = v[k];
                s = (f[q] - f[r] + q * q - r * r) / (2 * q - 2 * r);
            } while (s <= z[k] && --k > -1);
            k++;
            v[k] = q;
            z[k] = s;
            z[k + 1] = INF;
        }
        k = 0;
        for (let q = 0; q < n; q++) {
            while (z[k + 1] < q) k++;
            const r = v[k];
            d[q] = (q - r) * (q - r) + f[r];
        }
    }

    /** Uploaded: nothing dirty */
    clean(): void {
        this.dirtyFrom = Infinity;
        this.dirtyTo = 0;
        this.grown = false;
    }
}

const INF = 1e20;
