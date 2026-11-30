// ============================================================
// graphGPU - Icon atlas (node icons and images)
// ============================================================
// Icons (glyphs: characters, emoji, icon-font codepoints) and
// images are drawn once into fixed-size cells of one big canvas,
// which the backends upload as a (mipmapped) texture and the node
// shader samples by cell. The atlas is ATLAS_COLUMNS cells wide and
// grows downward (whole rows) as cells are taken, so a cell never
// moves. Pixels are uploaded premultiplied (clean edges when
// filtered), with a box-filtered mip chain down to 8 px cells.
// ============================================================

import type { ImageSource } from '../types/index.js';

/** Cell size, px */
export const ICON_CELL = 128;
/** Cells per atlas row */
export const ATLAS_COLUMNS = 16;
/** Mip levels: down to 8 px cells */
export const ATLAS_LEVELS = 5;
/** Most rows (16 × 32 = 512 icons / images) */
const MAX_ROWS = 32;

const DEFAULT_ICON_FONT = '"Apple Color Emoji","Segoe UI Emoji","Noto Color Emoji",-apple-system,"Segoe UI",sans-serif';

export interface AtlasCell {
    /** Cell index */
    index: number;
    /** An image (fills the node), not a glyph */
    image: boolean;
    /** A single-color glyph: drawn in a color that stands out on the node */
    tint: boolean;
}

/** One mip level: premultiplied RGBA */
export interface AtlasLevel {
    width: number;
    height: number;
    data: Uint8Array<ArrayBuffer>;
}

type Context2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export class IconAtlas {
    private canvas: HTMLCanvasElement | OffscreenCanvas | null = null;
    private ctx: Context2D | null = null;
    private rows = 0;
    private cells = new Map<string, AtlasCell>();
    private sourceIds = new WeakMap<object, number>();
    private nextSourceId = 1;
    private nextCell = 0;
    private failed = new Set<string>();
    /** No 2D canvas here: icons can't be drawn */
    private unavailable = false;

    /** Bumped when pixels change (the backends re-upload) */
    version = 0;
    /** Called when something finished loading (redraw) */
    onChange?: () => void;
    /** Called with a message when an icon or image can't be used */
    onWarning?: (message: string) => void;

    constructor(private font: string = DEFAULT_ICON_FONT) {}

    /** Atlas size in px */
    get width(): number { return ATLAS_COLUMNS * ICON_CELL; }
    get height(): number { return Math.max(1, this.rows) * ICON_CELL; }
    get rowCount(): number { return Math.max(1, this.rows); }

    /** Whether anything was ever drawn (no texture needed until then) */
    get used(): boolean {
        return this.cells.size > 0;
    }

    /** The cell of a glyph icon, drawn now; null if it can't be (no 2D canvas, atlas full) */
    icon(text: string): AtlasCell | null {
        const key = `t\u0000${text}`;
        const known = this.cells.get(key);
        if (known) return known;
        const cell = this.take(key, false);
        if (!cell) return null;
        const ctx = this.ctx!;
        const [x, y] = this.origin(cell.index);
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, ICON_CELL, ICON_CELL);
        ctx.clip();
        ctx.font = `${Math.round(ICON_CELL * 0.72)}px ${this.font}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = '#ffffff';
        ctx.fillText(text, x + ICON_CELL / 2, y + ICON_CELL / 2 + ICON_CELL * 0.04);
        ctx.restore();
        // Plain glyphs come out in the fill color (white) and get tinted;
        // emoji (even black & white ones) keep their look
        cell.tint = this.plain(x, y);
        this.version++;
        return cell;
    }

    /** The cell of an image: drawn now, or once it has loaded */
    image(source: ImageSource): AtlasCell | null {
        const key = typeof source === 'string'
            ? `u\u0000${source}`
            : `o\u0000${this.sourceId(source as object)}`;
        const known = this.cells.get(key);
        if (known) return known;
        if (this.failed.has(key)) return null;
        const cell = this.take(key, true);
        if (!cell) return null;
        if (typeof source === 'string') {
            if (typeof Image === 'undefined') return cell;
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.decoding = 'async';
            img.onload = () => this.drawImage(cell, img);
            img.onerror = () => {
                this.failed.add(key);
                this.onWarning?.(`graphGPU: couldn't load the node image ${source}`);
            };
            img.src = source;
        } else if (source instanceof HTMLImageElement && !source.complete) {
            source.addEventListener('load', () => this.drawImage(cell, source), { once: true });
        } else {
            this.drawImage(cell, source);
        }
        return cell;
    }

    /** Draw an image into its cell, covering it (cropped to a square, centered) */
    private drawImage(cell: AtlasCell, source: CanvasImageSource): void {
        const ctx = this.ctx;
        if (!ctx) return;
        const size = imageSize(source);
        if (!size) return;
        const [w, h] = size;
        const side = Math.min(w, h);
        const [x, y] = this.origin(cell.index);
        try {
            ctx.clearRect(x, y, ICON_CELL, ICON_CELL);
            ctx.drawImage(source, (w - side) / 2, (h - side) / 2, side, side, x, y, ICON_CELL, ICON_CELL);
        } catch {
            this.onWarning?.("graphGPU: couldn't draw a node image (cross-origin without CORS?)");
            return;
        }
        this.version++;
        this.onChange?.();
    }

    /** A new cell for `key` (growing the atlas by a row if needed) */
    private take(key: string, image: boolean): AtlasCell | null {
        if (!this.ensureCanvas()) return null;
        const index = this.nextCell;
        const row = Math.floor(index / ATLAS_COLUMNS);
        if (row >= MAX_ROWS) {
            this.onWarning?.(`graphGPU: the icon atlas is full (${MAX_ROWS * ATLAS_COLUMNS} icons and images)`);
            return null;
        }
        if (row >= this.rows) this.grow(Math.min(MAX_ROWS, Math.max(row + 1, this.rows * 2)));
        this.nextCell++;
        const cell: AtlasCell = { index, image, tint: false };
        this.cells.set(key, cell);
        return cell;
    }

    private ensureCanvas(): boolean {
        if (this.ctx) return true;
        if (this.unavailable) return false;
        try {
            this.canvas = typeof OffscreenCanvas !== 'undefined'
                ? new OffscreenCanvas(this.width, ICON_CELL)
                : Object.assign(document.createElement('canvas'), { width: this.width, height: ICON_CELL });
            this.ctx = this.canvas.getContext('2d', { willReadFrequently: true }) as Context2D | null;
        } catch {
            this.ctx = null;
        }
        if (!this.ctx) {
            this.unavailable = true; // don't try again
            this.onWarning?.('graphGPU: no 2D canvas to draw node icons with');
            return false;
        }
        this.rows = 1;
        return true;
    }

    /** More rows: a taller canvas, keeping what's drawn */
    private grow(rows: number): void {
        const old = this.canvas!;
        const height = rows * ICON_CELL;
        const canvas = typeof OffscreenCanvas !== 'undefined' && old instanceof OffscreenCanvas
            ? new OffscreenCanvas(this.width, height)
            : Object.assign(document.createElement('canvas'), { width: this.width, height });
        const ctx = canvas.getContext('2d', { willReadFrequently: true }) as Context2D;
        ctx.drawImage(old, 0, 0);
        this.canvas = canvas;
        this.ctx = ctx;
        this.rows = rows;
        this.version++;
    }

    private origin(index: number): [number, number] {
        return [(index % ATLAS_COLUMNS) * ICON_CELL, Math.floor(index / ATLAS_COLUMNS) * ICON_CELL];
    }

    /** Whether a cell holds nothing but the white it was drawn with (a plain glyph) */
    private plain(x: number, y: number): boolean {
        const d = this.ctx!.getImageData(x, y, ICON_CELL, ICON_CELL).data;
        for (let i = 0; i < d.length; i += 4) {
            if (d[i + 3] < 64) continue;
            if (d[i] < 200 || d[i + 1] < 200 || d[i + 2] < 200) return false;
        }
        return true;
    }

    private sourceId(source: object): number {
        let id = this.sourceIds.get(source);
        if (id === undefined) {
            id = this.nextSourceId++;
            this.sourceIds.set(source, id);
        }
        return id;
    }

    /** The atlas as premultiplied RGBA, with its mip chain (ATLAS_LEVELS levels) */
    levels(): AtlasLevel[] {
        const width = this.width, height = this.height;
        const data = new Uint8Array(width * height * 4);
        if (this.ctx) {
            data.set(this.ctx.getImageData(0, 0, width, height).data);
            for (let i = 0; i < data.length; i += 4) {
                const a = data[i + 3];
                if (a === 255) continue;
                data[i] = (data[i] * a + 127) / 255;
                data[i + 1] = (data[i + 1] * a + 127) / 255;
                data[i + 2] = (data[i + 2] * a + 127) / 255;
            }
        }
        const levels: AtlasLevel[] = [{ width, height, data }];
        for (let l = 1; l < ATLAS_LEVELS; l++) levels.push(halve(levels[l - 1]));
        return levels;
    }
}

/** A 2×2 box-filtered half-size level */
function halve(level: AtlasLevel): AtlasLevel {
    const width = level.width >> 1, height = level.height >> 1;
    const src = level.data, sw = level.width;
    const data = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const o = (y * width + x) * 4;
            const a = ((y * 2) * sw + x * 2) * 4, b = a + 4, c = a + sw * 4, d = c + 4;
            for (let k = 0; k < 4; k++) data[o + k] = (src[a + k] + src[b + k] + src[c + k] + src[d + k] + 2) >> 2;
        }
    }
    return { width, height, data };
}

/** An image's natural size, or null if it has none (yet) */
function imageSize(source: CanvasImageSource): [number, number] | null {
    const s = source as { naturalWidth?: number; naturalHeight?: number; videoWidth?: number; videoHeight?: number; width?: number | SVGAnimatedLength; height?: number | SVGAnimatedLength };
    const w = s.naturalWidth || s.videoWidth || (typeof s.width === 'number' ? s.width : 0);
    const h = s.naturalHeight || s.videoHeight || (typeof s.height === 'number' ? s.height : 0);
    return w > 0 && h > 0 ? [w, h] : null;
}
