// ============================================================
// graphGPU - Color Utilities
// ============================================================
// Handles all color parsing, conversion, and contrast logic.
// Inspired by graphGPU's idealForeground function.
// ============================================================

import type { ColorInput } from '../types/index.js';

/** Normalized RGBA tuple [0-1] */
export type RGBA = [number, number, number, number];

/**
 * Parse any ColorInput into a normalized [r, g, b, a] tuple (0-1 range).
 */
export function parseColor(input: ColorInput): RGBA {
    if (typeof input === 'string') {
        return parseColorString(input);
    }
    if (Array.isArray(input)) {
        return input.length === 3
            ? [input[0], input[1], input[2], 1.0]
            : [input[0], input[1], input[2], input[3]];
    }
    return [input.r, input.g, input.b, input.a ?? 1.0];
}

/**
 * Parse a CSS color string into RGBA: hex (#rgb, #rgba, #rrggbb,
 * #rrggbbaa), rgb()/rgba()/hsl()/hsla() (commas or spaces, `/ alpha`,
 * percentages), `transparent`, and, in a browser, anything else
 * canvas understands (named colors, color(), ...). Unparseable
 * colors become white, with a warning (once per string).
 */
function parseColorString(str: string): RGBA {
    const s = str.trim().toLowerCase();
    const color = parseHex(s) ?? parseColorFunction(s)
        ?? (s === 'transparent' ? [0, 0, 0, 0] as RGBA : null)
        ?? resolveWithCanvas(s);
    if (color) return color;

    if (!warnedColors.has(str)) {
        warnedColors.add(str);
        console.warn(`graphGPU: can't parse color "${str}", using white`);
    }
    return [1.0, 1.0, 1.0, 1.0];
}

const warnedColors = new Set<string>();

function parseHex(s: string): RGBA | null {
    if (!/^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/.test(s)) return null;
    let h = s.slice(1);
    if (h.length <= 4) h = [...h].map((c) => c + c).join('');
    const byte = (i: number) => parseInt(h.slice(i, i + 2), 16) / 255;
    return [byte(0), byte(2), byte(4), h.length === 8 ? byte(6) : 1.0];
}

const CSS_NUMBER = /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?(%|deg|grad|rad|turn)?$/;

/** A CSS number (with an optional unit), or NaN */
function cssNumber(p: string): number {
    return CSS_NUMBER.test(p) ? parseFloat(p) : NaN;
}

/** rgb() / rgba() / hsl() / hsla(), legacy (commas) or modern (spaces, / alpha) */
function parseColorFunction(s: string): RGBA | null {
    const m = s.match(/^(rgba?|hsla?)\(\s*([^)]*?)\s*\)$/);
    if (!m) return null;
    const parts = m[2].split(/\s*[,/]\s*|\s+/).filter(Boolean);
    if (parts.length !== 3 && parts.length !== 4) return null;

    const fraction = (p: string, scale: number) =>
        p.endsWith('%') ? cssNumber(p) / 100 : cssNumber(p) / scale;
    const alpha = parts.length === 4 ? fraction(parts[3], 1) : 1;

    let rgb: [number, number, number];
    if (m[1].startsWith('rgb')) {
        rgb = [fraction(parts[0], 255), fraction(parts[1], 255), fraction(parts[2], 255)];
    } else {
        const p = parts[0];
        let hue = cssNumber(p);
        if (p.endsWith('turn')) hue *= 360;
        else if (p.endsWith('grad')) hue *= 0.9;
        else if (p.endsWith('rad')) hue *= 180 / Math.PI;
        rgb = hslToRgb(hue, fraction(parts[1], 100), fraction(parts[2], 100));
    }

    const color = [...rgb, alpha].map((v) => Math.max(0, Math.min(1, v)));
    return color.some((v) => Number.isNaN(v)) ? null : color as RGBA;
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
    h = ((h % 360) + 360) % 360;
    s = Math.max(0, Math.min(1, s));
    l = Math.max(0, Math.min(1, l));
    const a = s * Math.min(l, 1 - l);
    const f = (n: number) => {
        const k = (n + h / 30) % 12;
        return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    };
    return [f(0), f(8), f(4)];
}

// In a browser, let a 2D canvas normalize everything else
let probe: CanvasRenderingContext2D | null = null;
const resolvedColors = new Map<string, RGBA>();

function resolveWithCanvas(s: string): RGBA | null {
    const cached = resolvedColors.get(s);
    if (cached) return [...cached] as RGBA;
    if (!probe) {
        try {
            probe = typeof document !== 'undefined'
                ? document.createElement('canvas').getContext('2d')
                : null;
        } catch {
            probe = null;
        }
        if (!probe) return null;
    }
    // Invalid colors are ignored by fillStyle: they'd keep whatever
    // was set before, so try over two different colors
    probe.fillStyle = '#000';
    probe.fillStyle = s;
    const a = String(probe.fillStyle);
    probe.fillStyle = '#fff';
    probe.fillStyle = s;
    if (String(probe.fillStyle) !== a) return null;
    const color = parseHex(a) ?? parseColorFunction(a);
    if (!color) return null;
    resolvedColors.set(s, color);
    return [...color] as RGBA;
}

/**
 * Convert RGBA to hex string.
 */
export function rgbaToHex(rgba: RGBA): string {
    const [r, g, b] = rgba;
    const toHex = (v: number) => Math.round(v * 255).toString(16).padStart(2, '0');
    return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

/**
 * Compute relative luminance (WCAG 2.0).
 * Port of graphGPU's idealForeground logic.
 */
export function luminance(rgba: RGBA): number {
    const linearize = (c: number) =>
        c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;

    const rLin = linearize(rgba[0]);
    const gLin = linearize(rgba[1]);
    const bLin = linearize(rgba[2]);

    return rLin * 0.2126 + gLin * 0.7152 + bLin * 0.0722;
}

/**
 * Get ideal foreground color (black or white) for given background.
 * Direct port of graphGPU's idealForeground function.
 */
export function idealForeground(bg: RGBA): RGBA {
    return luminance(bg) > 0.189
        ? [0, 0, 0, 1]   // black
        : [1, 1, 1, 1];  // white
}

/**
 * Darken a color by a factor (0-1).
 * Port of graphGPU's `darken` used in styleNode.
 */
export function darken(rgba: RGBA, amount: number): RGBA {
    const factor = 1 - amount;
    return [
        rgba[0] * factor,
        rgba[1] * factor,
        rgba[2] * factor,
        rgba[3],
    ];
}

/**
 * Lighten a color by a factor (0-1).
 */
export function lighten(rgba: RGBA, amount: number): RGBA {
    return [
        rgba[0] + (1 - rgba[0]) * amount,
        rgba[1] + (1 - rgba[1]) * amount,
        rgba[2] + (1 - rgba[2]) * amount,
        rgba[3],
    ];
}

/**
 * Write RGBA into a Float32Array at a given offset.
 * Hot path - no allocations.
 */
export function writeColorToBuffer(
    buffer: Float32Array,
    offset: number,
    rgba: RGBA,
): void {
    buffer[offset] = rgba[0];
    buffer[offset + 1] = rgba[1];
    buffer[offset + 2] = rgba[2];
    buffer[offset + 3] = rgba[3];
}
