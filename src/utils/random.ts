// ============================================================
// graphGPU - Seeded randomness
// ============================================================
// Small, fast, deterministic PRNG + string hashing, so the same
// graph (and seed) always gives the same picture.
// ============================================================

/** mulberry32: a fast 32-bit PRNG, returns numbers in [0, 1) */
export function seededRandom(seed: number): () => number {
    let s = seed >>> 0;
    return () => {
        s = (s + 0x6D2B79F5) >>> 0;
        let t = s;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** murmur3 finalizer: mixes all bits of a 32-bit integer */
function fmix32(h: number): number {
    h ^= h >>> 16;
    h = Math.imul(h, 0x85EBCA6B);
    h ^= h >>> 13;
    h = Math.imul(h, 0xC2B2AE35);
    h ^= h >>> 16;
    return h >>> 0;
}

/**
 * Two numbers in [0, 1) derived from a string and a seed: the
 * same key always lands on the same spot, whatever the order
 * nodes were added in.
 */
export function hashPoint(key: string, seed: number): [number, number] {
    // FNV-1a over the UTF-16 code units, seeded
    let h = (0x811C9DC5 ^ fmix32(seed >>> 0)) >>> 0;
    for (let i = 0; i < key.length; i++) {
        h ^= key.charCodeAt(i);
        h = Math.imul(h, 0x01000193);
    }
    const a = fmix32(h);
    const b = fmix32(a ^ 0x9E3779B9);
    return [a / 4294967296, b / 4294967296];
}
