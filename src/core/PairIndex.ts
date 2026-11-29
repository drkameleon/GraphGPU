// ============================================================
// graphGPU - Node pair index (parallel edges)
// ============================================================
// Which "lanes" are taken between each pair of nodes, so edges
// sharing a pair (either direction) get drawn apart: lane 0 is
// the straight line, the others curve out on alternating sides.
// Lanes are handed out lowest free first and never move while
// their edge exists, so adding or removing an edge never changes
// how its siblings are drawn (nothing else to re-upload).
//
// Open addressing over typed arrays (no Map: millions of edges
// would cost ~100 B each), one 32-bit mask of taken lanes per pair.
// ============================================================

/** Lanes per pair; edges past that share the last one */
export const MAX_LANES = 32;

const EMPTY = -1;

export class PairIndex {
    private keysA: Int32Array;
    private keysB: Int32Array;
    private masks: Uint32Array;
    /** Slots holding a key (including pairs whose mask went back to 0) */
    private used = 0;

    constructor(expected: number = 0) {
        let cap = 64;
        while (cap < expected * 2) cap *= 2;
        this.keysA = new Int32Array(cap).fill(EMPTY);
        this.keysB = new Int32Array(cap);
        this.masks = new Uint32Array(cap);
    }

    /** Take the lowest free lane between a and b (in either direction) */
    take(a: number, b: number): number {
        if (a > b) { const t = a; a = b; b = t; }
        let slot = this.find(a, b);
        if (this.keysA[slot] === EMPTY) {
            if ((this.used + 1) * 2 > this.keysA.length) {
                this.rehash(this.keysA.length * 2);
                slot = this.find(a, b);
            }
            this.keysA[slot] = a;
            this.keysB[slot] = b;
            this.masks[slot] = 0;
            this.used++;
        }
        const mask = this.masks[slot];
        if (mask === 0xFFFFFFFF) return MAX_LANES - 1; // all taken: share the last
        // Lowest zero bit
        const lane = 31 - Math.clz32(~mask & (mask + 1));
        this.masks[slot] = (mask | (1 << lane)) >>> 0;
        return lane;
    }

    /** Give a lane back */
    release(a: number, b: number, lane: number): void {
        if (a > b) { const t = a; a = b; b = t; }
        const slot = this.find(a, b);
        if (this.keysA[slot] === EMPTY) return;
        this.masks[slot] = (this.masks[slot] & ~(1 << lane)) >>> 0;
    }

    /** The slot holding (a, b), or the empty one where it would go */
    private find(a: number, b: number): number {
        const mask = this.keysA.length - 1;
        let slot = (Math.imul(a, 0x9E3779B1) ^ Math.imul(b + 0x7F4A7C15, 0x85EBCA77)) >>> 0;
        slot = (slot ^ (slot >>> 15)) & mask;
        const ka = this.keysA, kb = this.keysB;
        while (ka[slot] !== EMPTY && (ka[slot] !== a || kb[slot] !== b)) slot = (slot + 1) & mask;
        return slot;
    }

    /** Grow, dropping pairs with no lanes taken */
    private rehash(cap: number): void {
        const { keysA, keysB, masks } = this;
        // Pairs with lanes taken may need fewer slots than we have
        let live = 0;
        for (let i = 0; i < keysA.length; i++) if (keysA[i] !== EMPTY && masks[i] !== 0) live++;
        while (cap > 64 && (live + 1) * 4 <= cap) cap /= 2;
        this.keysA = new Int32Array(cap).fill(EMPTY);
        this.keysB = new Int32Array(cap);
        this.masks = new Uint32Array(cap);
        this.used = 0;
        for (let i = 0; i < keysA.length; i++) {
            if (keysA[i] === EMPTY || masks[i] === 0) continue;
            const slot = this.find(keysA[i], keysB[i]);
            this.keysA[slot] = keysA[i];
            this.keysB[slot] = keysB[i];
            this.masks[slot] = masks[i];
            this.used++;
        }
    }
}
