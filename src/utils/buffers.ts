// ============================================================
// graphGPU - Scratch buffer sizing
// ============================================================

/** Scratch arrays up to this length are never shrunk (not worth the churn) */
const KEEP = 4096;

/** A buffer more than this many times bigger than needed is reallocated */
export const SHRINK_RATIO = 4;

/**
 * Whether a scratch array for `need` items should be reallocated:
 * too small, or far bigger than needed (after a big graph was
 * cleared or mostly removed). Callers allocate about twice `need`.
 */
export function refit(length: number, need: number): boolean {
    return length < need || length > Math.max(need * SHRINK_RATIO, KEEP);
}
