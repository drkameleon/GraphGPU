// ============================================================
// graphGPU - Layout option resolution
// ============================================================

/**
 * Cap on an edge's spring strength factor: stiffer springs than this
 * make the integration unstable (k·dt² gets near 1).
 */
export const MAX_SPRING_FACTOR = 50;

/**
 * Spring strength factor of an edge from its weight: weight^influence
 * (influence 0: all the same, 1: proportional), capped. Weights of 0,
 * negative or NaN mean no spring.
 */
export function springFactor(weight: number, influence: number): number {
    if (influence === 0) return 1;
    if (!(weight > 0)) return 0;
    const f = influence === 1 ? weight : Math.pow(weight, influence);
    return f < MAX_SPRING_FACTOR ? f : MAX_SPRING_FACTOR;
}

/**
 * Merge layout options (later sources win), skipping unset
 * (undefined) values so they never override a default, and map
 * the legacy names (repulsion, attraction, gravity).
 */
export function resolveLayoutOptions<T extends object>(...sources: (object | undefined)[]): T {
    const out: Record<string, unknown> = {};
    for (const src of sources) {
        if (!src) continue;
        for (const [key, value] of Object.entries(src)) {
            if (value !== undefined) out[key] = value;
        }
    }

    const legacy: [string, string, (v: number) => number][] = [
        // Repulsion is a magnitude; the constant is negative = repulsive
        ['repulsion', 'gravitationalConstant', (v) => -Math.abs(v)],
        ['attraction', 'springConstant', (v) => v],
        ['gravity', 'centralGravity', (v) => v],
    ];
    for (const [old, name, map] of legacy) {
        if (typeof out[old] === 'number' && out[name] === undefined) {
            out[name] = map(out[old] as number);
        }
        delete out[old];
    }
    return out as T;
}
