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
 * Stiffness of the push between overlapping nodes (per unit of
 * overlap): far above the springs', so a crowd squeezed together by
 * gravity only overlaps a little, but within the integration's
 * stability limit even for the lightest nodes (ω·dt < 2 with
 * ω² = k·(1/mi + 1/mj), masses ≥ MIN_MASS, default dt).
 */
export const OVERLAP_STIFFNESS = 2;

/** Node radius in world units per unit of node size, by default (node size 6 → 0.06) */
export const DEFAULT_RADIUS_SCALE = 0.06;

/**
 * Floor on a node's (relative) mass: lighter nodes would get their
 * springs so stiff that the integration goes unstable.
 */
export const MIN_MASS = 0.25;

/**
 * Node mass from its degree: 1 + degree, relative to a typical node's
 * (`baseMass`: 1 + the median degree, so uniform graphs keep their
 * scale and typical nodes keep mass 1), at least MIN_MASS.
 */
export function degreeMass(degree: number, baseMass: number): number {
    const m = (1 + degree) / baseMass;
    return m > MIN_MASS ? m : MIN_MASS;
}

let histogram = new Uint32Array(64);

/**
 * 1 + the median degree of the active nodes (sizes > 0): the mass a
 * typical node has. The median, not the mean: in skewed (scale-free)
 * graphs the hubs pull the mean up, and the many low-degree nodes
 * would end up lighter than 1.
 */
export function baseMass(degree: (i: number) => number, sizes: Float32Array, n: number): number {
    let max = 0;
    let active = 0;
    for (let i = 0; i < n; i++) {
        if (sizes[i] <= 0) continue;
        const d = degree(i);
        if (d > max) max = d;
        active++;
    }
    if (active === 0) return 1;
    if (histogram.length < max + 1) histogram = new Uint32Array(Math.max(max + 1, histogram.length * 2));
    histogram.fill(0, 0, max + 1);
    for (let i = 0; i < n; i++) if (sizes[i] > 0) histogram[degree(i)]++;
    // Lower median
    const half = (active - 1) >> 1;
    let seen = 0;
    for (let d = 0; d <= max; d++) {
        seen += histogram[d];
        if (seen > half) return 1 + d;
    }
    return 1 + max;
}

/** Legacy names already warned about (once each) */
const warned = new Set<string>();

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
        if (old in out && !warned.has(old)) {
            warned.add(old);
            console.warn(`GraphGPU: the layout option '${old}' is deprecated (use '${name}'); it will be removed in 0.6.0`);
        }
        if (typeof out[old] === 'number' && out[name] === undefined) {
            out[name] = map(out[old] as number);
        }
        delete out[old];
    }
    return out as T;
}
