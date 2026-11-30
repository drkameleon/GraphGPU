// ============================================================
// graphGPU - Style rules
// ============================================================
// Declarative styling by tag (Neo4j Browser / Bloom style): per
// tag (and '*' for all), constant values or values mapped from a
// property (size by score, color by community, width by weight).
// Rules are applied in bulk, and again to each node / edge as it's
// added or changed. Anything set explicitly on a node or edge (in
// put / update / link / updateEdge) wins over the rules; when a
// rule goes away, what it set goes back to the default.
// ============================================================

import type {
    ColorInput, NodeShape, ImageSource, EdgeDash, Node, Edge, Palette,
} from '../types/index.js';
import type { Graph } from './Graph.js';
import { parseColor, type RGBA } from '../utils/color.js';
import { TagColorMap } from '../utils/palette.js';

/** A number from a property: linear from `domain` onto `range` (clamped) */
export interface NumberMapping {
    property: string;
    /** Output range. Default: the value itself */
    range?: [number, number];
    /** Input range. Default: the min / max of the property when the style was set */
    domain?: [number, number];
}

/**
 * A color from a property: `map` for given values; `range` for
 * numbers (a gradient over `domain`); neither: a palette color per value
 */
export interface ColorMapping {
    property: string;
    map?: Record<string, ColorInput>;
    range?: [ColorInput, ColorInput];
    domain?: [number, number];
}

/** A string from a property */
export interface PropertyRef {
    property: string;
}

export interface NodeRule {
    color?: ColorInput | ColorMapping;
    size?: number | NumberMapping;
    shape?: NodeShape;
    icon?: string | PropertyRef;
    image?: ImageSource | PropertyRef;
    borderWidth?: number | NumberMapping;
    borderColor?: ColorInput | ColorMapping;
    /** Label text: a property name, or a function of the node */
    caption?: string | ((node: Node) => string | undefined);
}

export interface EdgeRule {
    color?: ColorInput | ColorMapping;
    width?: number | NumberMapping;
    opacity?: number | NumberMapping;
    dash?: EdgeDash;
    /** Label text: a property name, or a function of the edge (default: its tag) */
    caption?: string | ((edge: Edge) => string | undefined);
}

/** Rules by tag ('*': every tag; a tag's own rule wins over it) */
export interface StyleRules {
    nodes?: Record<string, NodeRule>;
    edges?: Record<string, EdgeRule>;
}

// Per-attribute bits (explicitly set / set by a rule)
export const N_COLOR = 1, N_SIZE = 2, N_SHAPE = 4, N_ICON = 8, N_IMAGE = 16, N_BORDER_WIDTH = 32, N_BORDER_COLOR = 64;
export const E_COLOR = 1, E_WIDTH = 2, E_OPACITY = 4, E_DASH = 8;

type Mapping = NumberMapping | ColorMapping;

const isMapping = (v: unknown): v is Mapping =>
    typeof v === 'object' && v !== null && !Array.isArray(v) && typeof (v as Mapping).property === 'string';

export class StyleEngine {
    private rules: StyleRules = {};
    private nodeRules = new Map<string, NodeRule>();
    private edgeRules = new Map<string, EdgeRule>();
    /** Fitted domains of mappings that didn't give one */
    private domains = new Map<Mapping, [number, number]>();
    /** Palette colors per property value (color mappings without map / range) */
    private valueColors = new Map<Mapping, TagColorMap>();

    // Per slot: attributes set explicitly / by a rule (bits above)
    private nodeExplicit: Uint8Array = new Uint8Array(0);
    private nodeStyled: Uint8Array = new Uint8Array(0);
    private edgeExplicit: Uint8Array = new Uint8Array(0);
    private edgeStyled: Uint8Array = new Uint8Array(0);

    constructor(private graph: Graph, private defaultSize: number, private palette: () => Palette) {}

    /** Whether any rules are set */
    get active(): boolean {
        return this.rules.nodes !== undefined || this.rules.edges !== undefined;
    }

    /** Replace the rules and apply them to everything */
    setRules(rules: StyleRules): void {
        this.rules = rules;
        this.nodeRules.clear();
        this.edgeRules.clear();
        this.domains.clear();
        this.valueColors.clear();
        this.fitDomains();
        const g = this.graph;
        for (const slot of g.activeNodeIds()) this.applyNode(slot);
        for (const slot of g.activeEdgeIds()) this.applyEdge(slot);
    }

    getRules(): StyleRules {
        return this.rules;
    }

    /** The rule for a node tag: '*' and the tag's own, merged */
    nodeRule(tag: string): NodeRule | undefined {
        let rule = this.nodeRules.get(tag);
        if (rule === undefined && this.rules.nodes) {
            const all = this.rules.nodes['*'], own = tag !== '*' ? this.rules.nodes[tag] : undefined;
            rule = all || own ? { ...all, ...own } : {};
            this.nodeRules.set(tag, rule);
        }
        return rule;
    }

    edgeRule(tag: string): EdgeRule | undefined {
        let rule = this.edgeRules.get(tag);
        if (rule === undefined && this.rules.edges) {
            const all = this.rules.edges['*'], own = tag !== '*' ? this.rules.edges[tag] : undefined;
            rule = all || own ? { ...all, ...own } : {};
            this.edgeRules.set(tag, rule);
        }
        return rule;
    }

    // =========================================================
    // Explicit settings
    // =========================================================

    /** Attributes set explicitly on a node: rules leave them alone */
    markNode(slot: number, bits: number): void {
        if (bits === 0) return;
        this.nodeExplicit = ensure(this.nodeExplicit, slot);
        this.nodeExplicit[slot] |= bits;
        this.nodeStyled = ensure(this.nodeStyled, slot);
        this.nodeStyled[slot] &= ~bits;
    }

    /** Attributes reset to the default explicitly: rules may set them again */
    unmarkNode(slot: number, bits: number): void {
        if (slot < this.nodeExplicit.length) this.nodeExplicit[slot] &= ~bits;
    }

    markEdge(slot: number, bits: number): void {
        if (bits === 0) return;
        this.edgeExplicit = ensure(this.edgeExplicit, slot);
        this.edgeExplicit[slot] |= bits;
        this.edgeStyled = ensure(this.edgeStyled, slot);
        this.edgeStyled[slot] &= ~bits;
    }

    unmarkEdge(slot: number, bits: number): void {
        if (slot < this.edgeExplicit.length) this.edgeExplicit[slot] &= ~bits;
    }

    /** Attributes a rule set on a node (not its own: left out of exports) */
    styledNodeBits(slot: number): number {
        return slot < this.nodeStyled.length ? this.nodeStyled[slot] : 0;
    }

    styledEdgeBits(slot: number): number {
        return slot < this.edgeStyled.length ? this.edgeStyled[slot] : 0;
    }

    /** A slot was freed: the next node / edge in it starts unmarked */
    forget(type: 'node' | 'edge', slot: number): void {
        if (type === 'node') {
            if (slot < this.nodeExplicit.length) this.nodeExplicit[slot] = 0;
            if (slot < this.nodeStyled.length) this.nodeStyled[slot] = 0;
        } else {
            if (slot < this.edgeExplicit.length) this.edgeExplicit[slot] = 0;
            if (slot < this.edgeStyled.length) this.edgeStyled[slot] = 0;
        }
    }

    /** Everything was cleared */
    forgetAll(): void {
        this.nodeExplicit.fill(0);
        this.nodeStyled.fill(0);
        this.edgeExplicit.fill(0);
        this.edgeStyled.fill(0);
    }

    // =========================================================
    // Applying
    // =========================================================

    /** Apply the rules to a node (after it was added or changed) */
    applyNode(slot: number): void {
        const g = this.graph;
        const tag = g.getNodeTag(slot);
        if (tag === undefined) return;
        const rule = this.nodeRule(tag) ?? {};
        const props = g.getNodeProperties(slot) ?? {};
        this.nodeExplicit = ensure(this.nodeExplicit, slot);
        this.nodeStyled = ensure(this.nodeStyled, slot);
        const explicit = this.nodeExplicit[slot];
        let styled = this.nodeStyled[slot];

        const set = (bit: number, value: unknown, apply: () => void, reset: () => void) => {
            if (explicit & bit) return;
            if (value !== undefined && value !== null) {
                apply();
                styled |= bit;
            } else if (styled & bit) {
                reset();
                styled &= ~bit;
            }
        };

        const color = this.color(rule.color, props);
        set(N_COLOR, color, () => g.setNodeColor(slot, color!), () => g.resetNodeColor(slot));
        const size = this.number(rule.size, props);
        set(N_SIZE, size, () => g.setNodeSize(slot, size!), () => g.setNodeSize(slot, this.defaultSize));
        set(N_SHAPE, rule.shape, () => g.setNodeStyle(slot, { shape: rule.shape }), () => g.setNodeStyle(slot, { shape: null }));
        const icon = this.string(rule.icon, props);
        set(N_ICON, icon, () => g.setNodeStyle(slot, { icon }), () => g.setNodeStyle(slot, { icon: null }));
        const image = isRef(rule.image) ? this.string(rule.image, props) : rule.image;
        set(N_IMAGE, image, () => g.setNodeStyle(slot, { image }), () => g.setNodeStyle(slot, { image: null }));
        const bw = this.number(rule.borderWidth, props);
        set(N_BORDER_WIDTH, bw, () => g.setNodeStyle(slot, { borderWidth: bw }), () => g.setNodeStyle(slot, { borderWidth: null }));
        const bc = this.color(rule.borderColor, props);
        set(N_BORDER_COLOR, bc, () => g.setNodeStyle(slot, { borderColor: bc }), () => g.setNodeStyle(slot, { borderColor: null }));

        this.nodeStyled[slot] = styled;
    }

    /** Apply the rules to an edge (after it was added or changed) */
    applyEdge(slot: number): void {
        const g = this.graph;
        const tag = g.getEdgeTag(slot);
        if (tag === undefined) return;
        const rule = this.edgeRule(tag) ?? {};
        const props = g.getEdgeProperties(slot) ?? {};
        this.edgeExplicit = ensure(this.edgeExplicit, slot);
        this.edgeStyled = ensure(this.edgeStyled, slot);
        const explicit = this.edgeExplicit[slot];
        let styled = this.edgeStyled[slot];

        const set = (bit: number, value: unknown, apply: () => void, reset: () => void) => {
            if (explicit & bit) return;
            if (value !== undefined && value !== null) {
                apply();
                styled |= bit;
            } else if (styled & bit) {
                reset();
                styled &= ~bit;
            }
        };

        const color = this.color(rule.color, props);
        set(E_COLOR, color, () => g.setEdgeColor(slot, color!), () => g.setEdgeColor(slot, null));
        const width = this.number(rule.width, props);
        set(E_WIDTH, width, () => g.setEdgeStyle(slot, { width }), () => g.setEdgeStyle(slot, { width: null }));
        const opacity = this.number(rule.opacity, props);
        set(E_OPACITY, opacity, () => g.setEdgeStyle(slot, { opacity }), () => g.setEdgeStyle(slot, { opacity: null }));
        set(E_DASH, rule.dash, () => g.setEdgeStyle(slot, { dash: rule.dash }), () => g.setEdgeStyle(slot, { dash: null }));

        this.edgeStyled[slot] = styled;
    }

    /** A node's caption from the rules (undefined: the default label) */
    nodeCaption(slot: number): string | undefined {
        const tag = this.graph.getNodeTag(slot);
        const caption = tag !== undefined ? this.nodeRule(tag)?.caption : undefined;
        if (caption === undefined) return undefined;
        if (typeof caption === 'function') return caption(this.graph.getNode(slot)!);
        const value = this.graph.getNodeProperties(slot)?.[caption];
        return value === undefined || value === null ? undefined : String(value);
    }

    edgeCaption(slot: number): string | undefined {
        const tag = this.graph.getEdgeTag(slot);
        const caption = tag !== undefined ? this.edgeRule(tag)?.caption : undefined;
        if (caption === undefined) return undefined;
        if (typeof caption === 'function') return caption(this.graph.getEdge(slot)!);
        const value = this.graph.getEdgeProperties(slot)?.[caption];
        return value === undefined || value === null ? undefined : String(value);
    }

    /** Whether any rule has a node / edge caption */
    get hasNodeCaptions(): boolean {
        return Object.values(this.rules.nodes ?? {}).some((r) => r.caption !== undefined);
    }

    get hasEdgeCaptions(): boolean {
        return Object.values(this.rules.edges ?? {}).some((r) => r.caption !== undefined);
    }

    // =========================================================
    // Values
    // =========================================================

    private number(spec: number | NumberMapping | undefined, props: Record<string, unknown>): number | undefined {
        if (spec === undefined || typeof spec === 'number') return spec;
        const value = Number(props[spec.property]);
        if (props[spec.property] === undefined || props[spec.property] === null || !Number.isFinite(value)) return undefined;
        if (!spec.range) return value;
        const [d0, d1] = spec.domain ?? this.domains.get(spec) ?? [value, value];
        const t = d1 > d0 ? Math.min(1, Math.max(0, (value - d0) / (d1 - d0))) : 0.5;
        return spec.range[0] + (spec.range[1] - spec.range[0]) * t;
    }

    private color(spec: ColorInput | ColorMapping | undefined, props: Record<string, unknown>): RGBA | undefined {
        if (spec === undefined) return undefined;
        if (!isMapping(spec)) return parseColor(spec as ColorInput);
        const raw = props[spec.property];
        if (raw === undefined || raw === null) return undefined;
        if (spec.map) {
            const mapped = spec.map[String(raw)];
            return mapped === undefined ? undefined : parseColor(mapped);
        }
        if (spec.range) {
            const value = Number(raw);
            if (!Number.isFinite(value)) return undefined;
            const [d0, d1] = spec.domain ?? this.domains.get(spec) ?? [value, value];
            const t = d1 > d0 ? Math.min(1, Math.max(0, (value - d0) / (d1 - d0))) : 0.5;
            const a = parseColor(spec.range[0]), b = parseColor(spec.range[1]);
            return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3] + (b[3] - a[3]) * t];
        }
        // A palette color per value, assigned in order of appearance
        let colors = this.valueColors.get(spec);
        if (!colors) {
            colors = new TagColorMap(this.palette());
            this.valueColors.set(spec, colors);
        }
        return colors.getColor(String(raw)).bg;
    }

    private string(spec: string | PropertyRef | undefined, props: Record<string, unknown>): string | undefined {
        if (spec === undefined || typeof spec === 'string') return spec;
        const value = props[spec.property];
        return value === undefined || value === null || value === '' ? undefined : String(value);
    }

    /** Min / max of each numeric mapping without a domain, over what it applies to */
    private fitDomains(): void {
        const g = this.graph;
        const fit = (mapping: unknown, props: Record<string, unknown>) => {
            if (!isMapping(mapping) || mapping.domain || !('range' in mapping) || !mapping.range) return;
            const value = Number(props[mapping.property]);
            if (props[mapping.property] === undefined || !Number.isFinite(value)) return;
            const d = this.domains.get(mapping);
            this.domains.set(mapping, d ? [Math.min(d[0], value), Math.max(d[1], value)] : [value, value]);
        };
        if (this.rules.nodes) {
            for (const slot of g.activeNodeIds()) {
                const rule = this.nodeRule(g.getNodeTag(slot)!);
                if (!rule) continue;
                const props = g.getNodeProperties(slot)!;
                fit(rule.size, props); fit(rule.color, props); fit(rule.borderWidth, props); fit(rule.borderColor, props);
            }
        }
        if (this.rules.edges) {
            for (const slot of g.activeEdgeIds()) {
                const rule = this.edgeRule(g.getEdgeTag(slot)!);
                if (!rule) continue;
                const props = g.getEdgeProperties(slot)!;
                fit(rule.width, props); fit(rule.color, props); fit(rule.opacity, props);
            }
        }
    }
}

const isRef = (v: unknown): v is PropertyRef =>
    typeof v === 'object' && v !== null && typeof (v as PropertyRef).property === 'string';

/** A Uint8Array long enough for `slot` (grown, contents kept) */
function ensure(a: Uint8Array, slot: number): Uint8Array {
    if (slot < a.length) return a;
    const b = new Uint8Array(Math.max(64, (slot + 1) * 2));
    b.set(a);
    return b;
}
