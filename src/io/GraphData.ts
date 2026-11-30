// ============================================================
// graphGPU - Graph data: save / load, and other formats
// ============================================================
// GraphData is the plain-JSON form of a graph: what toJSON()
// writes and fromJSON() reads. Nodes carry an id of their own
// (any number or string, unique within the data) that edges
// refer to; it isn't the id the graph gives them when loaded.
//
// The other formats convert to and from it:
//   parseEdgeList   "a b [weight]" lines
//   parseGraphML    GraphML (yEd, Gephi, NetworkX, Neo4j APOC...)
//   parseGEXF       GEXF (Gephi), viz positions, colors and sizes
//   toGraphML       GraphML, back out
// The XML ones need a DOMParser (browsers, Deno; a DOM library
// such as happy-dom or linkedom in Node).
// ============================================================

import type { EdgeDash, NodeShape } from '../types/index.js';

/** The current GraphData version */
export const GRAPH_DATA_VERSION = 1;

/** A node in GraphData */
export interface NodeData {
    /** Its id within the data (edges refer to it) */
    id: string | number;
    /** External key (see `put()`'s `key` option) */
    key?: string;
    tag: string;
    properties?: Record<string, unknown>;
    /** Position (seeded, as for `put()`, when left out) */
    x?: number;
    y?: number;
    /** Its own size, color and style, where set (not the tag's, nor a style rule's) */
    size?: number;
    color?: string;
    shape?: NodeShape;
    borderWidth?: number;
    borderColor?: string;
    icon?: string;
    /** An image URL (images given as elements aren't saved) */
    image?: string;
    pinned?: boolean;
    hidden?: boolean;
}

/** An edge in GraphData */
export interface EdgeData {
    key?: string;
    tag: string;
    /** Node ids within the data */
    source: string | number;
    target: string | number;
    weight?: number;
    properties?: Record<string, unknown>;
    color?: string;
    width?: number;
    opacity?: number;
    dash?: EdgeDash;
    hidden?: boolean;
}

/** A whole graph as plain JSON (`toJSON()` / `fromJSON()`) */
export interface GraphData {
    format: 'graphgpu';
    version: number;
    nodes: NodeData[];
    edges: EdgeData[];
}

/** An empty GraphData to fill */
function graphData(): GraphData {
    return { format: 'graphgpu', version: GRAPH_DATA_VERSION, nodes: [], edges: [] };
}

/**
 * Check that data can be loaded: the format, node ids unique, keys
 * unique, and every edge's ends among the nodes. Throws if not.
 */
export function checkGraphData(data: GraphData): void {
    if (!data || typeof data !== 'object' || !Array.isArray(data.nodes) || !Array.isArray(data.edges)) {
        throw new TypeError('graphGPU: not graph data (expected { nodes: [...], edges: [...] })');
    }
    if (data.format !== undefined && data.format !== 'graphgpu') {
        throw new TypeError(`graphGPU: unknown graph data format '${String(data.format)}'`);
    }
    if (typeof data.version === 'number' && data.version > GRAPH_DATA_VERSION) {
        throw new RangeError(`graphGPU: graph data version ${data.version} is newer than this version reads (${GRAPH_DATA_VERSION})`);
    }
    const ids = new Set<string | number>();
    const keys = new Set<string>();
    for (const node of data.nodes) {
        if (typeof node.tag !== 'string') throw new TypeError(`graphGPU: node ${String(node.id)} has no tag`);
        if (ids.has(node.id)) throw new RangeError(`graphGPU: duplicate node id ${String(node.id)}`);
        ids.add(node.id);
        if (node.key !== undefined) {
            if (keys.has(node.key)) throw new RangeError(`graphGPU: duplicate node key '${node.key}'`);
            keys.add(node.key);
        }
    }
    keys.clear();
    for (const edge of data.edges) {
        if (typeof edge.tag !== 'string') throw new TypeError('graphGPU: an edge has no tag');
        for (const end of [edge.source, edge.target]) {
            if (!ids.has(end)) throw new RangeError(`graphGPU: edge end ${String(end)} is not a node in the data`);
        }
        if (edge.key !== undefined) {
            if (keys.has(edge.key)) throw new RangeError(`graphGPU: duplicate edge key '${edge.key}'`);
            keys.add(edge.key);
        }
    }
}

// =========================================================
// Edge lists
// =========================================================

export interface EdgeListOptions {
    /** Node tag (default: 'node') */
    tag?: string;
    /** Edge tag (default: 'edge') */
    edgeTag?: string;
    /** Column separator (default: commas, tabs or spaces) */
    delimiter?: string | RegExp;
}

/**
 * An edge list: one edge per line, "source target [weight]"; lines
 * starting with # or % are comments. Nodes are named by their
 * column values (in properties.name).
 */
export function parseEdgeList(text: string, options: EdgeListOptions = {}): GraphData {
    const data = graphData();
    const tag = options.tag ?? 'node', edgeTag = options.edgeTag ?? 'edge';
    const delimiter = options.delimiter ?? /\s*,\s*|\s+/;
    const seen = new Set<string>();
    const node = (name: string) => {
        if (seen.has(name)) return;
        seen.add(name);
        data.nodes.push({ id: name, tag, properties: { name } });
    };
    for (const raw of text.split(/\r?\n/)) {
        const line = raw.trim();
        if (line === '' || line[0] === '#' || line[0] === '%') continue;
        const [source, target, weight] = line.split(delimiter);
        if (target === undefined) {
            node(source); // a node on its own
            continue;
        }
        node(source);
        node(target);
        const edge: EdgeData = { tag: edgeTag, source, target };
        if (weight !== undefined && weight !== '' && Number.isFinite(Number(weight))) edge.weight = Number(weight);
        data.edges.push(edge);
    }
    return data;
}

// =========================================================
// XML formats
// =========================================================

function parseXML(text: string, what: string): Document {
    const Parser = (globalThis as { DOMParser?: typeof DOMParser }).DOMParser;
    if (!Parser) throw new Error(`graphGPU: reading ${what} needs a DOMParser (a browser, Deno, or a DOM library in Node)`);
    const doc = new Parser().parseFromString(text, 'application/xml');
    const error = doc.getElementsByTagName('parsererror')[0];
    if (error) throw new SyntaxError(`graphGPU: invalid ${what}: ${error.textContent?.trim().split('\n')[0] ?? ''}`);
    return doc;
}

/** Child elements by local name (any namespace prefix) */
function children(parent: Element | Document, name: string): Element[] {
    return Array.from(parent.getElementsByTagName('*')).filter((e) => e.localName === name);
}

function directChildren(parent: Element, name: string): Element[] {
    return Array.from(parent.children).filter((e) => e.localName === name);
}

function typed(value: string, type: string | null): unknown {
    switch (type) {
        case 'int': case 'long': case 'float': case 'double': case 'integer': {
            const n = Number(value);
            return Number.isNaN(n) ? value : n;
        }
        case 'boolean': return value.trim() === 'true' || value.trim() === '1';
        default: return value;
    }
}

/** Where a node's tag comes from, in order: the first of these attributes it has */
const TAG_NAMES = ['tag', 'type', 'labels', 'label'];

/** A Neo4j-style label list (":Person:Actor") as a tag: its first label */
function tagFrom(value: unknown): string {
    const s = String(value);
    return s.startsWith(':') ? s.slice(1).split(':')[0] : s;
}

export interface XMLGraphOptions {
    /** Node tag when the node has no tag attribute (default: 'node') */
    tag?: string;
    /** Edge tag when the edge has none (default: 'edge') */
    edgeTag?: string;
}

/**
 * GraphML. Data keys become properties (typed by their attr.type),
 * except: x / y (position), weight (edges), and the tag: a `tag`,
 * `type`, `labels` (Neo4j ":Person") or `label` key, in that order.
 */
export function parseGraphML(text: string, options: XMLGraphOptions = {}): GraphData {
    const doc = parseXML(text, 'GraphML');
    const data = graphData();
    // key id → name, type, default
    const keys = new Map<string, { name: string; type: string | null; fallback?: string; for: string }>();
    for (const key of children(doc, 'key')) {
        const fallback = directChildren(key, 'default')[0]?.textContent ?? undefined;
        keys.set(key.getAttribute('id') ?? '', {
            name: key.getAttribute('attr.name') ?? key.getAttribute('id') ?? '',
            type: key.getAttribute('attr.type'),
            fallback,
            for: key.getAttribute('for') ?? 'all',
        });
    }
    const valuesOf = (el: Element, kind: 'node' | 'edge'): Record<string, unknown> => {
        const values: Record<string, unknown> = {};
        for (const key of keys.values()) {
            if (key.fallback !== undefined && (key.for === kind || key.for === 'all')) values[key.name] = typed(key.fallback, key.type);
        }
        for (const d of directChildren(el, 'data')) {
            const key = keys.get(d.getAttribute('key') ?? '');
            const name = key?.name ?? d.getAttribute('key') ?? '';
            values[name] = typed(d.textContent ?? '', key?.type ?? null);
        }
        return values;
    };

    for (const el of children(doc, 'node')) {
        const values = valuesOf(el, 'node');
        const node: NodeData = { id: el.getAttribute('id') ?? String(data.nodes.length), tag: options.tag ?? 'node' };
        const tagName = TAG_NAMES.find((name) => values[name] !== undefined && values[name] !== '');
        if (tagName) {
            node.tag = tagFrom(values[tagName]);
            if (tagName === 'tag' || tagName === 'type' || tagName === 'labels') delete values[tagName];
        }
        if (typeof values.x === 'number' && typeof values.y === 'number') {
            node.x = values.x;
            node.y = values.y;
            delete values.x;
            delete values.y;
        }
        node.properties = values;
        data.nodes.push(node);
    }
    for (const el of children(doc, 'edge')) {
        const values = valuesOf(el, 'edge');
        const edge: EdgeData = {
            tag: options.edgeTag ?? 'edge',
            source: el.getAttribute('source') ?? '',
            target: el.getAttribute('target') ?? '',
        };
        const tagName = TAG_NAMES.find((name) => values[name] !== undefined && values[name] !== '');
        if (tagName) {
            edge.tag = tagFrom(values[tagName]);
            delete values[tagName];
        }
        if (typeof values.weight === 'number') {
            edge.weight = values.weight;
            delete values.weight;
        }
        edge.properties = values;
        data.edges.push(edge);
    }
    return data;
}

/**
 * GEXF (Gephi). Attributes become properties (a `tag` or `type`
 * attribute is the tag), the label goes into properties.name, and
 * viz:position / viz:color / viz:size are kept.
 */
export function parseGEXF(text: string, options: XMLGraphOptions = {}): GraphData {
    const doc = parseXML(text, 'GEXF');
    const data = graphData();
    // attribute id → title, type (per class)
    const attributes = { node: new Map<string, { title: string; type: string | null }>(), edge: new Map<string, { title: string; type: string | null }>() };
    for (const group of children(doc, 'attributes')) {
        const map = group.getAttribute('class') === 'edge' ? attributes.edge : attributes.node;
        for (const a of directChildren(group, 'attribute')) {
            map.set(a.getAttribute('id') ?? '', { title: a.getAttribute('title') ?? a.getAttribute('id') ?? '', type: a.getAttribute('type') });
        }
    }
    const valuesOf = (el: Element, kind: 'node' | 'edge'): Record<string, unknown> => {
        const values: Record<string, unknown> = {};
        const label = el.getAttribute('label');
        if (label !== null) values.name = label;
        for (const holder of directChildren(el, 'attvalues')) {
            for (const v of directChildren(holder, 'attvalue')) {
                const id = v.getAttribute('for') ?? v.getAttribute('id') ?? '';
                const a = attributes[kind].get(id);
                values[a?.title ?? id] = typed(v.getAttribute('value') ?? '', a?.type ?? null);
            }
        }
        return values;
    };
    const tagOf = (values: Record<string, unknown>, fallback: string) => {
        for (const name of ['tag', 'type']) {
            if (values[name] !== undefined && values[name] !== '') {
                const tag = tagFrom(values[name]);
                delete values[name];
                return tag;
            }
        }
        return fallback;
    };

    for (const el of children(doc, 'node')) {
        const values = valuesOf(el, 'node');
        const node: NodeData = { id: el.getAttribute('id') ?? String(data.nodes.length), tag: tagOf(values, options.tag ?? 'node') };
        const position = directChildren(el, 'position')[0];
        if (position) {
            node.x = Number(position.getAttribute('x'));
            node.y = Number(position.getAttribute('y'));
        }
        const color = directChildren(el, 'color')[0];
        if (color) {
            const hex = color.getAttribute('hex');
            const [r, g, b] = ['r', 'g', 'b'].map((c) => Number(color.getAttribute(c) ?? 0));
            const a = color.getAttribute('a');
            node.color = hex ?? (a !== null ? `rgba(${r}, ${g}, ${b}, ${Number(a)})` : `rgb(${r}, ${g}, ${b})`);
        }
        const size = directChildren(el, 'size')[0];
        if (size) node.size = Number(size.getAttribute('value'));
        node.properties = values;
        data.nodes.push(node);
    }
    for (const el of children(doc, 'edge')) {
        const values = valuesOf(el, 'edge');
        const edge: EdgeData = {
            tag: tagOf(values, options.edgeTag ?? 'edge'),
            source: el.getAttribute('source') ?? '',
            target: el.getAttribute('target') ?? '',
        };
        const weight = el.getAttribute('weight');
        if (weight !== null && Number.isFinite(Number(weight))) edge.weight = Number(weight);
        edge.properties = values;
        data.edges.push(edge);
    }
    return data;
}

const escapeXML = (s: string) => s.replace(/[<>&"']/g, (c) => `&${({ '<': 'lt', '>': 'gt', '&': 'amp', '"': 'quot', "'": 'apos' } as Record<string, string>)[c]};`);

/**
 * GraphML out: tags as a `tag` key, positions as x / y, weights,
 * and the properties (numbers as double, booleans, anything else as
 * a string; objects as JSON). parseGraphML() reads it back.
 */
export function toGraphML(data: GraphData): string {
    type Key = { id: string; name: string; type: string };
    const keys = { node: new Map<string, Key>(), edge: new Map<string, Key>() };
    const typeOf = (v: unknown) => typeof v === 'number' ? 'double' : typeof v === 'boolean' ? 'boolean' : 'string';
    const keyFor = (kind: 'node' | 'edge', name: string, value: unknown): Key => {
        let key = keys[kind].get(name);
        if (!key) {
            key = { id: `${kind[0]}${keys[kind].size}`, name, type: typeOf(value) };
            keys[kind].set(name, key);
        } else if (key.type !== typeOf(value)) {
            key.type = 'string'; // mixed types: as text
        }
        return key;
    };
    const text = (v: unknown) => typeof v === 'object' && v !== null ? JSON.stringify(v) : String(v);
    const fields = (kind: 'node' | 'edge', values: [string, unknown][]) => values
        .filter(([, v]) => v !== undefined && v !== null)
        .map(([name, v]) => `<data key="${keyFor(kind, name, v).id}">${escapeXML(text(v))}</data>`)
        .join('');

    const nodes = data.nodes.map((n) => `    <node id="${escapeXML(String(n.id))}">${fields('node', [
        ['tag', n.tag], ['x', n.x], ['y', n.y], ...Object.entries(n.properties ?? {}),
    ])}</node>`);
    const edges = data.edges.map((e) => `    <edge source="${escapeXML(String(e.source))}" target="${escapeXML(String(e.target))}">${fields('edge', [
        ['tag', e.tag], ['weight', e.weight], ...Object.entries(e.properties ?? {}),
    ])}</edge>`);
    const keyLines = (['node', 'edge'] as const).flatMap((kind) => [...keys[kind].values()].map((k) =>
        `  <key id="${k.id}" for="${kind}" attr.name="${escapeXML(k.name)}" attr.type="${k.type}"/>`));
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        ...keyLines,
        '  <graph edgedefault="directed">',
        ...nodes,
        ...edges,
        '  </graph>',
        '</graphml>',
        '',
    ].join('\n');
}
