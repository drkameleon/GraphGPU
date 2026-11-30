<div align="center">

<img align="center" width="500" src="logo.png"/>

<p align="center">
     <i>A WebGPU-accelerated, force-directed<br>graph visualization library for the browser</i> 
     <br><br>
     <img src="https://img.shields.io/github/license/drkameleon/GraphGPU?style=for-the-badge">
     <img src="https://img.shields.io/badge/language-TypeScript-3178C6.svg?style=for-the-badge" alt="TypeScript"/>
     <img src="https://img.shields.io/github/actions/workflow/status/drkameleon/GraphGPU/ci.yml?branch=main&style=for-the-badge" alt="Build status"/>
</p>
</div>

---

<!--ts-->

- [What does this do?](#what-does-this-do)
- [Showcase](#showcase)
- [How do I use it?](#how-do-i-use-it)
- [Features](#features)
- [API Reference](#api-reference)
- [Physics Engine](#physics-engine)
- [Performance](#performance)
- [Demo](#demo)
- [Architecture](#architecture)
- [Contributing](#contributing)
- [License](#license)

<!--te-->

---

### What does this do?

**GraphGPU** is a hardware-accelerated graph visualization library. Nodes, edges and selection halos are drawn through WebGPU pipelines, or WebGL2 where there's no WebGPU (labels go on a Canvas2D overlay on top). The physics simulation (force-directed layout) runs on either CPU or GPU compute shaders, with a model featuring gravitational repulsion, Hooke's law springs, central gravity, and proper velocity integration.

> [!NOTE]
> GraphGPU draws with WebGPU where it's available (Chrome & Edge 113+, Safari 26+, Firefox 141+ on Windows), and falls back to WebGL2 everywhere else (every current browser, including where WebGPU is disabled or blocklisted: older versions, many Linux / Android setups, VMs and remote desktops, headless CI). Both draw the same; WebGL2 just has no GPU layout (`startGPULayout()` runs the CPU layout instead). `g.getBackend()` says which one is in use; `renderer: 'webgpu' | 'webgl'` forces one.

### Showcase

From the [demo](https://graphgpu.com): live physics, layouts, styling by tag, editing, and loading or exporting data.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/movies.png" alt="A movie graph: people, movies and countries, with edge labels"/><p align="center"><sub>Movies, people and countries, laid out by the force layout, with edge labels</sub></p></td>
<td width="50%"><img src="docs/screenshots/communities.png" alt="Six teams as dense, colored clusters with a few links between them"/><p align="center"><sub>Communities: six teams, dense inside, a few links across</sub></p></td>
</tr>
<tr>
<td width="50%"><img src="docs/screenshots/org-chart.png" alt="An org chart in a radial layout, with the demo's data menu open"/><p align="center"><sub>An org chart in a radial layout, and the data menu: samples, files, export</sub></p></td>
<td width="50%"><img src="docs/screenshots/editing.png" alt="Editing a node's properties in a dialog"/><p align="center"><sub>Editing a node's properties</sub></p></td>
</tr>
</table>

### How do I use it?

```typescript
import { GraphGPU } from 'graphgpu';

const g = new GraphGPU({
    canvas: '#my-canvas',
    nodeSize: 8,
    edgeOpacity: 0.8,
    palette: 'vibrant',
});

await g.init();

const alice = g.put('person', { name: 'Alice', role: 'engineer' });
const bob   = g.put('person', { name: 'Bob', role: 'designer' });
const proj  = g.put('project', { name: 'GraphGPU' });

g.link(alice, 'worksOn', proj);
g.link(bob, 'worksOn', proj);
g.link(alice, 'knows', bob);

g.startLayout();
setTimeout(() => g.fitView(), 2000);
```

> [!TIP]
> Don't want to use a bundler? Grab `graphgpu.standalone.js` or `graphgpu.standalone.min.js` straight from the [latest release](https://github.com/drkameleon/GraphGPU/releases/latest) and drop it into a script tag:
> ```html
> <script src="graphgpu.standalone.min.js"></script>
> <script>
>     const g = new GraphGPU.GraphGPU({ canvas: '#my-canvas' });
> </script>
> ```
>
> Or as ES modules, straight from a CDN (`dist` needs no bundler):
> ```html
> <script type="module">
>     import { GraphGPU } from 'https://cdn.jsdelivr.net/npm/graphgpu/dist/index.js';
> </script>
> ```
>
> `graphgpu.esm.js` / `graphgpu.esm.min.js` are the same as a single ES module: `import { GraphGPU } from './graphgpu.esm.min.js'`.

### Features

- **WebGPU-native rendering** — instanced draw calls, MSAA, SDF circles for nodes, anti-aliased edge quads, all data pulled from storage buffers; a **WebGL2 fallback** where there's no WebGPU
- **Render on demand** — frames are only drawn when something changes: an idle graph costs nothing
- **GPU culling** — on big graphs, a compute pass keeps just what's on screen (in order, so nothing flickers) and the draws only cover that: zoomed into a corner of a huge graph, the cost follows what you see
- **Edge density** — optionally (`edgeDensity`), edges add up per pixel and are tone-mapped instead of drawn over each other, so a zoomed-out hairball keeps its structure instead of filling in
- **Physics** — gravitational repulsion, Hooke spring edges, central gravity, viscous damping
- **Dual layout engines** — CPU force layout with Barnes-Hut O(n log n) repulsion (optionally in a Web Worker, off the main thread), GPU compute shaders for large graphs (Barnes-Hut too, writing straight into the render buffers, no per-frame copies); `startLayout()` picks the GPU for 5000+ nodes when WebGPU is there (`layout.engine`)
- **Multigraphs** — parallel edges (either direction) curve apart, self-loops loop next to their node; picking and edge labels follow the curves
- **Static and structured layouts** — circular, grid, hierarchical, tree, radial and concentric, with animated transitions between layouts
- **Animated mode** — live physics simulation with interactive drag (pinned nodes, elastic rebalancing)
- **8 built-in palettes** — `default`, `vibrant`, `pastel`, `earthy`, `inferno`, `playful`, `viridis`, `rainbow`
- **Full interactivity** — pan, zoom, drag, node & edge selection, multi-select, box selection, hover (mouse, touch & pen), node & edge events, keyboard navigation; picking on the GPU, exactly as drawn
- **Selection API** — select, deselect and read the selection from code, fit or focus the camera on it
- **Labels** — auto-sizing, truncation, contrast-adaptive text color, on a Canvas2D overlay or (`labels.gpu`) drawn on the GPU from a glyph atlas
- **Styling** — per-node shapes, borders, icons and images; per-edge widths, opacity and dashes; style rules by tag, with values mapped from properties
- **Groups** — collapse nodes into one (communities, "+ 1,240 more"), with their edges merged and counted, and expand them back
- **Save, load, import, export** — `toJSON()` / `fromJSON()`, GraphML, GEXF and edge lists, and the view as an image (`toImage()`)
- **Contrast-adaptive selection halos** — lighter ring on dark backgrounds, darker on light, always the node's own color
- **Tag-based coloring** — nodes and edges auto-color by tag, palette-switchable at runtime
- **SoA data layout** — Structure-of-Arrays for cache-friendly access on large graphs
- **Robust** — recovers from GPU device loss, follows canvas size changes automatically, works in hidden/zero-size containers, gives memory back after big graphs are cleared

### API Reference

The full reference, generated from the doc comments: **[graphgpu.com/api](https://graphgpu.com/api/)** (`npm run docs` builds it locally, into `docs/api`). The tables below are the overview.

#### Constructor

```typescript
new GraphGPU({
    canvas: string | HTMLCanvasElement,
    nodeSize?: number,          // default: 6
    minNodeSize?: number,       // smallest on-screen radius, CSS px (default 1.5: zoomed out, nodes stay dots)
    maxNodeSize?: number,       // largest on-screen radius, CSS px (default: none)
    edgeOpacity?: number,       // default: 0.12
    palette?: string | Palette, // default: 'default'
    background?: ColorInput,    // default: [0.02, 0.02, 0.04, 1]; alpha < 1 (or 'transparent') shows the page through
    antialias?: boolean,        // default: true
    pixelRatio?: number,        // default: devicePixelRatio (followed as it changes: browser zoom, other screens)
    maxNodes?: number,          // initial capacity (grows automatically), default: 4096
    maxEdges?: number,          // initial capacity (grows automatically), default: 8192
    autoResize?: boolean,       // follow canvas size changes, default: true
    culling?: boolean | 'auto', // WebGPU: draw only what's on screen (default 'auto': from 20k nodes + edges)
    edgeDensity?: boolean | 'auto', // WebGPU: draw edges as tone-mapped density (default false; 'auto': from 100k edges)
    edgeWidth?: number,         // fixed edge width in CSS px (default: scales with node size)
    arrows?: boolean,           // arrowheads at edge targets (directed graphs), default: false
    seed?: number,              // initial positions of nodes added without x/y, default: 1 (same graph →
                                // same picture; keyed nodes are placed by key, in any insertion order)
    layout?: LayoutOptions,     // defaults for every layout, e.g. { useWorker: true }; with a `type`
                                // ('force' | 'force-gpu' | 'circular' | 'grid'), that layout also runs
                                // by itself once there are nodes after init()
    interaction?: {             // all default to true, except lasso and highlightNeighbors
        pan?, zoom?, zoomRange?, dragNodes?, hover?, selection?, multiSelect?, lasso?,
        hoverRing?,             // a subtle ring around the hovered node
        highlightNeighbors?,    // hover (or select) a node: it, its edges and neighbors stand out, the rest fades
        keyboard?,              // keyboard navigation (default: on, see below)
        ariaLabel?: string,     // the canvas's accessible name (default: 'Graph')
        gpuPicking?: boolean | 'auto', // hover & box selection on the GPU (default 'auto': while the GPU layout runs)
    },
    labels?: {
        enabled?: boolean,      // default: true
        font?: string,          // CSS font family
        color?: ColorInput,     // default: auto-contrast against the node
        visibleAtZoom?: number, // hide labels below this zoom level
        property?: string,      // node property to show (default: name, then title, then tag)
        maxLength?: number,     // truncate with an ellipsis
        position?: 'inside' | 'below', // default 'inside'; below: wider, never overlapping each other
        format?: (node) => string,     // label text (wins over property and style captions)
        minNodeRadius?: number, // smallest on-screen radius with a label (default 16 inside, 4 below)
        halo?: boolean | ColorInput,   // text outline for legibility (default: on below nodes)
        gpu?: boolean,          // WebGPU: node & edge labels drawn on the GPU (distance-field glyphs), no per-frame CPU work
        edges?: false | { property?, color? }, // edge labels: off, or what / in which color (default: the tag)
    },
    renderer?: 'auto' | 'webgpu' | 'webgl', // default 'auto': WebGPU, else WebGL2
    onWebGPUUnavailable?: () => void,  // no way to draw at all (neither backend works)
    onDeviceLost?: (info) => void,  // the renderer recovers by itself (a few tries; WebGL: context restore)
    onError?: (error) => void,      // GPU errors, also the `error` event (else: the console)
})
```

#### Graph operations

| Method | Description |
|--------|-------------|
| `put(tag, properties?, opts?)` | Add a node with a tag and optional properties (`opts`: `x`, `y`, `size`, `color`, `key`, `near`, and its look: `shape`, `borderWidth`, `borderColor`, `icon`, `image`) |
| `putMany(tag, items)` | Add many nodes at once |
| `link(source, tag, target, properties?, opts?)` | Add an edge (supports arrays for batch linking; `opts`: `key`, `weight`, `width`, `opacity`, `dash`); throws if an endpoint doesn't exist |
| `unput(nodeId)` | Remove a node and its connected edges |
| `unlink(edgeId)` | Remove an edge |
| `clear()` | Remove everything |
| `fetch(tag, filter?)` | Nodes with a tag (optionally matching some properties) |
| `what(nodeId)` | A node, with its tag and properties |
| `edge(edgeId)` | An edge, with its tag, endpoints and properties |
| `update(nodeId, changes)` | Change a node: `tag`, `properties` (merged, or replaced with `replaceProperties`), `color` (`null` = tag color), `size`, `x`, `y`, `shape`, `borderWidth`, `borderColor`, `icon`, `image` (`null` resets) |
| `updateEdge(edgeId, changes)` | Change an edge: `tag`, `properties`, `color`, `weight`, `width` (CSS px), `opacity`, `dash` (`'solid'`, `'dashed'`, `'dotted'`, `'dash-dot'`); `null` goes back to the default |
| `upsert(key, tag, properties?, opts?)` | Add a node with this key, or update the one that has it |
| `related(nodeId)` / `edges(nodeId)` | A node's neighbors / edges |
| `tags()` | All node tags |
| `nodeCount` / `edgeCount` | Number of nodes / edges |
| `setVisible(ids, bool)` / `setEdgesVisible(ids, bool)` | Hide / show nodes (with their edges) or edges, without removing them |
| `filter(nodePredicate?, edgePredicate?)` / `showAll()` | Show only what the predicates accept / everything again |
| `group(ids, opts?)` / `ungroup(id)` | Collapse nodes into one group node (`{ label, tag, key, properties, color, size }`), with their outside edges merged and counted (`properties.count`); expand it back |
| `isGroup(id)` / `getGroupMembers(id)` / `getGroupOf(id)` / `isGroupEdge(id)` | Inspect groups |
| `isVisible(id)` / `isEdgeVisible(id)` | Whether a node / edge is shown |

Nodes and edges can be given an external key (e.g. their database id): `put('Person', { name: 'Alice' }, { key: 'n:42' })`, `link('n:42', 'KNOWS', 'n:77', {}, { key: 'r:9' })`. Keys are unique strings, usable anywhere an id is (`what('n:42')`, `unput('n:42')`, `selectNodes(['n:42'])`...), and reported as `key` in nodes, edges and events.

New nodes start next to their neighbors: once a layout has run, a node added without `x`/`y` moves next to the first node it's linked to (between them, for several), instead of somewhere random, so expanding a node doesn't send its neighbors flying across the graph. `put(tag, props, { near: id })` places it right away. Before any layout, nodes keep their seeded spots, so a first load is laid out as a whole.

Nodes can be a `'circle'` (default), `'square'`, `'diamond'`, `'triangle'` or `'hexagon'`, with a border (`borderWidth` in CSS px, `borderColor`), and carry an `icon` (a character, emoji or icon-font glyph: plain glyphs are drawn in whatever stands out on the node, emoji keep their colors; set `iconFont` for icon fonts) or an `image` (a URL or anything drawable: an `<img>`, canvas, ImageBitmap) filling the node:

```typescript
g.put('Person', { name: 'Ann' }, { image: '/avatars/ann.jpg', borderWidth: 2, borderColor: '#fff' });
g.put('Movie', { title: 'Heat' }, { shape: 'square', icon: '🎬' });
```

Icons and images are drawn once into a texture atlas (up to 512 different ones).

Groups keep large results readable: a community, all `Movie` nodes of a director, or the "+ 1,240 more" neighbors of a big node become one node. The edges from its members to the rest of the graph are merged per end and tag, and carry how many there were. Groups can hold groups. Grouped nodes stay in the graph (ids, properties, `fetch()`), just not drawn, and `filter()` / `showAll()` leave them collapsed. `ungroup()` brings them back where they were, moved along if the group was dragged.

```typescript
const more = g.group(neighbors.slice(20), { label: `+ ${neighbors.length - 20} more` });
g.on('node:dblclick', (e) => { if (g.isGroup(e.target.id)) g.ungroup(e.target.id); });
```

#### Save, load, import

`g.toJSON()` gives the whole graph as plain JSON: nodes with their tag, key, properties, position and whatever was set on them (color, size, shape, border, icon, image URL, pinned, hidden), and edges. Anything that tags or style rules provide isn't saved, because those apply again on load. `JSON.stringify(g)` works too. `g.fromJSON(data)` loads it back, replacing the graph, or adds to it with `{ merge: true }`. It returns the new ids. The data is checked first, so bad data (duplicate ids or keys, edges to missing nodes) throws without changing anything.

```typescript
localStorage.graph = JSON.stringify(g);
g.fromJSON(JSON.parse(localStorage.graph));
```

Other formats convert to and from that data:

| Function | Description |
|----------|-------------|
| `parseEdgeList(text, opts?)` | `source target [weight]` lines (commas, tabs or spaces; `#`/`%` comments) |
| `parseGraphML(text, opts?)` | GraphML (yEd, Gephi, NetworkX, Neo4j APOC): typed properties, positions, weights; the tag from a `tag`, `type`, `labels` (`:Person`) or `label` key |
| `parseGEXF(text, opts?)` | GEXF (Gephi): attributes, labels, `viz` positions, colors and sizes |
| `toGraphML(data)` | GraphML out, e.g. `toGraphML(g.toJSON())` |

```typescript
import { parseGraphML } from 'graphgpu';
g.fromJSON(parseGraphML(await file.text()));
```

The XML formats need a `DOMParser` (browsers and Deno have one; in Node, a DOM library).

#### Style rules

`setStyle()` styles by tag (`'*'`: every tag; a tag's own rule wins over it), with constant values or values mapped from a property, like Neo4j Browser / Bloom. Rules apply to everything now and to whatever is added or changed later; anything set explicitly on a node or edge (`put`, `update`, `link`, `updateEdge`) wins, and setting it back to `null` hands it back to the rules.

```typescript
g.setStyle({
    nodes: {
        '*': { size: { property: 'pagerank', range: [4, 16] } },       // domain: fitted to the data
        Person: { color: '#4c8eda', icon: '👤', caption: 'name' },
        Company: { shape: 'square', color: { property: 'sector' } },   // a palette color per value
        Account: { color: { property: 'risk', range: ['#2a9d8f', '#e63946'], domain: [0, 1] } },
    },
    edges: {
        TRANSFER: { width: { property: 'amount', range: [1, 8] }, caption: (e) => `${e.properties.amount} EUR` },
        SIMILAR: { dash: 'dashed', opacity: 0.4 },
    },
});
```

Nodes: `color`, `size`, `shape`, `icon`, `image`, `borderWidth`, `borderColor`, `caption` (label: a property name, or a function). Edges: `color`, `width`, `opacity`, `dash`, `caption`. Calling `setStyle()` again replaces the rules (and refits domains to the data).

Hidden nodes and edges keep everything (ids, positions, properties, selection) but aren't drawn, labeled, picked or box-selected, and `fitView()` leaves them out: `g.filter((n) => n.tag !== 'Movie', (e) => e.tag === 'KNOWS')`. Hiding a node hides its edges. Layouts still move hidden nodes, so they come back in place.

Node and edge ids are never reused: once a node is removed, its id stops working (calls with it are ignored, `link()` throws), even after a new node takes its place in the buffers. `getGraph()` works with buffer slots instead: convert with `graph.nodeSlot(id)` / `graph.nodeHandle(slot)`.

#### Layout

| Method | Description |
|--------|-------------|
| `startLayout(opts?)` | Start force-directed layout: on the GPU for 5000+ nodes (WebGPU), else on the CPU (in a Web Worker for 2000+ nodes); `engine: 'gpu' \| 'cpu'` forces it |
| `stopLayout()` | Stop the running layout |
| `stabilize(opts?)` | Run the CPU layout until settled (or `iterations` ticks), as fast as it goes, yielding to the page in between (`onProgress(iteration, energy)`); resolves with the ticks run. E.g. `await g.stabilize(); g.fitView()` |
| `stepLayout(n?)` | Run N layout steps synchronously, on the main thread (blocks until done) |
| `startGPULayout(opts?)` | Start GPU compute layout (falls back to CPU if unavailable); stops by itself once settled |
| `stopGPULayout()` | Stop and destroy GPU layout resources |
| `applyLayout('circular' \| 'grid', opts?)` | Arrange nodes instantly (grouped by tag), no simulation |
| `applyLayout('hierarchical', opts?)` | Layers along edge direction (DAGs: dependencies, lineage, org charts); `direction`: `'TB'` (default), `'BT'`, `'LR'`, `'RL'` |
| `applyLayout('tree' \| 'radial', opts?)` | A tree from `roots` (ids or keys; default: one per component), parents centered over their children; `'radial'` puts it on rings around the root |
| `applyLayout('concentric', opts?)` | Rings by `value(node)` (default: degree), highest in the middle |

All of them take `animate: ms` (or `true`: 500 ms) to move nodes there smoothly instead of jumping; `applyLayout()` returns a promise that resolves once they arrive (`await g.applyLayout('radial', { animate: true }); g.fitView()`). Any other layout cuts the move short, and a node dragged meanwhile stays where it's dropped.
| `setAnimated(bool)` | Enable live physics mode (layout never auto-stops) |
| `pinNode(nodeId)` | Pin a node (excluded from physics, position set manually); kept across layout restarts until unpinned or removed |
| `unpinNode(nodeId)` | Unpin a node (rejoin physics simulation) |
| `isPinned(nodeId)` / `getPinnedNodes()` | Whether a node is pinned / the pinned nodes |
| `fitView(padding?, nodes?, opts?)` | Fit camera to show all visible nodes (or just `nodes`, e.g. the selection) |
| `focusNode(id, zoom?, opts?)` | Center the camera on a node, optionally zooming |
| `setView(x, y, zoom?, opts?)` / `getView()` / `resetView(opts?)` | Set / read / reset the camera |
| `worldToScreen(x, y)` / `screenToWorld(x, y)` | Convert between world coordinates and CSS pixels from the canvas's top-left corner |
| `getNodeScreenPosition(id)` | Where a node is on screen (CSS px), e.g. to anchor a tooltip or menu |
| `pickAt(x, y)` | What's at a point (CSS px): `{ node }`, `{ edge }` or `null`; on WebGPU picked on the GPU, exactly as drawn |

Camera moves take `{ animate: ms }` (or `true`: 400 ms) to get there smoothly (eased, zooming at a steady rate) instead of jumping, and return a promise that resolves on arrival: `await g.focusNode(result, 3, { animate: true })`. The user panning or zooming, or another camera move, stops them where they are.
| `resetPositions()` | Randomize all node positions (seeded: reproducible) |
| `resize()` | Re-read the canvas size (automatic unless `autoResize: false`) |

#### Appearance

| Method | Description |
|--------|-------------|
| `setPalette(name)` | Switch color palette (recolors nodes AND edges) |
| `setBackground(color)` | Change background color (any `ColorInput`; see-through with alpha < 1) |
| `setNodeSize(size)` | Change node size at runtime |
| `setEdgeOpacity(opacity)` | Change edge opacity at runtime |
| `setEdgeDensity(mode)` | Draw edges as density (`true`, `false`, `'auto'`; WebGPU) |
| `setNodeSizeLimits(min, max?)` | Keep nodes within these on-screen radii (CSS px, 0: none) |
| `setEdgeWidth(px)` | Fixed edge width in CSS px (0: scale with node size) |
| `setArrows(bool)` | Show/hide arrowheads at edge targets (tip on the target's circle) |
| `setLabelsVisible(bool)` | Show or hide all labels (node + edge) |
| `setEdgeLabelsVisible(bool)` | Show or hide edge labels only |
| `setLabelOptions(opts)` | Change label options (merged), e.g. `{ position: 'below' }` |
| `getTagColors()` | Get current tag→color assignments |
| `requestRender()` | Redraw after changes the library can't detect (e.g. editing raw buffers) |
| `getFps()` | Frames drawn per second (0 while idle) |
| `getBackend()` | `'webgpu'`, `'webgl'`, or `null` (before `init()`, or no way to draw) |
| `toImage(opts?)` | The current view, labels included, as an image `Blob` (PNG by default): `{ scale, type, quality, labels, background }`, e.g. `await g.toImage({ scale: 2 })` |

#### Interaction

| Method | Description |
|--------|-------------|
| `setSelectionEnabled(bool)` | Toggle node selection |
| `selectNodes(ids, additive?)` / `selectEdges(ids, additive?)` | Select from code (replaces the selection unless `additive`); fires the usual select events |
| `deselect(nodes?, edges?)` / `clearSelection()` | Deselect some / everything |
| `getSelectedNodes()` / `getSelectedEdges()` | Ids of the current selection |
| `setMultiSelectEnabled(bool)` | Toggle always-on multi-select |
| `interaction: { lasso: true }` | Box selection: shift-drag on empty canvas selects the nodes inside |
| `highlight(nodes, edges?)` | Highlight nodes (and edges: by default those between them), fading everything else |
| `highlightNeighbors(nodes)` / `clearHighlight()` | Highlight nodes with their neighbors and edges / end the highlight |
| `interaction: { highlightNeighbors: true }` | Do that on hover (and for the selection, when nothing is hovered) |
| `on(event, handler)` | Listen for events |
| `off(event, handler)` | Remove listener |

Dragging a node of a multi-selection drags the whole selection, keeping its arrangement (all of it pinned while dragging, so running layouts don't pull it apart; nodes pinned with `pinNode()` stay pinned).

#### Keyboard & accessibility

The canvas is focusable (`role="application"`, `aria-label`), and a polite live region announces the focused node and selection changes:

| Key | Does |
|-----|------|
| Arrows | Pan; once a node has focus, move the focus to the nearest node that way (Shift: pan) |
| Tab / Shift+Tab | Next / previous node (starting from the one nearest the middle); past the ends, focus leaves the canvas |
| Enter / Space | Select the focused node (Shift / Cmd / Ctrl: add to the selection) |
| Esc | Drop the focus, then the selection |
| `+` / `-` / `0` | Zoom in / out / fit the view |
| Cmd / Ctrl+A | Select all |

`node:focus` reports focus changes; `setKeyboardFocus(id)` / `getKeyboardFocus()` from code. Cmd / Ctrl+click adds to the selection like Shift+click. With `prefers-reduced-motion`, animated layouts and camera moves jump instead.

#### Events

`node:click` · `node:select` · `node:deselect` · `node:hover` · `node:hoverout` · `node:drag` · `node:dragstart` · `node:dragend` · `node:dblclick` · `node:contextmenu` · `edge:click` · `edge:dblclick` · `edge:contextmenu` · `edge:select` · `edge:deselect` · `edge:hover` · `edge:hoverout` · `canvas:click` · `canvas:dblclick` · `canvas:contextmenu` · `canvas:pan` · `canvas:zoom`

Context menus come from a right click, or a long press on touch screens (500 ms without moving). The browser's own menu is only suppressed where someone listens:

```typescript
g.on('node:contextmenu', (e) => openMenu(e.target, e.x, e.y));
```

Pointer-driven events carry where the pointer is: `x`, `y` (CSS px from the canvas's top-left corner), `worldX`, `worldY`, and the DOM event as `originalEvent`, so a tooltip or menu needs no conversions:

```typescript
g.on('node:hover', (e) => showTooltip(e.target, e.x, e.y));
```

`layout:start` · `layout:tick` (`{ iteration, energy }`) · `layout:stop` · `render:frame` (render stats: `fps`, `frameTime` (CPU ms), `nodeCount`, `edgeCount`, `visibleNodes` / `visibleEdges` (in view, counted on first read), `gpuTime` (ms, where the GPU supports timestamp queries))

`error` (`{ kind, message }`): GPU validation errors, failed allocations (saying what for), a lost device that couldn't be recovered (`kind: 'device-lost'`), and graphs too big for the device (`kind: 'limit'`). Each distinct error is reported once per device.

The device is created with the GPU's own buffer limits (often 2–4 GiB) rather than WebGPU's defaults (256 MiB buffers, 128 MiB storage bindings), so the renderer fits ~22M edges per 256 MiB of `maxBufferSize`. A graph that doesn't fit is drawn in part, with a `limit` error; `startGPULayout()` rejects with a `RangeError` saying what's too big.

```typescript
g.on('layout:stop', () => g.fitView());
g.on('render:frame', (e) => console.log(e.target.fps));
g.on('error', (e) => showBanner(e.target.message));
```

#### Lifecycle & raw data

| Method | Description |
|--------|-------------|
| `init()` | Set up the GPU (WebGPU, else WebGL2) and start drawing; resolves false if neither is there |
| `pause()` / `resume()` | Stop / restart the render loop |
| `destroy()` | Free everything: GPU resources, workers, listeners, the label overlay |
| `nodeCount` / `edgeCount` | How many nodes / edges there are |
| `positions` / `colors` | The raw position (`[x0, y0, x1, y1, ...]`) and color buffers, indexed by slot (see `getGraph()`); call `markDirty()` after writing to them |
| `getGraph()` | The underlying `Graph` (works with slots: `graph.nodeSlot(id)` / `graph.nodeHandle(slot)`) |
| `getStyle()` | The current style rules |

### Physics Engine

The layout simulation is modeled after [vis.js network](https://visjs.github.io/vis-network/docs/network/physics.html), with three force solvers running each tick:

| Force | Formula | Description |
|-------|---------|-------------|
| **Repulsion** | `F = G / dist²` | Barnes-Hut approximation (O(n log n) quadtree); falls back to brute-force when θ=0 |
| **Springs** | `F = k × (L - dist) / dist` | Hooke's law along edges with rest length L |
| **Central gravity** | `F = g / dist` | Pull toward origin to prevent drift |

Velocity integration uses viscous damping: `a = (F - damping × v) / mass`, then `v += a × dt`, `pos += v × dt`.

```typescript
// All physics parameters are tunable:
g.startLayout({
    gravitationalConstant: -0.25,  // negative = repulsive
    barnesHutTheta: 0.3,           // 0 = exact O(n²), higher = faster approximation
    springLength: 0.2,             // edge rest length
    springConstant: 0.06,          // spring stiffness
    edgeWeightInfluence: 1,        // stiffness × weight^influence (0 = ignore weights; capped at 50×)
    degreeMass: true,              // mass = 1 + degree (vs the median): hubs push harder, move slower
    preventOverlap: true,          // push apart nodes whose circles overlap (radius from node sizes)
    centralGravity: 0.012,         // pull toward center
    damping: 0.18,                 // velocity friction
    timestep: 0.35,                // integration step
    maxVelocity: 0.06,             // velocity clamp
    minVelocity: 0.0005,           // settled once every node is slower than this (for 10 ticks)
    maxIterations: 1000,           // stop after this many ticks anyway
    radiusScale: 0.06,             // preventOverlap: node radius = size × this (set from nodeSize)
});
```

> [!TIP]
> **Animated mode** gives you vis.js-style interactive physics. When enabled, the layout runs continuously and dragging a node pins it while the rest of the graph reacts elastically:
> ```typescript
> g.setAnimated(true);
> // Now drag any node — connected nodes will follow with spring physics!
> ```

> [!TIP]
> **Off the main thread**: graphs of 2000+ nodes (counted when the layout starts) run the CPU layout in a Web Worker by default (`useWorker: 'auto'`), so big layouts don't block the page; `true` / `false` force it either way. Positions are handed back and forth (transferred, not copied) once per frame, and nodes you drag keep their place. On pages that can share memory with workers ([`crossOriginIsolated`](https://developer.mozilla.org/docs/Web/API/Window/crossOriginIsolated): served with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`), the positions live in a `SharedArrayBuffer` instead: the worker moves the nodes in place, and the main thread copies nothing. There, big graphs (20 000+ nodes) also split the repulsion pass over more workers: one per spare CPU core, up to 4 (`workers`, e.g. `startLayout({ workers: 3 })`). The result is the same as with one. If workers aren't available, it quietly runs on the main thread instead. On the main thread, a frame runs up to 3 ticks, but no more than fit in `frameBudget` (default: 8 ms; at least one).
> ```typescript
> g.startLayout({ useWorker: true });
> // or, for every layout: new GraphGPU({ canvas, layout: { useWorker: true } })
> ```
> Works with bundlers (Vite, webpack) and the standalone build, with no config: if the worker script isn't where it should be (e.g. a dev server pre-bundled the library into one file), the worker loads the library's own bundle instead. Only if that fails too does the layout run on the main thread, with a console hint.

> **GPU by default for big graphs**: with WebGPU, `startLayout()` (and `layout: { type: 'force' }`) runs graphs of 5000+ nodes on the GPU layout (`engine: 'auto'`); `engine: 'gpu'` / `'cpu'` force it. Asking for CPU-only settings (`useWorker`, `barnesHutTheta`) keeps it on the CPU, and so do live physics (animated mode), `stabilize()` and `stepLayout()`. If the graph doesn't fit the device, it says so (`'limit'` error) and runs on the CPU.

> [!NOTE]
> The CPU layout uses Barnes-Hut quadtree approximation for O(n log n) repulsion. For exact (but slower) O(n²) computation, set `barnesHutTheta: 0`. The GPU layout runs the same physics model on compute shaders: exact all-pairs repulsion tiled through workgroup memory (Barnes-Hut above 16k nodes: a quadtree rebuilt on the GPU every step, `approximateRepulsion`), and race-free springs (every node sums its own, from a per-node edge list).

### Performance

What keeps it fast, frame after frame:

- **Nothing is drawn unless something changed** (camera, graph, selection, settings)
- **Edges never get re-uploaded when nodes move**: they're a static list of endpoint ids, and the edge shader reads node positions straight from the GPU buffer the nodes are drawn from
- **Moving nodes only uploads positions** (8 bytes per node); colors, sizes and selection only when they change
- **The GPU layout writes into that same buffer**: no per-frame copies between GPU and CPU, and frames never wait on the GPU (the CPU copy, for picking and labels, is refreshed in the background)
- **Only what's on screen is drawn**: on big graphs a compute pass culls nodes and edges against the view (and edges under half a pixel), and the draws are indirect, so the CPU never needs the counts
- **Picking, bounds and box selection run on the GPU** while the GPU layout runs, from the GPU's own positions: no readback for a hover
- **Labels** are culled, measured once and overlap-tested through a spatial grid, with no per-frame allocations; with `labels.gpu` they're drawn on the GPU instead (glyph atlas, fitting in the vertex shader)
- **Dense graphs** can draw their edges as density (`edgeDensity`): added up in one pass, in any order, and tone-mapped
- **The CPU layout can run in a Web Worker**: the positions buffer is handed back and forth (transferred, not copied) once per frame, or, on cross-origin isolated pages, shared (the worker moves the nodes in place)
- **The CPU layout's repulsion can be split over several workers** on cross-origin isolated pages, with exactly the same result
- **Picking** (elsewhere) goes through a spatial grid, rebuilt only when nodes change
- **Memory goes back down**: `clear()` shrinks the graph's arrays, and the GPU buffers and scratch arrays follow when the graph needs a quarter of them or less
- **Graph edits** are O(1) (removing a node: O(degree)); the adjacency index is built on demand

Every PR is benchmarked against its base in CI (CPU-side costs, with a fake GPU device), and runs a smoke test on a real WebGPU implementation (shader compilation, validation, pixels, layout physics against a CPU reference). A few numbers from that CI, before → after:

| | before | after |
|---|---:|---:|
| Frame after nodes moved (100k nodes / 200k edges) | 2.86 ms | 24 µs |
| Label overlay (10k nodes / 20k edges) | 141 ms | 10 ms |
| Removing 2k of 4k nodes | 85 ms | 1.1 ms |
| 1000 hit tests (100k nodes) | 1.17 s | 14 ms |

### Demo

The `demo/` folder is the site at [graphgpu.com](https://graphgpu.com) (Vue 3 + TypeScript + SCSS):

```bash
cd demo
npm install
npm run dev
```

It has:
- live physics (drag a node and the graph follows), circle and grid layouts, palettes, and a light / dark theme
- node editing and deletion, and a settings panel: node size, edge opacity, labels, FPS, and every physics parameter
- a **Data** menu: sample graphs (movies, communities, an org chart), opening JSON / GraphML / GEXF / edge-list files, and exporting JSON, GraphML or a PNG

To see how it scales on your GPU, use the **stress test** button, or open the demo with a graph size in the URL:

```
?nodes=100000&edges=300000&layout=gpu
```

`nodes` and `edges` set the random graph's size (edges default to 3× the nodes). `layout=gpu` or `layout=cpu` forces where the force layout runs; without it, the library picks (the GPU for big graphs, where there's WebGPU).

### Architecture

```
src/
    index.ts                  # Public API (GraphGPU class)
    core/
        Graph.ts              # SoA graph data structure (typed arrays, stable ids, keys, hiding)
        Groups.ts             # Groups: nodes collapsed into one, with merged edges
        Styles.ts             # Style rules by tag (constants, or mapped from properties)
        Camera.ts             # 2D camera with pan/zoom/fit
        BaseRenderer.ts       # Render loop, uploads (what & when), flags, Canvas2D labels, image export
        Renderer.ts           # WebGPU backend: culling, picking, GPU queries, GPU labels, edge density
        GLRenderer.ts         # WebGL2 backend (fallback)
        EdgeCurves.ts         # Parallel edges and self-loops (shared by shaders, picking, labels)
        PairIndex.ts          # Which lanes are taken between each pair of nodes
        IconAtlas.ts          # Node icons and images, drawn once into a texture atlas
        GlyphAtlas.ts         # Signed distance field glyphs for GPU labels
        limits.ts             # The device's limits (asked for, and checked against)
    shaders/
        index.ts              # WGSL: nodes, edges, labels, culling, queries, layout compute
        gl.ts                 # GLSL ES 3.00 shaders (WebGL2)
    interaction/
        Controls.ts           # Pointer & keyboard input: pan, zoom, pinch, drag, selection, events
        SpatialIndex.ts       # Uniform grids for node and edge picking (CPU)
    layout/
        ForceLayout.ts        # CPU force-directed layout (Barnes-Hut)
        WorkerForceLayout.ts  # The CPU layout in a Web Worker (main thread side)
        ForceWorker.ts        # ...and the worker side
        ParallelRepulsion.ts  # Repulsion split over helper workers (shared memory)
        GPUForceLayout.ts     # GPU compute force layout (exact, grid or Barnes-Hut repulsion)
        QuadTree.ts           # Barnes-Hut quadtree for O(n log n) repulsion
        StaticLayouts.ts      # Circular and grid layouts
        StructuredLayouts.ts  # Hierarchical, tree, radial and concentric layouts
        options.ts            # Layout option merging (defaults, legacy names)
    io/
        GraphData.ts          # Save / load format, GraphML, GEXF and edge lists
    utils/
        color.ts              # Color parsing (hex, rgb(), hsl(); in a browser, any CSS color) and contrast
        palette.ts            # 8 built-in color palettes
        buffers.ts            # Scratch buffer sizing (grow, and shrink when far too big)
        dom.ts                # DOM helpers (overlay placement)
        random.ts             # Seeded randomness (same graph, same picture)
    types/
        index.ts              # TypeScript type definitions
tests/                        # Unit tests (vitest, happy-dom, fake GPU device / WebGL2 context)
    gpu/smoke.ts              # Real-GPU smoke test (Deno WebGPU)
e2e/                          # Browser tests (Playwright + Chromium: WebGPU, WebGL2, the minified bundles)
bench/                        # Benchmarks (tinybench) + base-vs-head comparison
scripts/bundle.mjs            # Single-file bundles (standalone IIFE, ES module)
demo/                         # The demo site (graphgpu.com)
```

### Contributing

Anything you notice or want to suggest, just [open an issue](https://github.com/drkameleon/GraphGPU/issues).
Want to contribute code? You are 100% welcome too! Just make a PR. 🚀

What changed between versions, and how deprecations work, is in the [changelog](CHANGELOG.md).

To run the test suite:

```bash
npm install
npm test            # single run
npm run test:watch  # watch mode
npm run test:gpu    # real-GPU smoke test (needs Deno)
npm run lint        # ESLint (CI runs it too)
npm run docs        # API reference (TypeDoc) into docs/api
npm run bundle      # single-file bundles into dist (the browser tests also run on them)
npm run test:e2e    # browser tests (npx playwright install chromium first,
                    # or PW_CHANNEL=chrome to use your installed Chrome)
```

And the benchmarks:

```bash
npm run bench                       # run all benchmarks
npm run bench -- --filter QuadTree  # run only matching ones
npm run bench:compare -- main       # compare your changes against main
```

Every PR touching the library is benchmarked against its base branch in CI, and the comparison shows up in the run summary.

<hr/>

### License

MIT License

Copyright (c) 2026 Yanis Zafirópulos

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.