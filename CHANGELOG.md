# Changelog

All notable changes to graphGPU. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## Versioning and deprecations

- **Before 1.0**, a minor version (0.x.0) may change the API; patch versions (0.x.y) only fix things. From 1.0 on, only a major version breaks the API.
- **Deprecations come first.** Anything that's going away is marked `@deprecated` (your editor strikes it through), listed under *Deprecated* below, and warns once on the console when used. It keeps working for at least one more minor version (one more major from 1.0), and the warning says the version that removes it.
- **Breaking changes** are listed under *Changed* or *Removed*, with what to do under *Migrating*.

## [Unreleased]

## [0.5.0] - 2026-11-30

### Added

- **Data API.**
  - External keys for nodes and edges (`{ key: 'n:42' }`), accepted anywhere an id is (#122).
  - `update()`, `updateEdge()` and `upsert()` (#123).
  - Hiding and filtering nodes and edges (#147).
  - Groups: `group()` / `ungroup()` collapse nodes into one node, with their edges merged and counted (#181).
  - Save and load with `toJSON()` / `fromJSON()`; `parseGraphML()`, `parseGEXF()`, `parseEdgeList()` and `toGraphML()` (#178).
- **Layouts.**
  - Hierarchical, tree, radial and concentric layouts (#134), and animated transitions between layouts (#135).
  - Seeded initial positions (#127). New nodes are placed next to their neighbors (#130).
  - Async `stabilize()` (#129), and a per-frame time budget for the CPU layout (#128).
  - On cross-origin isolated pages, the layout worker moves the nodes in shared memory (#182), and big graphs split the repulsion over several workers (`workers`, #183).
  - Edge weights act on spring strength (#131), plus degree-based node mass (#132) and overlap prevention (#133).
  - Pins that survive layout restarts (#124) and that the GPU layout respects (#125).
  - Barnes-Hut repulsion in the GPU layout (#166). Graphs of 5000+ nodes run on the GPU layout by default (`layout.engine`, #167).
- **Rendering.**
  - A WebGL2 fallback renderer (#153).
  - Self-loops and parallel edges (#145), and arrowheads (#146).
  - Node shapes, borders, icons and images (#156), and per-edge width, opacity and dashes (#155).
  - Style rules (#157) and label options (#158).
  - Transparent backgrounds (#139). Following `devicePixelRatio` changes (#140). Nodes stay visible when zoomed out (#154).
  - GPU culling of off-screen nodes and edges (#163).
  - GPU labels, opt-in with `labels.gpu`: node labels (#168) and edge labels (#169).
  - Edge density for dense graphs, opt-in with `edgeDensity` (#171).
  - `toImage()`, which exports the view as an image (#170).
  - GPU errors reported through `onError` and the `error` event (#137), and the device's real buffer limits used (#138).
- **Interaction.**
  - Highlighting and a hover ring (#148), and context menu events (#149).
  - Dragging the whole selection (#150).
  - Animated camera moves (#151).
  - Keyboard navigation and accessibility (#159).
  - GPU picking with `pickAt()` (#164), and GPU bounds and box selection (#165).
  - Events carry the pointer position (#142).
- **Packaging.**
  - `dist` loads without a bundler (#172).
  - A single-file ES module bundle next to the standalone one (#173).
  - Browser tests (#126), including runs on the minified bundles.
  - An API reference generated from the doc comments, at graphgpu.com/api (#176).
  - `esbuild` pinned for the bundles, and ESLint in CI (#173, #175).

### Changed

- Node and edge ids are never reused: a removed node's id stops matching anything, so it can't refer to whatever takes its slot (#121).
- `link()` / `addEdge()` throw a `RangeError` for an endpoint that isn't an existing node (#114).
- Properties passed to `put()` / `link()` are copied, not kept by reference (#115).
- `layout: { type }` runs that layout once the graph has nodes (#119).
- `init()` can be called more than once; it shares the same attempt (#117).
- An error thrown in one event handler no longer stops the others (#116).
- `clear()` gives the memory back: the graph's arrays go back to their initial size, and the GPU buffers and scratch arrays shrink when far too big (#180).
- `package.json`: `types` first in `exports`, and `sideEffects`, so unused parts tree-shake (#174).

### Deprecated

- The layout options `repulsion`, `attraction` and `gravity`: use `gravitationalConstant`, `springConstant` and `centralGravity`. They now warn once and will be removed in 0.6.0.

### Fixed

- Nodes removed through `getGraph()` are forgotten by the renderer and selection (#118).
- More CSS color formats are parsed (#120).
- Overlay alignment (#141), render stats (#143), and loading the layout worker from pre-bundled code (#144).
- The documented layout defaults (`gravitationalConstant`, `springLength`, `damping`...) match the real ones.
- README: the architecture tree matches the files, and every public method and option is documented.

### Migrating from 0.4

- If you kept a node's id after removing it, expecting it to point at a node added later, use the new node's own id (or a `key`) instead.
- `link()` to a missing node used to create an edge that came alive later. It now throws: add the nodes first.
- Replace `repulsion` / `attraction` / `gravity` with `gravitationalConstant` / `springConstant` / `centralGravity`. Note that `gravitationalConstant` is negative for repulsion.
- Big graphs now use the GPU layout when WebGPU is there. Pass `engine: 'cpu'` (or any CPU-only option, such as `useWorker`) to keep the CPU one.

## [0.4.0] - 2026-11-27

### Added

- Render on demand: frames are only drawn when something changes (#30).
- The GPU layout writes straight into the render buffers (#32, #33), with grid-approximated repulsion for large graphs (#45).
- The CPU layout can run in a Web Worker (#51).
- Recovery from device loss, automatic resizing and zero-size canvases (#38).
- Layout and render events (#39), spatially indexed hit testing and edge events (#40).
- `edgeWidth` and label options (#46), circular and grid layouts (#47), box selection (#48) and edge selection (#49).
- A selection API (#54), `focusNode()`, and `fitView()` on given nodes (#56).
- Pointer events for mouse, touch and pen (#24).
- A test suite (#14), benchmarks (#15, #31) and a GPU smoke test in CI (#41).

### Fixed

- A QuadTree crash on coincident nodes (#16), and NaN positions for nodes added mid-layout (#17).
- Pan drift (#18), hit-testing scale (#25) and trackpad zoom speed (#26).
- `clear()` leaving stale adjacency (#19), node/edge counts ignoring deletions (#21), O(n²) removal (#22), and empty tags (#23).
- Layout loops stacking up (#27), GPU layout lifecycle issues (#28), and lost spring forces in the GPU layout (#36).
- `setPalette()` overwriting custom colors (#29), and edge shimmering (#37).
- Layouts stopping before they've settled (#43), layout options (#52), removed nodes staying selected (#53), and `fitView()` (#55).

## [0.3.2] - 2026-03-02

### Added

- The website deployment (#12).

## [0.3.0] - 2026-02-25

### Added

- Barnes-Hut QuadTree approximation for the CPU layout (#9).
- Proper animated mode (#7).

### Fixed

- Edge widths (#8).

## [0.2.0] - 2026-02-25

### Added

- Colors (#3), touch events (#4) and edge labels (#2).

## [0.1.2] - 2026-02-24

## [0.1.1] - 2026-02-24

## [0.1.0] - 2026-02-24

First release.

[Unreleased]: https://github.com/drkameleon/GraphGPU/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/drkameleon/GraphGPU/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/drkameleon/GraphGPU/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/drkameleon/GraphGPU/compare/v0.3.0...v0.3.2
[0.3.0]: https://github.com/drkameleon/GraphGPU/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/drkameleon/GraphGPU/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/drkameleon/GraphGPU/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/drkameleon/GraphGPU/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/drkameleon/GraphGPU/releases/tag/v0.1.0
