// ============================================================
// graphGPU - GPU smoke test (real WebGPU device)
// ============================================================
// Renders with the real Renderer on a real GPU (Deno's WebGPU)
// and checks actual pixels, plus that no validation errors
// occur. Catches shader/pipeline mistakes the fake device can't.
//
// Usage:
//   npm run test:gpu
// ============================================================

import { Graph } from '../../src/core/Graph';
import { Renderer } from '../../src/core/Renderer';
import { GPUForceLayout } from '../../src/layout/GPUForceLayout';

// Deno has no animation frames
const g = globalThis as Record<string, unknown>;
g.requestAnimationFrame ??= (cb: (t: number) => void) => setTimeout(() => cb(performance.now()), 4);
g.cancelAnimationFrame ??= (id: number) => clearTimeout(id);

const SIZE = 256;
const BG: [number, number, number, number] = [0, 0, 0, 1];

let failures = 0;
function check(name: string, ok: boolean, detail = ''): void {
    console.log(`${ok ? '✓' : '✗'} ${name}${detail ? `  (${detail})` : ''}`);
    if (!ok) failures++;
}

// -----------------------------------------------------------
// A headless "canvas" backed by a real texture
// -----------------------------------------------------------

const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) {
    // In CI the adapter is required (GPU_REQUIRED=1): fail instead of skipping
    console.log('No WebGPU adapter available' + (Deno.env.get('GPU_REQUIRED') ? '' : ', skipping'));
    Deno.exit(Deno.env.get('GPU_REQUIRED') ? 1 : 0);
}
const info = adapter.info ?? {};
console.log(`Adapter: ${[info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' / ') || 'unknown'}\n`);

let device!: GPUDevice;
let target!: GPUTexture;
const format = navigator.gpu.getPreferredCanvasFormat();

const context = {
    configure(cfg: GPUCanvasConfiguration) {
        device = cfg.device;

        // Deno only accepts views here (browsers & the spec take raw
        // ArrayBuffers too): wrap them, offsets/sizes are bytes either way
        const queue = device.queue;
        const writeBuffer = queue.writeBuffer.bind(queue);
        queue.writeBuffer = ((buf: GPUBuffer, offset: number, data: BufferSource, dataOffset = 0, size?: number) =>
            data instanceof ArrayBuffer
                ? writeBuffer(buf, offset, new Uint8Array(data), dataOffset, size)
                : writeBuffer(buf, offset, data as ArrayBufferView, dataOffset, size)
        ) as typeof queue.writeBuffer;
        device.addEventListener('uncapturederror', (e) => {
            check('no uncaptured GPU errors', false, (e as GPUUncapturedErrorEvent).error.message);
        });
        target = device.createTexture({
            size: [SIZE, SIZE],
            format,
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
    },
    getCurrentTexture: () => target,
};

const canvas = {
    width: SIZE,
    height: SIZE,
    clientWidth: SIZE,
    clientHeight: SIZE,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: SIZE, height: SIZE }),
    getContext: (type: string) => (type === 'webgpu' ? context : null),
} as unknown as HTMLCanvasElement;

async function readPixel(x: number, y: number): Promise<[number, number, number]> {
    const bytesPerRow = 256;
    const buffer = device.createBuffer({ size: bytesPerRow, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
        { texture: target, origin: [x, y] },
        { buffer, bytesPerRow },
        [1, 1],
    );
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(buffer.getMappedRange().slice(0, 4));
    buffer.unmap();
    buffer.destroy();
    // Normalize BGRA → RGB
    return format.startsWith('bgra') ? [px[2], px[1], px[0]] : [px[0], px[1], px[2]];
}

/** World coords → pixel (aspect 1, zoom 1: world [-1, 1] spans the canvas) */
const toPixel = (wx: number, wy: number): [number, number] => [
    Math.round((wx + 1) / 2 * SIZE),
    Math.round((1 - wy) / 2 * SIZE),
];

/** Brightest of 3 vertically adjacent pixels (lines are thin & antialiased) */
async function sample(wx: number, wy: number): Promise<[number, number, number]> {
    const [x, y] = toPixel(wx, wy);
    let best: [number, number, number] = [0, 0, 0];
    for (const dy of [-1, 0, 1]) {
        const c = await readPixel(x, Math.min(SIZE - 1, Math.max(0, y + dy)));
        if (c[0] + c[1] + c[2] > best[0] + best[1] + best[2]) best = c;
    }
    return best;
}

const isBackground = (c: number[]) => c[0] < 10 && c[1] < 10 && c[2] < 10;
const fmt = (c: number[]) => `rgb(${c.join(',')})`;

// -----------------------------------------------------------
// Scene: two nodes and an edge between them
// -----------------------------------------------------------

const graph = new Graph();
const a = graph.addNode({ tag: 'n', x: -0.6, y: 0, color: '#ff0000' });
const b = graph.addNode({ tag: 'n', x: 0.6, y: 0, color: '#0000ff' });
const e = graph.addEdge({ tag: 'link', source: a, target: b });
graph.edgeColors.set([0, 1, 0], e * 3);

const renderer = new Renderer(graph, {
    canvas,
    pixelRatio: 1,
    nodeSize: 1,
    edgeOpacity: 1,
    background: BG,
});

check('renderer initializes', await renderer.init());

device.pushErrorScope('validation');
renderer.renderFrame(16);
await device.queue.onSubmittedWorkDone();
const initErr = await device.popErrorScope();
check('first frame has no validation errors', initErr === null, initErr?.message);

// Frame timing (where the GPU supports timestamp queries)
if (device.features.has('timestamp-query')) {
    await new Promise((r) => setTimeout(r, 50));
    const timed = renderer.renderFrame(24);
    check('render stats have the GPU time', (timed.gpuTime ?? 0) > 0, `${timed.gpuTime?.toFixed(3)} ms`);
} else {
    console.log('  (no timestamp-query on this adapter: gpuTime not checked)');
}

// Edge midpoint is on the edge; node centers are the nodes
const mid = await sample(0, 0);
check('edge is drawn between its nodes', mid[1] > 150 && mid[0] < 30, fmt(mid));
const nodeA = await sample(-0.6, 0);
check('node is drawn with its color', nodeA[0] > 150 && nodeA[2] < 100, fmt(nodeA));
const empty = await sample(0, 0.8);
check('background stays empty', isBackground(empty), fmt(empty));

// -----------------------------------------------------------
// GPU labels. Deno has no Canvas2D: a stand-in draws every glyph as
// a solid block its advance wide (24 px at the atlas size), so a
// label is a bar of text color whose length shows the fitting
// -----------------------------------------------------------

{
    const PAD = 12, CELL = 72, ADVANCE = 24;
    (globalThis as Record<string, unknown>).OffscreenCanvas = class {
        constructor(public width: number, public height: number) {}
        getContext() {
            return {
                font: '', fillStyle: '', textAlign: '', textBaseline: '',
                measureText: () => ({ width: ADVANCE }),
                clearRect() {}, fillText() {},
                getImageData: (_x: number, _y: number, w: number, h: number) => {
                    const data = new Uint8ClampedArray(w * h * 4);
                    for (let y = 18; y < CELL - 18; y++) {
                        for (let x = PAD; x < PAD + ADVANCE; x++) data[(y * w + x) * 4 + 3] = 255;
                    }
                    return { data };
                },
            };
        }
    };
    device.pushErrorScope('validation');
    const c = graph.addNode({ tag: 'n', x: 0, y: 0.5, size: 30, color: '#ffffff' });
    graph.setNodeProperties(c, { name: 'WW' });
    renderer.setLabelOptions({ gpu: true });
    renderer.renderFrame(30);
    const [cx, cy] = toPixel(0, 0.5);
    const at = (dx: number, dy: number) => readPixel(cx + dx, cy + dy);
    const dark = (p: number[]) => p[0] < 100 && p[1] < 100 && p[2] < 100;
    const white = (p: number[]) => p[0] > 200 && p[1] > 200 && p[2] > 200;
    // r = 30 × 0.01 × 128 = 38.4 px: inside, font 10.75 px (× 0.224), "WW": 10.75 px wide
    const middle = await at(0, 0), above = await at(0, -15), aside = await at(9, 0);
    check('GPU label: dark text on a light node, centered', dark(middle) && white(above) && white(aside),
        `${fmt(middle)} / above ${fmt(above)} / aside ${fmt(aside)}`);

    // 20 glyphs (107 px) don't fit 1.6 r (61 px): 10 + an ellipsis (59 px)
    graph.setNodeProperties(c, { name: 'W'.repeat(20) });
    renderer.renderFrame(31);
    const inBar = await at(26, 0), pastBar = await at(33, 0);
    check('GPU label: cut and ellipsized to fit', dark(inBar) && white(pastBar), `${fmt(inBar)} / ${fmt(pastBar)}`);

    // Small (r < 16 px): no label
    graph.setNodeSize(c, 10);
    renderer.renderFrame(32);
    const small = await at(0, 0);
    check('GPU label: none on small nodes', white(small), fmt(small));

    // Edge labels: the a → b edge's "link" (4 glyphs: 14 px at the 7 px
    // minimum font) centered 8 px above the line's middle, in the edge
    // label color; only while some node is 16+ px (c, back to 38 px)
    const edgeAt = (dx: number, dy: number) => readPixel(SIZE / 2 + dx, SIZE / 2 + dy);
    const gray = (p: number[]) => p[0] > 90 && p[0] < 180 && p[2] > p[1];
    const gated = await edgeAt(0, -8);
    graph.setNodeSize(c, 30);
    renderer.renderFrame(34);
    const label = await edgeAt(0, -8), beyond = await edgeAt(10, -8), line = await edgeAt(0, 0);
    check('GPU edge label: above the middle of its edge', gray(label) && isBackground(beyond) && line[1] > 150,
        `${fmt(label)} / beyond ${fmt(beyond)} / line ${fmt(line)}`);
    check('GPU edge label: none while every node is small', isBackground(gated), fmt(gated));

    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('GPU labels have no validation errors', err === null, err?.message);
    renderer.setLabelOptions({ gpu: false });
    graph.removeNode(c);
    renderer.renderFrame(33);
}

// -----------------------------------------------------------
// Moving a node: the edge must follow it (positions on the GPU)
// -----------------------------------------------------------

graph.setNodePosition(a, -0.6, 0.6);
graph.setNodePosition(b, 0.6, 0.6);
renderer.renderFrame(32);

const oldMid = await sample(0, 0);
check('edge left its old position', isBackground(oldMid), fmt(oldMid));
const newMid = await sample(0, 0.6);
check('edge follows moved nodes', newMid[1] > 150, fmt(newMid));
// Same thin line, different sub-pixel position: same brightness
check('thin edges keep their brightness when moving', Math.abs(newMid[1] - mid[1]) < 40, `${mid[1]} vs ${newMid[1]}`);

// -----------------------------------------------------------
// Removing the edge hides it; adding many nodes/edges works
// -----------------------------------------------------------

// A fixed edge width: the line gets about that many pixels thick
renderer.setEdgeWidth(9);
renderer.renderFrame(40);
{
    const [x, y] = toPixel(0, 0.6);
    let thick = 0;
    for (let dy = -10; dy <= 10; dy++) if ((await readPixel(x, y + dy))[1] > 128) thick++;
    check('edgeWidth sets the drawn width', thick >= 8 && thick <= 10, `${thick}px`);
}
renderer.setEdgeWidth(0);

// A selected edge is drawn wider than a normal one
{
    const [x, y] = toPixel(0, 0.6);
    const thickness = async () => {
        let t = 0;
        for (let dy = -10; dy <= 10; dy++) if ((await readPixel(x, y + dy))[1] > 128) t++;
        return t;
    };
    renderer.renderFrame(42);
    const normal = await thickness();
    renderer.setEdgeSelection(e, true);
    renderer.renderFrame(44);
    const selected = await thickness();
    renderer.setEdgeSelection(e, false);
    check('selected edges are drawn wider', selected >= normal * 2, `${normal}px → ${selected}px`);
}

graph.removeEdge(e);
renderer.renderFrame(48);
const gone = await sample(0, 0.6);
check('removed edge is not drawn', isBackground(gone), fmt(gone));

// -----------------------------------------------------------
// Arrowheads: at the target's circle, wider than the line
// -----------------------------------------------------------

{
    const arrowed = graph.addEdge({ tag: 'link', source: a, target: b });
    graph.edgeColors.set([0, 1, 0], arrowed * 3);
    graph.invalidateEdges();
    // Node b at (0.6, 0.6), radius 0.06: the tip is at x = 0.54; 3px
    // off the line, 7px before the tip, is inside the arrowhead only
    const [x, y] = toPixel(0.54 - 7 / 128, 0.6);
    renderer.renderFrame(46);
    const plain = await readPixel(x, y - 3);
    device.pushErrorScope('validation');
    renderer.setArrows(true);
    renderer.renderFrame(47);
    const arrow = await readPixel(x, y - 3);
    const beyond = await readPixel(...toPixel(0.6, 0.6 + 0.08));
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('arrowheads have no validation errors', err === null, err?.message);
    check('arrowheads are drawn at the target', isBackground(plain) && arrow[1] > 150, `${fmt(plain)} → ${fmt(arrow)}`);
    check('nothing past the target', isBackground(beyond), fmt(beyond));
    renderer.setArrows(false);
    graph.removeEdge(arrowed);
}

// -----------------------------------------------------------
// Edge styles: own width, opacity, dashes
// -----------------------------------------------------------

{
    device.pushErrorScope('validation');
    const styled = graph.addEdge({ tag: 'link', source: a, target: b, width: 10 });
    graph.edgeColors.set([0, 1, 0], styled * 3);
    graph.invalidateEdges();
    renderer.renderFrame(45);
    const [x, y] = toPixel(0, 0.6);
    const thick = async () => {
        let t = 0;
        for (let dy = -10; dy <= 10; dy++) if ((await readPixel(x, y + dy))[1] > 128) t++;
        return t;
    };
    const width = await thick();
    check('edges take their own width', width >= 9 && width <= 11, `${width}px`);

    graph.setEdgeStyle(styled, { opacity: 0.5 });
    renderer.renderFrame(45);
    const half = await readPixel(x, y);
    check('edges take their own opacity', half[1] > 100 && half[1] < 160, fmt(half));

    // Dashed: along the line, some pixels on, some off (10px wide → 20px dashes, 10 off... ×2 u)
    graph.setEdgeStyle(styled, { opacity: 1, dash: 'dashed' });
    renderer.renderFrame(45);
    let on = 0, off = 0;
    for (let px = x - 60; px < x + 60; px++) {
        if ((await readPixel(px, y))[1] > 128) on++; else off++;
    }
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('dashed edges have gaps', on > 50 && off > 30, `${on} on, ${off} off over 120px`);
    check('edge styles have no validation errors', err === null, err?.message);
    graph.removeEdge(styled);
}

// -----------------------------------------------------------
// Parallel edges curve apart, self-loops loop
// -----------------------------------------------------------

{
    device.pushErrorScope('validation');
    const green = (id: number) => graph.edgeColors.set([0, 1, 0], id * 3);
    const there = graph.addEdge({ tag: 'link', source: a, target: b });
    const back = graph.addEdge({ tag: 'link', source: b, target: a }); // lane 1: bulges up by 0.18
    const loop = graph.addEdge({ tag: 'link', source: a, target: a });
    [there, back, loop].forEach(green);
    graph.invalidateEdges();
    renderer.renderFrame(50);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('curves have no validation errors', err === null, err?.message);

    const straight = await sample(0, 0.6);
    const curve = await sample(0, 0.78);
    const between = await sample(0, 0.69);
    check('the first edge of a pair stays straight', straight[1] > 150, fmt(straight));
    check('the second one curves around it', curve[1] > 150 && isBackground(between), `${fmt(curve)}, between ${fmt(between)}`);
    // Node radius 0.06: the loop's far side is 0.11 out, up-right
    const far = 0.06 + 0.0144 + 0.036;
    const loopPx = await sample(-0.6 + far * Math.SQRT1_2, 0.6 + far * Math.SQRT1_2);
    const opposite = await sample(-0.6 - far * Math.SQRT1_2, 0.6 - far * Math.SQRT1_2);
    check('self-loops are drawn next to their node', loopPx[1] > 100 && isBackground(opposite), `${fmt(loopPx)}, opposite ${fmt(opposite)}`);

    // Curves and loops with arrowheads
    device.pushErrorScope('validation');
    renderer.setArrows(true);
    renderer.renderFrame(51);
    await device.queue.onSubmittedWorkDone();
    const arrowErr = await device.popErrorScope();
    check('curved arrowheads have no validation errors', arrowErr === null, arrowErr?.message);
    renderer.setArrows(false);

    graph.removeEdge(there);
    graph.removeEdge(back);
    graph.removeEdge(loop);
    renderer.renderFrame(52);
    const curveGone = await sample(0, 0.78);
    check('removed curves are not drawn', isBackground(curveGone), fmt(curveGone));
}

// Highlight: the rest fades; hovered nodes get a ring
{
    device.pushErrorScope('validation');
    renderer.setHighlight([b], []);
    renderer.setHovered(b);
    renderer.renderFrame(53);
    const dimmed = await sample(-0.6, 0.6);
    const lit = await sample(0.6, 0.6);
    renderer.setHighlight([], []);
    renderer.setHovered(-1);
    renderer.renderFrame(54);
    const back = await sample(-0.6, 0.6);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('highlighting fades the rest', dimmed[0] > 10 && dimmed[0] < 80 && lit[2] > 150 && back[0] > 150,
        `${fmt(dimmed)}, highlighted ${fmt(lit)}, after ${fmt(back)}`);
    check('hover & highlight have no validation errors', err === null, err?.message);
}

// Zoomed far out, nodes stay visible dots (minNodeSize: 1.5 px radius)
{
    const camera = renderer.getCamera();
    const before = camera.getState();
    camera.setPosition(-0.6, 0.6);
    camera.setZoom(0.01); // 0.06 world radius: 0.008 px, unclamped
    renderer.renderFrame(56);
    const dot = await readPixel(SIZE / 2, SIZE / 2);
    renderer.setNodeSizeLimits(0, 0);
    renderer.renderFrame(57);
    const gone = await readPixel(SIZE / 2, SIZE / 2);
    renderer.setNodeSizeLimits(1.5, 0);
    check('zoomed out, nodes keep a minimum size', dot[0] > 100 && gone[0] < 60, `${fmt(dot)}; without the minimum ${fmt(gone)}`);
    // ...and a maximum
    camera.setZoom(50);
    renderer.setNodeSizeLimits(1.5, 4);
    renderer.renderFrame(58);
    const near = await readPixel(SIZE / 2 + 2, SIZE / 2);
    const far = await readPixel(SIZE / 2 + 8, SIZE / 2);
    renderer.setNodeSizeLimits(1.5, 0);
    check('maxNodeSize caps the on-screen size', near[0] > 100 && isBackground(far), `${fmt(near)} at 2px, ${fmt(far)} at 8px`);
    camera.setPosition(before.x, before.y);
    camera.setZoom(before.zoom);
}

// Shapes and borders
{
    device.pushErrorScope('validation');
    // Node a at (-0.6, 0.6), made radius 0.3 world (38 px): a point in
    // the square's corner is outside the circle
    graph.setNodeSize(a, 30);
    const corner = toPixel(-0.6 + 0.24, 0.6 + 0.24);
    renderer.renderFrame(59);
    const circleCorner = await readPixel(...corner);
    graph.setNodeStyle(a, { shape: 'square' });
    renderer.renderFrame(60);
    const squareCorner = await readPixel(...corner);
    check('nodes take their shape', isBackground(circleCorner) && squareCorner[0] > 150, `${fmt(circleCorner)} → ${fmt(squareCorner)}`);
    graph.setNodeSize(a, 6);
    graph.setNodeStyle(a, { shape: null, borderWidth: 3, borderColor: '#00ff00' });
    renderer.renderFrame(61);
    const [cx, cy] = toPixel(-0.6, 0.6);
    const rim = await readPixel(cx + 6, cy);
    const middle = await readPixel(cx, cy);
    graph.setNodeStyle(a, { borderWidth: null, borderColor: null });
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('nodes take their border', rim[1] > 150 && middle[0] > 150 && middle[1] < 60, `rim ${fmt(rim)}, middle ${fmt(middle)}`);
    check('node styles have no validation errors', err === null, err?.message);
}

// Culling: the same picture, drawing only what's on screen
{
    const r = renderer as unknown as { culling: boolean | 'auto'; indirect: GPUBuffer };
    const looped = graph.addEdge({ tag: 'link', source: a, target: b });
    const curved = graph.addEdge({ tag: 'link', source: b, target: a });
    graph.edgeColors.set([0, 1, 0], looped * 3);
    graph.edgeColors.set([0, 1, 0], curved * 3);
    graph.invalidateEdges();
    renderer.renderFrame(62);
    const plain = [await sample(-0.6, 0.6), await sample(0, 0.6), await sample(0, 0.78)];
    device.pushErrorScope('validation');
    r.culling = true;
    renderer.renderFrame(63);
    const culled = [await sample(-0.6, 0.6), await sample(0, 0.6), await sample(0, 0.78)];
    check('culling draws the same', culled.every((c, i) => fmt(c) === fmt(plain[i])), `${culled.map(fmt).join(' ')} vs ${plain.map(fmt).join(' ')}`);

    // Node a off screen (left), b on it: one node, one straight edge, one curve kept
    const camera = renderer.getCamera();
    camera.setPosition(1.5, 0.6);
    renderer.renderFrame(64);
    const read = device.createBuffer({ size: 768, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(r.indirect, 0, read, 0, 768);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const args = new Uint32Array(read.getMappedRange().slice(0));
    read.unmap();
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('culling keeps what is on screen', args[1] === 1 && args[65] === 1 && args[129] === 1,
        `nodes ${args[1]}, edges ${args[65]}, curves ${args[129]}`);
    check('culling has no validation errors', err === null, err?.message);

    // Many nodes: the visible list is in id order (stable stacking), and
    // has exactly the ones on screen
    const extra: number[] = [];
    for (let i = 0; i < 2000; i++) {
        extra.push(graph.addNode({ tag: 'c', x: ((i * 37) % 200) / 40 - 1, y: ((i * 91) % 160) / 40 - 1, size: 1 }));
    }
    camera.setPosition(1, 0.5);
    renderer.renderFrame(65);
    const vis = r as unknown as { visibleNodeList: GPUBuffer };
    const bytes = 4 * graph.nodeSlots;
    const readList = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const readArgs = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc2 = device.createCommandEncoder();
    enc2.copyBufferToBuffer(vis.visibleNodeList, 0, readList, 0, bytes);
    enc2.copyBufferToBuffer(r.indirect, 0, readArgs, 0, 16);
    device.queue.submit([enc2.finish()]);
    await readList.mapAsync(GPUMapMode.READ);
    await readArgs.mapAsync(GPUMapMode.READ);
    const kept = new Uint32Array(readArgs.getMappedRange().slice(0))[1];
    const list = new Uint32Array(readList.getMappedRange().slice(0)).subarray(0, kept);
    let ordered = true;
    for (let i = 1; i < list.length; i++) if (list[i] <= list[i - 1]) ordered = false;
    // CPU, the pass's own rule: the node's box (radius, min 1.5 px, × 1.15
    // for the halo, + 2 px) reaches the view grown by the margin (the
    // widest line, at least 4 px, × 2 + 1, + 4: a 10 px edge was styled
    // above); within a pixel of that border it's a toss-up
    let expected = 0, ambiguous = 0;
    const pxPerWorld = SIZE / 2;
    const margin = Math.max(graph.maxEdgeWidth, 4) * 2 + 1 + 4;
    for (let id = 0; id < graph.nodeSlots; id++) {
        if (!graph.isNodeActive(id)) continue;
        const [sx, sy] = camera.worldToScreen(graph.positions[id * 2], graph.positions[id * 2 + 1]);
        const r = Math.max(graph.sizes[id] * 0.01 * pxPerWorld, 1.5) * 1.15 + 2;
        const reach = margin + r;
        const out = Math.max(-reach - sx, sx - SIZE - reach, -reach - sy, sy - SIZE - reach);
        if (Math.abs(out) < 1) ambiguous++;
        else if (out < 0) expected++;
    }
    check('culled list is in id order', ordered && kept > 100, `${kept} kept`);
    check('culled list has the nodes on screen', kept >= expected && kept <= expected + ambiguous, `${kept} vs ${expected} (+${ambiguous} at the border)`);
    for (const id of extra) graph.removeNode(id);
    camera.setPosition(0, 0);
    r.culling = 'auto';
    graph.removeEdge(looped);
    graph.removeEdge(curved);
}

// Edge density: one edge as drawn; many stacked ones compressed, not
// filled in; a selected one still solid
{
    const r = renderer as unknown as { edgeDensity: boolean | 'auto' };
    renderer.setEdgeOpacity(0.2);
    const lone = graph.addEdge({ tag: 'link', source: a, target: b });
    graph.edgeColors.set([0, 1, 0], lone * 3);
    const ends: number[] = [];
    const stack: number[] = [];
    for (let i = 0; i < 40; i++) {
        const c = graph.addNode({ tag: 'd', x: -0.5, y: -0.5, size: 0.5 });
        const d = graph.addNode({ tag: 'd', x: 0.5, y: -0.5, size: 0.5 });
        ends.push(c, d);
        const id = graph.addEdge({ tag: 'link', source: c, target: d });
        graph.edgeColors.set([0, 1, 0], id * 3);
        stack.push(id);
    }
    graph.invalidateEdges();
    const look = async (t: number) => {
        renderer.renderFrame(t);
        return [(await sample(0, 0.6))[1], (await sample(0, -0.5))[1]];
    };
    const [lonePlain, stackPlain] = await look(66);
    device.pushErrorScope('validation');
    r.edgeDensity = true;
    const [loneDense, stackDense] = await look(67);
    renderer.setEdgeSelection(stack[7], true);
    const [, selectedDense] = await look(68);
    const hue = await sample(0, -0.5);
    renderer.setEdgeSelection(stack[7], false);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('edge density: one edge looks as drawn', Math.abs(loneDense - lonePlain) <= 8, `${lonePlain} vs ${loneDense}`);
    check('edge density: stacked edges are compressed, not filled in',
        stackPlain > 240 && stackDense < stackPlain - 40 && stackDense > loneDense + 40, `plain ${stackPlain}, density ${stackDense}, one ${loneDense}`);
    check('edge density: selected edges stay solid', selectedDense > 240 && hue[0] < 40 && hue[2] < 40, fmt(hue));
    check('edge density has no validation errors', err === null, err?.message);
    r.edgeDensity = false;
    renderer.setEdgeOpacity(1);
    for (const id of ends) graph.removeNode(id);
    graph.removeEdge(lone);
}

// GPU picking: exactly what's drawn
{
    device.pushErrorScope('validation');
    const straight = graph.addEdge({ tag: 'link', source: a, target: b });
    const back = graph.addEdge({ tag: 'link', source: b, target: a });   // curves up by 0.18
    const loop = graph.addEdge({ tag: 'link', source: b, target: b });
    graph.invalidateEdges();
    renderer.renderFrame(70);
    const at = (wx: number, wy: number) => renderer.pick(...toPixel(wx, wy));
    const name = (hit: { type: string; slot: number } | null) => hit ? `${hit.type} ${hit.slot}` : 'nothing';
    const hits = [
        await at(-0.6, 0.6),          // node a
        await at(0, 0.6),             // the straight edge
        await at(0, 0.78),            // the curve's middle
        await at(0, 0.69),            // between them
        await at(0.6 + 0.0744 * Math.SQRT1_2 + 0.036 * Math.SQRT1_2, 0.6 + 0.0744 * Math.SQRT1_2 + 0.036 * Math.SQRT1_2), // the loop
    ];
    check('picks nodes and edges as drawn', name(hits[0]) === `node ${a}` && name(hits[1]) === `edge ${straight}` &&
        name(hits[2]) === `edge ${back}` && hits[3] === null && name(hits[4]) === `edge ${loop}`,
        hits.map(name).join(', '));
    // Hidden things can't be picked
    graph.setNodeHidden(a, true);
    const hidden = await at(-0.6, 0.6);
    graph.setNodeHidden(a, false);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check("doesn't pick hidden nodes", hidden === null, name(hidden));
    check('picking has no validation errors', err === null, err?.message);
    for (const e of [straight, back, loop]) graph.removeEdge(e);
}

// GPU queries: bounds and box, from the GPU's positions
{
    device.pushErrorScope('validation');
    const r2 = renderer as unknown as {
        nodeBounds(): Promise<[number, number, number, number] | null>;
        nodesInBox(a: number, b: number, c: number, d: number): Promise<number[]>;
    };
    const bounds = await r2.nodeBounds();
    let cpu = [Infinity, Infinity, -Infinity, -Infinity];
    const scale = renderer.getNodeScale() * 0.01;
    for (let id = 0; id < graph.nodeSlots; id++) {
        if (!graph.isNodeVisible(id)) continue;
        const x = graph.positions[id * 2], y = graph.positions[id * 2 + 1], rr = graph.sizes[id] * scale;
        cpu = [Math.min(cpu[0], x - rr), Math.min(cpu[1], y - rr), Math.max(cpu[2], x + rr), Math.max(cpu[3], y + rr)];
    }
    const same = bounds !== null && bounds.every((v, i) => Math.abs(v - cpu[i]) < 1e-5);
    check('GPU bounds match the CPU', same, `${bounds?.map((v) => v.toFixed(3))} vs ${cpu.map((v) => v.toFixed(3))}`);
    const box = await r2.nodesInBox(-1, 0, 0, 1);
    const cpuBox: number[] = [];
    for (let id = 0; id < graph.nodeSlots; id++) {
        if (!graph.isNodeVisible(id)) continue;
        const x = graph.positions[id * 2], y = graph.positions[id * 2 + 1];
        if (x >= -1 && x <= 0 && y >= 0 && y <= 1) cpuBox.push(id);
    }
    check('GPU box query matches the CPU', box.join() === cpuBox.join() && box.length > 0, `${box} vs ${cpuBox}`);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('queries have no validation errors', err === null, err?.message);
}

// Hidden nodes aren't drawn (flags buffer), and come back
{
    device.pushErrorScope('validation');
    graph.setNodeHidden(a, true);
    renderer.renderFrame(54);
    const hidden = await sample(-0.6, 0.6);
    graph.setNodeHidden(a, false);
    renderer.renderFrame(55);
    const shown = await sample(-0.6, 0.6);
    await device.queue.onSubmittedWorkDone();
    const err = await device.popErrorScope();
    check('hidden nodes are not drawn', isBackground(hidden) && shown[0] > 150, `${fmt(hidden)} → ${fmt(shown)}`);
    check('node flags have no validation errors', err === null, err?.message);
}

device.pushErrorScope('validation');
for (let i = 0; i < 5000; i++) graph.addNode({ tag: 't', x: Math.random() * 2 - 1, y: Math.random() * 2 - 1 });
for (let i = 0; i < 10000; i++) {
    graph.addEdge({ tag: 'r', source: Math.floor(Math.random() * 5000), target: Math.floor(Math.random() * 5000) });
}
renderer.renderFrame(64);
await device.queue.onSubmittedWorkDone();
const growErr = await device.popErrorScope();
check('growing buffers has no validation errors', growErr === null, growErr?.message);

// -----------------------------------------------------------
// GPU layout writing straight into the renderer's buffer
// -----------------------------------------------------------

const before = graph.positions.slice(0, graph.nodeSlots * 2);
device.pushErrorScope('validation');
const layout = new GPUForceLayout(device, graph, { stepsPerFrame: 2, maxIterations: 100000 }, renderer);
await layout.start();
for (let i = 0; i < 30; i++) {
    await new Promise(r => setTimeout(r, 8));
    if (renderer.isDirty()) renderer.renderFrame(100 + i * 16);
}
// Nodes added while running end up in the shared buffer too
for (let i = 0; i < 300; i++) graph.addNode({ tag: 'late', x: 0, y: 0 });
for (let i = 0; i < 10; i++) {
    await new Promise(r => setTimeout(r, 8));
    if (renderer.isDirty()) renderer.renderFrame(600 + i * 16);
}
layout.stop();
await new Promise(r => setTimeout(r, 100));
await device.queue.onSubmittedWorkDone();
const layoutErr = await device.popErrorScope();
check('GPU layout + render has no validation errors', layoutErr === null, layoutErr?.message);

let moved = 0;
for (let i = 0; i < before.length; i++) if (Math.abs(graph.positions[i] - before[i]) > 1e-4) moved++;
check('GPU layout moved the nodes (CPU copy updated)', moved > before.length * 0.5, `${moved}/${before.length} coords`);

let finite = true;
for (const v of graph.positions.subarray(0, graph.nodeSlots * 2)) if (!Number.isFinite(v)) finite = false;
check('positions stay finite', finite);

// After stop, the renderer draws the CPU positions again: they must match the GPU's
device.pushErrorScope('validation');
graph.setNodePosition(0, 0, 0);
renderer.renderFrame(2000);
await device.queue.onSubmittedWorkDone();
const afterErr = await device.popErrorScope();
check('rendering after the GPU layout has no validation errors', afterErr === null, afterErr?.message);

layout.destroy();

// -----------------------------------------------------------
// Pinned nodes stay put while the rest moves
// -----------------------------------------------------------

{
    const pg = new Graph({ maxNodes: 64, maxEdges: 64 });
    for (let i = 0; i < 20; i++) pg.addNode({ tag: 'n', x: Math.cos(i) * 0.3, y: Math.sin(i) * 0.3 });
    for (let i = 1; i < 20; i++) pg.addEdge({ tag: 'e', source: 0, target: i });
    const start = pg.positions.slice(0, 40);
    device.pushErrorScope('validation');
    const pl = new GPUForceLayout(device, pg, { maxIterations: 1000 });
    pl.pin(0);
    pl.pin(7);
    await pl.step(30);
    const pinErr = await device.popErrorScope();
    check('pinning has no validation errors', pinErr === null, pinErr?.message);
    const still = (i: number) => pg.positions[i * 2] === start[i * 2] && pg.positions[i * 2 + 1] === start[i * 2 + 1];
    check('pinned nodes stay put', still(0) && still(7), `${pg.positions[0]},${pg.positions[1]}`);
    check('unpinned nodes move', !still(3) && !still(12));
    pl.unpin(7);
    await pl.step(30);
    check('unpinned nodes move again', !still(7) && still(0));
    pl.destroy();
}

/** Overlap push (factor on delta) for a pair at distance d, radii summing to rr */
function contact(d: number, rr: number): number {
    return d < rr ? 2 * (rr - d) / d : 0;
}

/** degreeMass: 1 + degree (no self-loops) over 1 + the (lower) median degree, at least 0.25 */
function degreeMasses(g: Graph, n: number): Float64Array {
    const deg = new Float64Array(n);
    for (const id of g.activeEdgeIds()) {
        const a = g.edgeIndices[id * 2], b = g.edgeIndices[id * 2 + 1];
        if (a === b) continue;
        deg[a]++; deg[b]++;
    }
    const median = Float64Array.from(deg).sort()[(n - 1) >> 1];
    return deg.map((d) => Math.max((1 + d) / (1 + median), 0.25));
}

// -----------------------------------------------------------
// Physics: one GPU step vs a plain CPU implementation
// -----------------------------------------------------------
// With velocity starting at 0 and no clamping, one step moves each
// node by exactly F·dt², so the GPU's force per node can be read off
// the position change and compared to the reference.

{
    const N = 400;
    const P = { G: -0.25, L: 0.2, K: 0.06, C: 0.012, dt: 0.1, R: 0.02 };
    const pg = new Graph({ maxNodes: N, maxEdges: 1000 });
    let seed = 7;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
    for (let i = 0; i < N; i++) pg.addNode({ tag: 'n', x: rand() * 2 - 1, y: rand() * 2 - 1 });
    pg.setNodePosition(N - 1, pg.positions[(N - 2) * 2], pg.positions[(N - 2) * 2 + 1]); // coincident pair
    for (let i = 1; i <= 150; i++) pg.addEdge({ tag: 'hub', source: 0, target: i }); // hub
    for (let i = 0; i < 300; i++) {
        pg.addEdge({ tag: 'r', source: Math.floor(rand() * N), target: Math.floor(rand() * N) });
    }
    pg.addEdge({ tag: 'loop', source: 5, target: 5 });                  // self-loop (ignored)
    const removed = pg.addEdge({ tag: 'gone', source: 3, target: 4 });
    pg.removeEdge(removed);
    // Weighted springs: stiffness × weight (0 = none, capped at 50)
    let k = 0;
    for (const id of pg.activeEdgeIds()) pg.setEdgeWeight(id, [1, 2.5, 0.3, 0, 80][k++ % 5]);
    const factor = (id: number) => Math.min(Math.max(pg.edgeWeights[id], 0), 50);
    const mass = degreeMasses(pg, N);

    const x0 = Array.from(pg.positions.subarray(0, N * 2));

    // CPU reference (same formulas as the shader)
    const ref = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) {
        let fx = 0, fy = 0;
        for (let j = 0; j < N; j++) {
            if (j === i) continue;
            const dx = x0[i * 2] - x0[j * 2], dy = x0[i * 2 + 1] - x0[j * 2 + 1];
            const d = Math.hypot(dx, dy);
            if (d < 0.0001) continue; // coincident: direction is arbitrary, checked separately
            const mag = P.G * mass[j] / (d * d);
            fx -= (dx / d) * mag;
            fy -= (dy / d) * mag;
            const c = contact(d, (pg.sizes[i] + pg.sizes[j]) * P.R) / mass[i];
            fx += dx * c;
            fy += dy * c;
        }
        const dc = Math.max(Math.hypot(x0[i * 2], x0[i * 2 + 1]), 0.0001);
        fx += -x0[i * 2] * (P.C / dc);
        fy += -x0[i * 2 + 1] * (P.C / dc);
        ref[i * 2] = fx;
        ref[i * 2 + 1] = fy;
    }
    for (const id of pg.activeEdgeIds()) {
        const a = pg.edgeIndices[id * 2], b = pg.edgeIndices[id * 2 + 1];
        if (a === b) continue;
        const dx = x0[a * 2] - x0[b * 2], dy = x0[a * 2 + 1] - x0[b * 2 + 1];
        const d = Math.max(Math.hypot(dx, dy), 0.0001);
        const sf = P.K * factor(id) * (P.L - d) / d;
        ref[a * 2] += dx * sf / mass[a]; ref[a * 2 + 1] += dy * sf / mass[a];
        ref[b * 2] -= dx * sf / mass[b]; ref[b * 2 + 1] -= dy * sf / mass[b];
    }

    device.pushErrorScope('validation');
    const physics = new GPUForceLayout(device, pg, {
        gravitationalConstant: P.G, springLength: P.L, springConstant: P.K,
        centralGravity: P.C, damping: 0, timestep: P.dt, maxVelocity: 1e9, radiusScale: P.R,
    });
    await physics.step(1);
    const physicsErr = await device.popErrorScope();
    check('GPU physics step has no validation errors', physicsErr === null, physicsErr?.message);

    const gpuForce = (i: number, k: number) => (pg.positions[i * 2 + k] - x0[i * 2 + k]) / (P.dt * P.dt);
    let worst = 0, worstId = -1;
    for (let i = 0; i < N; i++) {
        if (i === N - 2 || i === N - 1) continue; // coincident pair: has an extra push
        const err = Math.hypot(gpuForce(i, 0) - ref[i * 2], gpuForce(i, 1) - ref[i * 2 + 1]);
        const rel = err / Math.max(1e-3, Math.hypot(ref[i * 2], ref[i * 2 + 1]));
        if (rel > worst) { worst = rel; worstId = i; }
    }
    check('GPU forces match the CPU reference', worst < 0.02, `worst relative error ${(worst * 100).toFixed(2)}% at node ${worstId}`);

    // The hub's spring forces must all arrive (no lost updates)
    const hubSprings = (() => {
        let fx = 0, fy = 0;
        for (let i = 1; i <= 150; i++) {
            const dx = x0[0] - x0[i * 2], dy = x0[1] - x0[i * 2 + 1];
            const d = Math.max(Math.hypot(dx, dy), 0.0001);
            const sf = P.K * factor(i - 1) * (P.L - d) / d;
            fx += dx * sf; fy += dy * sf;
        }
        return Math.hypot(fx, fy);
    })();
    const hubErr = Math.hypot(gpuForce(0, 0) - ref[0], gpuForce(0, 1) - ref[1]) / Math.hypot(ref[0], ref[1]);
    check('the hub gets all 150 spring forces', hubErr < 0.02, `error ${(hubErr * 100).toFixed(2)}%, spring total ${hubSprings.toFixed(3)}`);

    const pair = Math.hypot(
        pg.positions[(N - 2) * 2] - pg.positions[(N - 1) * 2],
        pg.positions[(N - 2) * 2 + 1] - pg.positions[(N - 1) * 2 + 1],
    );
    check('coincident nodes are pushed apart', pair > 0 && Number.isFinite(pair), `distance ${pair.toExponential(2)}`);
    physics.destroy();
}

// -----------------------------------------------------------
// Grid-approximated repulsion (large graphs) vs exact reference
// -----------------------------------------------------------

{
    const N = 20000;
    const P = { G: -0.25, L: 0.2, K: 0.06, C: 0.012, dt: 0.1, R: 0.001 };
    const pg = new Graph({ maxNodes: N, maxEdges: N });
    let seed = 99;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
    for (let i = 0; i < N; i++) pg.addNode({ tag: 'n', x: rand() * 2 - 1, y: rand() * 2 - 1 });
    for (let i = 0; i < N; i++) {
        pg.addEdge({ tag: 'r', source: Math.floor(rand() * N), target: Math.floor(rand() * N) });
    }
    const x0 = Float64Array.from(pg.positions.subarray(0, N * 2));
    const mass = degreeMasses(pg, N);

    // Exact reference: O(n²) repulsion + springs + gravity
    const ref = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) {
        const xi = x0[i * 2], yi = x0[i * 2 + 1];
        let fx = 0, fy = 0;
        for (let j = 0; j < N; j++) {
            if (j === i) continue;
            const dx = xi - x0[j * 2], dy = yi - x0[j * 2 + 1];
            const d2 = dx * dx + dy * dy;
            if (d2 < 1e-8) continue;
            const d = Math.sqrt(d2);
            const mag = P.G * mass[j] / d2;
            fx -= (dx / d) * mag;
            fy -= (dy / d) * mag;
            const c = contact(d, (pg.sizes[i] + pg.sizes[j]) * P.R) / mass[i];
            fx += dx * c;
            fy += dy * c;
        }
        const dc = Math.max(Math.hypot(xi, yi), 0.0001);
        ref[i * 2] = fx - xi * (P.C / dc);
        ref[i * 2 + 1] = fy - yi * (P.C / dc);
    }
    for (const id of pg.activeEdgeIds()) {
        const a = pg.edgeIndices[id * 2], b = pg.edgeIndices[id * 2 + 1];
        if (a === b) continue;
        const dx = x0[a * 2] - x0[b * 2], dy = x0[a * 2 + 1] - x0[b * 2 + 1];
        const d = Math.max(Math.hypot(dx, dy), 0.0001);
        const sf = P.K * (P.L - d) / d;
        ref[a * 2] += dx * sf / mass[a]; ref[a * 2 + 1] += dy * sf / mass[a];
        ref[b * 2] -= dx * sf / mass[b]; ref[b * 2 + 1] -= dy * sf / mass[b];
    }

    device.pushErrorScope('validation');
    const approx = new GPUForceLayout(device, pg, {
        gravitationalConstant: P.G, springLength: P.L, springConstant: P.K,
        centralGravity: P.C, damping: 0, timestep: P.dt, maxVelocity: 1e9, radiusScale: P.R,
        approximateRepulsion: 'grid',
    });
    await approx.step(1);
    const gridErr = await device.popErrorScope();
    check('grid repulsion has no validation errors', gridErr === null, gridErr?.message);

    // Error relative to the typical force (plain relative error blows up
    // where forces nearly cancel)
    let meanForce = 0;
    for (let i = 0; i < N; i++) meanForce += Math.hypot(ref[i * 2], ref[i * 2 + 1]);
    meanForce /= N;
    const errors: number[] = [];
    for (let i = 0; i < N; i++) {
        const gx = (pg.positions[i * 2] - x0[i * 2]) / (P.dt * P.dt);
        const gy = (pg.positions[i * 2 + 1] - x0[i * 2 + 1]) / (P.dt * P.dt);
        errors.push(Math.hypot(gx - ref[i * 2], gy - ref[i * 2 + 1]) / meanForce);
    }
    errors.sort((a, b) => a - b);
    const median = errors[Math.floor(N * 0.5)], p99 = errors[Math.floor(N * 0.99)];
    console.log(`  grid error vs exact: median ${(median * 100).toFixed(2)}%, p99 ${(p99 * 100).toFixed(2)}%, max ${(errors[N - 1] * 100).toFixed(2)}% (of the mean force)`);
    check('grid repulsion stays close to exact', median < 0.005 && p99 < 0.01, `median ${(median * 100).toFixed(2)}%, p99 ${(p99 * 100).toFixed(2)}%`);
    approx.destroy();
}

// -----------------------------------------------------------
// Barnes-Hut vs the grid vs exact, on an uneven graph (dense
// clusters + a sparse periphery, like real data)
// -----------------------------------------------------------

{
    const N = 20000;
    const P = { G: -0.25, L: 0.2, K: 0.06, C: 0.012, dt: 0.1, R: 0.001 };
    let seed = 4242;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 4294967296);
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());
    const centers = [[-0.6, -0.4, 0.03], [0.5, 0.3, 0.06], [0.1, -0.7, 0.015], [-0.3, 0.6, 0.1]];
    const build = () => {
        const pg = new Graph({ maxNodes: N, maxEdges: N });
        seed = 4242;
        for (let i = 0; i < N; i++) {
            if (i % 10 === 0) {
                pg.addNode({ tag: 'n', x: rand() * 4 - 2, y: rand() * 4 - 2 });   // periphery
            } else {
                const [cx, cy, s] = centers[i % centers.length];
                pg.addNode({ tag: 'n', x: cx + gauss() * s, y: cy + gauss() * s });
            }
        }
        for (let i = 0; i < N; i++) pg.addEdge({ tag: 'r', source: Math.floor(rand() * N), target: Math.floor(rand() * N) });
        return pg;
    };
    const base = build();
    const x0 = Float64Array.from(base.positions.subarray(0, N * 2));
    const mass = degreeMasses(base, N);

    // Exact repulsion only (springs, gravity and overlaps are the same in every mode)
    const ref = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) {
        const xi = x0[i * 2], yi = x0[i * 2 + 1];
        let fx = 0, fy = 0;
        for (let j = 0; j < N; j++) {
            if (j === i) continue;
            const dx = xi - x0[j * 2], dy = yi - x0[j * 2 + 1];
            const d2 = dx * dx + dy * dy;
            if (d2 < 1e-8) continue;
            const d = Math.sqrt(d2);
            const mag = P.G * mass[j] / d2;
            fx -= (dx / d) * mag;
            fy -= (dy / d) * mag;
        }
        ref[i * 2] = fx;
        ref[i * 2 + 1] = fy;
    }
    let meanForce = 0;
    for (let i = 0; i < N; i++) meanForce += Math.hypot(ref[i * 2], ref[i * 2 + 1]);
    meanForce /= N;

    // The GPU's repulsion alone: its step, minus a step with no repulsion
    const stepOf = async (mode: boolean | 'tree' | 'grid', G: number) => {
        const pg = build();
        const layout = new GPUForceLayout(device, pg, {
            gravitationalConstant: G, springLength: P.L, springConstant: P.K,
            centralGravity: P.C, damping: 0, timestep: P.dt, maxVelocity: 1e9, radiusScale: 0,
            approximateRepulsion: mode,
        });
        await layout.step(1);
        layout.destroy();
        return Float64Array.from(pg.positions.subarray(0, N * 2));
    };
    device.pushErrorScope('validation');
    const none = await stepOf('tree', 0);
    const errorsOf = async (mode: 'tree' | 'grid') => {
        const after = await stepOf(mode, P.G);
        const errors: number[] = [];
        for (let i = 0; i < N; i++) {
            const gx = (after[i * 2] - none[i * 2]) / (P.dt * P.dt);
            const gy = (after[i * 2 + 1] - none[i * 2 + 1]) / (P.dt * P.dt);
            errors.push(Math.hypot(gx - ref[i * 2], gy - ref[i * 2 + 1]) / meanForce);
        }
        errors.sort((a, b) => a - b);
        return { median: errors[Math.floor(N * 0.5)], p99: errors[Math.floor(N * 0.99)], max: errors[N - 1] };
    };
    const tree = await errorsOf('tree');
    const grid = await errorsOf('grid');
    await device.queue.onSubmittedWorkDone();
    const treeErr = await device.popErrorScope();
    const pct = (e: { median: number; p99: number; max: number }) =>
        `median ${(e.median * 100).toFixed(2)}%, p99 ${(e.p99 * 100).toFixed(2)}%, max ${(e.max * 100).toFixed(2)}%`;
    console.log(`  uneven graph, error vs exact (of the mean force): tree ${pct(tree)}; grid ${pct(grid)}`);
    check('Barnes-Hut has no validation errors', treeErr === null, treeErr?.message);
    check('Barnes-Hut stays close to exact on uneven graphs', tree.median < 0.01 && tree.p99 < 0.05, pct(tree));
}

// Destroys the device too, so it goes last
renderer.destroy();

console.log(failures === 0 ? '\nGPU smoke test passed' : `\n${failures} check(s) failed`);
Deno.exit(failures === 0 ? 0 : 1);
