// ============================================================
// graphGPU - e2e fixture
// ============================================================
// A known scene for the browser tests: three nodes with fixed
// positions and colors, two edges, no layout. Exposes the
// instance and an event log on window.
// ============================================================

import { GraphGPU } from '../../src/index';

declare global {
    interface Window {
        g: GraphGPU;
        ready: Promise<boolean>;
        unavailable: boolean;
        events: { type: string; id?: number }[];
        /** Screen (CSS px) position of a node */
        toScreen(id: number): [number, number];
    }
}

const canvas = document.getElementById('c') as HTMLCanvasElement;

window.unavailable = false;
window.events = [];

// ?renderer=webgl: the WebGL2 backend (the same tests run on both)
const backend = new URLSearchParams(location.search).get('renderer') as 'webgpu' | 'webgl' | null;

const g = new GraphGPU({
    canvas,
    renderer: backend ?? 'auto',
    pixelRatio: 1,
    background: [0, 0, 0, 1],
    nodeSize: 4,
    interaction: { hover: true, selection: true, lasso: true },
    onWebGPUUnavailable: () => { window.unavailable = true; },
});

g.put('red', 'Red', {}, { x: -0.5, y: 0, color: '#ff0000' });
g.put('green', 'Green', {}, { x: 0.5, y: 0, color: '#00ff00' });
g.put('blue', 'Blue', {}, { x: 0, y: 0.5, color: '#0000ff' });
g.link(0, 'e', 1);
g.link(1, 'e', 2);

for (const type of ['node:click', 'node:select', 'node:deselect', 'node:dragend', 'canvas:click', 'layout:stop'] as const) {
    g.on(type, (e) => {
        const target = e.target as { id?: number } | null;
        window.events.push({ type, id: target?.id });
    });
}

window.g = g;
window.toScreen = (id: number) => {
    const camera = (g as unknown as { camera: { worldToScreen(x: number, y: number): [number, number] } }).camera;
    const rect = canvas.getBoundingClientRect();
    const [x, y] = camera.worldToScreen(g.positions[id * 2], g.positions[id * 2 + 1]);
    return [rect.left + x, rect.top + y];
};
window.ready = g.init();
