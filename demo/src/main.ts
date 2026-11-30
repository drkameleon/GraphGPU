// ============================================================
// graphGPU Demo — Vue 3 + TypeScript
// ============================================================

import { GraphGPU, parseGraphML, parseGEXF, parseEdgeList, toGraphML } from 'graphgpu';
import type { Node, NodeId, GraphData } from 'graphgpu';

// ============================================================
// Stress test config (URL: ?nodes=100000&edges=300000&layout=gpu|cpu;
// without layout=, the library picks: the GPU for big graphs)
// ============================================================

const params = new URLSearchParams(window.location.search);

function intParam(name: string, fallback: number, max: number): number {
    const v = parseInt(params.get(name) ?? '', 10);
    return Number.isFinite(v) && v > 0 ? Math.min(v, max) : fallback;
}

const STRESS_NODES = intParam('nodes', 500, 2_000_000);
const STRESS = {
    nodes: STRESS_NODES,
    edges: intParam('edges', STRESS_NODES * 3, 10_000_000),
    layout: params.get('layout') === 'gpu' ? 'gpu' as const : params.get('layout') === 'cpu' ? 'cpu' as const : 'auto' as const,
    fromUrl: params.has('nodes') || params.has('edges'),
};

const { createApp, ref, reactive, computed, onMounted } = Vue;

// ── Types ──

interface LegendItem {
    tag: string;
    color: string;
}

interface EditModalState {
    open: boolean;
    nodeId: NodeId | null;
    properties: Record<string, unknown>;
}

interface DeleteModalState {
    open: boolean;
    nodeId: NodeId | null;
    label: string;
}

interface SettingsModalState {
    open: boolean;
    nodeSize: number;
    edgeOpacity: number;
    showLabels: boolean;
    showFps: boolean;
    gravitationalConstant: number;
    springLength: number;
    springConstant: number;
    centralGravity: number;
    damping: number;
    barnesHutTheta: number;
}

// ── Constants ──

const PALETTE_NAMES = ['default', 'vibrant', 'pastel', 'earthy', 'inferno', 'playful', 'viridis', 'rainbow'] as const;

const DEFAULT_SETTINGS: Omit<SettingsModalState, 'open'> = {
    nodeSize: 8,
    edgeOpacity: 0.8,
    showLabels: true,
    showFps: false,
    gravitationalConstant: -0.25,
    springLength: 0.2,
    springConstant: 0.07,
    centralGravity: 0.01,
    damping: 0.14,
    barnesHutTheta: 0.3,
};

const LIGHT_BG: [number, number, number, number] = [0.957, 0.961, 0.969, 1]; // = --bg in style.scss
const DARK_BG: [number, number, number, number] = [0.078, 0.082, 0.106, 1];  // (dark)

// ── Helpers ──

function rgbaToHex(bg: readonly number[]): string {
    return `rgb(${Math.round(bg[0] * 255)},${Math.round(bg[1] * 255)},${Math.round(bg[2] * 255)})`;
}

function getNodeLabel(node: Node): string {
    return (node.properties.name ?? node.properties.title ?? node.tag) as string;
}

// ── App ──

createApp({
    setup() {
        let g: GraphGPU | null = null;

        // State
        const darkMode = ref(false);
        /** Live physics: the layout keeps running, so dragging a node pulls the rest along */
        const physicsOn = ref(true);
        const activePalette = ref('vibrant');
        const nodeCount = ref(0);
        const edgeCount = ref(0);

        // Selection / hover
        const selectedNode = ref<Node | null>(null);
        const selectedNodeId = ref<NodeId | null>(null);
        const selectedNodeColor = ref('#888');
        const hoveredNode = ref<Node | null>(null);
        const hoveredNodeColor = ref('#888');

        // Tooltip
        const tooltipVisible = ref(false);
        const tooltipStyle = ref<Record<string, string>>({});
        const tooltipTag = ref('');
        const tooltipName = ref('');
        const tooltipProps = ref('');
        const tooltipColor = ref('#888');

        // Modals
        const editModal = reactive<EditModalState>({ open: false, nodeId: null, properties: {} });
        const deleteModal = reactive<DeleteModalState>({ open: false, nodeId: null, label: '' });
        const settingsModal = reactive<SettingsModalState>({
            open: false,
            ...DEFAULT_SETTINGS,
        });

        // Legend
        const legendItems = ref<LegendItem[]>([]);
        const tagColorCache: Record<string, string> = {};

        // FPS display
        const fpsDisplay = reactive({ fps: 0, nodes: 0, edges: 0 });
        let fpsInterval: number | null = null;

        // Computed
        const hasSelection = computed(() => selectedNode.value !== null);
        const paletteNames = PALETTE_NAMES;

        // ── Palette / Legend ──

        function refreshLegend(): void {
            if (!g) return;
            const items: LegendItem[] = [];
            const nodeTags = new Set(g.tags());
            for (const [tag, { bg }] of g.getTagColors()) {
                const hex = rgbaToHex(bg);
                tagColorCache[tag] = hex;
                // The node tags of what's loaded (not edge tags), a handful at most
                if (nodeTags.has(tag) && items.length < 10) items.push({ tag, color: hex });
            }
            legendItems.value = items;
        }

        function updateCounts(): void {
            if (!g) return;
            nodeCount.value = g.nodeCount;
            edgeCount.value = g.edgeCount;
        }

        function getPalettePreview(name: string): string {
            return (GraphGPU as any).palettes[name]?.colors?.[0] ?? '#666';
        }

        function switchPalette(name: string): void {
            activePalette.value = name;
            g?.setPalette(name);
            refreshLegend();
        }

        // ── Layout / View ──

        function startPhysics(): void {
            if (!g) return;
            g.startLayout(getPhysicsOpts());
            g.setAnimated(true);
            physicsOn.value = true;
        }

        function stopPhysics(): void {
            if (!g) return;
            g.setAnimated(false);
            g.stopLayout();
            physicsOn.value = false;
        }

        function togglePhysics(): void {
            if (physicsOn.value) stopPhysics();
            else startPhysics();
        }

        function fitView(): void {
            g?.fitView(0.15);
        }

        function arrange(type: 'circular' | 'grid'): void {
            if (!g) return;
            stopPhysics();
            g.applyLayout(type);
            g.fitView(0.15);
        }

        function resetGraph(): void {
            if (!g) return;
            stopPhysics();
            g.resetPositions();
            // Pre-stabilize offscreen
            for (let i = 0; i < 300; i++) {
                g.stepLayout(3);
            }
            g.fitView(0.15);
            startPhysics();
            setTimeout(() => g!.fitView(0.15), 800);
        }

        // ── Theme ──

        function toggleDarkMode(): void {
            darkMode.value = !darkMode.value;
            document.body.classList.toggle('dark', darkMode.value);
            if (g) {
                g.setBackground(darkMode.value ? DARK_BG : LIGHT_BG);
            }
        }

        // ── Node editing ──

        function showEditModal(): void {
            if (!g || selectedNodeId.value === null) return;
            const node = g.what(selectedNodeId.value);
            if (!node) return;
            editModal.nodeId = selectedNodeId.value;
            editModal.properties = { ...node.properties };
            editModal.open = true;
        }

        function saveEdit(): void {
            if (!g || editModal.nodeId === null) return;
            if (!g.update(editModal.nodeId, { properties: editModal.properties })) return;
            const updated = g.what(editModal.nodeId);
            if (updated) selectedNode.value = { ...updated };
            editModal.open = false;
            updateCounts();
        }

        // ── Node deletion ──

        function deleteSelected(): void {
            if (!g || selectedNodeId.value === null) return;
            const node = g.what(selectedNodeId.value);
            if (!node) return;
            deleteModal.nodeId = selectedNodeId.value;
            deleteModal.label = getNodeLabel(node);
            deleteModal.open = true;
        }

        function confirmDelete(): void {
            if (!g || deleteModal.nodeId === null) return;
            g.unput(deleteModal.nodeId);
            selectedNode.value = null;
            selectedNodeId.value = null;
            deleteModal.open = false;
            updateCounts();
        }

        // ── Settings ──

        function getPhysicsOpts() {
            return {
                gravitationalConstant: settingsModal.gravitationalConstant,
                springLength: settingsModal.springLength,
                springConstant: settingsModal.springConstant,
                centralGravity: settingsModal.centralGravity,
                damping: settingsModal.damping,
                barnesHutTheta: settingsModal.barnesHutTheta,
                // Snappier than the library's defaults (0.35, 0.06): bigger
                // steps, faster nodes, for a quick, springy drag
                timestep: 0.45,
                maxVelocity: 0.1,
                maxIterations: 1000,
            };
        }

        function onSettingChange(key: string, event: Event): void {
            const val = parseFloat((event.target as HTMLInputElement).value);
            (settingsModal as any)[key] = val;

            if (!g) return;

            // Appearance — apply immediately
            if (key === 'nodeSize') {
                g.setNodeSize(val);
            } else if (key === 'edgeOpacity') {
                g.setEdgeOpacity(val);
            }

            // Physics — restart layout with new params
            if (['gravitationalConstant', 'springLength', 'springConstant',
                 'centralGravity', 'damping', 'barnesHutTheta'].includes(key)) {
                if (physicsOn.value) startPhysics();
            }
        }

        function onToggleSetting(key: string): void {
            if (key === 'showLabels') {
                settingsModal.showLabels = !settingsModal.showLabels;
                g?.setLabelsVisible(settingsModal.showLabels);
            } else if (key === 'showFps') {
                settingsModal.showFps = !settingsModal.showFps;
                if (settingsModal.showFps) {
                    fpsInterval = window.setInterval(() => {
                        if (!g) return;
                        fpsDisplay.fps = g.getFps();
                        fpsDisplay.nodes = g.nodeCount;
                        fpsDisplay.edges = g.edgeCount;
                    }, 250);
                } else if (fpsInterval !== null) {
                    clearInterval(fpsInterval);
                    fpsInterval = null;
                }
            }
        }

        function resetSettings(): void {
            Object.assign(settingsModal, DEFAULT_SETTINGS);
            if (!g) return;
            g.setNodeSize(DEFAULT_SETTINGS.nodeSize);
            g.setEdgeOpacity(DEFAULT_SETTINGS.edgeOpacity);
            g.setLabelsVisible(DEFAULT_SETTINGS.showLabels);
            if (fpsInterval !== null) {
                clearInterval(fpsInterval);
                fpsInterval = null;
            }
            if (physicsOn.value) startPhysics();
        }

        // ── Data: samples, files, export ──

        const dataMenu = ref(false);
        const toast = ref('');
        let toastTimer = 0;

        function notify(message: string): void {
            toast.value = message;
            clearTimeout(toastTimer);
            toastTimer = window.setTimeout(() => { toast.value = ''; }, 3500);
        }

        /** Lay out what was just loaded: physics for a graph without positions */
        function settle(positioned: boolean): void {
            if (!g) return;
            if (!positioned) {
                // Offscreen first (small graphs), so it doesn't start as a blob
                if (g.nodeCount <= 2000) for (let i = 0; i < 300; i++) g.stepLayout(3);
                startPhysics();
            }
            g.fitView(0.15);
            setTimeout(() => g!.fitView(0.15), 800);
            updateCounts();
            refreshLegend();
        }

        function loadSample(name: 'movies' | 'communities' | 'org'): void {
            if (!g) return;
            dataMenu.value = false;
            stopPhysics();
            g.clear();
            if (name === 'movies') {
                populateGraph(g);
                settle(false);
            } else if (name === 'communities') {
                populateCommunities(g);
                settle(false);
            } else {
                populateOrgChart(g);
                g.applyLayout('radial');
                settle(true);
            }
        }

        function openFile(): void {
            dataMenu.value = false;
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = '.json,.graphml,.xml,.gexf,.csv,.tsv,.txt';
            input.onchange = async () => {
                const file = input.files?.[0];
                if (!file || !g) return;
                try {
                    const text = await file.text();
                    const data = parseAny(file.name, text);
                    stopPhysics();
                    g.fromJSON(data);
                    settle(data.nodes.length > 0 && data.nodes.every((n) => n.x !== undefined && n.y !== undefined));
                    notify(`Loaded ${file.name}: ${data.nodes.length} nodes, ${data.edges.length} edges`);
                } catch (err) {
                    notify(`Couldn't load ${file.name}: ${(err as Error).message.replace(/^graphGPU: /, '')}`);
                }
            };
            input.click();
        }

        async function exportAs(format: 'json' | 'graphml' | 'png'): Promise<void> {
            if (!g) return;
            dataMenu.value = false;
            if (format === 'png') {
                const blob = await g.toImage({ scale: 2 });
                download(blob, 'graph.png');
            } else if (format === 'json') {
                download(new Blob([JSON.stringify(g.toJSON(), null, 2)], { type: 'application/json' }), 'graph.json');
            } else {
                download(new Blob([toGraphML(g.toJSON())], { type: 'application/xml' }), 'graph.graphml');
            }
        }

        // ── Stress Test ──
        // Configurable via URL, e.g. ?nodes=100000&edges=300000&layout=gpu

        async function stressTest(): Promise<void> {
            if (!g) return;
            const { nodes: N, edges: E, layout } = STRESS;

            // A one-shot layout (live physics on a huge graph would never rest)
            stopPhysics();
            g.clear();

            // Smaller nodes (and no labels) for big graphs, and, from
            // 100k edges, edges drawn as density (one pass, no MSAA)
            const nodeSize = N > 5000 ? 2 : 4;
            g.setNodeSize(nodeSize);
            settingsModal.nodeSize = nodeSize;
            g.setLabelsVisible(N <= 2000 && settingsModal.showLabels);
            g.setEdgeDensity('auto');

            // Start spread out, about as far apart as the layout will put
            // them (not all piled up in the middle: a big graph would then
            // start as one huge blob of overlapping nodes and edges)
            const spread = Math.sqrt(N) * 0.12;

            const tags = ['alpha', 'beta', 'gamma', 'delta', 'epsilon'];
            const edgeTags = ['connects', 'links', 'references', 'depends'];

            // (ids aren't 0..N-1 after clear(): they're never reused)
            const ids: NodeId[] = new Array(N);
            for (let i = 0; i < N; i++) {
                const tag = tags[i % tags.length];
                ids[i] = g.put(tag, { name: `${tag}-${i}` }, {
                    x: (Math.random() * 2 - 1) * spread,
                    y: (Math.random() * 2 - 1) * spread,
                });
            }
            for (let i = 0; i < E; i++) {
                const src = Math.floor(Math.random() * N);
                let tgt = Math.floor(Math.random() * N);
                if (src === tgt) tgt = (src + 1) % N;
                g.link(ids[src], edgeTags[i % edgeTags.length], ids[tgt]);
            }

            // Light pre-stabilization for small graphs (it blocks)
            if (layout !== 'gpu' && N <= 2000) {
                for (let i = 0; i < 50; i++) g.stepLayout(3);
            }
            g.fitView(0.15);

            // The library picks the engine (the GPU for big graphs), unless
            // the URL says. barnesHutTheta is CPU-only: passing it would
            // keep any graph on the CPU, and at 0.3 a 100k-node tick takes
            // seconds, so big graphs get a looser one.
            const { barnesHutTheta, ...physics } = getPhysicsOpts();
            const theta = N > 20_000 ? Math.max(barnesHutTheta, 0.8) : barnesHutTheta;
            if (layout === 'gpu') await g.startGPULayout(physics);
            else if (layout === 'cpu') g.startLayout({ ...physics, barnesHutTheta: theta });
            else g.startLayout(N > 5000 ? physics : { ...physics, barnesHutTheta: theta });
            // (a one-shot layout, not live: the button follows it, see bindEvents)
            setTimeout(() => g!.fitView(0.15), 500);
            setTimeout(() => g!.fitView(0.15), 2000);

            updateCounts();
            refreshLegend();

            // Auto-enable FPS display
            if (!settingsModal.showFps) onToggleSetting('showFps');
        }

        // ── Init ──

        onMounted(async () => {
            const canvas = document.getElementById('graph-canvas') as HTMLCanvasElement;
            const fallback = document.getElementById('fallback')!;

            g = new GraphGPU({
                canvas,
                palette: 'vibrant',
                nodeSize: 8,
                edgeOpacity: 0.8,
                antialias: true,
                background: LIGHT_BG,
                interaction: {
                    pan: true, zoom: true, dragNodes: true,
                    hover: true, selection: true, multiSelect: false,
                    lasso: true, // shift-drag to select a box of nodes
                },
            });

            const ok = await g.init();
            if (!ok) { fallback.classList.add('visible'); return; }
            (window as any).g = g; // for poking at it from the console

            // ── Tag colors ──
            const graph = g.getGraph();
            graph.tagColors.setColor('person', '#ff6b6b');
            graph.tagColors.setColor('movie', '#ffd93d');
            graph.tagColors.setColor('country', '#6bcb77');
            graph.tagColors.setColor('book', '#4d96ff');

            // ── Stress test straight from the URL (?nodes=&edges=&layout=) ──
            if (STRESS.fromUrl) {
                await stressTest();
                bindEvents();
                return;
            }

            // ── Populate, settle offscreen, then live physics ──
            populateGraph(g);
            settle(false);

            // The data menu closes on a click elsewhere, or Escape
            document.addEventListener('click', (e) => {
                if (!(e.target as Element).closest?.('.data-menu')) dataMenu.value = false;
            });
            document.addEventListener('keydown', (e) => { if (e.key === 'Escape') dataMenu.value = false; });

            bindEvents();
        });

        function bindEvents(): void {
            if (!g) return;

            // The physics button follows the layout (it also stops by itself, e.g. the stress test's)
            g.on('layout:start', () => { physicsOn.value = true; });
            g.on('layout:stop', () => { physicsOn.value = false; });

            // ── Events ──
            g.on('node:hover', (e: { target: Node }) => {
                const node = e.target;
                if (!node) return;
                hoveredNode.value = { ...node };
                hoveredNodeColor.value = tagColorCache[node.tag] ?? '#888';
                tooltipTag.value = node.tag;
                tooltipName.value = getNodeLabel(node);
                tooltipColor.value = tagColorCache[node.tag] ?? '#888';
                tooltipProps.value = Object.entries(node.properties)
                    .filter(([k]) => k !== 'name' && k !== 'title')
                    .map(([k, v]) => `${k}: ${v}`)
                    .join('\n');
                tooltipVisible.value = true;
            });

            g.on('node:hoverout', () => {
                hoveredNode.value = null;
                tooltipVisible.value = false;
            });

            g.on('node:select', (e: { target: Node }) => {
                const node = e.target;
                if (!node) return;
                selectedNode.value = { ...node };
                selectedNodeId.value = node.id;
                selectedNodeColor.value = tagColorCache[node.tag] ?? '#888';
            });

            g.on('node:deselect', () => {
                selectedNode.value = null;
                selectedNodeId.value = null;
            });

            const canvas = document.getElementById('graph-canvas') as HTMLCanvasElement;
            canvas.addEventListener('mousemove', (e: MouseEvent) => {
                tooltipStyle.value = {
                    left: `${e.clientX + 14}px`,
                    top: `${e.clientY - 8}px`,
                };
            });

            window.addEventListener('resize', () => g!.resize());

        }

        return {
            darkMode, physicsOn, activePalette,
            nodeCount, edgeCount, fpsDisplay,
            selectedNode, selectedNodeColor, hoveredNode, hoveredNodeColor,
            hasSelection,
            tooltipVisible, tooltipStyle, tooltipTag, tooltipName, tooltipProps, tooltipColor,
            legendItems, paletteNames,
            editModal, deleteModal, settingsModal,
            togglePhysics, fitView, arrange, resetGraph, toggleDarkMode,
            dataMenu, toast, loadSample, openFile, exportAs,
            switchPalette, getPalettePreview,
            showEditModal, saveEdit, deleteSelected, confirmDelete,
            onSettingChange, onToggleSetting, resetSettings, stressTest,
        };
    },
}).mount('#app');

// ============================================================
// Graph data (cinema sample)
// ============================================================

function populateGraph(g: GraphGPU): void {
    // Countries
    const uk = g.put('country', { name: 'United Kingdom' });
    const au = g.put('country', { name: 'Australia' });
    const us = g.put('country', { name: 'United States' });
    const ca = g.put('country', { name: 'Canada' });
    const fr = g.put('country', { name: 'France' });
    const de = g.put('country', { name: 'Germany' });
    const se = g.put('country', { name: 'Sweden' });
    const pl = g.put('country', { name: 'Poland' });

    // People
    const nolan = g.put('person', { name: 'Christopher Nolan', birthday: 1970 });
    const pearce = g.put('person', { name: 'Guy Pearce', birthday: 1967 });
    const hanson = g.put('person', { name: 'Curtis Hanson', birthday: 1945 });
    const spacey = g.put('person', { name: 'Kevin Spacey', birthday: 1959 });
    const dicaprio = g.put('person', { name: 'Leonardo DiCaprio', birthday: 1974 });
    const hardy = g.put('person', { name: 'Tom Hardy', birthday: 1977 });
    const cotillard = g.put('person', { name: 'Marion Cotillard', birthday: 1975 });
    const moss = g.put('person', { name: 'Carrie-Ann Moss', birthday: 1967 });
    const kidman = g.put('person', { name: 'Nicole Kidman', birthday: 1967 });
    const cruise = g.put('person', { name: 'Tom Cruise', birthday: 1962 });
    const kubrick = g.put('person', { name: 'Stanley Kubrick', birthday: 1928, died: 1999 });
    const burton = g.put('person', { name: 'Tim Burton', birthday: 1958 });
    const depp = g.put('person', { name: 'Johnny Depp', birthday: 1965 });
    const hallstrom = g.put('person', { name: 'Lasse Hallström', birthday: 1946 });
    const scorsese = g.put('person', { name: 'Martin Scorsese', birthday: 1942 });
    const sydow = g.put('person', { name: 'Max von Sydow', birthday: 1929, died: 2020 });
    const binoche = g.put('person', { name: 'Juliette Binoche', birthday: 1964 });
    const dench = g.put('person', { name: 'Judi Dench', birthday: 1934 });
    const eastwood = g.put('person', { name: 'Clint Eastwood', birthday: 1930 });
    const polanski = g.put('person', { name: 'Roman Polanski', birthday: 1933 });
    const olin = g.put('person', { name: 'Lena Olin', birthday: 1955 });
    const zimmer = g.put('person', { name: 'Hans Zimmer', birthday: 1957 });
    const pook = g.put('person', { name: 'Jocelyn Pook', birthday: 1960 });
    const lehane = g.put('person', { name: 'Dennis Lehane', birthday: 1965 });
    const penn = g.put('person', { name: 'Sean Penn', birthday: 1960 });
    const malick = g.put('person', { name: 'Terrence Malick', birthday: 1943 });
    const brody = g.put('person', { name: 'Adrien Brody', birthday: 1973 });
    const wach1 = g.put('person', { name: 'Lana Wachowski', birthday: 1965 });
    const wach2 = g.put('person', { name: 'Lilly Wachowski', birthday: 1967 });

    // Movies
    const memento = g.put('movie', { title: 'Memento', year: 2000 });
    const inception = g.put('movie', { title: 'Inception', year: 2010 });
    const laconfidential = g.put('movie', { title: 'L.A. Confidential', year: 1997 });
    const matrix = g.put('movie', { title: 'The Matrix', year: 1999 });
    const eyes = g.put('movie', { title: 'Eyes Wide Shut', year: 1999 });
    const bigfish = g.put('movie', { title: 'Big Fish', year: 2003 });
    const sleepyhollow = g.put('movie', { title: 'Sleepy Hollow', year: 1999 });
    const chocolat = g.put('movie', { title: 'Chocolat', year: 2000 });
    const jedgar = g.put('movie', { title: 'J. Edgar', year: 2011 });
    const ninthgate = g.put('movie', { title: 'The Ninth Gate', year: 1999 });
    const shutter = g.put('movie', { title: 'Shutter Island', year: 2010 });
    const mystic = g.put('movie', { title: 'Mystic River', year: 2003 });
    const redline = g.put('movie', { title: 'Thin Red Line', year: 1998 });
    const pianist = g.put('movie', { title: 'The Pianist', year: 2002 });

    // Books
    const mysticB = g.put('book', { title: 'Mystic River', year: 2001, language: 'en' });

    // ── Relationships ──
    g.link([nolan, hardy, dench, pook], 'isFrom', uk);
    g.link([pearce, kidman], 'isFrom', au);
    g.link([malick, brody, hanson, spacey, dicaprio, wach1, wach2, cruise, kubrick, burton, depp, eastwood, scorsese, lehane, penn], 'isFrom', us);
    g.link(moss, 'isFrom', ca);
    g.link([cotillard, binoche], 'isFrom', fr);
    g.link(polanski, 'isFrom', [fr, pl]);
    g.link([hallstrom, olin, sydow], 'isFrom', se);
    g.link(zimmer, 'isFrom', de);

    g.link(nolan, 'directed', [memento, inception]);
    g.link(hanson, 'directed', laconfidential);
    g.link([wach1, wach2], 'directed', matrix);
    g.link(kubrick, 'directed', eyes);
    g.link(burton, 'directed', [bigfish, sleepyhollow]);
    g.link(hallstrom, 'directed', chocolat);
    g.link(eastwood, 'directed', [jedgar, mystic]);
    g.link(polanski, 'directed', [pianist, ninthgate]);
    g.link(scorsese, 'directed', shutter);
    g.link(malick, 'directed', [pianist, redline]);

    g.link(pearce, 'actedIn', [memento, laconfidential]);
    g.link(spacey, 'actedIn', laconfidential);
    g.link([dicaprio, hardy, cotillard], 'actedIn', inception);
    g.link([dicaprio, sydow], 'actedIn', shutter);
    g.link(cotillard, 'actedIn', bigfish);
    g.link(moss, 'actedIn', [memento, matrix, chocolat]);
    g.link([cruise, kidman], 'actedIn', eyes);
    g.link(depp, 'actedIn', [chocolat, sleepyhollow]);
    g.link([binoche, dench, olin], 'actedIn', chocolat);
    g.link([dicaprio, dench], 'actedIn', jedgar);
    g.link([depp, olin], 'actedIn', ninthgate);
    g.link(penn, 'actedIn', [mystic, redline]);
    g.link(brody, 'actedIn', [redline, pianist]);

    g.link(zimmer, 'composed', inception);
    g.link(pook, 'composed', eyes);
    g.link(nolan, 'written', inception);
    g.link(lehane, 'written', mysticB);
    g.link(mystic, 'basedOn', mysticB);
    g.link(wach1, 'sibling', wach2);
    g.link(cruise, 'married', kidman);
}

// ============================================================
// Data helpers
// ============================================================

/** Graph data from a file: by extension, or by a look at the content */
function parseAny(name: string, text: string): GraphData {
    const ext = name.toLowerCase().split('.').pop() ?? '';
    const head = text.trimStart().slice(0, 200);
    if (ext === 'json' || head.startsWith('{')) return JSON.parse(text) as GraphData;
    if (ext === 'graphml' || head.includes('<graphml')) return parseGraphML(text);
    if (ext === 'gexf' || head.includes('<gexf')) return parseGEXF(text);
    return parseEdgeList(text);
}

function download(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const FIRST_NAMES = ['Ada', 'Ben', 'Chen', 'Dana', 'Eli', 'Femi', 'Gus', 'Hana', 'Ivo', 'Jade', 'Kai', 'Lea',
    'Milo', 'Nia', 'Omar', 'Pia', 'Quin', 'Rui', 'Sana', 'Teo', 'Uma', 'Vik', 'Wren', 'Yara', 'Zoe'];

/** A seeded random number generator, so the samples look the same every time */
function seeded(seed: number): () => number {
    return () => {
        seed = (seed + 0x6D2B79F5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Six teams, dense inside, a few links across */
function populateCommunities(g: GraphGPU): void {
    const rnd = seeded(7);
    const teams = ['design', 'research', 'sales', 'support', 'infra', 'data'];
    const members: NodeId[][] = teams.map((team) => Array.from({ length: 60 }, (_, i) =>
        g.put(team, { name: `${FIRST_NAMES[(i * 7 + team.length) % FIRST_NAMES.length]} ${i + 1}`, team })));
    for (const team of members) {
        for (let i = 1; i < team.length; i++) {
            // Each joins someone already there, plus an extra tie now and then
            g.link(team[i], 'works_with', team[Math.floor(rnd() * i)]);
            if (rnd() < 0.5) g.link(team[i], 'works_with', team[Math.floor(rnd() * i)]);
        }
    }
    for (let k = 0; k < 40; k++) {
        const a = Math.floor(rnd() * teams.length);
        const b = (a + 1 + Math.floor(rnd() * (teams.length - 1))) % teams.length;
        g.link(members[a][Math.floor(rnd() * 60)], 'knows', members[b][Math.floor(rnd() * 60)]);
    }
}

/** A company: CEO, 5 VPs, 4 managers each, 5 engineers per manager */
function populateOrgChart(g: GraphGPU): void {
    let n = 0;
    const person = (role: string) => g.put(role, { name: `${FIRST_NAMES[n++ % FIRST_NAMES.length]} ${Math.floor(n / FIRST_NAMES.length) + 1}`, role });
    const ceo = person('ceo');
    for (let v = 0; v < 5; v++) {
        const vp = person('vp');
        g.link(ceo, 'manages', vp);
        for (let m = 0; m < 4; m++) {
            const manager = person('manager');
            g.link(vp, 'manages', manager);
            for (let e = 0; e < 5; e++) g.link(manager, 'manages', person('engineer'));
        }
    }
}
