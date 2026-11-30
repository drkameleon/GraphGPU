// ============================================================
// graphGPU - WebGPU Renderer
// ============================================================
// The WebGPU backend: device setup (and recovery from device
// loss), pipelines, buffers, draws. Node positions live in a
// storage buffer the edge shader reads too (and the GPU layout
// writes into). What to upload when, labels and the rest are
// shared with the other backends (BaseRenderer).
// ============================================================

import type { PositionTarget } from '../layout/GPUForceLayout.js';
import { NODE_SHADER, EDGE_SHADER, CULL_SHADER, QUERY_SHADER, LABEL_SHADER, DENSITY_SHADER } from '../shaders/index.js';
import { GlyphAtlas } from './GlyphAtlas.js';
import { parseColor } from '../utils/color.js';
import { CURVE_SEGMENTS } from './EdgeCurves.js';
import { requiredLimits, deviceLimits, formatBytes, DEFAULT_LIMITS, type DeviceLimits } from './limits.js';
import type { AtlasLevel } from './IconAtlas.js';
import { BaseRenderer, NODE_UNIFORM_SIZE, EDGE_UNIFORM_SIZE, EDGE_WORDS, EDGE_BYTES, DEFAULT_FONT_FAMILY } from './BaseRenderer.js';

/** GPU labels: one list of glyph instances (node labels, or edge labels) */
interface GlyphSet {
    atlas: GlyphAtlas | null;
    texture: GPUTexture | null;
    metrics: GPUBuffer | null;
    words: Uint32Array;
    count: number;
    buffer: GPUBuffer | null;
    bindGroup: GPUBindGroup | null;
}

function newGlyphSet(atlas: GlyphAtlas | null = null): GlyphSet {
    return { atlas, texture: null, metrics: null, words: new Uint32Array(0), count: 0, buffer: null, bindGroup: null };
}

/** GPU labels: LabelParams (see LABEL_SHADER) */
const LABEL_PARAMS_SIZE = 112;

/** Picking: the target's size (px), hit circles × this, lines + this many px each side (as the CPU picking) */
const PICK_SIZE = 8;
const PICK_NODE_SCALE = 1.2;
const PICK_SLACK = 3;

/** Culling ('auto'): from this many nodes + edges */
const CULL_MIN = 20_000;

/** Culling parameters: camera (3 × vec4), viewport, nodeScale, min / max node px, count, margin, arrows */
const CULL_PARAMS_SIZE = 80;

/** Draw arguments of the three lists, this far apart (storage binding offset alignment) */
const INDIRECT_STRIDE = 256;

/** Waits between attempts to get a new device after a device loss, ms */
const RECOVERY_DELAYS = [0, 250, 1000, 4000];

/** edgeDensity 'auto': drawn as density from this many edges */
const DENSITY_MIN = 100_000;

export class Renderer extends BaseRenderer implements PositionTarget {
    private device!: GPUDevice;
    private context!: GPUCanvasContext;
    private format!: GPUTextureFormat;
    private msaaTexture: GPUTexture | null = null;

    // Edge density (edgeDensity): the edges added up into two
    // textures, then tone-mapped in the main pass
    private edgeDensityPipeline!: GPURenderPipeline;
    private curveDensityPipeline!: GPURenderPipeline;
    private densityPipeline!: GPURenderPipeline;
    private densityBindGroupLayout!: GPUBindGroupLayout;
    private densityTargets: [GPUTexture, GPUTexture] | null = null;
    private densitySize: [number, number] = [0, 0];
    private densityBindGroup: GPUBindGroup | null = null;

    // Pipelines
    private nodePipeline!: GPURenderPipeline;
    private edgePipeline!: GPURenderPipeline;
    private curvePipeline!: GPURenderPipeline;

    // GPU Buffers - Nodes
    private gpuPositions!: GPUBuffer;
    private gpuColors!: GPUBuffer;
    private gpuSizes!: GPUBuffer;
    private gpuSelection!: GPUBuffer;
    private gpuStyles!: GPUBuffer;
    private nodeUniformBuffer!: GPUBuffer;
    private nodeBindGroup!: GPUBindGroup;
    private nodeBindGroupLayout!: GPUBindGroupLayout;
    private atlasTexture: GPUTexture | null = null;
    private atlasSampler: GPUSampler | null = null;

    // GPU Buffers - Edges
    private gpuEdges!: GPUBuffer;           // per edge: src u32, tgt u32, rgba8 color
    private edgeBindGroupLayout!: GPUBindGroupLayout;
    private edgeUniformBuffer!: GPUBuffer;
    private edgeBindGroup!: GPUBindGroup;

    private gpuCurves: GPUBuffer | null = null;      // the curve list (see BaseRenderer)
    private curveBindGroup!: GPUBindGroup;

    // Queries
    private boundsPipeline!: GPUComputePipeline;
    private boxPipeline!: GPUComputePipeline;
    private queryBindGroupLayout!: GPUBindGroupLayout;
    private queryBindGroup!: GPUBindGroup;
    private queryParams: GPUBuffer | null = null;
    private queryOut: GPUBuffer | null = null;

    // Picking
    private nodePickPipeline!: GPURenderPipeline;
    private edgePickPipeline!: GPURenderPipeline;
    private curvePickPipeline!: GPURenderPipeline;
    private nodePickBindGroup!: GPUBindGroup;
    private edgePickBindGroup!: GPUBindGroup;
    private curvePickBindGroup!: GPUBindGroup;
    private pickNodeUniforms: GPUBuffer | null = null;
    private pickEdgeUniforms: GPUBuffer | null = null;
    private pickTarget: GPUTexture | null = null;
    private pickRead: GPUBuffer | null = null;

    // Culling: visible lists, their draw arguments, the passes
    private visibleNodeList: GPUBuffer | null = null;
    private visibleEdgeList: GPUBuffer | null = null;
    private visibleCurveList: GPUBuffer | null = null;
    private indirect: GPUBuffer | null = null;
    private indirectArgs = new Uint32Array(INDIRECT_STRIDE * 3 / 4);
    private cullParams: GPUBuffer[] = [];
    private cullParamData = new Float32Array(CULL_PARAMS_SIZE / 4);
    private cullPipelines: GPUComputePipeline[] = [];
    private scanPipeline!: GPUComputePipeline;
    private scatterPipeline!: GPUComputePipeline;
    /** Per list: marks (1: visible) and per-workgroup counts → offsets */
    private cullMarks: (GPUBuffer | null)[] = [null, null, null];
    private cullGroups: (GPUBuffer | null)[] = [null, null, null];
    private cullBindGroups: GPUBindGroup[] = [];
    private cullBindGroupLayout!: GPUBindGroupLayout;
    /** Some buffer a bind group references was replaced */
    private bindGroupsDirty = true;
    /** Cull what's off screen: always, never, or for big graphs */
    private culling: boolean | 'auto' = this.options.culling ?? 'auto';

    // =========================================================
    // Device
    // =========================================================

    /**
     * Request a device and create every GPU resource on it. While
     * recovering from a device loss, failures aren't reported here
     * (the retries are).
     */
    protected async setupBackend(recovering: boolean = false): Promise<boolean> {
        const unavailable = () => { if (!recovering) this.options.onWebGPUUnavailable?.(); };
        if (!navigator.gpu) {
            unavailable();
            return false;
        }

        // Any of these can reject or throw (blocklisted GPU, device
        // limits, a canvas that already has another context...):
        // that's "unavailable" too, not an exception for the caller
        let device: GPUDevice;
        try {
            const adapter = await navigator.gpu.requestAdapter();
            if (!adapter || this.destroyed) {
                if (!adapter) unavailable();
                return false;
            }
            device = await requestDevice(adapter);
        } catch {
            unavailable();
            return false;
        }
        if (this.destroyed) {
            device.destroy();
            return false;
        }

        try {
            const context = this.canvas.getContext('webgpu') as GPUCanvasContext | null;
            if (!context) throw new Error('no webgpu context');
            this.context = context;
            this.format = navigator.gpu.getPreferredCanvasFormat();
            this.configureContext(device);
        } catch {
            device.destroy();
            unavailable();
            return false;
        }

        this.device = device;
        this.limits = deviceLimits(device);
        this.reportedErrors.clear();
        device.lost?.then((info) => this.handleDeviceLost(device, info));
        // Errors nobody captured (validation, out of memory...)
        device.onuncapturederror = (event: GPUUncapturedErrorEvent) => {
            if (device === this.device) this.reportGPUError(event.error);
        };

        this.resizeCanvas(true);
        this.createPipelines();
        this.allocateBuffers();
        this.createTiming();

        this.initialized = true;
        this.invalidate();
        return true;
    }

    /**
     * The device was lost (driver reset, GPU switch, ...): everything on
     * it is gone, but the CPU still has the whole graph. Start over on
     * a new device and re-upload.
     */
    private async handleDeviceLost(device: GPUDevice, info: GPUDeviceLostInfo): Promise<void> {
        if (this.destroyed || device !== this.device || info.reason === 'destroyed') return;

        this.initialized = false;
        this.options.onDeviceLost?.({ reason: String(info.reason), message: info.message });
        this.onDeviceLost?.();

        // Forget all GPU-side state
        this.forgetGPUState();
        this.msaaTexture = null;
        this.densityTargets = null;
        this.densityBindGroup = null;
        this.gpuCurves = null;
        this.visibleCurveList = null;
        this.cullMarks = [null, null, null];
        this.cullGroups = [null, null, null];
        this.timing = null;
        // GPU labels: re-uploaded from scratch (the atlas's pixels are kept)
        this.glyphSets = this.glyphSets.map((set) => newGlyphSet(set.atlas));
        for (const set of this.glyphSets) if (set.atlas) { set.atlas.dirtyFrom = 0; set.atlas.dirtyTo = set.atlas.height; }
        this.glyphKey = '';

        // A few tries, further and further apart (the GPU process may
        // be restarting), then give up loudly
        for (const delay of RECOVERY_DELAYS) {
            if (delay > 0) await new Promise((resolve) => setTimeout(resolve, delay));
            if (this.destroyed) return;
            if (await this.setupBackend(true)) return;
        }
        this.reportError('device-lost', `graphGPU: the GPU device was lost (${info.message || info.reason}) and couldn't be recovered`);
        this.options.onWebGPUUnavailable?.();
    }

    // =========================================================
    // Limits & errors
    // =========================================================

    /** The device's limits: graphs that don't fit are drawn in part, and reported */
    private limits: DeviceLimits = DEFAULT_LIMITS;

    /** The biggest buffer the shaders can read whole (storage binding) */
    private maxBinding(): number {
        return Math.min(this.limits.maxBufferSize, this.limits.maxStorageBufferBindingSize);
    }

    /** Most node slots the buffers can hold: colors are 16 B per node, each a storage binding */
    protected maxNodeSlots(): number {
        return Math.floor(this.maxBinding() / 16);
    }

    /** Most edge slots the edge buffer can hold (16 B per edge, a storage binding) */
    protected maxEdgeSlots(): number {
        return Math.floor(this.maxBinding() / EDGE_BYTES);
    }

    protected limitDescription(): string {
        return `maxBufferSize ${formatBytes(this.limits.maxBufferSize)}, maxStorageBufferBindingSize ${formatBytes(this.limits.maxStorageBufferBindingSize)}`;
    }

    private reportGPUError(error: GPUError, context?: string): void {
        const kind = typeof GPUOutOfMemoryError !== 'undefined' && error instanceof GPUOutOfMemoryError ? 'out-of-memory'
            : typeof GPUInternalError !== 'undefined' && error instanceof GPUInternalError ? 'internal'
            : 'validation';
        this.reportError(kind, context ? `graphGPU: ${context}: ${error.message}` : `graphGPU: ${error.message}`);
    }

    /**
     * Create a (big) buffer, reporting a failed allocation with what
     * it was for, rather than as a later, puzzling validation error
     */
    private createBuffer(desc: GPUBufferDescriptor, what: string): GPUBuffer {
        const device = this.device;
        const scoped = typeof device.pushErrorScope === 'function';
        if (scoped) device.pushErrorScope('out-of-memory');
        const buffer = device.createBuffer(desc);
        if (scoped) {
            // (Promise.resolve: some implementations answer synchronously)
            void Promise.resolve(device.popErrorScope()).then((error) => {
                if (error && device === this.device) {
                    this.reportGPUError(error, `couldn't allocate ${what} (${formatBytes(desc.size)})`);
                }
            }, () => {});
        }
        return buffer;
    }

    /** Canvas alpha mode the context is configured with */
    private alphaMode: GPUCanvasAlphaMode = 'opaque';

    /**
     * Opaque unless the background is see-through: then premultiplied,
     * so the page shows through (the blend already writes
     * premultiplied colors, the clear color is premultiplied too)
     */
    private configureContext(device: GPUDevice): void {
        this.alphaMode = this.seeThrough ? 'premultiplied' : 'opaque';
        this.context.configure({ device, format: this.format, alphaMode: this.alphaMode });
    }

    protected backgroundChanged(): void {
        // Switching between opaque and see-through needs a reconfigure
        if ((this.seeThrough ? 'premultiplied' : 'opaque') !== this.alphaMode) this.configureContext(this.device);
    }

    // =========================================================
    // GPU timing (timestamp queries)
    // =========================================================
    // The render pass writes a timestamp at its start and end; they
    // are read back without waiting (one readback in flight at a
    // time), so stats report the latest measured frame.

    private timing: {
        querySet: GPUQuerySet;
        resolve: GPUBuffer;
        read: GPUBuffer;
        pending: boolean;
    } | null = null;

    private createTiming(): void {
        if (!this.device.features?.has('timestamp-query')) return;
        this.timing = {
            querySet: this.device.createQuerySet({ type: 'timestamp', count: 2 }),
            resolve: this.device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
            read: this.device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
            pending: false,
        };
    }

    /** After the pass: resolve the timestamps, and copy them out unless a readback is in flight */
    private resolveTiming(encoder: GPUCommandEncoder): boolean {
        const t = this.timing;
        if (!t) return false;
        encoder.resolveQuerySet(t.querySet, 0, 2, t.resolve, 0);
        if (t.pending) return false;
        encoder.copyBufferToBuffer(t.resolve, 0, t.read, 0, 16);
        return true;
    }

    private readTiming(): void {
        const t = this.timing!;
        t.pending = true;
        t.read.mapAsync(GPUMapMode.READ).then(() => {
            const [begin, end] = new BigUint64Array(t.read.getMappedRange());
            // Some implementations write 0s (e.g. timing disabled): no measurement
            if (end > begin) this.gpuTime = Number(end - begin) / 1e6;
            t.read.unmap();
            t.pending = false;
        }, () => {
            // Device lost or destroyed meanwhile
        });
    }

    protected maxTargetSize(): number {
        return this.device?.limits.maxTextureDimension2D ?? 8192;
    }

    protected resizeTarget(changed: boolean): void {
        if (this.antialias && this.device && (changed || !this.msaaTexture)) {
            this.msaaTexture?.destroy();
            this.msaaTexture = this.device.createTexture({
                size: { width: this.canvas.width, height: this.canvas.height },
                sampleCount: 4,
                format: this.format,
                usage: GPUTextureUsage.RENDER_ATTACHMENT,
            });
        }
    }

    // =========================================================
    // Pipelines
    // =========================================================

    private createPipelines(): void {
        const blendState: GPUBlendState = {
            color: {
                srcFactor: 'src-alpha',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
            },
            alpha: {
                srcFactor: 'one',
                dstFactor: 'one-minus-src-alpha',
                operation: 'add',
            },
        };

        const sampleCount = this.antialias ? 4 : 1;

        // --- Node pipeline (instanced quads) ---
        const nodeModule = this.device.createShaderModule({ code: NODE_SHADER });

        this.nodeBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform' },
                },
                // The icon atlas
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
                // Node data, pulled by id: positions, colors, sizes, flags,
                // styles, and the culling pass's visible ids
                ...[3, 4, 5, 6, 7, 8].map((binding) => ({
                    binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' as const },
                })),
            ],
        });
        const nodeBindGroupLayout = this.nodeBindGroupLayout;

        const nodeLayout = this.device.createPipelineLayout({ bindGroupLayouts: [nodeBindGroupLayout] });
        // Picking: the same vertices, ids out (no blending, no MSAA)
        this.nodePickPipeline = this.device.createRenderPipeline({
            layout: nodeLayout,
            vertex: { module: nodeModule, entryPoint: 'vs_node', buffers: [] },
            fragment: { module: nodeModule, entryPoint: 'fs_node_pick', targets: [{ format: 'r32uint' }] },
            primitive: { topology: 'triangle-list' },
        });

        this.nodePipeline = this.device.createRenderPipeline({
            layout: nodeLayout,
            vertex: {
                module: nodeModule,
                entryPoint: 'vs_node',
                buffers: [],   // everything is pulled from storage by id
            },
            fragment: {
                module: nodeModule,
                entryPoint: 'fs_node',
                targets: [{ format: this.format, blend: blendState }],
            },
            primitive: { topology: 'triangle-list' },
            multisample: { count: sampleCount },
        });

        // --- Edge pipeline (lines) ---
        const edgeModule = this.device.createShaderModule({ code: EDGE_SHADER });

        this.edgeBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform' },
                },
                {
                    // Node positions, read directly by the edge vertex shader
                    binding: 1,
                    visibility: GPUShaderStage.VERTEX,
                    buffer: { type: 'read-only-storage' },
                },
                {
                    // Node sizes (self-loops are sized by their node)
                    binding: 2,
                    visibility: GPUShaderStage.VERTEX,
                    buffer: { type: 'read-only-storage' },
                },
                // The instances (straight edges, or the curve list) and the
                // culling pass's visible ones
                { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
            ],
        });

        // Straight edges (vs_edge) and curved ones (vs_curve): same
        // instance format, layout and fragment shader
        const edgeLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.edgeBindGroupLayout],
        });
        const edgePipeline = (entryPoint: string) => this.device.createRenderPipeline({
            layout: edgeLayout,
            vertex: {
                module: edgeModule,
                entryPoint,
                buffers: [],   // instances are pulled from storage
            },
            fragment: {
                module: edgeModule,
                entryPoint: 'fs_edge',
                targets: [{ format: this.format, blend: blendState }],
            },
            primitive: { topology: 'triangle-list' },
            multisample: { count: sampleCount },
        });
        this.edgePipeline = edgePipeline('vs_edge');
        this.curvePipeline = edgePipeline('vs_curve');
        const edgePickPipeline = (entryPoint: string) => this.device.createRenderPipeline({
            layout: edgeLayout,
            vertex: { module: edgeModule, entryPoint, buffers: [] },
            fragment: { module: edgeModule, entryPoint: 'fs_edge_pick', targets: [{ format: 'r32uint' }] },
            primitive: { topology: 'triangle-list' },
        });
        this.edgePickPipeline = edgePickPipeline('vs_edge');
        this.curvePickPipeline = edgePickPipeline('vs_curve');

        // Edge density: the same vertices, added up (sums) and kept at
        // their strongest (peaks), no MSAA; then one triangle tone-maps
        // them in the main pass
        const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
        const peak: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one', operation: 'max' };
        const edgeDensityPipeline = (entryPoint: string) => this.device.createRenderPipeline({
            layout: edgeLayout,
            vertex: { module: edgeModule, entryPoint, buffers: [] },
            fragment: {
                module: edgeModule,
                entryPoint: 'fs_edge_density',
                targets: [
                    { format: 'rgba16float', blend: { color: add, alpha: add } },
                    { format: 'r16float', blend: { color: peak, alpha: peak } },
                ],
            },
            primitive: { topology: 'triangle-list' },
        });
        this.edgeDensityPipeline = edgeDensityPipeline('vs_edge');
        this.curveDensityPipeline = edgeDensityPipeline('vs_curve');
        const densityModule = this.device.createShaderModule({ code: DENSITY_SHADER });
        this.densityBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
                { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
            ],
        });
        this.densityPipeline = this.device.createRenderPipeline({
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.densityBindGroupLayout] }),
            vertex: { module: densityModule, entryPoint: 'vs_density', buffers: [] },
            fragment: { module: densityModule, entryPoint: 'fs_density', targets: [{ format: this.format, blend: blendState }] },
            primitive: { topology: 'triangle-list' },
            multisample: { count: sampleCount },
        });

        // --- Uniform buffers ---
        this.nodeUniformBuffer = this.device.createBuffer({
            size: NODE_UNIFORM_SIZE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.edgeUniformBuffer = this.device.createBuffer({
            size: EDGE_UNIFORM_SIZE,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        // --- Bind groups ---
        // The icon atlas: a 1×1 placeholder until there are icons
        this.atlasSampler = this.device.createSampler({
            magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
        });
        this.atlasTexture = this.device.createTexture({
            size: [1, 1], format: 'rgba8unorm',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        this.atlasVersion = -1; // (re)upload it, if there are icons

        // --- Labels (GPU) ---
        const labelModule = this.device.createShaderModule({ code: LABEL_SHADER });
        const V = GPUShaderStage.VERTEX, F = GPUShaderStage.FRAGMENT;
        this.labelBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: V, buffer: { type: 'uniform' } },
                { binding: 1, visibility: V, buffer: { type: 'uniform' } },
                { binding: 2, visibility: V | F, texture: { sampleType: 'float' } },
                { binding: 3, visibility: F, sampler: { type: 'filtering' } },
                ...[4, 5, 6, 7, 8, 9, 10].map((binding) => ({ binding, visibility: V, buffer: { type: 'read-only-storage' as const } })),
            ],
        });
        this.labelPipeline = this.device.createRenderPipeline({
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.labelBindGroupLayout] }),
            vertex: { module: labelModule, entryPoint: 'vs_label', buffers: [] },
            fragment: { module: labelModule, entryPoint: 'fs_label', targets: [{ format: this.format, blend: blendState }] },
            primitive: { topology: 'triangle-list' },
            multisample: { count: sampleCount },
        });
        this.edgeLabelPipeline = this.device.createRenderPipeline({
            layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.labelBindGroupLayout] }),
            vertex: { module: labelModule, entryPoint: 'vs_edge_label', buffers: [] },
            fragment: { module: labelModule, entryPoint: 'fs_label', targets: [{ format: this.format, blend: blendState }] },
            primitive: { topology: 'triangle-list' },
            multisample: { count: sampleCount },
        });
        this.labelParams = this.device.createBuffer({ size: LABEL_PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.glyphSampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        this.labelBindDirty = true;

        // --- Culling (compute) ---
        const cullModule = this.device.createShaderModule({ code: CULL_SHADER });
        this.cullBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        const cullLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.cullBindGroupLayout] });
        const cullPipeline = (entryPoint: string) => this.device.createComputePipeline({
            layout: cullLayout, compute: { module: cullModule, entryPoint },
        });
        this.cullPipelines = [cullPipeline('cs_mark_nodes'), cullPipeline('cs_mark_edges'), cullPipeline('cs_mark_curves')];
        this.scanPipeline = cullPipeline('cs_scan');
        this.scatterPipeline = cullPipeline('cs_scatter');
        this.cullParams = [0, 1, 2].map(() => this.device.createBuffer({
            size: CULL_PARAMS_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }));
        // Draw arguments of the three lists, 256 bytes apart (storage offset alignment)
        this.indirect = this.device.createBuffer({
            size: INDIRECT_STRIDE * 3,
            usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        // --- Picking ---
        this.pickNodeUniforms = this.device.createBuffer({ size: NODE_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.pickEdgeUniforms = this.device.createBuffer({ size: EDGE_UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.pickTarget = this.device.createTexture({
            size: [PICK_SIZE, PICK_SIZE], format: 'r32uint',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        this.pickRead = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        // --- Queries (bounds, box selection) ---
        const queryModule = this.device.createShaderModule({ code: QUERY_SHADER });
        this.queryBindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            ],
        });
        const queryLayout = this.device.createPipelineLayout({ bindGroupLayouts: [this.queryBindGroupLayout] });
        this.boundsPipeline = this.device.createComputePipeline({ layout: queryLayout, compute: { module: queryModule, entryPoint: 'cs_bounds' } });
        this.boxPipeline = this.device.createComputePipeline({ layout: queryLayout, compute: { module: queryModule, entryPoint: 'cs_in_box' } });
        this.queryParams = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        // Stand-ins until there are curves
        this.gpuCurves ??= this.storage(EDGE_BYTES, 'the curve list');
        this.visibleCurveList ??= this.storage(4, 'the visible curve list');
        if (!this.cullMarks[2]) this.cullLists(2, 1, 'the culling lists');
        this.bindGroupsDirty = true;
    }

    /** Culling scratch for a list of `cap` entries: marks, and a count per workgroup of 64 */
    private cullLists(k: number, cap: number, what: string): void {
        this.cullMarks[k]?.destroy();
        this.cullGroups[k]?.destroy();
        this.cullMarks[k] = this.storage(cap * 4, what);
        this.cullGroups[k] = this.storage(Math.ceil(cap / 64) * 4, what);
    }

    /** A buffer the shaders read (and the culling pass writes); copyable, for inspection */
    private storage(size: number, what: string): GPUBuffer {
        return this.createBuffer({
            size: Math.max(16, size),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        }, what);
    }

    /** (Re)create the bind groups: after any buffer they reference was replaced */
    private createBindGroups(): void {
        this.bindGroupsDirty = false;
        this.labelBindDirty = true;
        const buffer = (b: GPUBuffer) => ({ buffer: b });
        const nodes = (uniforms: GPUBuffer) => this.device.createBindGroup({
            layout: this.nodeBindGroupLayout,
            entries: [
                { binding: 0, resource: buffer(uniforms) },
                { binding: 1, resource: this.atlasTexture!.createView() },
                { binding: 2, resource: this.atlasSampler! },
                { binding: 3, resource: buffer(this.gpuPositions) },
                { binding: 4, resource: buffer(this.gpuColors) },
                { binding: 5, resource: buffer(this.gpuSizes) },
                { binding: 6, resource: buffer(this.gpuSelection) },
                { binding: 7, resource: buffer(this.gpuStyles) },
                { binding: 8, resource: buffer(this.visibleNodeList!) },
            ],
        });
        this.nodeBindGroup = nodes(this.nodeUniformBuffer);
        this.nodePickBindGroup = nodes(this.pickNodeUniforms!);
        const edges = (instances: GPUBuffer, visible: GPUBuffer, uniforms: GPUBuffer = this.edgeUniformBuffer) => this.device.createBindGroup({
            layout: this.edgeBindGroupLayout,
            entries: [
                { binding: 0, resource: buffer(uniforms) },
                { binding: 1, resource: buffer(this.gpuPositions) },
                { binding: 2, resource: buffer(this.gpuSizes) },
                { binding: 3, resource: buffer(instances) },
                { binding: 4, resource: buffer(visible) },
            ],
        });
        this.edgeBindGroup = edges(this.gpuEdges, this.visibleEdgeList!);
        this.curveBindGroup = edges(this.gpuCurves!, this.visibleCurveList!);
        this.edgePickBindGroup = edges(this.gpuEdges, this.visibleEdgeList!, this.pickEdgeUniforms!);
        this.curvePickBindGroup = edges(this.gpuCurves!, this.visibleCurveList!, this.pickEdgeUniforms!);
        this.queryBindGroup = this.device.createBindGroup({
            layout: this.queryBindGroupLayout,
            entries: [
                { binding: 0, resource: buffer(this.queryParams!) },
                { binding: 1, resource: buffer(this.gpuPositions) },
                { binding: 2, resource: buffer(this.gpuSizes) },
                { binding: 3, resource: buffer(this.gpuSelection) },
                { binding: 4, resource: buffer(this.queryOut!) },
            ],
        });
        const cull = (k: number, items: GPUBuffer, visible: GPUBuffer) => this.device.createBindGroup({
            layout: this.cullBindGroupLayout,
            entries: [
                { binding: 0, resource: buffer(this.cullParams[k]) },
                { binding: 1, resource: buffer(this.gpuPositions) },
                { binding: 2, resource: buffer(this.gpuSizes) },
                { binding: 3, resource: buffer(this.gpuSelection) },
                { binding: 4, resource: buffer(items) },
                { binding: 5, resource: buffer(visible) },
                { binding: 6, resource: { buffer: this.indirect!, offset: k * INDIRECT_STRIDE, size: 16 } },
                { binding: 7, resource: buffer(this.cullMarks[k]!) },
                { binding: 8, resource: buffer(this.cullGroups[k]!) },
            ],
        });
        this.cullBindGroups = [
            cull(0, this.gpuEdges, this.visibleNodeList!),   // (items unused)
            cull(1, this.gpuEdges, this.visibleEdgeList!),
            cull(2, this.gpuCurves!, this.visibleCurveList!),
        ];
    }

    // =========================================================
    // Buffers
    // =========================================================

    protected allocNodeBuffers(cap: number): void {
        const oldPositions = this.gpuPositions;
        const oldCapacity = this.gpuNodeCapacity;
        this.gpuColors?.destroy();
        this.gpuSizes?.destroy();
        this.gpuSelection?.destroy();
        this.gpuStyles?.destroy();

        const what = `node buffers for ${cap} nodes`;
        this.gpuPositions = this.createBuffer({
            size: cap * 2 * 4,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE |
                GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuColors = this.createBuffer({
            size: cap * 4 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuSizes = this.createBuffer({
            size: cap * 4,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuSelection = this.createBuffer({
            size: cap * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuStyles = this.createBuffer({
            size: cap * 8,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }, what);
        this.visibleNodeList?.destroy();
        this.visibleNodeList = this.storage(cap * 4, what);
        // Query results: 4 bounds keys, a count, the ids found
        this.queryOut?.destroy();
        this.queryOut = this.storage((5 + cap) * 4, what);
        this.cullLists(0, cap, what);
        this.bindGroupsDirty = true;

        if (oldPositions) {
            // While the GPU layout owns positions, the GPU copy is the
            // only up-to-date one: carry it over
            if (this.externalPositions && oldCapacity > 0) {
                const encoder = this.device.createCommandEncoder();
                encoder.copyBufferToBuffer(oldPositions, 0, this.gpuPositions, 0, Math.min(oldCapacity, cap) * 8);
                this.device.queue.submit([encoder.finish()]);
            }
            oldPositions.destroy();
        }
    }

    protected allocEdgeBuffer(cap: number): void {
        this.gpuEdges?.destroy();
        this.gpuEdges = this.storage(cap * EDGE_BYTES, `the edge buffer for ${cap} edges`); // src | lane, tgt, color, style
        this.visibleEdgeList?.destroy();
        this.visibleEdgeList = this.storage(cap * 4, `the visible edge list for ${cap} edges`);
        this.cullLists(1, cap, `the culling lists for ${cap} edges`);
        this.bindGroupsDirty = true;
    }

    protected allocCurveBuffer(cap: number): void {
        this.gpuCurves?.destroy();
        this.gpuCurves = this.storage(cap * EDGE_BYTES, `the curved-edge buffer for ${cap} edges`);
        this.visibleCurveList?.destroy();
        this.visibleCurveList = this.storage(cap * 4, `the visible curve list for ${cap} edges`);
        this.cullLists(2, cap, `the culling lists for ${cap} curves`);
        this.bindGroupsDirty = true;
    }

    protected writePositions(n: number): void {
        this.device.queue.writeBuffer(this.gpuPositions, 0, this.graph.positions.buffer, 0, n * 2 * 4);
    }

    protected writeColors(n: number): void {
        this.device.queue.writeBuffer(this.gpuColors, 0, this.graph.colors.buffer, 0, n * 4 * 4);
    }

    protected writeSizes(n: number): void {
        this.device.queue.writeBuffer(this.gpuSizes, 0, this.graph.sizes.buffer, 0, n * 4);
    }

    protected writePosition(slot: number, x: number, y: number): void {
        this.device.queue.writeBuffer(this.gpuPositions, slot * 8, new Float32Array([x, y]));
    }

    protected writeFlags(from: number, to: number): void {
        this.device.queue.writeBuffer(this.gpuSelection, from * 4, this.nodeFlags.buffer, from * 4, (to - from) * 4);
    }

    protected writeStyles(n: number): void {
        this.device.queue.writeBuffer(this.gpuStyles, 0, this.nodeStyleData.buffer, 0, n * 8);
    }

    protected writeAtlas(levels: AtlasLevel[]): void {
        const [first] = levels;
        const t = this.atlasTexture;
        if (!t || t.width !== first.width || t.height !== first.height || t.mipLevelCount !== levels.length) {
            t?.destroy();
            this.atlasTexture = this.device.createTexture({
                size: [first.width, first.height],
                format: 'rgba8unorm',
                mipLevelCount: levels.length,
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            this.bindGroupsDirty = true;
        }
        levels.forEach((level, mipLevel) => {
            this.device.queue.writeTexture(
                { texture: this.atlasTexture!, mipLevel },
                level.data,
                { bytesPerRow: level.width * 4 },
                [level.width, level.height],
            );
        });
    }

    protected writeEdges(first: number, count: number): void {
        this.device.queue.writeBuffer(this.gpuEdges, first * EDGE_BYTES, this.edgeData.buffer, first * EDGE_BYTES, count * EDGE_BYTES);
    }

    protected writeCurves(first: number, count: number): void {
        this.device.queue.writeBuffer(this.gpuCurves!, first * EDGE_BYTES, this.curveData.buffer, first * EDGE_BYTES, count * EDGE_BYTES);
    }

    protected writeEdgeColor(slot: number): void {
        this.device.queue.writeBuffer(this.gpuEdges, slot * EDGE_BYTES + 8, this.edgeData.buffer as ArrayBuffer, (slot * EDGE_WORDS + 2) * 4, 4);
    }

    protected writeCurveColor(k: number): void {
        this.device.queue.writeBuffer(this.gpuCurves!, k * EDGE_BYTES + 8, this.curveData.buffer as ArrayBuffer, (k * EDGE_WORDS + 2) * 4, 4);
    }

    // =========================================================
    // Draw
    // =========================================================

    protected draw(nodeCount: number): void {
        if (this.bindGroupsDirty) this.createBindGroups();
        const glyphs = this.prepareLabels();
        const arrow = this.arrows ? 3 : 0;
        const culled = this.culling === true ||
            (this.culling === 'auto' && nodeCount + this.drawnEdges + this.curveCount >= CULL_MIN);
        this.nodeUniforms[21] = culled ? 1 : 0;
        this.edgeUniforms[22] = culled ? 1 : 0;
        this.device.queue.writeBuffer(this.nodeUniformBuffer, 0, this.nodeUniforms);
        this.device.queue.writeBuffer(this.edgeUniformBuffer, 0, this.edgeUniforms);

        const density = this.visibleEdges > 0 && (this.edgeDensity === true ||
            (this.edgeDensity === 'auto' && this.drawnEdges + this.curveCount >= DENSITY_MIN));

        const encoder = this.device.createCommandEncoder();
        if (culled) this.cull(encoder, nodeCount, arrow);
        if (density) this.drawDensity(encoder, culled, arrow);

        const colorAttachment: GPURenderPassColorAttachment = this.antialias
            ? {
                    view: this.msaaTexture!.createView(),
                    resolveTarget: this.context.getCurrentTexture().createView(),
                    clearValue: this.clearColor(),
                    loadOp: 'clear' as const,
                    storeOp: 'discard' as const,
                }
            : {
                    view: this.context.getCurrentTexture().createView(),
                    clearValue: this.clearColor(),
                    loadOp: 'clear' as const,
                    storeOp: 'store' as const,
                };

        const passDesc: GPURenderPassDescriptor = { colorAttachments: [colorAttachment] };
        if (this.timing) {
            passDesc.timestampWrites = { querySet: this.timing.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
        }
        const pass = encoder.beginRenderPass(passDesc);

        // Draw edges first (behind nodes) - 6 verts per quad (+ 3 for an
        // arrowhead), instanced; culled: as many as the pass kept
        if (density) {
            pass.setPipeline(this.densityPipeline);
            pass.setBindGroup(0, this.densityBindGroup!);
            pass.draw(3);
        } else if (this.visibleEdges > 0) {
            this.drawEdges(pass, this.edgePipeline, this.curvePipeline, culled, arrow);
        }

        // Draw nodes
        if (nodeCount > 0) {
            pass.setPipeline(this.nodePipeline);
            pass.setBindGroup(0, this.nodeBindGroup);
            if (culled) pass.drawIndirect(this.indirect!, 0);
            else pass.draw(6, nodeCount); // 6 vertices per quad, instanced
        }

        // Labels (GPU labels): a quad per glyph, over the nodes; edge
        // labels first, node labels on top
        if (glyphs) {
            const [nodeSet, edgeSet] = this.glyphSets;
            if (edgeSet.count > 0) {
                pass.setPipeline(this.edgeLabelPipeline);
                pass.setBindGroup(0, edgeSet.bindGroup!);
                pass.draw(6, edgeSet.count);
            }
            if (nodeSet.count > 0) {
                pass.setPipeline(this.labelPipeline);
                pass.setBindGroup(0, nodeSet.bindGroup!);
                pass.draw(6, nodeSet.count);
            }
        }

        pass.end();
        const timed = this.resolveTiming(encoder);
        this.device.queue.submit([encoder.finish()]);
        if (timed) this.readTiming();
    }

    /** The straight edges, then the curves (culled: as many as the culling pass kept) */
    private drawEdges(pass: GPURenderPassEncoder, edges: GPURenderPipeline, curves: GPURenderPipeline, culled: boolean, arrow: number): void {
        pass.setPipeline(edges);
        pass.setBindGroup(0, this.edgeBindGroup);
        if (culled) pass.drawIndirect(this.indirect!, INDIRECT_STRIDE);
        else pass.draw(6 + arrow, this.drawnEdges);
        if (this.curveCount > 0) {
            pass.setPipeline(curves);
            pass.setBindGroup(0, this.curveBindGroup);
            if (culled) pass.drawIndirect(this.indirect!, INDIRECT_STRIDE * 2);
            else pass.draw(6 * CURVE_SEGMENTS + arrow, this.curveCount);
        }
    }

    /** Edge density: the edges added up into the density targets (canvas-sized) */
    private drawDensity(encoder: GPUCommandEncoder, culled: boolean, arrow: number): void {
        const width = this.canvas.width, height = this.canvas.height;
        if (!this.densityTargets || this.densitySize[0] !== width || this.densitySize[1] !== height) {
            for (const t of this.densityTargets ?? []) t.destroy();
            const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
            const targets: [GPUTexture, GPUTexture] = [
                this.device.createTexture({ size: { width, height }, format: 'rgba16float', usage }),
                this.device.createTexture({ size: { width, height }, format: 'r16float', usage }),
            ];
            this.densityTargets = targets;
            this.densitySize = [width, height];
            this.densityBindGroup = this.device.createBindGroup({
                layout: this.densityBindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: this.edgeUniformBuffer } },
                    { binding: 1, resource: targets[0].createView() },
                    { binding: 2, resource: targets[1].createView() },
                ],
            });
        }
        const clear = { r: 0, g: 0, b: 0, a: 0 };
        const pass = encoder.beginRenderPass({
            colorAttachments: this.densityTargets.map((t) => ({
                view: t.createView(), clearValue: clear, loadOp: 'clear' as const, storeOp: 'store' as const,
            })),
        });
        this.drawEdges(pass, this.edgeDensityPipeline, this.curveDensityPipeline, culled, arrow);
        pass.end();
    }

    // =========================================================
    // Labels on the GPU (labels.gpu)
    // =========================================================
    // Glyph instances are rebuilt when label text may have changed
    // (nodes added / removed, properties, tags, styles, label options);
    // everything per frame (which labels show, where, how big, cut or
    // not) happens in the vertex shader.

    private labelPipeline!: GPURenderPipeline;
    private labelBindGroupLayout!: GPUBindGroupLayout;
    private edgeLabelPipeline!: GPURenderPipeline;
    /** Glyph instances: node labels, edge labels */
    private glyphSets: GlyphSet[] = [newGlyphSet(), newGlyphSet()];
    private labelBindDirty = true;
    private labelParams: GPUBuffer | null = null;
    private labelParamData = new ArrayBuffer(LABEL_PARAMS_SIZE);
    private glyphSampler: GPUSampler | null = null;
    private glyphFamily = '';
    private glyphKey = '';

    protected get gpuNodeLabels(): boolean {
        const opts = this.options.labels;
        return this.initialized && this.labelsVisible && opts?.gpu === true && opts.position !== 'below';
    }

    /** Whether there are glyphs to draw this frame (with everything uploaded) */
    private prepareLabels(): boolean {
        if (!this.gpuNodeLabels) return false;
        const opts = this.options.labels!;
        const family = opts.font ?? DEFAULT_FONT_FAMILY;
        const [nodeSet, edgeSet] = this.glyphSets;
        if (!nodeSet.atlas || this.glyphFamily !== family) {
            // Node labels are semibold, edge labels medium (as on Canvas2D)
            nodeSet.atlas = new GlyphAtlas(family, 600);
            edgeSet.atlas = new GlyphAtlas(family, 500);
            this.glyphFamily = family;
            this.glyphKey = '';
        }
        const graph = this.graph;
        const key = `${graph.structureVersion}:${graph.labelsVersion}:${graph.nodeStyleVersion}:${this.labelOptionsVersion}`;
        if (key !== this.glyphKey) {
            this.glyphKey = key;
            this.buildGlyphs();
        }
        if (nodeSet.count + edgeSet.count === 0) return false;
        const ellipsis = nodeSet.atlas.glyph('…');
        for (const set of this.glyphSets) this.uploadAtlas(set);

        // Per frame: thresholds, colors
        const f = new Float32Array(this.labelParamData), u = new Uint32Array(this.labelParamData);
        f[0] = opts.minNodeRadius ?? 16;
        f[1] = opts.visibleAtZoom === undefined || this.camera.getZoom() >= opts.visibleAtZoom ? 1 : 0;
        f[2] = this.labelColor ? 1 : 0;
        const halo = opts.halo ?? false;
        f[3] = halo === false ? 0 : 1;
        u[4] = ellipsis?.index ?? 0;
        if (this.labelColor) f.set(parseColor(this.labelColor), 8);
        const [br, bg, bb, ba] = this.backgroundColor;
        f.set(halo === true || halo === false ? [br, bg, bb, Math.min(ba, 0.85)] : parseColor(halo), 12);
        const dark = br * 0.2126 + bg * 0.7152 + bb * 0.0722 < 0.5 || ba < 0.5;
        f.set(this.labelColor ? parseColor(this.labelColor) : dark ? [235 / 255, 235 / 255, 245 / 255, 0.95] : [20 / 255, 20 / 255, 30 / 255, 0.9], 16);
        // Edge labels: on, and next to nodes of 16+ px (as on Canvas2D)
        const edgeOpts = opts.edges ?? true;
        const unitRadius = this.nodeScale * 0.01 * Math.abs(this.camera.matrix[0]) * this.canvas.clientWidth * 0.5;
        const maxSize = this.maxVisibleNodeSize();
        const maxRadius = maxSize <= 0 ? 0
            : Math.min(this.maxNodeSize > 0 ? this.maxNodeSize : Infinity, Math.max(this.minNodeSize, maxSize * unitRadius));
        f.set(typeof edgeOpts === 'object' && edgeOpts.color !== undefined ? parseColor(edgeOpts.color) : [160 / 255, 155 / 255, 175 / 255, 0.85], 20);
        f[24] = edgeOpts !== false && maxRadius >= 16 ? 1 : 0;
        f[25] = Math.max(2.5, unitRadius);
        this.device.queue.writeBuffer(this.labelParams!, 0, this.labelParamData);

        if (this.labelBindDirty) {
            this.labelBindDirty = false;
            const buffer = (b: GPUBuffer) => ({ buffer: b });
            for (const set of this.glyphSets) {
                if (!set.buffer || !set.texture || !set.metrics) continue;
                set.bindGroup = this.device.createBindGroup({
                    layout: this.labelBindGroupLayout,
                    entries: [
                        { binding: 0, resource: buffer(this.nodeUniformBuffer) },
                        { binding: 1, resource: buffer(this.labelParams!) },
                        { binding: 2, resource: set.texture.createView() },
                        { binding: 3, resource: this.glyphSampler! },
                        { binding: 4, resource: buffer(this.gpuPositions) },
                        { binding: 5, resource: buffer(this.gpuColors) },
                        { binding: 6, resource: buffer(this.gpuSizes) },
                        { binding: 7, resource: buffer(this.gpuSelection) },
                        { binding: 8, resource: buffer(set.buffer) },
                        { binding: 9, resource: buffer(set.metrics) },
                        { binding: 10, resource: buffer(this.gpuEdges) },
                    ],
                });
            }
        }
        return true;
    }

    /** A set's atlas pixels and glyph metrics, uploaded (what changed) */
    private uploadAtlas(set: GlyphSet): void {
        const atlas = set.atlas;
        if (!atlas || atlas.glyphCount === 0) return;
        if (!set.texture || atlas.grown || set.texture.height !== atlas.height) {
            set.texture?.destroy();
            set.texture = this.device.createTexture({
                size: [atlas.width, atlas.height], format: 'r8unorm',
                usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            });
            atlas.dirtyFrom = 0;
            atlas.dirtyTo = atlas.height;
            this.labelBindDirty = true;
        }
        if (atlas.dirtyTo <= atlas.dirtyFrom) return;
        const y0 = atlas.dirtyFrom, y1 = Math.min(atlas.dirtyTo, atlas.height);
        this.device.queue.writeTexture(
            { texture: set.texture, origin: [0, y0] },
            atlas.data, { offset: y0 * atlas.width, bytesPerRow: atlas.width },
            [atlas.width, y1 - y0],
        );
        const metricBytes = atlas.glyphCount * 16;
        if (!set.metrics || set.metrics.size < metricBytes) {
            set.metrics?.destroy();
            set.metrics = this.createBuffer({
                size: Math.max(256, 2 ** Math.ceil(Math.log2(metricBytes))),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            }, 'the label glyph metrics');
            this.labelBindDirty = true;
        }
        this.device.queue.writeBuffer(set.metrics, 0, atlas.metrics.buffer, 0, metricBytes);
        atlas.clean();
    }

    /** Lay every node's and edge's label out as glyph instances (see LABEL_SHADER), and upload them */
    private buildGlyphs(): void {
        const graph = this.graph;
        const format = this.options.labels?.format;
        const edgeOpts = this.options.labels?.edges ?? true;
        const property = typeof edgeOpts === 'object' ? edgeOpts.property : undefined;
        const [nodeSet, edgeSet] = this.glyphSets;
        this.layoutGlyphs(nodeSet.atlas!, nodeSet, Math.min(graph.nodeSlots, this.gpuNodeCapacity), true,
            (id) => graph.isNodeActive(id) ? this.labelText(id, format) : null, 'labels');
        this.layoutGlyphs(edgeSet.atlas!, edgeSet, edgeOpts === false ? 0 : Math.min(graph.edgeSlots, this.gpuEdgeCapacity), false,
            (eid) => this.edgeLabelText(eid, property), 'edge labels');
    }

    /** Glyph instances for items 0 .. count - 1 (text or null), into a set's buffer */
    private layoutGlyphs(
        atlas: GlyphAtlas, set: GlyphSet, count: number, ellipsize: boolean,
        textOf: (id: number) => string | null, what: string,
    ): void {
        const ellipsis = ellipsize ? atlas.glyph('…') : null;
        let words = set.words;
        let floats = new Float32Array(words.buffer);
        let n = 0;
        const push = (item: number, glyph: number, start: number, pen: number, kind: number, k: number) => {
            if ((n + 1) * 8 > words.length) {
                const grown = new Uint32Array(Math.max(1024, words.length * 2));
                grown.set(words);
                words = grown;
                floats = new Float32Array(words.buffer);
            }
            const o = n * 8;
            words[o] = item;
            words[o + 1] = glyph;
            words[o + 2] = start;
            floats[o + 4] = pen;
            words[o + 6] = kind;
            words[o + 7] = k;
            n++;
        };
        for (let id = 0; id < count; id++) {
            const text = textOf(id);
            if (text === null) continue;
            const start = n;
            let pen = 0, k = 0;
            for (const char of text) {
                const glyph = atlas.glyph(char);
                if (!glyph) continue; // atlas full, or no 2D canvas
                push(id, glyph.index, start, pen, glyph.empty ? 2 : 0, k);
                pen += glyph.advance;
                k++;
            }
            if (k === 0) continue;
            if (ellipsis) push(id, ellipsis.index, start, 0, 1, k);
            // The label's glyph count and width, on each of its instances
            for (let i = start; i < n; i++) {
                words[i * 8 + 3] = k;
                floats[i * 8 + 5] = pen;
            }
        }
        set.words = words;
        set.count = n;
        if (n === 0) return;
        const bytes = n * 32;
        if (!set.buffer || set.buffer.size < bytes) {
            set.buffer?.destroy();
            set.buffer = this.createBuffer({
                size: 2 ** Math.ceil(Math.log2(Math.max(bytes, 1024))),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            }, `the ${what}' ${n} glyphs`);
            this.labelBindDirty = true;
        }
        this.device.queue.writeBuffer(set.buffer, 0, words.buffer, 0, bytes);
    }

    // =========================================================
    // Picking
    // =========================================================
    // What's drawn at a point, exactly as drawn: the same vertex
    // shaders render ids (nodes over edges) into a tiny r32uint target
    // around the point, with hit areas a bit bigger (nodes × 1.2, lines
    // + 3 px each side, like the CPU picking), and the middle texel is
    // read back. One pick at a time; the GPU's positions are the ones
    // used (current even while the GPU layout runs).

    private pickQueue: Promise<unknown> = Promise.resolve();

    get canPick(): boolean {
        return true;
    }

    /** What's at a point (canvas px): a node or edge slot, or null */
    pick(x: number, y: number): Promise<{ type: 'node' | 'edge'; slot: number } | null> {
        const run = this.pickQueue.then(() => this.pickNow(x, y));
        this.pickQueue = run.catch(() => null);
        return run;
    }

    private async pickNow(x: number, y: number): Promise<{ type: 'node' | 'edge'; slot: number } | null> {
        if (!this.initialized || this.destroyed) return null;
        // Bring the data up to date (positions, edges...)
        if (this.isDirty()) this.renderFrame(performance.now());
        if (this.bindGroupsDirty) this.createBindGroups();
        const device = this.device;

        // The camera, zoomed onto a PICK_SIZE square of pixels, its middle
        // texel's center on the point
        this.camera.update();
        const W = this.canvas.width, H = this.canvas.height, S = PICK_SIZE;
        const ox = x - S / 2 - 0.5, oy = y - S / 2 - 0.5;
        const cx = (ox + S / 2) / W * 2 - 1, cy = 1 - (oy + S / 2) / H * 2;
        const hx = S / W, hy = S / H;
        const node = this.nodeUniforms.slice(), edge = this.edgeUniforms.slice();
        const m = this.camera.matrix;
        for (const u of [node, edge]) {
            u.set(m, 0);
            u[0] = m[0] / hx;
            u[5] = m[5] / hy;
            u[8] = (m[8] - cx) / hx;
            u[9] = (m[9] - cy) / hy;
            u[12] = S;
            u[13] = S;
        }
        node[21] = 0;                       // every instance (not the culled view's lists)
        node[22] = PICK_NODE_SCALE;
        edge[22] = 0;
        edge[23] = PICK_SLACK * this.pixelRatio;
        device.queue.writeBuffer(this.pickNodeUniforms!, 0, node);
        device.queue.writeBuffer(this.pickEdgeUniforms!, 0, edge);

        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: this.pickTarget!.createView(),
                clearValue: { r: 0, g: 0, b: 0, a: 0 },
                loadOp: 'clear', storeOp: 'store',
            }],
        });
        const arrow = this.arrows ? 3 : 0;
        if (this.visibleEdges > 0) {
            pass.setPipeline(this.edgePickPipeline);
            pass.setBindGroup(0, this.edgePickBindGroup);
            pass.draw(6 + arrow, this.drawnEdges);
            if (this.curveCount > 0) {
                pass.setPipeline(this.curvePickPipeline);
                pass.setBindGroup(0, this.curvePickBindGroup);
                pass.draw(6 * CURVE_SEGMENTS + arrow, this.curveCount);
            }
        }
        const nodeCount = Math.min(this.graph.nodeSlots, this.gpuNodeCapacity);
        if (nodeCount > 0) {
            pass.setPipeline(this.nodePickPipeline);
            pass.setBindGroup(0, this.nodePickBindGroup);
            pass.draw(6, nodeCount);
        }
        pass.end();
        encoder.copyTextureToBuffer(
            { texture: this.pickTarget!, origin: [S / 2, S / 2] },
            { buffer: this.pickRead!, bytesPerRow: 256 },
            [1, 1],
        );
        // The curve list as of now (entries can move later)
        const curveSlots = this.curveSlots.slice(0, this.curveCount);
        device.queue.submit([encoder.finish()]);

        const read = this.pickRead!;
        try {
            await read.mapAsync(GPUMapMode.READ);
        } catch {
            return null; // device lost, destroyed
        }
        if (device !== this.device) return null;
        const value = new Uint32Array(read.getMappedRange(0, 4).slice(0))[0];
        read.unmap();
        if (value === 0) return null;
        if (value >>> 31) return { type: 'edge', slot: (value & 0x7FFFFFFF) - 1 };
        if (value & (1 << 30)) {
            const k = (value & 0x3FFFFFFF) - 1;
            return k < curveSlots.length ? { type: 'edge', slot: curveSlots[k] } : null;
        }
        return { type: 'node', slot: value - 1 };
    }

    // =========================================================
    // Queries (from the GPU's positions)
    // =========================================================

    /** Run a query pass and read back the first `words` words of its output */
    private async query(pipeline: GPUComputePipeline, init: Uint32Array<ArrayBuffer>, box: number[], words: (count: number) => number): Promise<Uint32Array | null> {
        const run = this.pickQueue.then(async () => {
            if (!this.initialized || this.destroyed) return null;
            if (this.isDirty()) this.renderFrame(performance.now());
            if (this.bindGroupsDirty) this.createBindGroups();
            const device = this.device;
            const n = Math.min(this.graph.nodeSlots, this.gpuNodeCapacity);
            const params = new ArrayBuffer(32);
            new Float32Array(params, 0, 4).set(box);
            new Uint32Array(params, 16, 1)[0] = n;
            new Float32Array(params, 20, 1)[0] = this.nodeScale * 0.01;
            device.queue.writeBuffer(this.queryParams!, 0, params);
            device.queue.writeBuffer(this.queryOut!, 0, init);
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, this.queryBindGroup);
            pass.dispatchWorkgroups(Math.max(1, Math.ceil(n / 64)));
            pass.end();
            const size = Math.min(words(n), 5 + n) * 4;
            const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            encoder.copyBufferToBuffer(this.queryOut!, 0, read, 0, size);
            device.queue.submit([encoder.finish()]);
            try {
                await read.mapAsync(GPUMapMode.READ);
            } catch {
                return null;
            }
            const out = new Uint32Array(read.getMappedRange().slice(0));
            read.unmap();
            read.destroy();
            return device === this.device ? out : null;
        });
        this.pickQueue = run.catch(() => null);
        return run;
    }

    /** Bounds of the visible nodes with their radius (world), from the GPU's positions; null if none */
    async nodeBounds(): Promise<[number, number, number, number] | null> {
        const init = new Uint32Array([0xFFFFFFFF, 0xFFFFFFFF, 0, 0, 0]);
        const out = await this.query(this.boundsPipeline, init, [0, 0, 0, 0], () => 4);
        if (!out || out[0] === 0xFFFFFFFF) return null;
        const [minX, minY, maxX, maxY] = [...out.subarray(0, 4)].map(unkey);
        return [minX, minY, maxX, maxY];
    }

    /** Visible nodes whose centers are in a box (world), from the GPU's positions, in id order */
    async nodesInBox(minX: number, minY: number, maxX: number, maxY: number): Promise<number[]> {
        const out = await this.query(this.boxPipeline, new Uint32Array(5), [minX, minY, maxX, maxY], (n) => 5 + n);
        if (!out) return [];
        return [...out.subarray(5, 5 + out[4])].sort((a, b) => a - b);
    }

    get canQuery(): boolean {
        return true;
    }

    // =========================================================
    // Culling
    // =========================================================

    /**
     * Before the render pass: reset the draw arguments, and let the
     * three culling passes fill the visible lists and instance counts
     */
    private cull(encoder: GPUCommandEncoder, nodeCount: number, arrow: number): void {
        const args = this.indirectArgs;
        args.fill(0);
        args[0] = 6;
        args[INDIRECT_STRIDE / 4] = 6 + arrow;
        args[INDIRECT_STRIDE / 2] = 6 * CURVE_SEGMENTS + arrow;
        this.device.queue.writeBuffer(this.indirect!, 0, args);

        // Room for line widths, arrowheads, halos: generous
        const m = this.edgeUniforms;
        const widest = Math.max(m[16], this.graph.maxEdgeWidth * this.pixelRatio, 4) * 2 + 1;
        const margin = widest + (this.arrows ? 6 + widest * 2 : 0) + 4;
        const counts = [nodeCount, this.drawnEdges, this.curveCount];
        const params = this.cullParamData;
        params.set(this.nodeUniforms.subarray(0, 14), 0);    // camera, viewport
        params[14] = this.nodeScale;
        params[15] = this.nodeUniforms[17];                   // min / max node px
        params[16] = this.nodeUniforms[18];
        params[18] = margin;
        params[19] = this.arrows ? 1 : 0;
        const pass = encoder.beginComputePass();
        for (let k = 0; k < 3; k++) {
            if (counts[k] === 0) continue;
            new Uint32Array(params.buffer)[17] = counts[k];
            this.device.queue.writeBuffer(this.cullParams[k], 0, params);
            const groups = Math.ceil(counts[k] / 64);
            pass.setBindGroup(0, this.cullBindGroups[k]);
            // Mark & count per workgroup, scan the counts, scatter: in id order
            pass.setPipeline(this.cullPipelines[k]);
            pass.dispatchWorkgroups(groups);
            pass.setPipeline(this.scanPipeline);
            pass.dispatchWorkgroups(1);
            pass.setPipeline(this.scatterPipeline);
            pass.dispatchWorkgroups(groups);
        }
        pass.end();
    }

    // =========================================================
    // Shared positions (PositionTarget, for the GPU layout)
    // =========================================================

    acquirePositions(slots: number): GPUBuffer {
        if (!this.externalPositions) {
            this.externalPositions = true;
            this.graph.trackPositionEdits(true);
        }
        if (slots > this.gpuNodeCapacity) {
            this.reallocNodeBuffers(slots);
            this.graph.dirtyNodes = true;
            this.graph.dirtyNodeAttributes = true; // new buffers: colors/sizes too
        }
        return this.gpuPositions;
    }

    releasePositions(): void {
        if (!this.externalPositions) return;
        this.flushPositionEdits();
        this.externalPositions = false;
        this.graph.trackPositionEdits(false);
        // CPU positions are in sync again
        this.graph.dirtyNodes = true;
        this.invalidate();
    }

    positionsChanged(): void {
        this.invalidate();
    }

    /** The GPU device (for the GPU layout) */
    getDevice(): GPUDevice | null {
        return this.device ?? null;
    }

    protected destroyBackend(): void {
        this.gpuPositions?.destroy();
        this.gpuColors?.destroy();
        this.gpuSizes?.destroy();
        this.gpuSelection?.destroy();
        this.gpuStyles?.destroy();
        this.atlasTexture?.destroy();
        this.gpuEdges?.destroy();
        this.gpuCurves?.destroy();
        this.visibleNodeList?.destroy();
        this.visibleEdgeList?.destroy();
        this.visibleCurveList?.destroy();
        this.indirect?.destroy();
        for (const set of this.glyphSets) {
            set.buffer?.destroy();
            set.texture?.destroy();
            set.metrics?.destroy();
        }
        this.labelParams?.destroy();
        this.pickTarget?.destroy();
        this.queryOut?.destroy();
        this.queryParams?.destroy();
        this.pickRead?.destroy();
        this.pickNodeUniforms?.destroy();
        this.pickEdgeUniforms?.destroy();
        for (const b of this.cullParams) b.destroy();
        for (const b of [...this.cullMarks, ...this.cullGroups]) b?.destroy();
        this.nodeUniformBuffer?.destroy();
        this.edgeUniformBuffer?.destroy();
        this.msaaTexture?.destroy();
        for (const t of this.densityTargets ?? []) t.destroy();
        this.timing?.querySet.destroy();
        this.timing?.resolve.destroy();
        this.timing?.read.destroy();
        this.device?.destroy();
    }
}

/** A float back from its order-preserving u32 key (see QUERY_SHADER) */
function unkey(k: number): number {
    const bits = k & 0x80000000 ? (k & 0x7FFFFFFF) >>> 0 : (~k) >>> 0;
    return new Float32Array(new Uint32Array([bits]).buffer)[0];
}

/**
 * A device with as much as the GPU allows of the limits we need, not
 * WebGPU's (small) defaults; with the defaults if that's refused
 */
async function requestDevice(adapter: GPUAdapter): Promise<GPUDevice> {
    const limits = requiredLimits(adapter);
    // GPU frame timing (RenderStats.gpuTime), where supported
    const features: GPUFeatureName[] = adapter.features?.has('timestamp-query') ? ['timestamp-query'] : [];
    if (Object.keys(limits).length > 0 || features.length > 0) {
        try {
            return await adapter.requestDevice({ requiredLimits: limits, requiredFeatures: features });
        } catch {
            // Fall through
        }
    }
    return await adapter.requestDevice();
}
