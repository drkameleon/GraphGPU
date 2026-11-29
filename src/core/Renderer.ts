// ============================================================
// graphGPU - WebGPU Renderer
// ============================================================
// The WebGPU backend: device setup (and recovery from device
// loss), pipelines, buffers, draws. Node positions live in a
// storage buffer the edge shader reads too (and the GPU layout
// writes into). What to upload when, labels and the rest are
// shared with the other backends (BaseRenderer).
// ============================================================

import type { PositionTarget } from '../layout/GPUForceLayout';
import { NODE_SHADER, EDGE_SHADER } from '../shaders';
import { CURVE_SEGMENTS } from './EdgeCurves';
import { requiredLimits, deviceLimits, formatBytes, DEFAULT_LIMITS, type DeviceLimits } from './limits';
import type { AtlasLevel } from './IconAtlas';
import { BaseRenderer, NODE_UNIFORM_SIZE, EDGE_UNIFORM_SIZE, EDGE_WORDS, EDGE_BYTES } from './BaseRenderer';

/** Waits between attempts to get a new device after a device loss, ms */
const RECOVERY_DELAYS = [0, 250, 1000, 4000];

export class Renderer extends BaseRenderer implements PositionTarget {
    private device!: GPUDevice;
    private context!: GPUCanvasContext;
    private format!: GPUTextureFormat;
    private msaaTexture: GPUTexture | null = null;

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
        this.gpuCurves = null;
        this.timing = null;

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

    /** Most node slots the buffers can hold: colors are 16 B per node, positions a storage binding */
    protected maxNodeSlots(): number {
        return Math.min(Math.floor(this.limits.maxBufferSize / 16), Math.floor(this.limits.maxStorageBufferBindingSize / 8));
    }

    /** Most edge slots the edge buffer can hold (16 B per edge) */
    protected maxEdgeSlots(): number {
        return Math.floor(this.limits.maxBufferSize / EDGE_BYTES);
    }

    protected limitDescription(what: 'nodes' | 'edges'): string {
        return what === 'nodes'
            ? `maxBufferSize ${formatBytes(this.limits.maxBufferSize)}, maxStorageBufferBindingSize ${formatBytes(this.limits.maxStorageBufferBindingSize)}`
            : `maxBufferSize ${formatBytes(this.limits.maxBufferSize)}`;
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
            ],
        });
        const nodeBindGroupLayout = this.nodeBindGroupLayout;

        this.nodePipeline = this.device.createRenderPipeline({
            layout: this.device.createPipelineLayout({
                bindGroupLayouts: [nodeBindGroupLayout],
            }),
            vertex: {
                module: nodeModule,
                entryPoint: 'vs_node',
                buffers: [
                    {
                        // positions: vec2f per instance
                        arrayStride: 8,
                        stepMode: 'instance',
                        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
                    },
                    {
                        // colors: vec4f per instance
                        arrayStride: 16,
                        stepMode: 'instance',
                        attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }],
                    },
                    {
                        // sizes: f32 per instance
                        arrayStride: 4,
                        stepMode: 'instance',
                        attributes: [{ shaderLocation: 2, offset: 0, format: 'float32' }],
                    },
                    {
                        // flags: u32 per instance (selected, hidden)
                        arrayStride: 4,
                        stepMode: 'instance',
                        attributes: [{ shaderLocation: 3, offset: 0, format: 'uint32' }],
                    },
                    {
                        // style: shape | border | icon, border color
                        arrayStride: 8,
                        stepMode: 'instance',
                        attributes: [{ shaderLocation: 4, offset: 0, format: 'uint32x2' }],
                    },
                ],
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
                buffers: [{
                    // Per-instance: endpoints (2 × u32, lane in the source's top bits)
                    // + color (rgba8, a = 0 → hidden)
                    arrayStride: EDGE_BYTES,
                    stepMode: 'instance',
                    attributes: [
                        { shaderLocation: 0, offset: 0, format: 'uint32x2' },   // src | lane, tgt
                        { shaderLocation: 1, offset: 8, format: 'unorm8x4' },   // color
                        { shaderLocation: 2, offset: 12, format: 'uint32' },    // style
                    ],
                }],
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
        this.createNodeBindGroup();
    }

    /** (Re)create the node bind group: it references the atlas texture */
    private createNodeBindGroup(): void {
        this.nodeBindGroup = this.device.createBindGroup({
            layout: this.nodeBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.nodeUniformBuffer } },
                { binding: 1, resource: this.atlasTexture!.createView() },
                { binding: 2, resource: this.atlasSampler! },
            ],
        });
    }

    /** (Re)create the edge bind group: it references the positions buffer */
    private createEdgeBindGroup(): void {
        this.edgeBindGroup = this.device.createBindGroup({
            layout: this.edgeBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.edgeUniformBuffer } },
                { binding: 1, resource: { buffer: this.gpuPositions } },
                { binding: 2, resource: { buffer: this.gpuSizes } },
            ],
        });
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
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuSizes = this.createBuffer({
            size: cap * 4,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuSelection = this.createBuffer({
            size: cap * 4,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        }, what);
        this.gpuStyles = this.createBuffer({
            size: cap * 8,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        }, what);
        this.createEdgeBindGroup();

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
        this.gpuEdges = this.createBuffer({
            size: cap * EDGE_BYTES, // src, tgt, packed color, style
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        }, `the edge buffer for ${cap} edges`);
    }

    protected allocCurveBuffer(cap: number): void {
        this.gpuCurves?.destroy();
        this.gpuCurves = this.createBuffer({
            size: cap * EDGE_BYTES,
            usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        }, `the curved-edge buffer for ${cap} edges`);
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
            this.createNodeBindGroup();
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
        this.device.queue.writeBuffer(this.nodeUniformBuffer, 0, this.nodeUniforms);
        this.device.queue.writeBuffer(this.edgeUniformBuffer, 0, this.edgeUniforms);

        const encoder = this.device.createCommandEncoder();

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

        // Draw edges first (behind nodes) - 6 verts per quad, instanced
        if (this.visibleEdges > 0) {
            pass.setPipeline(this.edgePipeline);
            pass.setBindGroup(0, this.edgeBindGroup);
            pass.setVertexBuffer(0, this.gpuEdges);
            // A quad per edge, + a triangle for its arrowhead
            const arrow = this.arrows ? 3 : 0;
            pass.draw(6 + arrow, this.drawnEdges);
            if (this.curveCount > 0) {
                pass.setPipeline(this.curvePipeline);
                pass.setVertexBuffer(0, this.gpuCurves!);
                pass.draw(6 * CURVE_SEGMENTS + arrow, this.curveCount);
            }
        }

        // Draw nodes
        if (nodeCount > 0) {
            pass.setPipeline(this.nodePipeline);
            pass.setBindGroup(0, this.nodeBindGroup);
            pass.setVertexBuffer(0, this.gpuPositions);
            pass.setVertexBuffer(1, this.gpuColors);
            pass.setVertexBuffer(2, this.gpuSizes);
            pass.setVertexBuffer(3, this.gpuSelection);
            pass.setVertexBuffer(4, this.gpuStyles);
            pass.draw(6, nodeCount); // 6 vertices per quad, instanced
        }

        pass.end();
        const timed = this.resolveTiming(encoder);
        this.device.queue.submit([encoder.finish()]);
        if (timed) this.readTiming();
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
        this.nodeUniformBuffer?.destroy();
        this.edgeUniformBuffer?.destroy();
        this.msaaTexture?.destroy();
        this.timing?.querySet.destroy();
        this.timing?.resolve.destroy();
        this.timing?.read.destroy();
        this.device?.destroy();
    }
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
