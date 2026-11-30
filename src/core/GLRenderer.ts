// ============================================================
// graphGPU - WebGL2 Renderer (fallback backend)
// ============================================================
// For browsers / machines without WebGPU: the same drawing as the
// WebGPU backend, on WebGL2. Node positions and sizes live in float
// textures the shaders fetch by node id (WebGL2 vertex shaders
// can't read storage buffers); colors, flags and edge instances
// are instanced vertex attributes with the same layouts as on
// WebGPU, so all the staging, packing and incremental updates are
// shared (BaseRenderer). No GPU layout here: layouts run on the CPU.
// ============================================================

import { BaseRenderer, EDGE_WORDS, EDGE_BYTES } from './BaseRenderer.js';
import { CURVE_SEGMENTS } from './EdgeCurves.js';
import type { AtlasLevel } from './IconAtlas.js';
import {
    TEXTURE_WIDTH,
    GL_NODE_VS, GL_NODE_FS, GL_EDGE_VS, GL_CURVE_VS, GL_EDGE_FS,
} from '../shaders/gl.js';

/** Vertex buffers can't be bigger than what fits a signed 32-bit size */
const MAX_BUFFER_BYTES = 0x7fffffff;

interface Program {
    program: WebGLProgram;
    uniforms: Record<string, WebGLUniformLocation | null>;
}

const COMMON_UNIFORMS = ['u_col0', 'u_col1', 'u_col2', 'u_viewport', 'u_nodeScale', 'u_dim', 'u_minNodePx', 'u_maxNodePx', 'u_positions', 'u_sizes', 'u_pixelRatio'];
const NODE_UNIFORMS = [...COMMON_UNIFORMS, 'u_atlas', 'u_atlasRows'];
const EDGE_UNIFORMS = [...COMMON_UNIFORMS, 'u_edgeOpacity', 'u_edgeWidth', 'u_arrows'];

export class GLRenderer extends BaseRenderer {
    private gl: WebGL2RenderingContext | null = null;

    private nodeProgram!: Program;
    private edgeProgram!: Program;
    private curveProgram!: Program;

    // Node data: positions & sizes in textures (fetched by id),
    // colors & flags as instanced attributes
    private positionsTexture: WebGLTexture | null = null;
    private sizesTexture: WebGLTexture | null = null;
    private colorsBuffer: WebGLBuffer | null = null;
    private flagsBuffer: WebGLBuffer | null = null;
    private stylesBuffer: WebGLBuffer | null = null;
    /** Node icons and images (1×1 until there are some) */
    private atlasTexture: WebGLTexture | null = null;
    /** Texture rows (TEXTURE_WIDTH nodes each) */
    private textureRows = 0;
    /** Positions / sizes padded to whole texture rows, for uploads */
    private positionStage = new Float32Array(0);
    private sizeStage = new Float32Array(0);

    // Edge instances (12 bytes each, as on WebGPU)
    private edgesBuffer: WebGLBuffer | null = null;
    private curvesBuffer: WebGLBuffer | null = null;

    private nodeVAO: WebGLVertexArrayObject | null = null;
    private edgeVAO: WebGLVertexArrayObject | null = null;
    private curveVAO: WebGLVertexArrayObject | null = null;

    private maxTextureSize = 4096;

    // =========================================================
    // Context
    // =========================================================

    private onContextLost = (e: Event) => {
        // Tell the browser we'll handle restoring it
        e.preventDefault();
        if (this.destroyed) return;
        this.initialized = false;
        this.options.onDeviceLost?.({ reason: 'context lost', message: 'the WebGL context was lost' });
        this.onDeviceLost?.();
        this.forgetGPUState();
    };

    private onContextRestored = () => {
        if (this.destroyed) return;
        if (!this.setupGL()) {
            this.reportError('device-lost', "graphGPU: the WebGL context was lost and couldn't be restored");
        }
    };

    protected async setupBackend(): Promise<boolean> {
        if (typeof WebGL2RenderingContext === 'undefined') return false;
        let gl: WebGL2RenderingContext | null = null;
        try {
            gl = this.canvas.getContext('webgl2', {
                antialias: this.antialias,
                alpha: true,
                premultipliedAlpha: true,
                preserveDrawingBuffer: false,
                powerPreference: 'high-performance',
            });
        } catch {
            gl = null;
        }
        if (!gl || this.destroyed) return false;
        this.gl = gl;
        this.canvas.addEventListener('webglcontextlost', this.onContextLost);
        this.canvas.addEventListener('webglcontextrestored', this.onContextRestored);
        return this.setupGL();
    }

    /** Create everything on the (new or restored) context */
    private setupGL(): boolean {
        const gl = this.gl!;
        try {
            this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
            this.nodeProgram = this.program(GL_NODE_VS, GL_NODE_FS, NODE_UNIFORMS);
            this.edgeProgram = this.program(GL_EDGE_VS, GL_EDGE_FS, EDGE_UNIFORMS);
            this.curveProgram = this.program(GL_CURVE_VS, GL_EDGE_FS, EDGE_UNIFORMS);
        } catch (err) {
            this.reportError('internal', `graphGPU: ${(err as Error).message}`);
            return false;
        }
        this.nodeVAO = gl.createVertexArray();
        this.edgeVAO = gl.createVertexArray();
        this.curveVAO = gl.createVertexArray();
        this.atlasTexture = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.atlasTexture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
        this.atlasVersion = -1; // (re)upload it, if there are icons

        this.resizeCanvas(true);
        this.allocateBuffers();
        this.initialized = true;
        this.invalidate();
        return true;
    }

    private program(vs: string, fs: string, uniforms: string[]): Program {
        const gl = this.gl!;
        const compile = (type: number, source: string) => {
            const shader = gl.createShader(type)!;
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) {
                throw new Error(`WebGL shader: ${gl.getShaderInfoLog(shader)}`);
            }
            return shader;
        };
        const program = gl.createProgram()!;
        gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
        gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) {
            throw new Error(`WebGL program: ${gl.getProgramInfoLog(program)}`);
        }
        const locations: Program['uniforms'] = {};
        for (const name of uniforms) locations[name] = gl.getUniformLocation(program, name);
        return { program, uniforms: locations };
    }

    protected destroyBackend(): void {
        this.canvas.removeEventListener('webglcontextlost', this.onContextLost);
        this.canvas.removeEventListener('webglcontextrestored', this.onContextRestored);
        const gl = this.gl;
        if (!gl) return;
        gl.deleteTexture(this.positionsTexture);
        gl.deleteTexture(this.sizesTexture);
        gl.deleteTexture(this.atlasTexture);
        for (const b of [this.colorsBuffer, this.flagsBuffer, this.stylesBuffer, this.edgesBuffer, this.curvesBuffer]) gl.deleteBuffer(b);
        for (const v of [this.nodeVAO, this.edgeVAO, this.curveVAO]) gl.deleteVertexArray(v);
        for (const p of [this.nodeProgram, this.edgeProgram, this.curveProgram]) if (p) gl.deleteProgram(p.program);
        this.gl = null;
    }

    protected maxTargetSize(): number {
        return this.maxTextureSize;
    }

    protected resizeTarget(): void {
        // The default framebuffer follows the canvas size by itself
    }

    protected backgroundChanged(): void {
        // The clear color is premultiplied when see-through: nothing to reconfigure
    }

    // =========================================================
    // Limits
    // =========================================================

    protected maxNodeSlots(): number {
        return TEXTURE_WIDTH * this.maxTextureSize;
    }

    protected maxEdgeSlots(): number {
        return Math.floor(MAX_BUFFER_BYTES / EDGE_BYTES);
    }

    protected limitDescription(what: 'nodes' | 'edges'): string {
        return what === 'nodes'
            ? `MAX_TEXTURE_SIZE ${this.maxTextureSize}: ${TEXTURE_WIDTH} × ${this.maxTextureSize} nodes`
            : 'WebGL buffer size';
    }

    // =========================================================
    // Buffers
    // =========================================================

    protected allocNodeBuffers(cap: number): void {
        const gl = this.gl!;
        const rows = Math.ceil(cap / TEXTURE_WIDTH);
        this.textureRows = rows;
        this.positionStage = new Float32Array(rows * TEXTURE_WIDTH * 2);
        this.sizeStage = new Float32Array(rows * TEXTURE_WIDTH);

        gl.deleteTexture(this.positionsTexture);
        gl.deleteTexture(this.sizesTexture);
        this.positionsTexture = this.texture(gl.RG32F, rows);
        this.sizesTexture = this.texture(gl.R32F, rows);

        gl.deleteBuffer(this.colorsBuffer);
        gl.deleteBuffer(this.flagsBuffer);
        gl.deleteBuffer(this.stylesBuffer);
        this.colorsBuffer = this.buffer(cap * 16);
        this.flagsBuffer = this.buffer(cap * 4);
        this.stylesBuffer = this.buffer(cap * 8);

        // Instanced attributes: color (vec4f), flags (u32)
        gl.bindVertexArray(this.nodeVAO);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.colorsBuffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
        gl.vertexAttribDivisor(0, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.flagsBuffer);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 4, 0);
        gl.vertexAttribDivisor(1, 1);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.stylesBuffer);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribIPointer(2, 2, gl.UNSIGNED_INT, 8, 0);
        gl.vertexAttribDivisor(2, 1);
        gl.bindVertexArray(null);
    }

    private texture(internalFormat: number, rows: number): WebGLTexture {
        const gl = this.gl!;
        const texture = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, TEXTURE_WIDTH, Math.max(1, rows));
        // Fetched with texelFetch: no filtering, no mips
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        return texture;
    }

    private buffer(bytes: number): WebGLBuffer {
        const gl = this.gl!;
        const buffer = gl.createBuffer()!;
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, Math.max(16, bytes), gl.DYNAMIC_DRAW);
        if (gl.getError() === gl.OUT_OF_MEMORY) {
            this.reportError('out-of-memory', `graphGPU: couldn't allocate a WebGL buffer of ${bytes} bytes`);
        }
        return buffer;
    }

    /** Edge instance attributes (as on WebGPU): ends (2 × u32), color (rgba8, normalized), style (u32) */
    private edgeAttributes(vao: WebGLVertexArrayObject | null, buffer: WebGLBuffer | null): void {
        const gl = this.gl!;
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribIPointer(0, 2, gl.UNSIGNED_INT, EDGE_BYTES, 0);
        gl.vertexAttribDivisor(0, 1);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, EDGE_BYTES, 8);
        gl.vertexAttribDivisor(1, 1);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, EDGE_BYTES, 12);
        gl.vertexAttribDivisor(2, 1);
        gl.bindVertexArray(null);
    }

    protected allocEdgeBuffer(cap: number): void {
        this.gl!.deleteBuffer(this.edgesBuffer);
        this.edgesBuffer = this.buffer(cap * EDGE_BYTES);
        this.edgeAttributes(this.edgeVAO, this.edgesBuffer);
    }

    protected allocCurveBuffer(cap: number): void {
        this.gl!.deleteBuffer(this.curvesBuffer);
        this.curvesBuffer = this.buffer(cap * EDGE_BYTES);
        this.edgeAttributes(this.curveVAO, this.curvesBuffer);
    }

    // =========================================================
    // Writes
    // =========================================================

    /** Upload whole texture rows covering the first n nodes */
    private uploadRows(texture: WebGLTexture | null, format: number, stage: Float32Array, n: number): void {
        const gl = this.gl!;
        const rows = Math.min(this.textureRows, Math.ceil(n / TEXTURE_WIDTH));
        if (rows === 0) return;
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEXTURE_WIDTH, rows, format, gl.FLOAT, stage);
    }

    protected writePositions(n: number): void {
        this.positionStage.set(this.graph.positions.subarray(0, n * 2));
        this.uploadRows(this.positionsTexture, this.gl!.RG, this.positionStage, n);
    }

    protected writeSizes(n: number): void {
        this.sizeStage.set(this.graph.sizes.subarray(0, n));
        this.uploadRows(this.sizesTexture, this.gl!.RED, this.sizeStage, n);
    }

    protected writePosition(slot: number, x: number, y: number): void {
        const gl = this.gl!;
        gl.bindTexture(gl.TEXTURE_2D, this.positionsTexture);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, slot % TEXTURE_WIDTH, Math.floor(slot / TEXTURE_WIDTH), 1, 1,
            gl.RG, gl.FLOAT, new Float32Array([x, y]));
    }

    private write(buffer: WebGLBuffer | null, byteOffset: number, data: ArrayBufferView, elemOffset: number, elemCount: number): void {
        const gl = this.gl!;
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, byteOffset, data, elemOffset, elemCount);
    }

    protected writeColors(n: number): void {
        this.write(this.colorsBuffer, 0, this.graph.colors, 0, n * 4);
    }

    protected writeFlags(from: number, to: number): void {
        this.write(this.flagsBuffer, from * 4, this.nodeFlags, from, to - from);
    }

    protected writeStyles(n: number): void {
        this.write(this.stylesBuffer, 0, this.nodeStyleData, 0, n * 2);
    }

    protected writeAtlas(levels: AtlasLevel[]): void {
        const gl = this.gl!;
        gl.bindTexture(gl.TEXTURE_2D, this.atlasTexture);
        levels.forEach((level, i) => {
            gl.texImage2D(gl.TEXTURE_2D, i, gl.RGBA8, level.width, level.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, level.data);
        });
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAX_LEVEL, levels.length - 1);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }

    protected writeEdges(first: number, count: number): void {
        this.write(this.edgesBuffer, first * EDGE_BYTES, this.edgeData, first * EDGE_WORDS, count * EDGE_WORDS);
    }

    protected writeCurves(first: number, count: number): void {
        this.write(this.curvesBuffer, first * EDGE_BYTES, this.curveData, first * EDGE_WORDS, count * EDGE_WORDS);
    }

    protected writeEdgeColor(slot: number): void {
        this.write(this.edgesBuffer, slot * EDGE_BYTES + 8, this.edgeData, slot * EDGE_WORDS + 2, 1);
    }

    protected writeCurveColor(k: number): void {
        this.write(this.curvesBuffer, k * EDGE_BYTES + 8, this.curveData, k * EDGE_WORDS + 2, 1);
    }

    // =========================================================
    // Draw
    // =========================================================

    /** Common uniforms (camera, viewport...) and the node textures */
    private useProgram(p: Program, uniforms: Float32Array): void {
        const gl = this.gl!;
        const u = p.uniforms;
        gl.useProgram(p.program);
        gl.uniform4f(u.u_col0, uniforms[0], uniforms[1], uniforms[2], uniforms[3]);
        gl.uniform4f(u.u_col1, uniforms[4], uniforms[5], uniforms[6], uniforms[7]);
        gl.uniform4f(u.u_col2, uniforms[8], uniforms[9], uniforms[10], uniforms[11]);
        gl.uniform2f(u.u_viewport, uniforms[12], uniforms[13]);
        gl.uniform1f(u.u_nodeScale, this.nodeScale);
        gl.uniform1f(u.u_dim, this.nodeUniforms[16]);
        gl.uniform1f(u.u_minNodePx, this.nodeUniforms[17]);
        gl.uniform1f(u.u_maxNodePx, this.nodeUniforms[18]);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.positionsTexture);
        gl.uniform1i(u.u_positions, 0);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.sizesTexture);
        gl.uniform1i(u.u_sizes, 1);
        gl.uniform1f(u.u_pixelRatio, this.pixelRatio);
        if (p === this.nodeProgram) {
            gl.activeTexture(gl.TEXTURE2);
            gl.bindTexture(gl.TEXTURE_2D, this.atlasTexture);
            gl.uniform1i(u.u_atlas, 2);
            gl.uniform1f(u.u_atlasRows, this.nodeUniforms[19]);
        } else {
            gl.uniform1f(u.u_edgeOpacity, uniforms[14]);
            gl.uniform1f(u.u_edgeWidth, uniforms[16]);
            gl.uniform1f(u.u_arrows, uniforms[17]);
        }
    }

    protected draw(nodeCount: number): void {
        const gl = this.gl!;
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, this.canvas.width, this.canvas.height);
        const c = this.clearColor();
        gl.clearColor(c.r, c.g, c.b, c.a);
        gl.clear(gl.COLOR_BUFFER_BIT);

        // Straight alpha in, premultiplied out (as on WebGPU)
        gl.enable(gl.BLEND);
        gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.disable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);

        // Edges first (behind nodes): a quad each, + a triangle for its arrowhead
        if (this.visibleEdges > 0) {
            const arrow = this.arrows ? 3 : 0;
            this.useProgram(this.edgeProgram, this.edgeUniforms);
            gl.bindVertexArray(this.edgeVAO);
            gl.drawArraysInstanced(gl.TRIANGLES, 0, 6 + arrow, this.drawnEdges);
            if (this.curveCount > 0) {
                this.useProgram(this.curveProgram, this.edgeUniforms);
                gl.bindVertexArray(this.curveVAO);
                gl.drawArraysInstanced(gl.TRIANGLES, 0, 6 * CURVE_SEGMENTS + arrow, this.curveCount);
            }
        }

        if (nodeCount > 0) {
            this.useProgram(this.nodeProgram, this.nodeUniforms);
            gl.bindVertexArray(this.nodeVAO);
            gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, nodeCount);
        }
        gl.bindVertexArray(null);
    }
}
