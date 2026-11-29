// ============================================================
// graphGPU - Fake WebGL2 context (for tests)
// ============================================================
// Enough of WebGL2 for the GLRenderer to run: every call is a
// no-op, but draws, buffer and texture writes are recorded.
// ============================================================

import { vi } from 'vitest';

export const gl = {
    /** drawArraysInstanced calls: [vertexCount, instanceCount] */
    draws: [] as [number, number][],
    /** bufferSubData calls: bytes written */
    bufferWrites: [] as number[],
    /** texSubImage2D calls: [width, height] */
    textureWrites: [] as [number, number][],
    /** texImage2D calls: [level, width, height] */
    textureImages: [] as [number, number, number][],
    /** Shader sources compiled */
    shaders: [] as string[],
    contexts: [] as unknown[],
};

export function resetGL(): void {
    gl.draws = [];
    gl.bufferWrites = [];
    gl.textureWrites = [];
    gl.shaders = [];
    gl.contexts = [];
    gl.textureImages = [];
}

function fakeContext(): unknown {
    const handle = () => ({});
    const noop = () => {};
    let lost = false;
    const context = {
        MAX_TEXTURE_SIZE: 0x0D33, COMPILE_STATUS: 0x8B81, LINK_STATUS: 0x8B82,
        VERTEX_SHADER: 0x8B31, FRAGMENT_SHADER: 0x8B30, ARRAY_BUFFER: 0x8892, DYNAMIC_DRAW: 0x88E8,
        TEXTURE_2D: 0x0DE1, TEXTURE0: 0x84C0, TEXTURE1: 0x84C1, RG32F: 0x8230, R32F: 0x822E, RG: 0x8227, RED: 0x1903,
        FLOAT: 0x1406, UNSIGNED_INT: 0x1405, UNSIGNED_BYTE: 0x1401, NEAREST: 0x2600,
        TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800, FRAMEBUFFER: 0x8D40, COLOR_BUFFER_BIT: 0x4000,
        BLEND: 0x0BE2, DEPTH_TEST: 0x0B71, CULL_FACE: 0x0B44, TRIANGLES: 4, OUT_OF_MEMORY: 0x0505,
        SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303, ONE: 1,
        TEXTURE2: 0x84C2, RGBA8: 0x8058, RGBA: 0x1908, LINEAR: 0x2601, LINEAR_MIPMAP_LINEAR: 0x2703,
        TEXTURE_MAX_LEVEL: 0x813D, TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, CLAMP_TO_EDGE: 0x812F,
        getParameter: () => 4096,
        createShader: handle, createProgram: handle, createBuffer: handle, createTexture: handle, createVertexArray: handle,
        shaderSource: (_s: unknown, source: string) => { gl.shaders.push(source); },
        compileShader: noop, attachShader: noop, linkProgram: noop,
        getShaderParameter: () => true, getProgramParameter: () => true,
        getShaderInfoLog: () => '', getProgramInfoLog: () => '',
        getUniformLocation: handle,
        deleteShader: noop, deleteProgram: noop, deleteBuffer: noop, deleteTexture: noop, deleteVertexArray: noop,
        bindBuffer: noop, bufferData: noop,
        bufferSubData: (_t: number, _o: number, data: ArrayBufferView, _s: number, length: number) => {
            gl.bufferWrites.push(length * ((data as Uint32Array).BYTES_PER_ELEMENT ?? 1));
        },
        bindTexture: noop, texStorage2D: noop, texParameteri: noop,
        texImage2D: (_t: number, level: number, _f: number, w: number, h: number) => { gl.textureImages.push([level, w, h]); },
        texSubImage2D: (_t: number, _l: number, _x: number, _y: number, w: number, h: number) => { gl.textureWrites.push([w, h]); },
        bindVertexArray: noop, enableVertexAttribArray: noop, vertexAttribPointer: noop,
        vertexAttribIPointer: noop, vertexAttribDivisor: noop,
        useProgram: noop, uniform1f: noop, uniform2f: noop, uniform4f: noop, uniform1i: noop, activeTexture: noop,
        bindFramebuffer: noop, viewport: noop, clearColor: noop, clear: noop,
        enable: noop, disable: noop, blendFuncSeparate: noop,
        drawArraysInstanced: (_mode: number, _first: number, count: number, instances: number) => {
            gl.draws.push([count, instances]);
        },
        getError: () => 0,
        isContextLost: () => lost,
        lose: () => { lost = true; },
        restore: () => { lost = false; },
    };
    gl.contexts.push(context);
    return context;
}

/** Give a canvas a fake 'webgl2' context (and the WebGL2RenderingContext global) */
export function installFakeWebGL(canvas: HTMLCanvasElement): void {
    resetGL();
    vi.stubGlobal('WebGL2RenderingContext', class {});
    let context: unknown = null;
    const original = canvas.getContext.bind(canvas);
    Object.defineProperty(canvas, 'getContext', {
        configurable: true,
        value: ((type: string, ...args: unknown[]) => {
            if (type === 'webgl2') return (context ??= fakeContext());
            return (original as (...a: unknown[]) => unknown)(type, ...args);
        }) as typeof canvas.getContext,
    });
}
