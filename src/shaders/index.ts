// ============================================================
// graphGPU - WGSL Shaders
// ============================================================

import { MIN_MASS, OVERLAP_STIFFNESS } from '../layout/options.js';
import { CURVES_WGSL } from '../core/EdgeCurves.js';
import { ATLAS_COLUMNS } from '../core/IconAtlas.js';
import { GLYPH_SIZE, GLYPH_PAD, GLYPH_CELL, GLYPH_RADIUS } from '../core/GlyphAtlas.js';

/** How much of a node a glyph icon fills (its radius, as a fraction of the node's) */
export const ICON_SCALE = 0.62;

/** Opacity of what isn't highlighted, while something is (× its own) */
export const DIM_OPACITY = 0.15;

/** Node flags, shapes, borders and the icon atlas layout: shared by the node shader's parts */
const NODE_COMMON_WGSL = /* wgsl */ `
// Per-node flags (see BaseRenderer)
const NODE_SELECTED: u32 = 1u;
const NODE_HIDDEN: u32 = 2u;
const NODE_HOVERED: u32 = 4u;
const NODE_HIGHLIGHTED: u32 = 8u;
const NODE_FOCUSED: u32 = 16u;

const DIM_OPACITY: f32 = ${DIM_OPACITY};

// Icon atlas: ATLAS_COLUMNS cells per row; glyphs fill ICON_SCALE of the node
const ATLAS_COLUMNS: f32 = ${ATLAS_COLUMNS}.0;
const ICON_SCALE: f32 = ${ICON_SCALE};

/**
 * How far out a point is, for each shape: its outline at 1 (circle,
 * square, diamond, triangle, hexagon), all within the node's quad
 */
fn shapeDistance(p: vec2f, shape: u32) -> f32 {
  let a = abs(p);
  switch (shape) {
    case 1u: { return max(a.x, a.y) / 0.86; }                                       // square
    case 2u: { return a.x + a.y; }                                                  // diamond
    case 3u: { return max(max(p.x * 0.866 + p.y * 0.5, -p.x * 0.866 + p.y * 0.5), -p.y) / 0.5; } // triangle
    case 4u: { return max(a.x * 0.866 + a.y * 0.5, a.y) / 0.866; }                  // hexagon
    default: { return length(p); }                                                  // circle
  }
}

/** Border width in device px (0: none / the default rim) */
fn borderWidthPx(style: u32, pixelRatio: f32) -> f32 {
  let field = (style >> 3u) & 0x1FFFu;
  return select(0.0, f32(field - 1u) / 4.0 * pixelRatio, field > 0u);
}
`;

/** Node vertex + fragment shader (instanced quads: shapes, borders, icons, selection/hover halo) */
export const NODE_SHADER = /* wgsl */ `

struct Camera {
  col0: vec4f,
  col1: vec4f,
  col2: vec4f,
};

struct FrameUniforms {
  camera: Camera,
  viewport: vec2f,
  time: f32,
  nodeScale: f32,
  dim: f32,          // 1: something is highlighted, dim the rest
  minNodePx: f32,    // on-screen radius limits, device px (0: none)
  maxNodePx: f32,
  atlasRows: f32,    // icon atlas height, in cells
  pixelRatio: f32,   // device px per CSS px (border widths are CSS px)
  culled: f32,       // 1: instances are the culling pass's list of visible ids
  pickScale: f32,    // picking: hit circles this much bigger (0: drawing)
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlasSampler: sampler;
// Node data, pulled by id
@group(0) @binding(3) var<storage, read> nodePositions: array<vec2f>;
@group(0) @binding(4) var<storage, read> nodeColors: array<vec4f>;
@group(0) @binding(5) var<storage, read> nodeSizes: array<f32>;
@group(0) @binding(6) var<storage, read> nodeFlags: array<u32>;
@group(0) @binding(7) var<storage, read> nodeStyles: array<vec2u>;
@group(0) @binding(8) var<storage, read> visibleNodes: array<u32>;

${NODE_COMMON_WGSL}

struct VSOut {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
  @location(1) uv: vec2f,
  @location(2) ring: f32,                            // halo strength: selected, hovered (subtler), or none
  @location(3) @interpolate(flat) expand: f32,       // quad size / node size (1, or more with a halo)
  @location(4) @interpolate(flat) style: u32,        // shape | border | icon (see Renderer)
  @location(5) @interpolate(flat) borderColor: vec4f,
  @location(6) @interpolate(flat) borderUv: f32,     // border width, in node radii
  @location(7) @interpolate(flat) pickId: u32,       // picking: node id + 1
};

var<private> QUAD: array<vec2f, 6> = array<vec2f, 6>(
  vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1),
  vec2f(-1, 1),  vec2f(1, -1), vec2f(1, 1),
);

fn applyCamera(pos: vec2f) -> vec2f {
  let cam = frame.camera;
  return vec2f(
    pos.x * cam.col0.x + pos.y * cam.col1.x + cam.col2.x,
    pos.x * cam.col0.y + pos.y * cam.col1.y + cam.col2.y,
  );
}

fn getCameraZoom() -> f32 {
  return length(vec2f(frame.camera.col0.x, frame.camera.col0.y));
}

/** A node's radius in world units: size-scaled, kept within the on-screen limits */
fn nodeRadius(size: f32) -> f32 {
  if (size <= 0.0) { return 0.0; }
  let pxPerWorld = frame.camera.col1.y * frame.viewport.y * 0.5;
  var px = size * frame.nodeScale * 0.01 * pxPerWorld;
  px = max(px, frame.minNodePx);
  if (frame.maxNodePx > 0.0) { px = min(px, frame.maxNodePx); }
  return px / pxPerWorld;
}

@vertex
fn vs_node(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> VSOut {
  // Instance i: node i, or (culled) the i-th visible one
  let id = select(ii, visibleNodes[ii], frame.culled > 0.5);
  let center = nodePositions[id];
  let color = nodeColors[id];
  let size = nodeSizes[id];
  let flags = nodeFlags[id];    // NODE_SELECTED | NODE_HIDDEN | NODE_HOVERED | NODE_HIGHLIGHTED | NODE_FOCUSED
  let style = nodeStyles[id];   // shape | border | icon, border color (rgba8)
  var out: VSOut;
  if ((flags & NODE_HIDDEN) != 0u) {
    // Hidden: a degenerate quad outside the clip volume
    out.position = vec4f(2.0, 2.0, 2.0, 1.0);
    out.color = color;
    out.uv = vec2f(0.0);
    out.ring = 0.0;
    out.expand = 1.0;
    out.style = 0u;
    out.borderColor = vec4f(0.0);
    out.borderUv = 0.0;
    out.pickId = 0u;
    return out;
  }
  let selected = (flags & NODE_SELECTED) != 0u;
  let hovered = (flags & NODE_HOVERED) != 0u;
  let focused = (flags & NODE_FOCUSED) != 0u;
  let q = QUAD[vi];
  let cameraZoom = getCameraZoom();

  // World-space sizing
  let worldSize = nodeRadius(size);

  // Halo expansion when selected or hovered (thin outline); picking:
  // the hit circle (bigger, like CPU picking's)
  let expand = select(1.0, 1.15, selected || hovered || focused) * select(1.0, frame.pickScale, frame.pickScale > 0.0);
  let finalWorldSize = worldSize * expand;

  let projected = applyCamera(center);
  let ndcSize = vec2f(
    finalWorldSize * cameraZoom,
    finalWorldSize * cameraZoom * (frame.viewport.x / frame.viewport.y)
  );
  let pos = projected + q * ndcSize;

  out.position = vec4f(pos, 0.0, 1.0);
  out.color = color;
  // Not highlighted while something is: faded
  if (frame.dim > 0.5 && (flags & NODE_HIGHLIGHTED) == 0u) {
    out.color.a = color.a * DIM_OPACITY;
  }
  out.uv = q;
  // Ring strength: selected, keyboard focus, hover
  out.ring = select(select(select(0.0, 0.6, hovered), 0.8, focused), 0.95, selected);
  out.expand = expand;
  out.style = style.x;
  out.borderColor = unpack4x8unorm(style.y);
  // Border width (CSS px) in node radii
  let radiusPx = worldSize * frame.camera.col1.y * frame.viewport.y * 0.5;
  out.borderUv = borderWidthPx(style.x, frame.pixelRatio) / max(radiusPx, 1e-6);
  out.pickId = id + 1u;
  return out;
}

/** Picking: the node's id (+ 1) wherever its shape (or hit circle) covers */
@fragment
fn fs_node_pick(in: VSOut) -> @location(0) u32 {
  let p = in.uv * in.expand;
  if (shapeDistance(p, in.style & 7u) > in.expand) { discard; }
  return in.pickId;
}

@fragment
fn fs_node(in: VSOut) -> @location(0) vec4f {
  // Node space: the body's outline at 1 (the halo, if any, beyond)
  let p = in.uv * in.expand;
  let d = shapeDistance(p, in.style & 7u);

  // Icon / image (sampled up front: before any discard, in uniform control flow)
  let iconCell = (in.style >> 16u) & 0x3FFFu;
  let isImage = (in.style & (1u << 30u)) != 0u;
  let local = select(p / ICON_SCALE, p, isImage);
  let cell = f32(max(iconCell, 1u) - 1u);
  let atlasUv = vec2f(
    (cell % ATLAS_COLUMNS + local.x * 0.5 + 0.5) / ATLAS_COLUMNS,
    (floor(cell / ATLAS_COLUMNS) + 0.5 - local.y * 0.5) / frame.atlasRows,
  );
  let texel = textureSample(atlas, atlasSampler, atlasUv);

  if (d > in.expand) { discard; }
  let aa = fwidth(d);
  // A 2px ramp, but no more than half the radius: tiny nodes stay solid dots
  let edge = smoothstep(in.expand, in.expand - min(aa * 2.0, 0.5 * in.expand), d);

  // Flat fill - no glow, no 3D shading
  let baseColor = in.color.rgb;
  var finalColor = baseColor;

  // Icon or image, inside the body (premultiplied texels)
  if (iconCell > 0u && d <= 1.0 && max(abs(local.x), abs(local.y)) <= 1.0) {
    var ink = texel.rgb;
    if ((in.style & (1u << 31u)) != 0u) {
      // A single-color glyph: whichever of dark / light stands out
      let lum = dot(baseColor, vec3f(0.2126, 0.7152, 0.0722));
      ink = select(vec3f(1.0), vec3f(0.08), lum > 0.55) * texel.a;
    }
    finalColor = finalColor * (1.0 - texel.a) + ink;
  }

  // Border: its own (width & color), or a thin darker rim
  let borderField = (in.style >> 3u) & 0x1FFFu;
  if (borderField > 0u) {
    let border = smoothstep(1.0 - in.borderUv - aa, 1.0 - in.borderUv, d) * step(d, 1.0 + aa);
    let ownColor = in.borderColor.a > 0.0;
    let borderColor = select(baseColor * 0.6, in.borderColor.rgb, ownColor);
    let borderAlpha = select(1.0, in.borderColor.a, ownColor);
    finalColor = mix(finalColor, borderColor, select(0.0, border * borderAlpha, in.borderUv > 0.0));
  } else {
    let borderMask = smoothstep(0.85 - aa, 0.85, d);
    finalColor = mix(finalColor, baseColor * 0.6, borderMask * 0.4);
  }

  // Selection / hover: ring outline using node's own color, shifted for contrast
  if (in.ring > 0.0) {
    let ring = smoothstep(1.0 - aa * 1.5, 1.0, d) * smoothstep(in.expand, in.expand - aa * 3.0, d);
    let lum = dot(baseColor, vec3f(0.2126, 0.7152, 0.0722));
    let lighter = mix(baseColor, vec3f(1.0), 0.55);
    let darker = baseColor * 0.35;
    let haloColor = select(lighter, darker, lum > 0.5);
    finalColor = mix(finalColor, haloColor, ring * in.ring);
  }

  // Straight (non-premultiplied) alpha: the blend multiplies by alpha,
  // so the color must not be scaled by the edge factor as well
  return vec4f(finalColor, in.color.a * edge);
}
`;

/**
 * Edge shader - instanced quads between node pairs.
 *
 * Each instance only carries its endpoint ids and color; node
 * positions are read from the same storage buffer the nodes are
 * drawn from, so moving nodes never requires re-uploading edges.
 * Instances with color alpha 0 are removed slots and get culled.
 *
 * The source id's top 6 bits hold the edge's lane (see
 * EdgeCurves): lane 0 edges are straight quads (vs_edge); the
 * others and self-loops are drawn from their own, compact
 * instance list as curves of CURVE_SEGMENTS quads (vs_curve),
 * skipped by vs_edge.
 *
 * Widths are computed in screen space (aspect-corrected), so they
 * are the same whatever the edge's angle.
 */
export const EDGE_SHADER = /* wgsl */ `

struct Camera {
  col0: vec4f,
  col1: vec4f,
  col2: vec4f,
};

struct FrameUniforms {
  camera: Camera,
  viewport: vec2f,
  edgeOpacity: f32,
  nodeScale: f32,
  edgeWidth: f32,   // fixed width in device pixels, 0 = scale with nodes
  arrows: f32,      // 1 = arrowheads at the target end
  dim: f32,         // 1: something is highlighted, dim the rest
  pixelRatio: f32,  // device px per CSS px (edge widths are CSS px)
  minNodePx: f32,   // node on-screen radius limits, device px (0: none)
  maxNodePx: f32,
  culled: f32,      // 1: instances are the culling pass's list of visible ones
  pickSlack: f32,   // picking: lines this many px wider each side (0: drawing)
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
// Edge instances (the straight list, or the curve list), pulled by index:
// src | lane << 26, tgt, color (rgba8, alpha = flags), style
@group(0) @binding(3) var<storage, read> instances: array<vec4u>;
@group(0) @binding(4) var<storage, read> visible: array<u32>;

${CURVES_WGSL}

const ID_MASK: u32 = 0x3FFFFFFu;

// The color's alpha byte: 0 = not drawn, else EDGE_LIVE | flags
const EDGE_SELECTED: u32 = 1u;
const EDGE_HIGHLIGHTED: u32 = 2u;
const DIM_OPACITY: f32 = ${DIM_OPACITY};

fn edgeFlags(color: vec4f) -> u32 { return u32(round(color.a * 255.0)); }
fn edgeSelected(color: vec4f) -> bool { return (edgeFlags(color) & EDGE_SELECTED) != 0u; }

// The instance's style word (set by the entry points): width × 16
// (CSS px, 0: default) | opacity byte << 16 (0: default) | dash << 24
var<private> edgeStyle: u32;

/** Its opacity: its own, or the default */
fn baseOpacity() -> f32 {
  let o = (edgeStyle >> 16u) & 0xFFu;
  return select(frame.edgeOpacity, f32(o - 1u) / 254.0, o > 0u);
}

/** Selected: opaque; while something is highlighted: highlighted ones stand out, the rest fade */
fn edgeAlpha(color: vec4f) -> f32 {
  let flags = edgeFlags(color);
  if ((flags & EDGE_SELECTED) != 0u) { return 1.0; }
  let opacity = baseOpacity();
  if (frame.dim > 0.5) {
    return select(opacity * DIM_OPACITY, max(opacity, 0.5), (flags & EDGE_HIGHLIGHTED) != 0u);
  }
  return opacity;
}

struct VSOut {
  @builtin(position) position: vec4f,
  @location(0) alpha: f32,
  @location(1) vEdge: f32,                            // signed distance from the center line, in pixels
  @location(2) color: vec3f,
  @location(3) @interpolate(flat) halfWidth: f32,     // line half-width, in pixels
  @location(4) along: f32,                            // distance from the source, in pixels (dashes)
  @location(5) @interpolate(flat) dash: u32,          // dash pattern (0: solid)
  @location(6) @interpolate(flat) pickId: u32,        // picking: what this is (see edgePickId)
};

// Picking: 1 << 31 | edge slot + 1 (straight), 1 << 30 | curve list entry + 1
var<private> edgePickId: u32;

fn applyCamera(pos: vec2f) -> vec2f {
  let cam = frame.camera;
  return vec2f(
    pos.x * cam.col0.x + pos.y * cam.col1.x + cam.col2.x,
    pos.x * cam.col0.y + pos.y * cam.col1.y + cam.col2.y,
  );
}

/** A node's radius in world units: size-scaled, kept within the on-screen limits */
fn nodeRadius(size: f32) -> f32 {
  if (size <= 0.0) { return 0.0; }
  let pxPerWorld = frame.camera.col1.y * frame.viewport.y * 0.5;
  var px = size * frame.nodeScale * 0.01 * pxPerWorld;
  px = max(px, frame.minNodePx);
  if (frame.maxNodePx > 0.0) { px = min(px, frame.maxNodePx); }
  return px / pxPerWorld;
}

/** A direction through the camera (no translation) */
fn cameraDir(d: vec2f) -> vec2f {
  let cam = frame.camera;
  return vec2f(d.x * cam.col0.x + d.y * cam.col1.x, d.x * cam.col0.y + d.y * cam.col1.y);
}

/** An instance that draws nothing */
fn hidden(color: vec3f) -> VSOut {
  var out: VSOut;
  out.position = vec4f(2.0, 2.0, 2.0, 1.0);
  out.alpha = 0.0;
  out.vEdge = 0.0;
  out.color = color;
  out.halfWidth = 0.0;
  out.along = 0.0;
  out.dash = 0u;
  out.pickId = 0u;
  return out;
}

/** Line half-width in pixels: its own width, the fixed edgeWidth, or node-scaled (at least 1.25px) */
fn halfWidthPx(selected: bool) -> f32 {
  let cameraZoom = length(vec2f(frame.camera.col0.x, frame.camera.col0.y));
  let projectedNodeR = frame.nodeScale * 0.01 * cameraZoom;
  let minWidth = 2.5 / frame.viewport.y;
  var w = max(minWidth, projectedNodeR) * frame.viewport.y * 0.5;
  if (frame.edgeWidth > 0.0) {
    w = frame.edgeWidth * 0.5;
  }
  let own = edgeStyle & 0xFFFFu;
  if (own > 0u) {
    w = f32(own) / 16.0 * frame.pixelRatio * 0.5;
  }
  if (selected) {
    w = w * 2.0 + 1.0;
  }
  return w + frame.pickSlack;
}

/**
 * The vertex at clip-space point p, offset sideways by s (-1, +1)
 * from the line along clip-space direction dir
 */
fn lineVertex(p: vec2f, dir: vec2f, s: f32, color: vec4f, along: f32) -> VSOut {
  // Square screen space (aspect-corrected), for the perpendicular
  let aspect = frame.viewport.x / frame.viewport.y;
  let screenDir = vec2f(dir.x * aspect, dir.y);
  let len = length(screenDir);
  if (len < 1e-7) {
    return hidden(color.rgb);
  }
  let fwd = screenDir / len;
  let ndcPerp = vec2f(-fwd.y / aspect, fwd.x);

  let halfWidth = halfWidthPx(edgeSelected(color));
  // A perpendicular offset of 1 (in these units) spans viewport.y / 2
  // pixels. Grow the quad by 1px so the antialiasing ramp fits outside.
  let pxPerUnit = frame.viewport.y * 0.5;
  let quadHalf = halfWidth + 1.0;

  var out: VSOut;
  out.position = vec4f(p + ndcPerp * s * (quadHalf / pxPerUnit), 0.0, 1.0);
  out.alpha = edgeAlpha(color);
  out.vEdge = s * quadHalf;
  out.color = color.rgb;
  out.halfWidth = halfWidth;
  out.along = along;
  out.dash = (edgeStyle >> 24u) & 0xFu;
  out.pickId = edgePickId;
  return out;
}

// ── Arrowheads ──
// Drawn as 3 more vertices per instance (only when on), the tip on
// the target node's circle. The line stops under the arrowhead, so
// see-through lines don't show through it.

/** Arrowhead length and half-width in pixels, for a line half-width */
fn arrowLengthPx(halfWidth: f32) -> f32 { return 6.0 + halfWidth * 4.0; }
fn arrowHalfPx(halfWidth: f32) -> f32 { return 3.0 + halfWidth * 2.0; }

/** Clip space → square screen space (aspect-corrected; 1 unit = viewport.y / 2 px) */
fn toSquare(p: vec2f) -> vec2f { return vec2f(p.x * frame.viewport.x / frame.viewport.y, p.y); }
fn fromSquare(p: vec2f) -> vec2f { return vec2f(p.x * frame.viewport.y / frame.viewport.x, p.y); }

/** Corner (0: tip, 1, 2: base) of an arrowhead from base to tip, in clip space */
fn arrowVertex(base: vec2f, tip: vec2f, corner: u32, color: vec4f) -> VSOut {
  let halfWidth = halfWidthPx(edgeSelected(color));
  let pxPerUnit = frame.viewport.y * 0.5;
  let sb = toSquare(base);
  let st = toSquare(tip);
  let d = st - sb;
  let len = length(d);
  if (len < 1e-7) {
    return hidden(color.rgb);
  }
  let fwd = d / len;
  let perp = vec2f(-fwd.y, fwd.x) * (arrowHalfPx(halfWidth) / pxPerUnit);
  var p = st;
  if (corner == 1u) { p = sb + perp; }
  if (corner == 2u) { p = sb - perp; }
  var out: VSOut;
  out.position = vec4f(fromSquare(p), 0.0, 1.0);
  out.alpha = edgeAlpha(color);
  // Solid inside (the edges of the triangle are antialiased by MSAA)
  out.vEdge = 0.0;
  out.color = color.rgb;
  out.halfWidth = 1e4;
  out.along = 0.0;
  out.dash = 0u;  // arrowheads are solid
  out.pickId = edgePickId;
  return out;
}

// Per-vertex data for edge quad (6 verts = 2 tris)
// t: position along edge (0=source, 1=target)
// s: perpendicular offset (-1=left, +1=right)
var<private> ET: array<f32, 6> = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
var<private> ES: array<f32, 6> = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);

/** Instance i: entry i, or (culled) the i-th visible one; sets edgePickId */
fn instanceAt(ii: u32, kind: u32) -> vec4u {
  let index = select(ii, visible[ii], frame.culled > 0.5);
  edgePickId = kind | (index + 1u);
  return instances[index];
}

@vertex
fn vs_edge(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> VSOut {
  let instance = instanceAt(ii, 1u << 31u);
  let ends = instance.xy;
  let packedColor = unpack4x8unorm(instance.z);
  edgeStyle = instance.w;
  let src = ends.x & ID_MASK;
  let lane = ends.x >> 26u;
  // Removed slot (alpha 0), or drawn by vs_curve
  if (packedColor.a == 0.0 || lane != 0u || src == ends.y) {
    return hidden(packedColor.rgb);
  }

  let srcProj = applyCamera(positions[src]);
  let tgtProj = applyCamera(positions[ends.y]);
  let pxPerUnit = frame.viewport.y * 0.5;
  if (frame.arrows < 0.5) {
    let lengthPx = length(toSquare(tgtProj) - toSquare(srcProj)) * pxPerUnit;
    return lineVertex(mix(srcProj, tgtProj, ET[vi]), tgtProj - srcProj, ES[vi], packedColor, ET[vi] * lengthPx);
  }

  // Arrowhead: tip on the target's circle, the line ending under it
  let ss = toSquare(srcProj);
  let st = toSquare(tgtProj);
  let len = length(st - ss);
  if (len < 1e-7) {
    return hidden(packedColor.rgb);
  }
  let fwd = (st - ss) / len;
  // Node radius: world size × zoom (square units are clip y units)
  let targetR = nodeRadius(sizes[ends.y]) * frame.camera.col1.y;
  let arrowLen = arrowLengthPx(halfWidthPx(edgeSelected(packedColor))) / (frame.viewport.y * 0.5);
  let tip = st - fwd * targetR;
  let base = tip - fwd * arrowLen;
  if (vi >= 6u) {
    return arrowVertex(fromSquare(base), fromSquare(tip), vi - 6u, packedColor);
  }
  let lineEnd = base + fwd * arrowLen * 0.2;
  let lengthPx = length(lineEnd - ss) * pxPerUnit;
  return lineVertex(mix(srcProj, fromSquare(lineEnd), ET[vi]), tgtProj - srcProj, ES[vi], packedColor, ET[vi] * lengthPx);
}

@vertex
fn vs_curve(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> VSOut {
  let instance = instanceAt(ii, 1u << 30u);
  let ends = instance.xy;
  let packedColor = unpack4x8unorm(instance.z);
  let style = instance.w;
  edgeStyle = style;
  if (packedColor.a == 0.0) {
    return hidden(packedColor.rgb);
  }
  let src = ends.x & ID_MASK;
  let lane = ends.x >> 26u;
  let tgt = ends.y;

  // With arrowheads, the line stops under the arrowhead: [0, tLine]
  var tLine = 1.0;
  var tTip = 1.0;
  var tBase = 1.0;
  if (frame.arrows > 0.5) {
    // Curve speed at the end (world units per unit of t): close enough
    // to constant over the arrowhead's length
    let speed = max(length(curveAt(src, tgt, lane, 1.0).dir), 1e-9);
    let zoom = frame.camera.col1.y;
    let baseWidth = frame.nodeScale * 0.01;
    let arrowLen = arrowLengthPx(halfWidthPx(edgeSelected(packedColor))) / (frame.viewport.y * 0.5) / zoom;
    // Bezier curves end at the target's center; loops on its circle already
    let targetR = select(nodeRadius(sizes[tgt]), 0.0, src == tgt);
    tTip = clamp(1.0 - targetR / speed, 0.0, 1.0);
    tBase = clamp(tTip - arrowLen / speed, 0.0, 1.0);
    tLine = tBase + (tTip - tBase) * 0.2;
  }

  let segments = CURVE_SEGMENTS * 6u;
  if (vi >= segments) {
    let tip = applyCamera(curveAt(src, tgt, lane, tTip).pos);
    let base = applyCamera(curveAt(src, tgt, lane, tBase).pos);
    return arrowVertex(base, tip, vi - segments, packedColor);
  }

  // Quad per segment; neighbors share their vertices exactly (same t,
  // same tangent), so segments join without gaps or overlaps
  let corner = vi % 6u;
  let t = (f32(vi / 6u) + ET[corner]) / f32(CURVE_SEGMENTS) * tLine;
  let c = curveAt(src, tgt, lane, t);
  // Distance along it, for dashes: the speed at its middle (close
  // enough to the average) × t
  var along = 0.0;
  if ((style >> 24u) != 0u) {
    let speed = length(toSquare(cameraDir(curveAt(src, tgt, lane, 0.5).dir))) * frame.viewport.y * 0.5;
    along = t * speed;
  }
  return lineVertex(applyCamera(c.pos), cameraDir(c.dir), ES[corner], packedColor, along);
}

/** Point and tangent at t along a curved edge or self-loop (world space) */
fn curveAt(src: u32, tgt: u32, lane: u32, t: f32) -> CurvePoint {
  if (src == tgt) {
    let baseWidth = frame.nodeScale * 0.01;
    return loopAt(positions[src], nodeRadius(sizes[src]), baseWidth, lane, t);
  }
  return bezierAt(positions[src], positions[tgt], src, tgt, lane, t);
}

/**
 * How much of a dash covers a point "along" px down the line (0-1,
 * with a 1px ramp at dash ends); patterns are in units of the width
 */
fn dashCoverage(dash: u32, along: f32, halfWidth: f32) -> f32 {
  let u = max(halfWidth * 2.0, 2.0);
  var period = 5.0 * u;           // dashed: 3 on, 2 off
  var on = vec4f(0.0, 3.0 * u, 0.0, 0.0);
  if (dash == 2u) {               // dotted: 1 on, 1.5 off
    period = 2.5 * u;
    on = vec4f(0.0, u, 0.0, 0.0);
  } else if (dash == 3u) {        // dash-dot: 3 on, 1.5 off, 1 on, 1.5 off
    period = 7.0 * u;
    on = vec4f(0.0, 3.0 * u, 4.5 * u, 5.5 * u);
  }
  let x = along - floor(along / period) * period;
  let a = clamp(min(x - on.x, on.y - x) + 0.5, 0.0, 1.0);
  let b = select(0.0, clamp(min(x - on.z, on.w - x) + 0.5, 0.0, 1.0), on.w > 0.0);
  return max(a, b);
}

/** Picking: what's here, where the (widened) line covers at least half the pixel */
@fragment
fn fs_edge_pick(in: VSOut) -> @location(0) u32 {
  if (clamp(in.halfWidth + 0.5 - abs(in.vEdge), 0.0, 1.0) < 0.5) { discard; }
  return in.pickId;
}

/**
 * Coverage of this pixel by the line, with a 1px ramp at its border.
 * Measured in pixels, so thin lines keep the same brightness wherever
 * they fall relative to the pixel grid (no shimmering while moving).
 */
fn edgeCoverage(in: VSOut) -> f32 {
  var coverage = clamp(in.halfWidth + 0.5 - abs(in.vEdge), 0.0, 1.0);
  if (in.dash != 0u) {
    coverage = coverage * dashCoverage(in.dash, in.along, in.halfWidth);
  }
  return coverage;
}

@fragment
fn fs_edge(in: VSOut) -> @location(0) vec4f {
  return vec4f(in.color, in.alpha * edgeCoverage(in));
}

struct DensityOut {
  @location(0) sum: vec4f,   // added up: color × alpha, alpha
  @location(1) peak: f32,    // kept: the strongest alpha
};

/** Edge density: every edge adds up, in any order (see DENSITY_SHADER) */
@fragment
fn fs_edge_density(in: VSOut) -> DensityOut {
  let a = in.alpha * edgeCoverage(in);
  var out: DensityOut;
  out.sum = vec4f(in.color * a, a);
  out.peak = a;
  return out;
}
`;

/**
 * Edge density, drawn in place of the edges: what fs_edge_density
 * added up per pixel, tone-mapped. n overlapping edges of opacity o
 * show as 1 - (1 - o)^(1 + 1.5 ln n) instead of 1 - (1 - o)^n, so dense
 * areas keep their structure instead of filling in; one edge looks as
 * drawn, and no edge shows fainter than its own (selected ones stay
 * solid). The color is the edges' own, mixed by weight.
 */
export const DENSITY_SHADER = /* wgsl */ `
struct Frame {
  col0: vec4f,
  col1: vec4f,
  col2: vec4f,
  view: vec4f,   // viewport (2), edgeOpacity, nodeScale
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var sums: texture_2d<f32>;
@group(0) @binding(2) var peaks: texture_2d<f32>;

/** One triangle over the whole screen */
@vertex
fn vs_density(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_density(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let pixel = vec2i(position.xy);
  let sum = textureLoad(sums, pixel, 0);
  if (sum.a <= 0.0) { discard; }
  let o = clamp(frame.view.z, 0.01, 0.99);
  let n = sum.a / o;   // how many edges of the usual opacity
  let e = select(n, 1.0 + 1.5 * log(n), n > 1.0);
  let alpha = max(1.0 - pow(1.0 - o, e), textureLoad(peaks, pixel, 0).r);
  return vec4f(sum.rgb / sum.a, min(alpha, 1.0));
}
`;

/**
 * GPU Compute shader for vis.js-style force-directed layout.
 *
 * Two passes per step:
 *   cs_forces     one thread per node: repulsion (all pairs, tiled
 *                 through workgroup memory), springs (the node's own
 *                 neighbor list, so no two threads write the same
 *                 node) and central gravity
 *   cs_integrate  velocity + position update
 */
const FORCE_PARAMS = /* wgsl */ `
struct ForceParams {
  nodeCount: u32,
  neighborCount: u32,
  gravitationalConstant: f32,  // negative = repulsive (default: -0.25)
  springLength: f32,           // rest length (default: 0.2)
  springConstant: f32,         // Hooke stiffness (default: 0.06)
  centralGravity: f32,         // pull toward origin (default: 0.012)
  damping: f32,                // viscous friction (default: 0.18)
  timestep: f32,               // integration dt (default: 0.35)
  maxVelocity: f32,            // velocity clamp (default: 0.06)
  gridDim: u32,                // grid repulsion: cells per side
  gridMinX: f32,               // grid repulsion: origin
  gridMinY: f32,
  cellSize: f32,               // grid repulsion: cell size (world units)
  baseMass: f32,               // degreeMass: 1 + median degree (0 = all masses 1)
  radiusScale: f32,            // overlap: node radius = size × this (0 = off)
  treeLeaf: u32,               // Barnes-Hut: where the leaf level starts in the tree (0: grid)
};
`;

/** Node mass: 1 + degree (from the CSR offsets), relative to a typical node's */
const MASS_OF = /* wgsl */ `
fn massOf(j: u32) -> f32 {
  if (params.baseMass <= 0.0) { return 1.0; }
  return max(f32(1u + offsets[j + 1u] - offsets[j]) / params.baseMass, ${MIN_MASS.toFixed(4)});
}
`;

/**
 * Springs (from node i's own neighbor list) + central gravity, per
 * unit mass (springs pull a heavy node less; gravity pulls all alike)
 */
const SPRINGS_AND_GRAVITY = /* wgsl */ `
${MASS_OF}
fn springsAndGravity(i: u32, pos_i: vec2f) -> vec2f {
  var force = vec2f(0.0, 0.0);
  // vis.js: springForce = springConstant * (springLength - distance) / distance
  let end = offsets[i + 1u];
  for (var e = offsets[i]; e < end; e++) {
    // (neighbor, spring strength factor from the edge's weight)
    let spring = neighbors[e];
    let j = spring.x;
    if (sizes[j] <= 0.0) { continue; }
    let k = params.springConstant * bitcast<f32>(spring.y);
    let delta = pos_i - positions[j];
    let dist = max(length(delta), 0.0001);
    force += delta * (k * (params.springLength - dist) / dist);
  }
  force = force / massOf(i);
  // vis.js: gravityForce = centralGravity / distance
  let toCenter = -pos_i;
  let dc = max(length(toCenter), 0.0001);
  force += toCenter * (params.centralGravity / dc);
  return force;
}
`;

/**
 * Push between overlapping nodes i and j (radii ri, rj): k·overlap
 * along delta = pos_i - pos_j (dist = its length, > 0)
 */
const OVERLAP = /* wgsl */ `
fn overlapPush(delta: vec2f, dist: f32, ri: f32, rj: f32) -> vec2f {
  let rr = ri + rj;
  if (dist >= rr) { return vec2f(0.0, 0.0); }
  return delta * (${OVERLAP_STIFFNESS.toFixed(4)} * (rr - dist) / dist);
}
`;

/** Deterministic unit vector for a coincident pair, antisymmetric in (a, b) */
const PAIR_DIRECTION = /* wgsl */ `
fn pairDirection(a: u32, b: u32) -> vec2f {
  let lo = min(a, b);
  let hi = max(a, b);
  var h = (lo * 0x9E3779B1u) ^ ((hi + 1u) * 0x85EBCA77u);
  h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
  h = h ^ (h >> 13u);
  let angle = f32(h) / 4294967296.0 * 6.28318530718;
  let sign = select(-1.0, 1.0, a == lo);
  return vec2f(cos(angle), sin(angle)) * sign;
}
`;

export const FORCE_COMPUTE_SHADER = /* wgsl */ `
${FORCE_PARAMS}

@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read_write> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> velocities: array<vec2f>;
// Adjacency (CSR): node i's neighbors are neighbors[offsets[i] .. offsets[i + 1]],
// as (neighbor id, spring factor bits)
@group(0) @binding(3) var<storage, read> neighbors: array<vec2u>;
@group(0) @binding(4) var<storage, read> sizes: array<f32>;
@group(0) @binding(5) var<storage, read_write> forces: array<vec2f>;
@group(0) @binding(6) var<storage, read> offsets: array<u32>;
// 1 = pinned: held in place (dragged, or pinned by the app)
@group(0) @binding(7) var<storage, read> pinned: array<u32>;

const TILE: u32 = 64u;
var<workgroup> tilePos: array<vec2f, 64>;
var<workgroup> tileMass: array<f32, 64>;  // 0 = inactive
var<workgroup> tileRadius: array<f32, 64>;

${PAIR_DIRECTION}
${OVERLAP}
${SPRINGS_AND_GRAVITY}

// ── Pass 1: all forces on node i ──
@compute @workgroup_size(64)
fn cs_forces(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let i = gid.x;
  let n = params.nodeCount;
  let inRange = i < n;

  var pos_i = vec2f(0.0, 0.0);
  var isActive = false;
  if (inRange) {
    pos_i = positions[i];
    isActive = sizes[i] > 0.0;
  }

  // Repulsion: F = G·mi·mj / dist² (G < 0 → push apart), per unit
  // mass (so mj), over all nodes, one tile of positions at a time
  // through workgroup memory.
  // Every thread takes part in loading tiles (barriers need uniform flow).
  var force = vec2f(0.0, 0.0);
  var contact = vec2f(0.0, 0.0);  // overlap pushes (divided by i's mass at the end)
  let G = params.gravitationalConstant;
  let ri = select(0.0, sizes[min(i, n - 1u)] * params.radiusScale, inRange);
  let tiles = (n + TILE - 1u) / TILE;
  for (var t = 0u; t < tiles; t++) {
    let j = t * TILE + lid.x;
    if (j < n) {
      tilePos[lid.x] = positions[j];
      tileMass[lid.x] = select(0.0, massOf(j), sizes[j] > 0.0);
      tileRadius[lid.x] = sizes[j] * params.radiusScale;
    } else {
      tileMass[lid.x] = 0.0;
    }
    workgroupBarrier();

    if (isActive) {
      for (var k = 0u; k < TILE; k++) {
        let jj = t * TILE + k;
        if (jj == i || tileMass[k] == 0.0) { continue; }
        var delta = pos_i - tilePos[k];
        var dist = length(delta);
        if (dist < 0.0001) {
          // Coincident: push apart along a fixed per-pair direction
          dist = 0.01;
          delta = pairDirection(i, jj) * dist;
        }
        force -= (delta / dist) * (G * tileMass[k] / (dist * dist));
        if (ri > 0.0) { contact += overlapPush(delta, dist, ri, tileRadius[k]); }
      }
    }
    workgroupBarrier();
  }

  if (!inRange) { return; }
  if (!isActive) {
    forces[i] = vec2f(0.0, 0.0);
    return;
  }

  forces[i] = force + contact / massOf(i) + springsAndGravity(i, pos_i);
}

// ── Pass 2: Velocity integration + position update ──
// vis.js: a = (F - damping*v) / mass; v += a * dt; x += v * dt
@compute @workgroup_size(64)
fn cs_integrate(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  if (sizes[i] <= 0.0) { return; }
  if (pinned[i] != 0u) {
    velocities[i] = vec2f(0.0, 0.0);
    return;
  }

  let dt = params.timestep;
  let damp = params.damping;
  let maxV = params.maxVelocity;

  var vel = velocities[i];
  let f = forces[i];

  // Acceleration = (force - damping * velocity) / mass (mass=1)
  let acc = f - damp * vel;
  vel += acc * dt;

  // Clamp velocity
  vel = clamp(vel, vec2f(-maxV), vec2f(maxV));

  // Update position
  positions[i] += vel * dt;
  velocities[i] = vel;
}
`;

// ============================================================
// Grid-approximated repulsion (large graphs)
// ============================================================
// Per step: bin nodes into a gridDim² grid (counting sort: count,
// scan, scatter), sum each cell's mass & center of mass, then per
// node: exact repulsion from nodes in the surrounding 5×5 cells,
// and each farther cell's center of mass for the rest.
// Each kernel binds only what it needs (≤ 8 storage buffers).
// ============================================================

const GRID_NEAR = 2; // cells: exact repulsion within ±2 cells

const CELL_OF = /* wgsl */ `
fn cellCoords(p: vec2f) -> vec2i {
  let g = i32(params.gridDim);
  let c = vec2i(floor((p - vec2f(params.gridMinX, params.gridMinY)) / params.cellSize));
  return clamp(c, vec2i(0, 0), vec2i(g - 1, g - 1));
}
`;

/** 1. Count nodes per cell */
export const GRID_COUNT_SHADER = /* wgsl */ `
${FORCE_PARAMS}
${CELL_OF}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
@group(0) @binding(3) var<storage, read_write> cellOf: array<u32>;
@group(0) @binding(4) var<storage, read_write> cellCount: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cs_grid_count(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  if (sizes[i] <= 0.0) {
    cellOf[i] = 0xFFFFFFFFu;
    return;
  }
  let c = cellCoords(positions[i]);
  let cell = u32(c.y) * params.gridDim + u32(c.x);
  cellOf[i] = cell;
  atomicAdd(&cellCount[cell], 1u);
}
`;

/** 2. Exclusive prefix sum of the counts (one workgroup) */
export const GRID_SCAN_SHADER = /* wgsl */ `
${FORCE_PARAMS}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read_write> cellCount: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> cellStart: array<u32>;
@group(0) @binding(3) var<storage, read_write> cellCursor: array<atomic<u32>>;

var<workgroup> partial: array<u32, 256>;

@compute @workgroup_size(256)
fn cs_grid_scan(@builtin(local_invocation_id) lid: vec3u) {
  let cells = params.gridDim * params.gridDim;
  let per = (cells + 255u) / 256u;
  let first = min(lid.x * per, cells);
  let last = min(first + per, cells);

  var sum = 0u;
  for (var k = first; k < last; k++) { sum += atomicLoad(&cellCount[k]); }
  partial[lid.x] = sum;
  workgroupBarrier();

  // Inclusive scan of the 256 partial sums (Hillis-Steele)
  for (var offset = 1u; offset < 256u; offset = offset * 2u) {
    var v = partial[lid.x];
    if (lid.x >= offset) { v += partial[lid.x - offset]; }
    workgroupBarrier();
    partial[lid.x] = v;
    workgroupBarrier();
  }

  var running = partial[lid.x] - sum;
  for (var k = first; k < last; k++) {
    cellStart[k] = running;
    atomicStore(&cellCursor[k], running);
    running += atomicLoad(&cellCount[k]);
  }
  if (lid.x == 255u) { cellStart[cells] = partial[255]; }
}
`;

/** 3. Place each node in its cell's slot range */
export const GRID_SCATTER_SHADER = /* wgsl */ `
${FORCE_PARAMS}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read> cellOf: array<u32>;
@group(0) @binding(2) var<storage, read_write> cellCursor: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> sorted: array<u32>;

@compute @workgroup_size(64)
fn cs_grid_scatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  let cell = cellOf[i];
  if (cell == 0xFFFFFFFFu) { return; }
  sorted[atomicAdd(&cellCursor[cell], 1u)] = i;
}
`;

/** 4. Mass & center of mass per cell (and reset counts for the next step) */
export const GRID_MASS_SHADER = /* wgsl */ `
${FORCE_PARAMS}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> cellStart: array<u32>;
@group(0) @binding(3) var<storage, read> sorted: array<u32>;
@group(0) @binding(4) var<storage, read_write> cellMass: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> cellCount: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> offsets: array<u32>;
${MASS_OF}

@compute @workgroup_size(64)
fn cs_grid_mass(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  if (c >= params.gridDim * params.gridDim) { return; }
  let first = cellStart[c];
  let last = cellStart[c + 1u];
  var sum = vec2f(0.0, 0.0);
  var m = 0.0;
  for (var k = first; k < last; k++) {
    let j = sorted[k];
    let mj = massOf(j);
    sum += positions[j] * mj;
    m += mj;
  }
  cellMass[params.treeLeaf + c] = vec4f(select(vec2f(0.0, 0.0), sum / m, m > 0.0), m, 0.0);
  atomicStore(&cellCount[c], 0u);
}
`;

/** 5. Forces: near cells exact, far cells by center of mass, + springs & gravity */
export const GRID_FORCES_SHADER = /* wgsl */ `
${FORCE_PARAMS}
${CELL_OF}
${PAIR_DIRECTION}
${OVERLAP}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
@group(0) @binding(3) var<storage, read> neighbors: array<vec2u>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> forces: array<vec2f>;
@group(0) @binding(6) var<storage, read> cellStart: array<u32>;
@group(0) @binding(7) var<storage, read> sorted: array<u32>;
@group(0) @binding(8) var<storage, read> cellMass: array<vec4f>;
${SPRINGS_AND_GRAVITY}

const NEAR: i32 = ${GRID_NEAR};

@compute @workgroup_size(64)
fn cs_grid_forces(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  if (sizes[i] <= 0.0) {
    forces[i] = vec2f(0.0, 0.0);
    return;
  }

  let pos_i = positions[i];
  let own = cellCoords(pos_i);
  let g = i32(params.gridDim);
  let G = params.gravitationalConstant;
  var force = vec2f(0.0, 0.0);
  var contact = vec2f(0.0, 0.0);
  let ri = sizes[i] * params.radiusScale;

  for (var cy = 0; cy < g; cy++) {
    for (var cx = 0; cx < g; cx++) {
      let c = u32(cy * g + cx);
      if (abs(cx - own.x) <= NEAR && abs(cy - own.y) <= NEAR) {
        // Near: exact, node by node
        let end = cellStart[c + 1u];
        for (var k = cellStart[c]; k < end; k++) {
          let j = sorted[k];
          if (j == i) { continue; }
          var delta = pos_i - positions[j];
          var dist = length(delta);
          if (dist < 0.0001) {
            dist = 0.01;
            delta = pairDirection(i, j) * dist;
          }
          force -= (delta / dist) * (G * massOf(j) / (dist * dist));
          // Overlaps: only within the near cells (fine unless nodes are
          // bigger than ~2 grid cells)
          if (ri > 0.0) { contact += overlapPush(delta, dist, ri, sizes[j] * params.radiusScale); }
        }
      } else {
        // Far: the whole cell as one mass at its center of mass
        let cm = cellMass[c];
        if (cm.z == 0.0) { continue; }
        let delta = pos_i - cm.xy;
        let dist = max(length(delta), 0.0001);
        force -= (delta / dist) * (G * cm.z / (dist * dist));
      }
    }
  }

  forces[i] = force + contact / massOf(i) + springsAndGravity(i, pos_i);
}
`;

// ============================================================
// Barnes-Hut repulsion: a complete quadtree over the grid
// ============================================================
// The grid (2^L cells per side) is the tree's leaf level; each level
// above sums 4 cells into 1 (mass, center of mass), level by level.
// Per node, level by level from the top: the cells that are children
// of its parent's near cells, but not near cells themselves, count as
// one mass each (well separated: at least TREE_NEAR cells away, so
// cell size / distance ≤ 1 / TREE_NEAR); at the leaf level, the near
// cells' nodes count one by one. Every node is counted exactly once,
// with O(log n) cells per node. Levels are stored top-down, row by
// row: level l (2^l per side) starts at (4^l - 1) / 3.

const TREE_NEAR = 2; // cells: well-separated beyond this, at every level

const TREE_OFFSET = /* wgsl */ `
fn levelStart(l: u32) -> u32 {
  return ((1u << (2u * l)) - 1u) / 3u;
}
`;

/** Sum a level's cells (4 by 4) into the level above */
export const TREE_REDUCE_SHADER = /* wgsl */ `
struct TreeLevel {
  level: u32,   // the level being filled (from level + 1)
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};
@group(0) @binding(0) var<uniform> level: TreeLevel;
@group(0) @binding(1) var<storage, read_write> tree: array<vec4f>;
${TREE_OFFSET}

@compute @workgroup_size(64)
fn cs_tree_reduce(@builtin(global_invocation_id) gid: vec3u) {
  let l = level.level;
  let dim = 1u << l;
  let p = gid.x;
  if (p >= dim * dim) { return; }
  let x = p % dim;
  let y = p / dim;
  let child = levelStart(l + 1u);
  let cdim = dim * 2u;
  var sum = vec2f(0.0, 0.0);
  var m = 0.0;
  for (var k = 0u; k < 4u; k++) {
    let c = tree[child + (y * 2u + (k >> 1u)) * cdim + x * 2u + (k & 1u)];
    sum += c.xy * c.z;
    m += c.z;
  }
  tree[levelStart(l) + p] = vec4f(select(vec2f(0.0, 0.0), sum / m, m > 0.0), m, 0.0);
}
`;

/** Forces: Barnes-Hut repulsion over the tree, + springs & gravity */
export const TREE_FORCES_SHADER = /* wgsl */ `
${FORCE_PARAMS}
${CELL_OF}
${PAIR_DIRECTION}
${OVERLAP}
@group(0) @binding(0) var<uniform> params: ForceParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
@group(0) @binding(3) var<storage, read> neighbors: array<vec2u>;
@group(0) @binding(4) var<storage, read> offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> forces: array<vec2f>;
@group(0) @binding(6) var<storage, read> cellStart: array<u32>;
@group(0) @binding(7) var<storage, read> sorted: array<u32>;
@group(0) @binding(8) var<storage, read> tree: array<vec4f>;
${SPRINGS_AND_GRAVITY}
${TREE_OFFSET}

const NEAR: i32 = ${TREE_NEAR};

@compute @workgroup_size(64)
fn cs_tree_forces(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.nodeCount) { return; }
  if (sizes[i] <= 0.0) {
    forces[i] = vec2f(0.0, 0.0);
    return;
  }

  let pos_i = positions[i];
  let leaf = cellCoords(pos_i);
  let L = countTrailingZeros(params.gridDim);
  let G = params.gravitationalConstant;
  var force = vec2f(0.0, 0.0);
  var contact = vec2f(0.0, 0.0);
  let ri = sizes[i] * params.radiusScale;

  // Far: per level, the well-separated children of the parent's near cells
  for (var l = 1u; l <= L; l++) {
    let dim = i32(1u << l);
    let own = leaf >> vec2u(L - l);
    let parent = own >> vec2u(1u);
    let lo = max(parent * 2 - 2 * NEAR, vec2i(0, 0));
    let hi = min(parent * 2 + 2 * NEAR + 1, vec2i(dim - 1, dim - 1));
    let base = levelStart(l);
    for (var cy = lo.y; cy <= hi.y; cy++) {
      for (var cx = lo.x; cx <= hi.x; cx++) {
        if (abs(cx - own.x) <= NEAR && abs(cy - own.y) <= NEAR) { continue; }
        let cm = tree[base + u32(cy * dim + cx)];
        if (cm.z == 0.0) { continue; }
        let delta = pos_i - cm.xy;
        let dist = max(length(delta), 0.0001);
        force -= (delta / dist) * (G * cm.z / (dist * dist));
      }
    }
  }

  // Near: the leaves around, node by node
  let g = i32(params.gridDim);
  let lo = max(leaf - NEAR, vec2i(0, 0));
  let hi = min(leaf + NEAR, vec2i(g - 1, g - 1));
  for (var cy = lo.y; cy <= hi.y; cy++) {
    for (var cx = lo.x; cx <= hi.x; cx++) {
      let c = u32(cy * g + cx);
      let end = cellStart[c + 1u];
      for (var k = cellStart[c]; k < end; k++) {
        let j = sorted[k];
        if (j == i) { continue; }
        var delta = pos_i - positions[j];
        var dist = length(delta);
        if (dist < 0.0001) {
          dist = 0.01;
          delta = pairDirection(i, j) * dist;
        }
        force -= (delta / dist) * (G * massOf(j) / (dist * dist));
        if (ri > 0.0) { contact += overlapPush(delta, dist, ri, sizes[j] * params.radiusScale); }
      }
    }
  }

  forces[i] = force + contact / massOf(i) + springsAndGravity(i, pos_i);
}
`;

/**
 * Culling: per list (nodes, straight edges, curves), the entries on
 * screen are compacted into a list of visible ids, kept in id order
 * (so overlapping nodes stack the same way as without culling), and
 * counted into indirect draw arguments (vertexCount, instanceCount,
 * firstVertex, firstInstance). Three passes: mark the visible entries
 * and count them per workgroup; scan the counts into offsets (one
 * workgroup); scatter. Removed and hidden entries drop out, and so do
 * edges shorter than half a pixel (no arrowheads to show).
 */
export const CULL_SHADER = /* wgsl */ `

struct Camera {
  col0: vec4f,
  col1: vec4f,
  col2: vec4f,
};

struct CullParams {
  camera: Camera,
  viewport: vec2f,   // device px
  nodeScale: f32,
  minNodePx: f32,
  maxNodePx: f32,
  count: u32,        // entries in this pass's list
  marginPx: f32,     // room for line widths, arrowheads, halos
  arrows: f32,
};

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read> items: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> visible: array<u32>;
@group(0) @binding(6) var<storage, read_write> args: array<u32>;
@group(0) @binding(7) var<storage, read_write> marks: array<u32>;
@group(0) @binding(8) var<storage, read_write> groups: array<u32>;

${CURVES_WGSL}

const ID_MASK: u32 = 0x3FFFFFFu;
const NODE_HIDDEN: u32 = 2u;
const GROUP: u32 = 64u;
const SCAN_THREADS: u32 = 256u;

var<workgroup> scan: array<u32, 256>;

/** World → device px */
fn toPx(p: vec2f) -> vec2f {
  let cam = params.camera;
  let clip = vec2f(
    p.x * cam.col0.x + p.y * cam.col1.x + cam.col2.x,
    p.x * cam.col0.y + p.y * cam.col1.y + cam.col2.y,
  );
  return vec2f((clip.x + 1.0) * 0.5 * params.viewport.x, (1.0 - clip.y) * 0.5 * params.viewport.y);
}

/** Device px per world unit */
fn pxPerWorld() -> f32 {
  return params.camera.col1.y * params.viewport.y * 0.5;
}

/** A node's on-screen radius, device px (within the size limits) */
fn radiusPx(size: f32) -> f32 {
  if (size <= 0.0) { return 0.0; }
  var px = max(size * params.nodeScale * 0.01 * pxPerWorld(), params.minNodePx);
  if (params.maxNodePx > 0.0) { px = min(px, params.maxNodePx); }
  return px;
}

/** Whether a box (device px) reaches the screen, give or take a margin */
fn onScreen(lo: vec2f, hi: vec2f, margin: f32) -> bool {
  return hi.x >= -margin && hi.y >= -margin && lo.x <= params.viewport.x + margin && lo.y <= params.viewport.y + margin;
}

fn nodeVisible(id: u32) -> bool {
  if ((flags[id] & NODE_HIDDEN) != 0u) { return false; }
  let size = sizes[id];
  if (size <= 0.0) { return false; }   // removed
  let c = toPx(positions[id]);
  let r = radiusPx(size) * 1.15 + 2.0;   // + the selection halo
  return onScreen(c - r, c + r, params.marginPx);
}

fn edgeVisible(id: u32) -> bool {
  let w = items[id];
  if ((w.z >> 24u) == 0u) { return false; }   // removed or hidden
  let src = w.x & ID_MASK;
  let lane = w.x >> 26u;
  if (lane != 0u || src == w.y) { return false; }   // drawn from the curve list
  let a = toPx(positions[src]);
  let b = toPx(positions[w.y]);
  if (!onScreen(min(a, b), max(a, b), params.marginPx)) { return false; }
  // Shorter than half a pixel: nothing to see (unless it has an arrowhead)
  return params.arrows > 0.5 || distance(a, b) >= 0.5;
}

fn curveVisible(id: u32) -> bool {
  let w = items[id];
  if ((w.z >> 24u) == 0u) { return false; }
  let src = w.x & ID_MASK;
  let lane = w.x >> 26u;
  let tgt = w.y;
  var lo: vec2f;
  var hi: vec2f;
  if (src == tgt) {
    // A self-loop: within its circle, next to the node
    let k = pxPerWorld();
    let nodeR = radiusPx(sizes[src]) / k;
    let ring = f32(lane >> 2u);
    let radius = max(LOOP_RADIUS * nodeR, LOOP_MIN_RADIUS * params.nodeScale * 0.01) * (1.0 + 0.5 * ring);
    let reach = (nodeR + radius * 1.4) * k;
    let c = toPx(positions[src]);
    lo = c - reach;
    hi = c + reach;
  } else {
    // A curve: within the triangle of its ends and control point
    let pa = positions[src];
    let pb = positions[tgt];
    let flip = select(1.0, -1.0, src > tgt);
    let d = pb - pa;
    let control = (pa + pb) * 0.5 + vec2f(-d.y, d.x) * (laneSteps(lane) * CURVE_BEND * flip);
    let a = toPx(pa);
    let b = toPx(pb);
    let c = toPx(control);
    lo = min(min(a, b), c);
    hi = max(max(a, b), c);
  }
  return onScreen(lo, hi, params.marginPx);
}

/** Inclusive prefix sum of v across the first n threads of the workgroup */
fn workgroupScan(lid: u32, v: u32, n: u32) -> u32 {
  scan[lid] = v;
  workgroupBarrier();
  for (var offset = 1u; offset < n; offset = offset * 2u) {
    var add = 0u;
    if (lid >= offset) { add = scan[lid - offset]; }
    workgroupBarrier();
    scan[lid] = scan[lid] + add;
    workgroupBarrier();
  }
  return scan[lid];
}

/** Pass 1: mark (list-specific), and count per workgroup */
fn markAndCount(id: u32, lid: u32, group: u32, keep: bool) {
  let k = select(0u, 1u, keep);
  if (id < params.count) { marks[id] = k; }
  let total = workgroupScan(lid, k, GROUP);
  if (lid == GROUP - 1u) { groups[group] = total; }
}

@compute @workgroup_size(64)
fn cs_mark_nodes(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = gid.x;
  markAndCount(id, lid, wid.x, id < params.count && nodeVisible(id));
}

@compute @workgroup_size(64)
fn cs_mark_edges(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = gid.x;
  markAndCount(id, lid, wid.x, id < params.count && edgeVisible(id));
}

@compute @workgroup_size(64)
fn cs_mark_curves(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = gid.x;
  markAndCount(id, lid, wid.x, id < params.count && curveVisible(id));
}

/** Pass 2 (one workgroup): the group counts into exclusive offsets; the total is the instance count */
@compute @workgroup_size(256)
fn cs_scan(@builtin(local_invocation_index) lid: u32) {
  let groupCount = (params.count + GROUP - 1u) / GROUP;
  let chunk = (groupCount + SCAN_THREADS - 1u) / SCAN_THREADS;
  let first = lid * chunk;
  let last = min(first + chunk, groupCount);
  var sum = 0u;
  for (var g = first; g < last; g++) { sum += groups[g]; }
  let inclusive = workgroupScan(lid, sum, SCAN_THREADS);
  var offset = inclusive - sum;
  for (var g = first; g < last; g++) {
    let count = groups[g];
    groups[g] = offset;
    offset += count;
  }
  if (lid == SCAN_THREADS - 1u) { args[1] = inclusive; }
}

/** Pass 3: each kept entry to its place */
@compute @workgroup_size(64)
fn cs_scatter(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let id = gid.x;
  var k = 0u;
  if (id < params.count) { k = marks[id]; }
  let inclusive = workgroupScan(lid, k, GROUP);
  if (k == 1u) { visible[groups[wid.x] + inclusive - 1u] = id; }
}
`;

/**
 * Node labels on the GPU: one quad per glyph, placed from the node's
 * position and on-screen radius, with the Canvas2D labels' rules:
 * - shown on nodes at least `threshold` px in radius (inside, font
 *   0.28 r within 7-22 px, fitted to 1.6 r), and on hovered, selected
 *   or focused smaller ones (below, font 0.35 r within 10-15 px,
 *   fitted to 220 px)
 * - too long: cut and ellipsized where it fits, or not shown at all
 * - dark or light text by the node's color (inside), or `color`
 * - faded with its node while something else is highlighted
 *
 * Glyph instances (2 × vec4u): node, glyph, label's first instance,
 * label's glyph count | pen (px at GLYPH_SIZE), label width, kind
 * (0 glyph, 1 the label's ellipsis, 2 whitespace), index in the label
 */
export const LABEL_SHADER = /* wgsl */ `
struct Camera {
  col0: vec4f,
  col1: vec4f,
  col2: vec4f,
};

// The node pass's uniforms (only some fields used here)
struct FrameUniforms {
  camera: Camera,
  viewport: vec2f,
  time: f32,
  nodeScale: f32,
  dim: f32,
  minNodePx: f32,
  maxNodePx: f32,
  atlasRows: f32,
  pixelRatio: f32,
  culled: f32,
  _pad1: f32,
  _pad2: f32,
};

struct LabelParams {
  threshold: f32,     // CSS px: inside labels from this node radius
  visible: f32,       // 0: none (visibleAtZoom)
  fixedColor: f32,    // 1: color for inside labels too
  halo: f32,          // 1: outlined
  ellipsis: u32,      // the ellipsis glyph
  _pad0: f32,
  _pad1: f32,
  _pad: f32,
  color: vec4f,       // text color (fixed), premultiplied no
  haloColor: vec4f,
  belowColor: vec4f,  // text color below nodes
  edgeColor: vec4f,   // edge labels
  edgeLabels: f32,    // 1: edge labels show (on, and some node is 16+ px)
  edgeWidthPx: f32,   // CSS px: edge labels sit this + their font's half above the line
  _pad2: f32,
  _pad3: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> params: LabelParams;
@group(0) @binding(2) var atlas: texture_2d<f32>;
@group(0) @binding(3) var atlasSampler: sampler;
@group(0) @binding(4) var<storage, read> nodePositions: array<vec2f>;
@group(0) @binding(5) var<storage, read> nodeColors: array<vec4f>;
@group(0) @binding(6) var<storage, read> nodeSizes: array<f32>;
@group(0) @binding(7) var<storage, read> nodeFlags: array<u32>;
@group(0) @binding(8) var<storage, read> glyphs: array<vec4u>;
@group(0) @binding(9) var<storage, read> metrics: array<vec4f>;   // x, y, width (atlas px), advance
@group(0) @binding(10) var<storage, read> edges: array<vec4u>;    // edge instances (edge labels)

${CURVES_WGSL}
const ID_MASK: u32 = 0x3FFFFFFu;
const EDGE_HIGHLIGHTED: u32 = 2u;

const GLYPH_SIZE: f32 = ${GLYPH_SIZE}.0;
const GLYPH_PAD: f32 = ${GLYPH_PAD}.0;
const GLYPH_CELL: f32 = ${GLYPH_CELL}.0;
const GLYPH_RADIUS: f32 = ${GLYPH_RADIUS}.0;
const DIM_OPACITY: f32 = ${DIM_OPACITY};
const NODE_HIDDEN: u32 = 2u;
const NODE_HIGHLIGHTED: u32 = 8u;
const NODE_PRIORITY: u32 = 21u;   // selected | hovered | focused

struct LOut {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat) color: vec4f,
  @location(2) @interpolate(flat) haloColor: vec4f,
  @location(3) @interpolate(flat) haloEdge: f32,   // distance-field value where the halo ends
};

fn none() -> LOut {
  var out: LOut;
  out.position = vec4f(2.0, 2.0, 2.0, 1.0);
  out.uv = vec2f(0.0);
  out.color = vec4f(0.0);
  out.haloColor = vec4f(0.0);
  out.haloEdge = 0.5;
  return out;
}

/** Where glyph k of a label starts (px at GLYPH_SIZE) */
fn penOf(start: u32, k: u32) -> f32 {
  return bitcast<f32>(glyphs[(start + k) * 2u + 1u].x);
}

var<private> QUAD: array<vec2f, 6> = array<vec2f, 6>(
  vec2f(0, 0), vec2f(1, 0), vec2f(0, 1),
  vec2f(0, 1), vec2f(1, 0), vec2f(1, 1),
);

@vertex
fn vs_label(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LOut {
  let a = glyphs[ii * 2u];
  let b = glyphs[ii * 2u + 1u];
  let node = a.x;
  let flags = nodeFlags[node];
  let size = nodeSizes[node];
  if (params.visible < 0.5 || size <= 0.0 || (flags & NODE_HIDDEN) != 0u || b.z == 2u) { return none(); }

  // On-screen radius, CSS px (as the node pass, within the limits)
  let pr = frame.pixelRatio;
  let pxPerWorld = frame.camera.col1.y * frame.viewport.y * 0.5;
  var radiusPx = max(size * frame.nodeScale * 0.01 * pxPerWorld, frame.minNodePx);
  if (frame.maxNodePx > 0.0) { radiusPx = min(radiusPx, frame.maxNodePx); }
  let r = radiusPx / pr;
  let inside = r >= params.threshold;
  if (!inside && (flags & NODE_PRIORITY) == 0u) { return none(); }

  let font = select(clamp(r * 0.35, 10.0, 15.0), clamp(r * 0.28, 7.0, 22.0), inside);
  let maxWidth = select(220.0, r * 1.6, inside);
  let scale = font / GLYPH_SIZE;   // CSS px per atlas px

  // Fit: whole, or cut where the rest + an ellipsis fits
  let start = a.z;
  let count = a.w;
  let width = bitcast<f32>(b.y);
  var cut = count;
  var shown = width;
  let truncated = width * scale > maxWidth;
  if (truncated) {
    let ellipsis = metrics[params.ellipsis].w;
    let limit = maxWidth / scale;
    cut = 0u;
    for (var j = i32(count) - 1; j >= 1; j--) {
      if (penOf(start, u32(j)) + ellipsis <= limit) { cut = u32(j); break; }
    }
    if (cut == 0u) { return none(); }
    shown = penOf(start, cut) + ellipsis;
  }
  var pen: f32;
  if (b.z == 1u) {
    if (!truncated) { return none(); }
    pen = penOf(start, cut);
  } else {
    if (b.w >= cut) { return none(); }
    pen = bitcast<f32>(b.x);
  }

  // The node's center, CSS px from the top-left
  let p = nodePositions[node];
  let cam = frame.camera;
  let clip = vec2f(
    p.x * cam.col0.x + p.y * cam.col1.x + cam.col2.x,
    p.x * cam.col0.y + p.y * cam.col1.y + cam.col2.y,
  );
  let view = frame.viewport / pr;
  let sx = (clip.x + 1.0) * 0.5 * view.x;
  let sy = (1.0 - clip.y) * 0.5 * view.y;
  // Off screen (± 60 px, as on Canvas2D)
  if (sx < -60.0 || sx > view.x + 60.0 || sy < -60.0 || sy > view.y + 60.0) { return none(); }
  let middle = select(sy + r + 3.0 + font * 0.6, sy, inside);

  let m = metrics[a.y];
  let q = QUAD[vi];
  let x = sx - shown * scale * 0.5 + (pen - GLYPH_PAD + q.x * m.z) * scale;
  let y = middle + (q.y - 0.5) * GLYPH_CELL * scale;

  var out: LOut;
  out.position = vec4f(x / view.x * 2.0 - 1.0, 1.0 - y / view.y * 2.0, 0.0, 1.0);
  out.uv = (m.xy + q * vec2f(m.z, GLYPH_CELL)) / vec2f(textureDimensions(atlas));

  var color = params.belowColor;
  if (inside) {
    if (params.fixedColor > 0.5) {
      color = params.color;
    } else {
      let c = nodeColors[node];
      let lum = c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
      color = select(vec4f(1.0, 1.0, 1.0, 0.93), vec4f(0.0, 0.0, 0.0, 0.88), lum > 0.189);
    }
  }
  var fade = 1.0;
  if (frame.dim > 0.5 && (flags & NODE_HIGHLIGHTED) == 0u) { fade = DIM_OPACITY; }
  out.color = vec4f(color.rgb, color.a * fade);
  out.haloColor = vec4f(params.haloColor.rgb, params.haloColor.a * fade * params.halo);
  // A 3 px stroke: 1.5 px beyond the edge
  out.haloEdge = 0.5 - (1.5 / scale) / (2.0 * GLYPH_RADIUS);
  return out;
}

/** On-screen radius of a node (CSS px), as the node pass draws it */
fn radiusCss(size: f32) -> f32 {
  let pxPerWorld = frame.camera.col1.y * frame.viewport.y * 0.5;
  var px = max(size * frame.nodeScale * 0.01 * pxPerWorld, frame.minNodePx);
  if (frame.maxNodePx > 0.0) { px = min(px, frame.maxNodePx); }
  return select(px / frame.pixelRatio, 0.0, size <= 0.0);
}

/** World → CSS px from the top-left */
fn toCss(p: vec2f) -> vec2f {
  let cam = frame.camera;
  let clip = vec2f(
    p.x * cam.col0.x + p.y * cam.col1.x + cam.col2.x,
    p.x * cam.col0.y + p.y * cam.col1.y + cam.col2.y,
  );
  let view = frame.viewport / frame.pixelRatio;
  return vec2f((clip.x + 1.0) * 0.5 * view.x, (1.0 - clip.y) * 0.5 * view.y);
}

/**
 * Edge labels (glyph instances as for nodes, by edge id): along the
 * edge, upright, above the line at its middle (the curve's middle for
 * curved edges); not on edges under 40 px, nor where the label would
 * cover one of its end nodes
 */
@vertex
fn vs_edge_label(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> LOut {
  let a = glyphs[ii * 2u];
  let b = glyphs[ii * 2u + 1u];
  let e = edges[a.x];
  let alpha = e.z >> 24u;
  if (params.visible < 0.5 || params.edgeLabels < 0.5 || alpha == 0u || b.z != 0u) { return none(); }
  let src = e.x & ID_MASK;
  let lane = e.x >> 26u;
  let tgt = e.y;
  let pa = nodePositions[src];
  let pb = nodePositions[tgt];
  let sa = toCss(pa);
  let sb = toCss(pb);
  let d = sb - sa;
  if (dot(d, d) < 1600.0) { return none(); }

  let mid = select(bezierAt(pa, pb, src, tgt, lane, 0.5).pos, (pa + pb) * 0.5, lane == 0u || src == tgt);
  let anchor = toCss(mid);
  let view = frame.viewport / frame.pixelRatio;
  if (anchor.x < -80.0 || anchor.x > view.x + 80.0 || anchor.y < -40.0 || anchor.y > view.y + 40.0) { return none(); }

  var angle = atan2(d.y, d.x);
  if (angle > PI / 2.0) { angle -= PI; }
  if (angle < -PI / 2.0) { angle += PI; }
  let ra = radiusCss(nodeSizes[src]);
  let rb = radiusCss(nodeSizes[tgt]);
  let font = max(7.0, (ra + rb) * 0.5 * 0.28 * 0.65);
  let scale = font / GLYPH_SIZE;
  let width = bitcast<f32>(b.y);
  let offset = params.edgeWidthPx * 0.5 + font * 0.55 + 3.0;
  let cosA = cos(angle);
  let sinA = sin(angle);

  // The label's box (as on Canvas2D) must stay clear of both end nodes
  let halfW = width * scale * 0.5 + 4.0;
  let halfH = font * 0.6 + 4.0;
  for (var k = 0u; k < 4u; k++) {
    let local = vec2f(select(-halfW, halfW, (k & 1u) == 1u), -offset + select(-halfH, halfH, k >= 2u));
    let corner = anchor + vec2f(cosA * local.x - sinA * local.y, sinA * local.x + cosA * local.y);
    if (distance(corner, sa) < ra || distance(corner, sb) < rb) { return none(); }
  }

  let m = metrics[a.y];
  let q = QUAD[vi];
  let local = vec2f(
    -width * scale * 0.5 + (bitcast<f32>(b.x) - GLYPH_PAD + q.x * m.z) * scale,
    -offset + (q.y - 0.5) * GLYPH_CELL * scale,
  );
  let p = anchor + vec2f(cosA * local.x - sinA * local.y, sinA * local.x + cosA * local.y);

  var out: LOut;
  out.position = vec4f(p.x / view.x * 2.0 - 1.0, 1.0 - p.y / view.y * 2.0, 0.0, 1.0);
  out.uv = (m.xy + q * vec2f(m.z, GLYPH_CELL)) / vec2f(textureDimensions(atlas));
  var fade = 1.0;
  if (frame.dim > 0.5 && ((alpha & 0x7Fu) & EDGE_HIGHLIGHTED) == 0u) { fade = DIM_OPACITY; }
  out.color = vec4f(params.edgeColor.rgb, params.edgeColor.a * fade);
  out.haloColor = vec4f(0.0);
  out.haloEdge = 0.5;
  return out;
}

@fragment
fn fs_label(in: LOut) -> @location(0) vec4f {
  let d = textureSample(atlas, atlasSampler, in.uv).r;
  let aa = max(fwidth(d) * 0.7, 1e-4);
  let fill = smoothstep(0.5 - aa, 0.5 + aa, d) * in.color.a;
  let halo = smoothstep(in.haloEdge - aa, in.haloEdge + aa, d) * in.haloColor.a;
  // Premultiplied: the fill over its halo
  return vec4f(in.color.rgb * fill, fill) + vec4f(in.haloColor.rgb * halo, halo) * (1.0 - fill);
}
`;

/**
 * Queries over node positions on the GPU (current while the GPU
 * layout runs): the bounds of the visible nodes (with their radius),
 * and the nodes whose centers are in a box. Bounds go through atomic
 * min / max on order-preserving u32 keys of the floats.
 *
 * out: [minX, minY, maxX, maxY] keys, then a count and the ids found
 */
export const QUERY_SHADER = /* wgsl */ `

struct QueryParams {
  box: vec4f,          // minX, minY, maxX, maxY (world)
  count: u32,          // node slots
  radiusScale: f32,    // world radius per unit of size
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: QueryParams;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;
@group(0) @binding(3) var<storage, read> flags: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<atomic<u32>>;

const NODE_HIDDEN: u32 = 2u;

/** A float as a u32 that sorts the same way */
fn key(f: f32) -> u32 {
  let bits = bitcast<u32>(f);
  return select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn counts(id: u32) -> bool {
  return id < params.count && sizes[id] > 0.0 && (flags[id] & NODE_HIDDEN) == 0u;
}

@compute @workgroup_size(64)
fn cs_bounds(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (!counts(id)) { return; }
  let p = positions[id];
  if (p.x != p.x || p.y != p.y) { return; }   // NaN
  let r = sizes[id] * params.radiusScale;
  atomicMin(&out[0], key(p.x - r));
  atomicMin(&out[1], key(p.y - r));
  atomicMax(&out[2], key(p.x + r));
  atomicMax(&out[3], key(p.y + r));
}

@compute @workgroup_size(64)
fn cs_in_box(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (!counts(id)) { return; }
  let p = positions[id];
  let b = params.box;
  if (p.x < b.x || p.x > b.z || p.y < b.y || p.y > b.w) { return; }
  let k = atomicAdd(&out[4], 1u);
  atomicStore(&out[5u + k], id);
}
`;
