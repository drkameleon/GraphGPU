// ============================================================
// graphGPU - WGSL Shaders
// ============================================================

import { MIN_MASS, OVERLAP_STIFFNESS } from '../layout/options';
import { CURVES_WGSL } from '../core/EdgeCurves';
import { ATLAS_COLUMNS } from '../core/IconAtlas';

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
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlasSampler: sampler;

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
  @location(0) center: vec2f,
  @location(1) color: vec4f,
  @location(2) size: f32,
  @location(3) flags: u32,      // NODE_SELECTED | NODE_HIDDEN | NODE_HOVERED | NODE_HIGHLIGHTED
  @location(4) style: vec2u,    // shape | border | icon, border color (rgba8)
) -> VSOut {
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
    return out;
  }
  let selected = (flags & NODE_SELECTED) != 0u;
  let hovered = (flags & NODE_HOVERED) != 0u;
  let focused = (flags & NODE_FOCUSED) != 0u;
  let q = QUAD[vi];
  let cameraZoom = getCameraZoom();

  // World-space sizing
  let worldSize = nodeRadius(size);

  // Halo expansion when selected or hovered (thin outline)
  let expand = select(1.0, 1.15, selected || hovered || focused);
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
  return out;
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
  _pad4: f32,
  _pad5: f32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec2f>;
@group(0) @binding(2) var<storage, read> sizes: array<f32>;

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
};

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
  return w;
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
  return out;
}

// Per-vertex data for edge quad (6 verts = 2 tris)
// t: position along edge (0=source, 1=target)
// s: perpendicular offset (-1=left, +1=right)
var<private> ET: array<f32, 6> = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
var<private> ES: array<f32, 6> = array<f32, 6>(-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);

@vertex
fn vs_edge(
  @builtin(vertex_index) vi: u32,
  @location(0) ends: vec2u,
  @location(1) packedColor: vec4f,
  @location(2) style: u32,
) -> VSOut {
  edgeStyle = style;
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
  @location(0) ends: vec2u,
  @location(1) packedColor: vec4f,
  @location(2) style: u32,
) -> VSOut {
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

@fragment
fn fs_edge(in: VSOut) -> @location(0) vec4f {
  // Coverage of this pixel by the line, with a 1px ramp at its border.
  // Measured in pixels, so thin lines keep the same brightness wherever
  // they fall relative to the pixel grid (no shimmering while moving).
  var coverage = clamp(in.halfWidth + 0.5 - abs(in.vEdge), 0.0, 1.0);
  if (in.dash != 0u) {
    coverage = coverage * dashCoverage(in.dash, in.along, in.halfWidth);
  }
  return vec4f(in.color, in.alpha * coverage);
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
  _pad3: f32,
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
  cellMass[c] = vec4f(select(vec2f(0.0, 0.0), sum / m, m > 0.0), m, 0.0);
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
