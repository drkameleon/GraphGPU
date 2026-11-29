// ============================================================
// graphGPU - GLSL ES 3.00 shaders (WebGL2 backend)
// ============================================================
// The same drawing as the WGSL shaders (see index.ts), for the
// WebGL2 fallback. WebGL2 vertex shaders can't read storage
// buffers, so node positions and sizes come from float textures
// (one texel per node, TEXTURE_WIDTH nodes per row), fetched by
// node id like the WebGPU shaders index their storage buffers.
// ============================================================

import { CURVES_GLSL } from '../core/EdgeCurves';
import { DIM_OPACITY } from './index';

/** Nodes per row of the position / size textures */
export const TEXTURE_WIDTH = 2048;

const COMMON = /* glsl */ `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform vec4 u_col0;      // camera matrix columns (xy used)
uniform vec4 u_col1;
uniform vec4 u_col2;
uniform vec2 u_viewport;  // device pixels
uniform float u_nodeScale;
uniform float u_dim;      // 1: something is highlighted, dim the rest
uniform float u_minNodePx; // node on-screen radius limits, device px (0: none)
uniform float u_maxNodePx;

uniform sampler2D u_positions;  // RG32F, a texel per node
uniform sampler2D u_sizes;      // R32F, a texel per node

const int TEXTURE_WIDTH = ${TEXTURE_WIDTH};
const float DIM_OPACITY = ${DIM_OPACITY.toFixed(6)};

ivec2 texel(uint id) { return ivec2(int(id) % TEXTURE_WIDTH, int(id) / TEXTURE_WIDTH); }
vec2 nodePosition(uint id) { return texelFetch(u_positions, texel(id), 0).xy; }
float nodeSize(uint id) { return texelFetch(u_sizes, texel(id), 0).x; }

vec2 applyCamera(vec2 p) {
  return vec2(p.x * u_col0.x + p.y * u_col1.x + u_col2.x, p.x * u_col0.y + p.y * u_col1.y + u_col2.y);
}

/** A node's radius in world units: size-scaled, kept within the on-screen limits */
float nodeRadius(float size) {
  if (size <= 0.0) return 0.0;
  float pxPerWorld = u_col1.y * u_viewport.y * 0.5;
  float px = max(size * u_nodeScale * 0.01 * pxPerWorld, u_minNodePx);
  if (u_maxNodePx > 0.0) px = min(px, u_maxNodePx);
  return px / pxPerWorld;
}

/** A direction through the camera (no translation) */
vec2 cameraDir(vec2 d) {
  return vec2(d.x * u_col0.x + d.y * u_col1.x, d.x * u_col0.y + d.y * u_col1.y);
}

const vec2 QUAD[6] = vec2[6](
  vec2(-1, -1), vec2(1, -1), vec2(-1, 1),
  vec2(-1, 1), vec2(1, -1), vec2(1, 1)
);
`;

// -----------------------------------------------------------
// Nodes
// -----------------------------------------------------------

export const GL_NODE_VS = COMMON + /* glsl */ `
const uint NODE_SELECTED = 1u;
const uint NODE_HIDDEN = 2u;
const uint NODE_HOVERED = 4u;
const uint NODE_HIGHLIGHTED = 8u;

layout(location = 0) in vec4 a_color;
layout(location = 1) in uint a_flags;

out vec4 v_color;
out vec2 v_uv;
out float v_ring;

void main() {
  uint id = uint(gl_InstanceID);
  if ((a_flags & NODE_HIDDEN) != 0u) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_color = a_color;
    v_uv = vec2(0.0);
    v_ring = 0.0;
    return;
  }
  bool selected = (a_flags & NODE_SELECTED) != 0u;
  bool hovered = (a_flags & NODE_HOVERED) != 0u;
  vec2 q = QUAD[gl_VertexID];
  float cameraZoom = length(u_col0.xy);
  float worldSize = nodeRadius(nodeSize(id));
  float finalWorldSize = worldSize * ((selected || hovered) ? 1.15 : 1.0);
  vec2 ndcSize = vec2(finalWorldSize * cameraZoom, finalWorldSize * cameraZoom * (u_viewport.x / u_viewport.y));
  gl_Position = vec4(applyCamera(nodePosition(id)) + q * ndcSize, 0.0, 1.0);
  v_color = a_color;
  if (u_dim > 0.5 && (a_flags & NODE_HIGHLIGHTED) == 0u) v_color.a = a_color.a * DIM_OPACITY;
  v_uv = q;
  v_ring = selected ? 0.95 : (hovered ? 0.6 : 0.0);
}
`;

export const GL_NODE_FS = /* glsl */ `#version 300 es
precision highp float;

in vec4 v_color;
in vec2 v_uv;
in float v_ring;
out vec4 outColor;

void main() {
  float dist = length(v_uv);
  if (dist > 1.0) discard;
  float aa = fwidth(dist);
  // A 2px ramp, but no more than half the radius: tiny nodes stay solid dots
  float edge = smoothstep(1.0, 1.0 - min(aa * 2.0, 0.5), dist);

  vec3 baseColor = v_color.rgb;
  vec3 finalColor = baseColor;

  // Thin dark border at the edge
  float borderMask = smoothstep(0.85 - aa, 0.85, dist);
  finalColor = mix(finalColor, baseColor * 0.6, borderMask * 0.4);

  // Selection / hover ring, in the node's own color shifted for contrast
  if (v_ring > 0.0) {
    float innerR = 1.0 / 1.15;
    float ring = smoothstep(innerR - aa * 1.5, innerR, dist) * smoothstep(1.0, 1.0 - aa * 3.0, dist);
    float lum = dot(baseColor, vec3(0.2126, 0.7152, 0.0722));
    vec3 haloColor = lum > 0.5 ? baseColor * 0.35 : mix(baseColor, vec3(1.0), 0.55);
    finalColor = mix(finalColor, haloColor, ring * v_ring);
  }

  // Straight alpha: the blend multiplies by alpha
  outColor = vec4(finalColor, v_color.a * edge);
}
`;

// -----------------------------------------------------------
// Edges: straight (default) or curved (#define CURVE)
// -----------------------------------------------------------

const EDGE_VS = COMMON + CURVES_GLSL + /* glsl */ `
uniform float u_edgeOpacity;
uniform float u_edgeWidth;  // fixed width in device pixels, 0 = scale with nodes
uniform float u_arrows;     // 1 = arrowheads at the target end
uniform float u_pixelRatio; // device px per CSS px (edge widths are CSS px)

layout(location = 0) in uvec2 a_ends;   // src | lane << 26, tgt
layout(location = 1) in vec4 a_color;   // rgb, alpha byte: 0 = not drawn, else 0x80 | flags
layout(location = 2) in uint a_style;   // width × 16 (CSS px) | opacity byte << 16 | dash << 24

out float v_alpha;
out float v_edge;
out vec3 v_color;
flat out float v_halfWidth;
out float v_along;          // distance from the source, in pixels (dashes)
flat out uint v_dash;       // dash pattern (0: solid)

const uint ID_MASK = 0x3FFFFFFu;
const uint EDGE_SELECTED = 1u;
const uint EDGE_HIGHLIGHTED = 2u;

const float ET[6] = float[6](0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
const float ES[6] = float[6](-1.0, -1.0, 1.0, 1.0, -1.0, 1.0);

uint edgeFlags() { return uint(round(a_color.a * 255.0)); }
bool edgeSelected() { return (edgeFlags() & EDGE_SELECTED) != 0u; }

/** Its opacity: its own, or the default */
float baseOpacity() {
  uint o = (a_style >> 16u) & 0xFFu;
  return o > 0u ? float(o - 1u) / 254.0 : u_edgeOpacity;
}

float edgeAlpha() {
  uint flags = edgeFlags();
  if ((flags & EDGE_SELECTED) != 0u) return 1.0;
  float opacity = baseOpacity();
  if (u_dim > 0.5) {
    return (flags & EDGE_HIGHLIGHTED) != 0u ? max(opacity, 0.5) : opacity * DIM_OPACITY;
  }
  return opacity;
}

void hide() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  v_alpha = 0.0;
  v_edge = 0.0;
  v_color = a_color.rgb;
  v_halfWidth = 0.0;
  v_along = 0.0;
  v_dash = 0u;
}

float halfWidthPx(bool selected) {
  float cameraZoom = length(u_col0.xy);
  float projectedNodeR = u_nodeScale * 0.01 * cameraZoom;
  float minWidth = 2.5 / u_viewport.y;
  float w = max(minWidth, projectedNodeR) * u_viewport.y * 0.5;
  if (u_edgeWidth > 0.0) w = u_edgeWidth * 0.5;
  uint own = a_style & 0xFFFFu;
  if (own > 0u) w = float(own) / 16.0 * u_pixelRatio * 0.5;
  if (selected) w = w * 2.0 + 1.0;
  return w;
}

/** The vertex at clip-space point p, offset sideways by s from the line along dir */
void lineVertex(vec2 p, vec2 dir, float s, float along) {
  float aspect = u_viewport.x / u_viewport.y;
  vec2 screenDir = vec2(dir.x * aspect, dir.y);
  float len = length(screenDir);
  if (len < 1e-7) { hide(); return; }
  vec2 fwd = screenDir / len;
  vec2 ndcPerp = vec2(-fwd.y / aspect, fwd.x);
  float halfWidth = halfWidthPx(edgeSelected());
  float pxPerUnit = u_viewport.y * 0.5;
  float quadHalf = halfWidth + 1.0;
  gl_Position = vec4(p + ndcPerp * s * (quadHalf / pxPerUnit), 0.0, 1.0);
  v_alpha = edgeAlpha();
  v_edge = s * quadHalf;
  v_color = a_color.rgb;
  v_halfWidth = halfWidth;
  v_along = along;
  v_dash = (a_style >> 24u) & 0xFu;
}

float arrowLengthPx(float halfWidth) { return 6.0 + halfWidth * 4.0; }
float arrowHalfPx(float halfWidth) { return 3.0 + halfWidth * 2.0; }
vec2 toSquare(vec2 p) { return vec2(p.x * u_viewport.x / u_viewport.y, p.y); }
vec2 fromSquare(vec2 p) { return vec2(p.x * u_viewport.y / u_viewport.x, p.y); }

/** Corner (0: tip, 1, 2: base) of an arrowhead from base to tip, in clip space */
void arrowVertex(vec2 base, vec2 tip, int corner) {
  float halfWidth = halfWidthPx(edgeSelected());
  float pxPerUnit = u_viewport.y * 0.5;
  vec2 sb = toSquare(base);
  vec2 st = toSquare(tip);
  vec2 d = st - sb;
  float len = length(d);
  if (len < 1e-7) { hide(); return; }
  vec2 fwd = d / len;
  vec2 perp = vec2(-fwd.y, fwd.x) * (arrowHalfPx(halfWidth) / pxPerUnit);
  vec2 p = st;
  if (corner == 1) p = sb + perp;
  if (corner == 2) p = sb - perp;
  gl_Position = vec4(fromSquare(p), 0.0, 1.0);
  v_alpha = edgeAlpha();
  v_edge = 0.0;
  v_color = a_color.rgb;
  v_halfWidth = 1e4;
  v_along = 0.0;
  v_dash = 0u;  // arrowheads are solid
}

/** Point and tangent at t along a curved edge or self-loop (world space) */
CurvePoint curveAt(uint src, uint tgt, uint lane, float t) {
  if (src == tgt) {
    float baseWidth = u_nodeScale * 0.01;
    return loopAt(nodePosition(src), nodeRadius(nodeSize(src)), baseWidth, lane, t);
  }
  return bezierAt(nodePosition(src), nodePosition(tgt), src, tgt, lane, t);
}

void main() {
  int vi = gl_VertexID;
  uint src = a_ends.x & ID_MASK;
  uint lane = a_ends.x >> 26u;
  uint tgt = a_ends.y;
#ifndef CURVE
  // Removed slot (alpha 0), or drawn by the curve program
  if (a_color.a == 0.0 || lane != 0u || src == tgt) { hide(); return; }
  vec2 srcProj = applyCamera(nodePosition(src));
  vec2 tgtProj = applyCamera(nodePosition(tgt));
  float pxPerUnit = u_viewport.y * 0.5;
  if (u_arrows < 0.5) {
    float lengthPx = length(toSquare(tgtProj) - toSquare(srcProj)) * pxPerUnit;
    lineVertex(mix(srcProj, tgtProj, ET[vi]), tgtProj - srcProj, ES[vi], ET[vi] * lengthPx);
    return;
  }
  // Arrowhead: tip on the target's circle, the line ending under it
  vec2 ss = toSquare(srcProj);
  vec2 st = toSquare(tgtProj);
  float len = length(st - ss);
  if (len < 1e-7) { hide(); return; }
  vec2 fwd = (st - ss) / len;
  float targetR = nodeRadius(nodeSize(tgt)) * u_col1.y;
  float arrowLen = arrowLengthPx(halfWidthPx(edgeSelected())) / (u_viewport.y * 0.5);
  vec2 tip = st - fwd * targetR;
  vec2 base = tip - fwd * arrowLen;
  if (vi >= 6) { arrowVertex(fromSquare(base), fromSquare(tip), vi - 6); return; }
  vec2 lineEnd = base + fwd * arrowLen * 0.2;
  float lengthPx = length(lineEnd - ss) * pxPerUnit;
  lineVertex(mix(srcProj, fromSquare(lineEnd), ET[vi]), tgtProj - srcProj, ES[vi], ET[vi] * lengthPx);
#else
  if (a_color.a == 0.0) { hide(); return; }
  float tLine = 1.0, tTip = 1.0, tBase = 1.0;
  if (u_arrows > 0.5) {
    float speed = max(length(curveAt(src, tgt, lane, 1.0).dir), 1e-9);
    float zoom = u_col1.y;
    float baseWidth = u_nodeScale * 0.01;
    float arrowLen = arrowLengthPx(halfWidthPx(edgeSelected())) / (u_viewport.y * 0.5) / zoom;
    // Bezier curves end at the target's center; loops on its circle already
    float targetR = src == tgt ? 0.0 : nodeRadius(nodeSize(tgt));
    tTip = clamp(1.0 - targetR / speed, 0.0, 1.0);
    tBase = clamp(tTip - arrowLen / speed, 0.0, 1.0);
    tLine = tBase + (tTip - tBase) * 0.2;
  }
  int segments = int(CURVE_SEGMENTS) * 6;
  if (vi >= segments) {
    vec2 tip = applyCamera(curveAt(src, tgt, lane, tTip).pos);
    vec2 base = applyCamera(curveAt(src, tgt, lane, tBase).pos);
    arrowVertex(base, tip, vi - segments);
    return;
  }
  int corner = vi % 6;
  float t = (float(vi / 6) + ET[corner]) / float(CURVE_SEGMENTS) * tLine;
  CurvePoint c = curveAt(src, tgt, lane, t);
  // Distance along it, for dashes: the speed at its middle × t
  float along = 0.0;
  if ((a_style >> 24u) != 0u) {
    along = t * length(toSquare(cameraDir(curveAt(src, tgt, lane, 0.5).dir))) * u_viewport.y * 0.5;
  }
  lineVertex(applyCamera(c.pos), cameraDir(c.dir), ES[corner], along);
#endif
}
`;

/** Straight edges */
export const GL_EDGE_VS = EDGE_VS;
/** Curved edges and self-loops */
export const GL_CURVE_VS = EDGE_VS.replace('#version 300 es\n', '#version 300 es\n#define CURVE\n');

export const GL_EDGE_FS = /* glsl */ `#version 300 es
precision highp float;

in float v_alpha;
in float v_edge;
in vec3 v_color;
flat in float v_halfWidth;
in float v_along;
flat in uint v_dash;
out vec4 outColor;

/** How much of a dash covers a point "along" px down the line (patterns in units of the width) */
float dashCoverage(uint dash, float along, float halfWidth) {
  float u = max(halfWidth * 2.0, 2.0);
  float period = 5.0 * u;                    // dashed: 3 on, 2 off
  vec4 on = vec4(0.0, 3.0 * u, 0.0, 0.0);
  if (dash == 2u) {                          // dotted: 1 on, 1.5 off
    period = 2.5 * u;
    on = vec4(0.0, u, 0.0, 0.0);
  } else if (dash == 3u) {                   // dash-dot: 3 on, 1.5 off, 1 on, 1.5 off
    period = 7.0 * u;
    on = vec4(0.0, 3.0 * u, 4.5 * u, 5.5 * u);
  }
  float x = along - floor(along / period) * period;
  float a = clamp(min(x - on.x, on.y - x) + 0.5, 0.0, 1.0);
  float b = on.w > 0.0 ? clamp(min(x - on.z, on.w - x) + 0.5, 0.0, 1.0) : 0.0;
  return max(a, b);
}

void main() {
  // Coverage of this pixel by the line, with a 1px ramp at its border
  float coverage = clamp(v_halfWidth + 0.5 - abs(v_edge), 0.0, 1.0);
  if (v_dash != 0u) coverage *= dashCoverage(v_dash, v_along, v_halfWidth);
  outColor = vec4(v_color, v_alpha * coverage);
}
`;
