// ============================================================
// graphGPU - Edge curves (parallel edges, self-loops)
// ============================================================
// Shared by the edge shader (mirrored in WGSL), hit testing and
// edge labels, so what's picked is exactly what's drawn.
//
//   - lane 0 between two nodes: a straight line
//   - lanes 1, 2, 3, 4...: quadratic curves bulging out by
//     CURVE_BEND × length × 1, 1, 2, 2... (odd lanes on the left of
//     the lower → higher node id direction, even ones on the right,
//     so A→B and B→A keep apart)
//   - self-loops: a circle next to the node, the part inside the
//     node hidden under it; lanes go round the node (4 directions),
//     then further out
// ============================================================

/** Segments per curve (each drawn as a quad) */
export const CURVE_SEGMENTS = 16;

/** Control point offset per lane step, × the edge's length */
export const CURVE_BEND = 0.3;

/** Self-loop radius, × the node's radius (at least LOOP_MIN_RADIUS × the base edge width) */
export const LOOP_RADIUS = 0.6;

/** Self-loops are at least this many base half-widths (nodeScale × 0.01) in radius */
export const LOOP_MIN_RADIUS = 2.5;

/** Signed lane offset in steps: 0, +1, -1, +2, -2, ... */
export function laneSteps(lane: number): number {
    return lane === 0 ? 0 : (lane & 1 ? 1 : -1) * ((lane + 1) >> 1);
}

/**
 * Control point of a curved edge from (ax, ay) (node `a`) to (bx, by)
 * (node `b`), for its lane
 */
export function curveControl(
    ax: number, ay: number, bx: number, by: number,
    a: number, b: number, lane: number,
): [number, number] {
    // Left normal of the lower → higher id direction, times the bend
    const flip = a > b ? -1 : 1;
    const k = laneSteps(lane) * CURVE_BEND * flip;
    return [(ax + bx) / 2 - (by - ay) * k, (ay + by) / 2 + (bx - ax) * k];
}

/** A self-loop's circle (center, radius) and the arc of it outside the node */
export interface Loop {
    cx: number;
    cy: number;
    radius: number;
    /** Arc start angle and sweep (radians, counter-clockwise), from the node's edge round to it */
    start: number;
    sweep: number;
}

/**
 * The self-loop of a node at (x, y) with radius `nodeRadius`, for a
 * lane; `baseWidth` is nodeScale × 0.01 (the edges' base half-width)
 */
export function loopGeometry(x: number, y: number, nodeRadius: number, baseWidth: number, lane: number): Loop {
    const ring = lane >> 2;
    const radius = Math.max(LOOP_RADIUS * nodeRadius, LOOP_MIN_RADIUS * baseWidth) * (1 + 0.5 * ring);
    // Up-right first, then round the node; outer rings in between
    const angle = Math.PI / 4 + (lane & 3) * (Math.PI / 2) + ring * (Math.PI / 4);
    const ux = Math.cos(angle), uy = Math.sin(angle);
    const dist = nodeRadius + radius * 0.4;
    // Where the loop's circle crosses the node's: angle from the
    // direction back to the node (law of cosines)
    const cos = (dist * dist + radius * radius - nodeRadius * nodeRadius) / (2 * dist * radius);
    const half = Math.acos(Math.max(-1, Math.min(1, cos)));
    return {
        cx: x + ux * dist,
        cy: y + uy * dist,
        radius,
        start: angle + Math.PI + half,
        sweep: 2 * (Math.PI - half),
    };
}

/**
 * Point `t` (0..1) along an edge's curve, into `out` (x, y). For
 * curves, (cx, cy) is the control point; for loops, `loop` is given.
 */
export function curvePoint(
    ax: number, ay: number, bx: number, by: number,
    cx: number, cy: number, t: number, out: [number, number],
): [number, number] {
    const u = 1 - t;
    out[0] = u * u * ax + 2 * u * t * cx + t * t * bx;
    out[1] = u * u * ay + 2 * u * t * cy + t * t * by;
    return out;
}

/** Point `t` (0..1) along a self-loop's arc, into `out` */
export function loopPoint(loop: Loop, t: number, out: [number, number]): [number, number] {
    const a = loop.start + loop.sweep * t;
    out[0] = loop.cx + Math.cos(a) * loop.radius;
    out[1] = loop.cy + Math.sin(a) * loop.radius;
    return out;
}

/** WGSL versions of the above (same constants) */
export const CURVES_WGSL = /* wgsl */ `
const CURVE_SEGMENTS: u32 = ${CURVE_SEGMENTS}u;
const CURVE_BEND: f32 = ${CURVE_BEND};
const LOOP_RADIUS: f32 = ${LOOP_RADIUS};
const LOOP_MIN_RADIUS: f32 = ${LOOP_MIN_RADIUS};
const PI: f32 = 3.14159265358979;

fn laneSteps(lane: u32) -> f32 {
  if (lane == 0u) { return 0.0; }
  let steps = f32((lane + 1u) >> 1u);
  return select(-steps, steps, (lane & 1u) == 1u);
}

// Point and tangent (not normalized) at t along an edge's curve, world space
struct CurvePoint { pos: vec2f, dir: vec2f };

fn bezierAt(a: vec2f, b: vec2f, src: u32, tgt: u32, lane: u32, t: f32) -> CurvePoint {
  let flip = select(1.0, -1.0, src > tgt);
  let k = laneSteps(lane) * CURVE_BEND * flip;
  let d = b - a;
  let c = (a + b) * 0.5 + vec2f(-d.y, d.x) * k;
  let u = 1.0 - t;
  var out: CurvePoint;
  out.pos = u * u * a + 2.0 * u * t * c + t * t * b;
  out.dir = 2.0 * u * (c - a) + 2.0 * t * (b - c);
  return out;
}

fn loopAt(center: vec2f, nodeRadius: f32, baseWidth: f32, lane: u32, t: f32) -> CurvePoint {
  let ring = f32(lane >> 2u);
  let radius = max(LOOP_RADIUS * nodeRadius, LOOP_MIN_RADIUS * baseWidth) * (1.0 + 0.5 * ring);
  let angle = PI / 4.0 + f32(lane & 3u) * (PI / 2.0) + ring * (PI / 4.0);
  let u = vec2f(cos(angle), sin(angle));
  let dist = nodeRadius + radius * 0.4;
  let c = clamp((dist * dist + radius * radius - nodeRadius * nodeRadius) / (2.0 * dist * radius), -1.0, 1.0);
  let half = acos(c);
  let sweep = 2.0 * (PI - half);
  let a = angle + PI + half + sweep * t;
  var out: CurvePoint;
  out.pos = center + u * dist + vec2f(cos(a), sin(a)) * radius;
  out.dir = vec2f(-sin(a), cos(a)) * (radius * sweep);
  return out;
}
`;

/** GLSL ES 3.00 versions of the above (same constants), for the WebGL2 backend */
export const CURVES_GLSL = /* glsl */ `
const uint CURVE_SEGMENTS = ${CURVE_SEGMENTS}u;
const float CURVE_BEND = ${CURVE_BEND.toFixed(6)};
const float LOOP_RADIUS = ${LOOP_RADIUS.toFixed(6)};
const float LOOP_MIN_RADIUS = ${LOOP_MIN_RADIUS.toFixed(6)};
const float PI = 3.14159265358979;

float laneSteps(uint lane) {
  if (lane == 0u) return 0.0;
  float steps = float((lane + 1u) >> 1u);
  return (lane & 1u) == 1u ? steps : -steps;
}

// Point and tangent (not normalized) at t along an edge's curve, world space
struct CurvePoint { vec2 pos; vec2 dir; };

CurvePoint bezierAt(vec2 a, vec2 b, uint src, uint tgt, uint lane, float t) {
  float flip = src > tgt ? -1.0 : 1.0;
  float k = laneSteps(lane) * CURVE_BEND * flip;
  vec2 d = b - a;
  vec2 c = (a + b) * 0.5 + vec2(-d.y, d.x) * k;
  float u = 1.0 - t;
  CurvePoint p;
  p.pos = u * u * a + 2.0 * u * t * c + t * t * b;
  p.dir = 2.0 * u * (c - a) + 2.0 * t * (b - c);
  return p;
}

CurvePoint loopAt(vec2 center, float nodeRadius, float baseWidth, uint lane, float t) {
  float ring = float(lane >> 2u);
  float radius = max(LOOP_RADIUS * nodeRadius, LOOP_MIN_RADIUS * baseWidth) * (1.0 + 0.5 * ring);
  float angle = PI / 4.0 + float(lane & 3u) * (PI / 2.0) + ring * (PI / 4.0);
  vec2 u = vec2(cos(angle), sin(angle));
  float dist = nodeRadius + radius * 0.4;
  float c = clamp((dist * dist + radius * radius - nodeRadius * nodeRadius) / (2.0 * dist * radius), -1.0, 1.0);
  float halfAngle = acos(c);
  float sweep = 2.0 * (PI - halfAngle);
  float a = angle + PI + halfAngle + sweep * t;
  CurvePoint p;
  p.pos = center + u * dist + vec2(cos(a), sin(a)) * radius;
  p.dir = vec2(-sin(a), cos(a)) * (radius * sweep);
  return p;
}
`;
