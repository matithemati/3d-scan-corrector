import { type BufferGeometry, Color, Vector3 } from "three";
import type { Text } from "../../i18n";

/** Ways of colouring the surface. */
export type Look = "clay" | "normals" | "curvature" | "wireframe" | "seam" | "thin" | "photo";
export type Point = [number, number, number];

export const LOOKS: Record<Look, { name: Text; legend: Text | null }> = {
  clay: { name: "Clay", legend: null },
  normals: { name: "Surface direction", legend: "Colour shows which way the surface faces." },
  curvature: { name: "Curvature", legend: "Light: ridges. Blue: creases." },
  wireframe: { name: "Wireframe", legend: "Triangles of the lighter copy on screen. The model itself has more." },
  seam: { name: "Seam", legend: "Blue: taken from the face scan. Red: where the two scans meet." },
  thin: { name: "Thin parts", legend: null },
  photo: { name: "Photo colours", legend: "Colours from your photos." },
};

export const CLAY = "#d3b19a";
export const SEAM = "#e2463b";
export const THIN = "#d0201c";
export const FILLED = "#8a5cff";
const rgb = (hex: string) => new Color(hex).toArray();

/** Mean curvature at each vertex in 1/mm: positive on ridges, negative in creases. */
export function curvature(geometry: BufferGeometry): Float32Array {
  const p = geometry.getAttribute("position").array;
  const n = geometry.getAttribute("normal").array;
  const index = geometry.index!.array;
  const count = p.length / 3;
  const uses = new Float32Array(count);
  let value = new Float32Array(count);
  const edges = (visit: (a: number, b: number) => void) => {
    for (let i = 0; i < index.length; i += 3) {
      const [a, b, c] = [index[i]!, index[i + 1]!, index[i + 2]!];
      visit(a, b);
      visit(b, c);
      visit(c, a);
    }
  };
  edges((a, b) => {
    const [i, j] = [3 * a, 3 * b];
    const [x, y, z] = [p[j]! - p[i]!, p[j + 1]! - p[i + 1]!, p[j + 2]! - p[i + 2]!];
    const turn = (n[j]! - n[i]!) * x + (n[j + 1]! - n[i + 1]!) * y + (n[j + 2]! - n[i + 2]!) * z;
    const k = turn / Math.max(x * x + y * y + z * z, 1e-12);
    value[a]! += k;
    value[b]! += k;
    uses[a]!++;
    uses[b]!++;
  });
  for (let i = 0; i < count; i++) value[i]! /= uses[i] || 1;
  // Averaging with the neighbours calms scanner noise.
  for (let pass = 0; pass < 2; pass++) {
    const sum = value.slice();
    edges((a, b) => {
      sum[a]! += value[b]!;
      sum[b]! += value[a]!;
    });
    for (let i = 0; i < count; i++) sum[i]! /= 1 + uses[i]!;
    value = sum;
  }
  return value;
}

/** Marks the vertices that lie inside the seam and are connected to the middle of the face. */
export function insideSeam(geometry: BufferGeometry, centre: Point, seam: Point[]): Uint8Array {
  const p = geometry.getAttribute("position").array;
  const index = geometry.index!.array;
  const c = new Vector3(...centre);
  const rays = seam.map((s) => new Vector3(...s).sub(c));
  const forward = rays.reduce((sum, r) => sum.add(r.clone().normalize()), new Vector3()).normalize();
  const across = new Vector3(0, 1, 0).cross(forward).normalize();
  const up = forward.clone().cross(across);
  const bins = 720;
  const slot = (x: number, y: number) => Math.floor(((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1) * bins) % bins;
  // How far from straight ahead the seam runs, for each direction around the face.
  const limit = new Float32Array(bins).fill(NaN);
  for (const [i, a] of rays.entries()) {
    const b = rays[(i + 1) % rays.length]!;
    for (let k = 0; k < 24; k++) {
      const r = a.clone().lerp(b, k / 24);
      const [x, y] = [r.dot(across), r.dot(up)];
      limit[slot(x, y)] = Math.atan2(Math.hypot(x, y), r.dot(forward));
    }
  }
  for (let i = 0; i < 2 * bins; i++) if (Number.isNaN(limit[i % bins]!)) limit[i % bins] = limit[(i + bins - 1) % bins]!;
  const reach = 1.6 * Math.max(...rays.map((r) => r.length()));

  const count = p.length / 3;
  const inside = new Uint8Array(count);
  let [middle, best] = [-1, Infinity];
  const v = new Vector3();
  for (let i = 0; i < count; i++) {
    v.fromArray(p, 3 * i).sub(c);
    if (v.lengthSq() > reach * reach) continue;
    const [x, y] = [v.dot(across), v.dot(up)];
    const away = Math.atan2(Math.hypot(x, y), v.dot(forward));
    if (!(away < limit[slot(x, y)]!)) continue;
    inside[i] = 1;
    if (away < best) [middle, best] = [i, away];
  }
  if (middle < 0) return inside;
  // Hair hanging in front of the forehead is in the same direction, but not connected inside the seam.
  const parent = Uint32Array.from({ length: count }, (_, i) => i);
  const root = (i: number) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]!]!;
    return i;
  };
  for (let i = 0; i < index.length; i += 3) {
    const [a, b, d] = [index[i]!, index[i + 1]!, index[i + 2]!];
    if (!inside[a] || !inside[b] || !inside[d]) continue;
    parent[root(a)] = root(b);
    parent[root(b)] = root(d);
  }
  const face = root(middle);
  for (let i = 0; i < count; i++) if (inside[i] && root(i) !== face) inside[i] = 0;
  return inside;
}

/** Surface area that belongs to each vertex. */
export function areas(geometry: BufferGeometry): Float32Array {
  const p = geometry.getAttribute("position").array;
  const index = geometry.index!.array;
  const out = new Float32Array(p.length / 3);
  const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
  for (let i = 0; i < index.length; i += 3) {
    a.fromArray(p, 3 * index[i]!);
    b.fromArray(p, 3 * index[i + 1]!).sub(a);
    c.fromArray(p, 3 * index[i + 2]!).sub(a);
    const third = b.cross(c).length() / 6;
    for (let k = 0; k < 3; k++) out[index[i + k]!]! += third;
  }
  return out;
}

/** Share of the surface where the wall is thinner than `limit`. */
export function thinShare(area: Float32Array, thickness: Float32Array, limit: number): number {
  let [thin, all] = [0, 0];
  for (let i = 0; i < area.length; i++) {
    all += area[i]!;
    if (thickness[i]! < limit) thin += area[i]!;
  }
  return all ? thin / all : 0;
}

/** The engine's colours, ready to be drawn: bytes are stored as the eye sees them, and drawn as light.
 * With `mark`, what no photo shows is tinted. */
export function photoColours(data: Uint8Array, mark: boolean): Float32Array {
  const light = Float32Array.from({ length: 256 }, (_, v) =>
    v <= 10 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4,
  );
  const tint = rgb(FILLED);
  const out = new Float32Array((3 * data.length) / 4);
  for (let i = 0; i < data.length / 4; i++) {
    // The same limit as in the share that the engine reports.
    const share = mark && data[4 * i + 3]! < 25.5 ? 0.6 : 0;
    for (let c = 0; c < 3; c++) out[3 * i + c] = (1 - share) * light[data[4 * i + c]!]! + share * tint[c]!;
  }
  return out;
}

/** One colour per vertex, blended between stops. `at` gives a position among the stops, 0 being the first. */
export function paint(count: number, stops: string[], at: (i: number) => number): Float32Array {
  const colours = stops.map(rgb);
  const out = new Float32Array(3 * count);
  for (let i = 0; i < count; i++) {
    const t = Math.min(Math.max(at(i), 0), stops.length - 1);
    const k = Math.min(Math.floor(t), stops.length - 2);
    for (let c = 0; c < 3; c++) out[3 * i + c] = colours[k]![c]! + (t - k) * (colours[k + 1]![c]! - colours[k]![c]!);
  }
  return out;
}
