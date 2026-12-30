/** Changes made by hand, shown at once on the lighter copy on screen. The engine repeats them on the full
 * model when they are applied. `stroke_field` and `_relax` in the engine's `deform.py` do the same. */
import type { Touch } from "@scan/api-types";
import type { BufferGeometry } from "three";
import { num, t } from "../../i18n";
import type { Point } from "./looks";

export type Tool = Touch["tool"];
export const MOST_POINTS = 400;

/** The strongest a brush of this size can be without the surface folding. */
export const mostAmount = (tool: Tool, radius: number) =>
  tool === "smooth" ? 1 : tool === "move" ? Math.min(12, 0.3 * radius) : Math.min(4, 0.25 * radius);

/** "Raised, 1.5 mm" */
export function touchTitle({ tool, amount }: Touch): string {
  if (tool === "smooth") return `${t("Smoothed")}, ${num(100 * amount)}%`;
  return `${t(({ raise: "Raised", lower: "Lowered", move: "Moved" } as const)[tool])}, ${num(amount, 1)} mm`;
}

/** 1 in the middle, falling smoothly to 0 where q² reaches 1. */
const bump = (q2: number) => (q2 < 1 ? (1 - q2) ** 3 : 0);

/** Squared distance of a place from the line between two others. */
function offLine(x: number, y: number, z: number, a: Point, b: Point): number {
  const [ux, uy, uz] = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const [dx, dy, dz] = [x - a[0], y - a[1], z - a[2]];
  const t = Math.min(Math.max((dx * ux + dy * uy + dz * uz) / Math.max(ux * ux + uy * uy + uz * uz, 1e-12), 0), 1);
  return (dx - t * ux) ** 2 + (dy - t * uy) ** 2 + (dz - t * uz) ** 2;
}

/** Where the path to a point starts. Across a gap wider than the brush, the hand jumped. */
const linkFrom = (before: Point | undefined, to: Point, radius: number): Point =>
  before && Math.hypot(to[0] - before[0], to[1] - before[1], to[2] - before[2]) <= radius ? before : to;

/** Pushes everything near a path that can still grow. */
export class Push {
  readonly from: Float32Array;
  private readonly best: Float32Array;
  private readonly total: Float32Array;
  private readonly ways: Float32Array;
  readonly near: number[] = [];
  private last: Point | undefined;

  constructor(
    private readonly positions: Float32Array,
    private readonly radius: number,
  ) {
    this.from = positions.slice();
    this.best = new Float32Array(positions.length / 3);
    this.total = new Float32Array(positions.length / 3);
    this.ways = new Float32Array(positions.length);
  }

  add(to: Point, way: Point): void {
    const { from, best, total, ways, radius: r } = this;
    const [x, y, z] = to;
    const start = linkFrom(this.last, to, r);
    this.last = to;
    const [low, high] = [[0, 1, 2].map((c) => Math.min(to[c]!, start[c]!) - r), [0, 1, 2].map((c) => Math.max(to[c]!, start[c]!) + r)];
    const [x0, y0, z0, x1, y1, z1] = [...low, ...high] as [number, number, number, number, number, number];
    for (let i = 0, k = 0; k < from.length; i++, k += 3) {
      const [px, py, pz] = [from[k]!, from[k + 1]!, from[k + 2]!];
      if (px < x0 || px > x1 || py < y0 || py > y1 || pz < z0 || pz > z1) continue;
      const strong = bump(offLine(px, py, pz, start, to) / (r * r));
      if (strong === 0) continue;
      if (best[i] === 0) this.near.push(i);
      best[i] = Math.max(best[i]!, strong);
      const w = bump(((px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2) / (r * r));
      total[i]! += w;
      for (let c = 0; c < 3; c++) ways[k + c]! += w * way[c]!;
    }
  }

  /** Another direction for a path of a single point. */
  turn(way: Point): void {
    for (const i of this.near) for (let c = 0; c < 3; c++) this.ways[3 * i + c] = this.total[i]! * way[c]!;
  }

  apply(amount: number): void {
    for (const i of this.near) {
      // As strong as the nearest part of the path makes it, however often the path passes.
      const strength = (amount * this.best[i]!) / Math.max(this.total[i]!, 1e-12);
      for (let k = 3 * i; k < 3 * i + 3; k++) this.positions[k] = this.from[k]! + strength * this.ways[k]!;
    }
  }
}

interface Step {
  touch: Touch;
  near: Uint32Array;
  before: Float32Array;
}

/** Applies strokes to a model on screen and takes them back again. */
export class Sculptor {
  private readonly positions: Float32Array;
  private readonly normals: Float32Array;
  private readonly index: Uint32Array;
  /** Which triangles touch each point: those from `start[i]` to `start[i + 1]` in `around`. */
  private readonly start: Uint32Array;
  private readonly around: Uint32Array;
  private readonly steps: Step[] = [];

  constructor(readonly geometry: BufferGeometry) {
    this.positions = geometry.getAttribute("position").array as Float32Array;
    this.normals = geometry.getAttribute("normal").array as Float32Array;
    this.index = geometry.index!.array as Uint32Array;
    const count = this.positions.length / 3;
    this.start = new Uint32Array(count + 1);
    for (const v of this.index) this.start[v + 1]!++;
    for (let i = 0; i < count; i++) this.start[i + 1]! += this.start[i]!;
    const next = this.start.slice();
    this.around = new Uint32Array(this.index.length);
    for (let i = 0; i < this.index.length; i++) this.around[next[this.index[i]!]!++] = Math.floor(i / 3);
  }

  /** How many strokes are applied. */
  get count(): number {
    return this.steps.length;
  }

  begin = (radius: number) => new Push(this.positions, radius);

  /** The direction the surface faces around a place, not swayed by small bumps. */
  facing([x, y, z]: Point, towards: Point, radius: number): Point {
    const { positions: p, normals: n } = this;
    const r2 = (radius / 2) ** 2;
    const sum: Point = [0, 0, 0];
    for (let k = 0; k < p.length; k += 3) {
      const d2 = (p[k]! - x) ** 2 + (p[k + 1]! - y) ** 2 + (p[k + 2]! - z) ** 2;
      if (d2 > r2 || n[k]! * towards[0] + n[k + 1]! * towards[1] + n[k + 2]! * towards[2] <= 0) continue;
      for (let c = 0; c < 3; c++) sum[c]! += n[k + c]!;
    }
    const length = Math.hypot(...sum);
    return length > 0 ? [sum[0] / length, sum[1] / length, sum[2] / length] : towards;
  }

  /** Records a stroke that is already visible, so that it can be undone. */
  keep(touch: Touch, push: Push): void {
    const near = Uint32Array.from(push.near);
    this.steps.push({ touch, near, before: this.taken(near, push.from) });
  }

  run(touch: Touch): void {
    if (touch.tool === "smooth") return this.smooth(touch);
    const push = this.begin(touch.radius);
    touch.points.forEach((p, i) => push.add(p, touch.ways[i]!));
    push.apply(touch.amount);
    this.keep(touch, push);
    this.refresh(push.near);
  }

  undo(): void {
    const step = this.steps.pop();
    if (!step) return;
    step.near.forEach((v, i) => this.positions.set(step.before.subarray(3 * i, 3 * i + 3), 3 * v));
    this.refresh(step.near);
  }

  private taken(near: Uint32Array, from: Float32Array): Float32Array {
    const out = new Float32Array(3 * near.length);
    near.forEach((v, i) => out.set(from.subarray(3 * v, 3 * v + 3), 3 * i));
    return out;
  }

  private smooth(touch: Touch): void {
    const { positions: p, index, start, around } = this;
    const { points, radius, amount } = touch;
    const low = [0, 1, 2].map((c) => Math.min(...points.map((q) => q[c]!)) - radius);
    const high = [0, 1, 2].map((c) => Math.max(...points.map((q) => q[c]!)) + radius);
    const near: number[] = [];
    const weight: number[] = [];
    for (let i = 0, k = 0; k < p.length; i++, k += 3) {
      const [x, y, z] = [p[k]!, p[k + 1]!, p[k + 2]!];
      if (x < low[0]! || x > high[0]! || y < low[1]! || y > high[1]! || z < low[2]! || z > high[2]!) continue;
      let gap = Infinity;
      for (let j = 0; j < points.length; j++) gap = Math.min(gap, offLine(x, y, z, linkFrom(points[j - 1], points[j]!, radius), points[j]!));
      const w = bump(gap / radius ** 2);
      if (w > 0) {
        near.push(i);
        weight.push(Math.min(amount, 1) * w);
      }
    }
    const before = this.taken(Uint32Array.from(near), p);
    // Neighbours are needed to smooth the edge, but don't move themselves.
    const place = new Map(near.map((v, i) => [v, i]));
    const part = [...near];
    for (let ring = 0; ring < 2; ring++)
      for (const v of part.slice())
        for (let t = start[v]!; t < start[v + 1]!; t++)
          for (let c = 0; c < 3; c++) {
            const other = index[3 * around[t]! + c]!;
            if (place.has(other)) continue;
            place.set(other, part.length);
            part.push(other);
          }
    const links = part.map((v) => {
      const out: number[] = [];
      for (let t = start[v]!; t < start[v + 1]!; t++)
        for (let c = 0; c < 3; c++) {
          const other = place.get(index[3 * around[t]! + c]!);
          if (other !== undefined && part[other] !== v) out.push(other);
        }
      return out;
    });
    let now = Float64Array.from(this.taken(Uint32Array.from(part), p));
    const lengths = links.flatMap((l, i) =>
      l.slice(0, 1).map((j) => Math.hypot(now[3 * i]! - now[3 * j]!, now[3 * i + 1]! - now[3 * j + 1]!, now[3 * i + 2]! - now[3 * j + 2]!)),
    );
    const edge = lengths.sort((a, b) => a - b)[lengths.length >> 1] ?? 1;
    const size = Math.min(Math.max(radius / 4, 1.5), 6);
    const times = Math.min(Math.max(Math.floor(4 * (size / edge) ** 2), 1), 400);
    let next = new Float64Array(now.length);
    for (let n = 0; n < times; n++) {
      links.forEach((l, i) => {
        for (let c = 0; c < 3; c++) {
          let sum = 0;
          for (const j of l) sum += now[3 * j + c]!;
          next[3 * i + c] = l.length ? 0.5 * now[3 * i + c]! + (0.5 * sum) / l.length : now[3 * i + c]!;
        }
      });
      [now, next] = [next, now];
    }
    near.forEach((v, i) => {
      const move = [0, 1, 2].map((c) => now[3 * i + c]! - p[3 * v + c]!);
      const share = weight[i]! * Math.min(1, 2 / Math.max(Math.hypot(...move), 1e-9));
      for (let c = 0; c < 3; c++) p[3 * v + c]! += share * move[c]!;
    });
    this.steps.push({ touch, near: Uint32Array.from(near), before });
    this.refresh(near);
  }

  /** Brings the shading up to date around points that have moved. */
  refresh(moved: Iterable<number>): void {
    const { positions: p, normals: n, index, start, around } = this;
    const touched = new Set<number>();
    for (const v of moved)
      for (let t = start[v]!; t < start[v + 1]!; t++) for (let c = 0; c < 3; c++) touched.add(index[3 * around[t]! + c]!);
    for (const v of touched) {
      let [x, y, z] = [0, 0, 0];
      for (let t = start[v]!; t < start[v + 1]!; t++) {
        const f = 3 * around[t]!;
        const [a, b, c] = [3 * index[f]!, 3 * index[f + 1]!, 3 * index[f + 2]!];
        const [ux, uy, uz] = [p[b]! - p[a]!, p[b + 1]! - p[a + 1]!, p[b + 2]! - p[a + 2]!];
        const [vx, vy, vz] = [p[c]! - p[a]!, p[c + 1]! - p[a + 1]!, p[c + 2]! - p[a + 2]!];
        x += uy * vz - uz * vy;
        y += uz * vx - ux * vz;
        z += ux * vy - uy * vx;
      }
      const length = Math.hypot(x, y, z) || 1;
      n[3 * v] = x / length;
      n[3 * v + 1] = y / length;
      n[3 * v + 2] = z / length;
    }
    this.geometry.getAttribute("position").needsUpdate = true;
    this.geometry.getAttribute("normal").needsUpdate = true;
  }
}
