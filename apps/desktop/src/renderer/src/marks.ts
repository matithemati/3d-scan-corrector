/** What the pencil marks on the model: everything within its radius of the line, and what the line goes
 * around. The engine goes by the same rule, see `Mask` in its `deform.py`. */
import type { MarkedArea } from "@scan/api-types";
import type { Point } from "./looks";
import type { Sculptor } from "./retouch";

export type PencilStroke = MarkedArea["strokes"][number];
export const MOST_MARKS = 8000; // places in all strokes together
const MOST_IN_STROKE = 6000;
const LARGEST_INSIDE = 0.25; // share of the model that a line can go around

const away = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Marks points of the model. `under` holds how far under the pencil each one is, from 0 to 1. */
export class Marks {
  readonly under: Float32Array;

  constructor(private readonly model: Sculptor) {
    this.under = new Float32Array(model.positions.length / 3);
  }

  clear(): void {
    this.under.fill(0);
  }

  add([x, y, z]: Point, radius: number): void {
    const { positions: p } = this.model;
    const { under } = this;
    for (let i = 0, k = 0; k < p.length; i++, k += 3) {
      const [dx, dy, dz] = [p[k]! - x, p[k + 1]! - y, p[k + 2]! - z];
      if (Math.abs(dx) >= radius || Math.abs(dy) >= radius || Math.abs(dz) >= radius) continue;
      const deep = 1 - Math.hypot(dx, dy, dz) / radius;
      if (deep > under[i]!) under[i] = deep;
    }
  }

  show(strokes: PencilStroke[]): void {
    this.clear();
    for (const { points, radius } of strokes) for (const p of points) this.add(p, radius);
  }

  /** The stroke with what it goes around, if it comes back to where it began. */
  filled(line: Point[], radius: number): Point[] {
    const length = line.slice(1).reduce((sum, p, i) => sum + away(p, line[i]!), 0);
    const [first, last] = [line[0]!, line.at(-1)!];
    const gap = away(first, last);
    if (length < 6 * radius || gap > Math.max(2.5 * radius, 0.12 * length)) return line;
    const closed = [...line];
    const steps = Math.ceil(gap / (radius / 2));
    for (let i = 1; i < steps; i++) closed.push([0, 1, 2].map((c) => last[c]! + ((first[c]! - last[c]!) * i) / steps) as Point);
    return [...closed, ...this.inside(closed, radius)].slice(0, MOST_IN_STROKE);
  }

  private inside(line: Point[], radius: number): Point[] {
    const { positions: p, index, start, around } = this.model;
    const wall = new Marks(this.model);
    for (const point of line) wall.add(point, radius);
    const seen = Uint8Array.from(wall.under, (deep) => (deep > 0 ? 1 : 0));
    const neighbours = (v: number, visit: (other: number) => void) => {
      for (let t = start[v]!; t < start[v + 1]!; t++) for (let c = 0; c < 3; c++) visit(index[3 * around[t]! + c]!);
    };
    // The line splits the surface around it into parts. All but the largest one are inside.
    const parts: number[][] = [];
    wall.under.forEach((deep, v) => {
      if (deep === 0) return;
      neighbours(v, (next) => {
        if (seen[next]) return;
        seen[next] = 1;
        const part = [next];
        for (let i = 0; i < part.length; i++)
          neighbours(part[i]!, (other) => {
            if (seen[other]) return;
            seen[other] = 1;
            part.push(other);
          });
        parts.push(part);
      });
    });
    parts.sort((a, b) => a.length - b.length);
    parts.pop();
    const most = (LARGEST_INSIDE * p.length) / 3;
    // One point for each cell is enough, as each marks everything within the radius.
    const cell = radius / 2;
    const taken = new Map<string, Point>();
    for (const part of parts) {
      if (part.length > most) continue;
      for (const v of part) {
        const at: Point = [p[3 * v]!, p[3 * v + 1]!, p[3 * v + 2]!];
        const key = at.map((c) => Math.floor(c / cell)).join();
        if (!taken.has(key)) taken.set(key, at.map((c) => Math.round(1000 * c) / 1000) as Point);
      }
    }
    return [...taken.values()];
  }
}

export const countMarks = (strokes: PencilStroke[]) => strokes.reduce((sum, s) => sum + s.points.length, 0);
