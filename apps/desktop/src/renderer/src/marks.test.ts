import { BufferAttribute, BufferGeometry } from "three";
import { expect, test } from "vitest";
import type { Point } from "./looks";
import { countMarks, Marks } from "./marks";
import { Sculptor } from "./retouch";

/** A flat square of 100 x 100 mm with a point every 2 mm. */
function sheet() {
  const n = 51;
  const points = Float32Array.from({ length: 3 * n * n }, (_, k) => {
    const i = Math.floor(k / 3);
    return [2 * (i % n), 2 * Math.floor(i / n), 0][k % 3]!;
  });
  const faces: number[] = [];
  for (let y = 0; y < n - 1; y++)
    for (let x = 0; x < n - 1; x++) {
      const a = y * n + x;
      faces.push(a, a + 1, a + n + 1, a, a + n + 1, a + n);
    }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(points, 3));
  geometry.setIndex(new BufferAttribute(Uint32Array.from(faces), 1));
  geometry.computeVertexNormals();
  return new Sculptor(geometry);
}
const circle = (radius: number, share = 1): Point[] =>
  Array.from({ length: 80 }, (_, i) => {
    const a = (2 * Math.PI * share * i) / 80;
    return [50 + radius * Math.cos(a), 50 + radius * Math.sin(a), 0];
  });
const marked = (marks: Marks) => marks.under.reduce((n, deep) => n + (deep > 0 ? 1 : 0), 0);
const at = (marks: Marks, x: number, y: number) => marks.under[(y / 2) * 51 + x / 2]!;

test("the pencil marks what is within its radius", () => {
  const marks = new Marks(sheet());
  marks.show([{ points: [[50, 50, 0]], radius: 5 }]);
  expect(at(marks, 50, 50)).toBe(1);
  expect([at(marks, 54, 50) > 0, at(marks, 56, 50)]).toEqual([true, 0]);
  marks.show([{ points: [[20, 20, 0]], radius: 3 }]);
  expect(at(marks, 50, 50)).toBe(0); // what was there before is gone
});

test("a line around a place marks what is inside", () => {
  const marks = new Marks(sheet());
  const line = circle(20, 0.97); // nobody ends exactly where they began
  const points = marks.filled(line, 3);
  expect(points.length).toBeGreaterThan(line.length);
  marks.show([{ points, radius: 3 }]);
  const outline = Math.PI * 23 ** 2;
  expect(marked(marks) * 4).toBeGreaterThan(0.97 * outline);
  expect(marked(marks) * 4).toBeLessThan(1.05 * outline);
  expect([at(marks, 50, 50) > 0, at(marks, 50, 76)]).toEqual([true, 0]);
  expect(countMarks([{ points, radius: 3 }])).toBe(points.length);
});

test("an open line, a dot and a line around most of the model mark nothing else", () => {
  const marks = new Marks(sheet());
  for (const line of [circle(20, 0.6), [[50, 50, 0]] as Point[], circle(46)])
    expect(marks.filled(line, 3).filter(([x, y]) => Math.hypot(x - 50, y - 50) < 15 && line.length > 1)).toEqual([]);
});
