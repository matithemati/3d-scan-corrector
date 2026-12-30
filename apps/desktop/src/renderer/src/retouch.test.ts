import type { Touch } from "@scan/api-types";
import { PlaneGeometry, SphereGeometry } from "three";
import { mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { expect, test } from "vitest";
import cases from "../../../../../packages/api-types/strokes.json";
import type { Point } from "./looks";
import { mostAmount, Push, Sculptor, touchTitle } from "./retouch";
import { setLanguage } from "../../i18n";

setLanguage("en");

function ball(radius: number) {
  const g = new SphereGeometry(radius, 96, 64);
  g.deleteAttribute("uv");
  g.deleteAttribute("normal");
  const welded = mergeVertices(g, 1e-4);
  welded.computeVertexNormals();
  return welded;
}
const touch = (part: Partial<Touch>): Touch => ({
  id: "a",
  tool: "raise",
  points: [[0, 0, 50]],
  ways: [[0, 0, 1]],
  radius: 15,
  amount: 2,
  on: true,
  ...part,
});

test("the preview moves the surface as the engine does", () => {
  for (const c of cases) {
    const positions = Float32Array.from(c.at.flat());
    const push = new Push(positions, c.radius);
    c.points.forEach((p, i) => push.add(p as Point, c.ways[i] as Point));
    push.apply(c.amount);
    c.move.flat().forEach((m, k) => expect(positions[k]! - c.at.flat()[k]!).toBeCloseTo(m, 3));
  }
});

test("strokes can be undone in turn, and the shading follows", () => {
  const g = ball(50);
  const [p, n] = [g.getAttribute("position").array, g.getAttribute("normal").array];
  const [before, shading] = [p.slice(), n.slice()];
  const s = new Sculptor(g);
  s.run(touch({}));
  expect(Math.max(...p)).toBeCloseTo(52, 1);
  const once = p.slice();
  g.computeVertexNormals();
  const right = n.slice();
  s.refresh(Array.from({ length: p.length / 3 }, (_, i) => i));
  for (let i = 0; i < n.length; i++) expect(n[i]).toBeCloseTo(right[i]!, 4);
  s.run(touch({ tool: "smooth", ways: [], amount: 1 }));
  expect(p).not.toEqual(once);
  s.undo();
  expect(p).toEqual(once);
  s.undo();
  expect(p).toEqual(before);
  for (let i = 0; i < n.length; i++) expect(n[i]).toBeCloseTo(shading[i]!, 4);
  s.undo(); // nothing left
});

test("smoothing flattens noise under the brush only", () => {
  const g = mergeVertices(new PlaneGeometry(100, 100, 100, 100));
  const p = g.getAttribute("position").array;
  for (let k = 0, x = 7; k < p.length; k += 3) p[k + 2] = 0.4 * (((x = (x * 16807) % 2147483647) / 2147483647) * 2 - 1);
  g.computeVertexNormals();
  const before = p.slice();
  new Sculptor(g).run(touch({ tool: "smooth", points: [[0, 0, 0]], ways: [], radius: 20, amount: 1 }));
  let [rough, left] = [0, 0];
  for (let k = 0; k < p.length; k += 3) {
    const away = Math.hypot(p[k]!, p[k + 1]!);
    if (away > 21) expect(p[k + 2]).toBe(before[k + 2]);
    if (away < 6) [rough, left] = [rough + before[k + 2]! ** 2, left + p[k + 2]! ** 2];
  }
  expect(Math.sqrt(left / rough)).toBeLessThan(0.3);
});

test("a brush stroke follows the surface, not its bumps", () => {
  const facing = new Sculptor(ball(50)).facing([0, 0, 50], [0.3, 0, 0.95], 12);
  expect(facing[2]).toBeGreaterThan(0.999);
});

test("limits and names", () => {
  expect(mostAmount("raise", 4)).toBe(1);
  expect(mostAmount("lower", 40)).toBe(4);
  expect(mostAmount("move", 40)).toBe(12);
  expect(touchTitle(touch({ amount: 1.5 }))).toBe("Raised, 1.5 mm");
  expect(touchTitle(touch({ tool: "smooth", amount: 0.4 }))).toBe("Smoothed, 40%");
});
