import { BufferGeometry, Float32BufferAttribute, SphereGeometry } from "three";
import { mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { expect, test } from "vitest";
import { areas, curvature, insideSeam, paint, type Point, thinShare } from "./looks";

function ball(radius: number, x = 0, y = 0, z = 0): BufferGeometry {
  const g = new SphereGeometry(radius, 64, 48);
  g.deleteAttribute("uv");
  g.deleteAttribute("normal");
  const welded = mergeVertices(g, 1e-4).translate(x, y, z);
  welded.computeVertexNormals();
  return welded;
}
const middle = (v: Float32Array) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)]!;

test("curvature is one over the radius, and negative inside a hollow", () => {
  expect(middle(curvature(ball(20)))).toBeCloseTo(1 / 20, 3);
  const hollow = ball(10);
  const index = hollow.index!.array;
  for (let i = 0; i < index.length; i += 3) [index[i], index[i + 1]] = [index[i + 1]!, index[i]!];
  hollow.computeVertexNormals();
  expect(middle(curvature(hollow))).toBeCloseTo(-1 / 10, 3);
});

test("areas add up to the surface", () => {
  const area = areas(ball(10));
  const all = area.reduce((a, b) => a + b, 0);
  expect(all / (4 * Math.PI * 100)).toBeCloseTo(1, 1);
  const thickness = Float32Array.from(area, (_, i) => (i % 2 ? 1 : 3));
  expect(thinShare(area, thickness, 2)).toBeCloseTo(0.5, 1);
  expect(thinShare(area, thickness, 0.5)).toBe(0);
});

test("the seam encloses the front of the head but not something floating before it", () => {
  const [head, lump] = [ball(100, 5, 1600, 10), ball(8, 5, 1600, 130)];
  const shift = head.getAttribute("position").count;
  const both = new BufferGeometry();
  const join = (name: string) => [...head.getAttribute(name).array, ...lump.getAttribute(name).array];
  both.setAttribute("position", new Float32BufferAttribute(join("position"), 3));
  both.setIndex([...head.index!.array, ...Array.from(lump.index!.array, (i) => i + shift)]);
  const seam: Point[] = Array.from({ length: 120 }, (_, i) => {
    const a = (i / 120) * 2 * Math.PI;
    return [5 + 100 * Math.sin(1) * Math.cos(a), 1600 + 100 * Math.sin(1) * Math.sin(a), 10 + 100 * Math.cos(1)];
  });
  // The lump is nearest to straight ahead, so aim a little to the side of it.
  both.getAttribute("position").setXYZ(shift, 9, 1604, 130);
  const inside = insideSeam(both, [5, 1600, 10], seam);
  const p = head.getAttribute("position");
  let [right, wrong] = [0, 0];
  for (let i = 0; i < shift; i++) {
    const away = Math.acos(Math.min(1, (p.getZ(i) - 10) / 100));
    if (Math.abs(away - 1) < 0.08) continue;
    if (inside[i] === Number(away < 1)) right++;
    else wrong++;
  }
  expect(wrong).toBe(0);
  expect(right).toBeGreaterThan(1000);
  expect(inside.slice(shift).some(Boolean)).toBe(false);
});

test("paint blends between stops and stays within them", () => {
  const c = paint(4, ["#000000", "#ffffff"], (i) => [-1, 0.5, 1, 9][i]!);
  expect([c[0], c[3], c[6], c[9]]).toEqual([0, 0.5, 1, 1]);
});
