import { BoxGeometry, Vector3 } from "three";
import { expect, test } from "vitest";
import { fileSize, headBox, heightInMm, numberFrom, parseView, previewRotation, sizeText, turn, uprightMatrix, type Turn } from "./geometry";
import { setLanguage } from "../../i18n";

setLanguage("en");

const start = { up: "-y", facing: "-z" } as const;

test("upright matrix brings the file's up and front to +Y and +Z", () => {
  const m = uprightMatrix(start);
  expect(new Vector3(0, -1, 0).applyMatrix4(m).toArray()).toEqual([0, 1, 0]);
  expect(new Vector3(0, 0, -1).applyMatrix4(m).toArray()).toEqual([0, 0, 1]);
  expect(m.determinant()).toBeCloseTo(1);
});

test("turns do what their names say in the preview", () => {
  // Where the person's nose and crown point after each turn, seen from the front.
  const expected: Record<Turn, [number[], number[]]> = {
    left: [[-1, 0, 0], [0, 1, 0]],
    right: [[1, 0, 0], [0, 1, 0]],
    forward: [[0, -1, 0], [0, 0, 1]],
    over: [[0, 0, 1], [0, -1, 0]],
  };
  for (const [how, [nose, crown]] of Object.entries(expected) as [Turn, [number[], number[]]][]) {
    const m = previewRotation(start, turn(start, how));
    const round = (v: Vector3) => v.toArray().map((x) => Math.round(x) + 0);
    expect(round(new Vector3(0, 0, 1).applyMatrix4(m)), `${how} nose`).toEqual(nose);
    expect(round(new Vector3(0, 1, 0).applyMatrix4(m)), `${how} crown`).toEqual(crown);
  }
});

test("four turns in one direction return to the start", () => {
  for (const how of ["left", "right", "forward"] as const) {
    let pose: ReturnType<typeof turn> = start;
    for (let i = 0; i < 4; i++) pose = turn(pose, how);
    expect(pose).toEqual(start);
  }
});

test("mesh data is read, and damaged data refused", () => {
  const data = new ArrayBuffer(16 + 36 + 12);
  const view = new DataView(data);
  view.setUint32(0, 0x53434e56);
  [1, 3, 1].forEach((n, i) => view.setUint32(4 + 4 * i, n, true));
  new Float32Array(data, 16, 9).set([0, 0, 0, 10, 0, 0, 0, 20, 0]);
  new Uint32Array(data, 52, 3).set([0, 1, 2]);
  const g = parseView(data);
  expect(g.boundingBox!.max.toArray()).toEqual([10, 20, 0]);
  expect(Array.from(g.getAttribute("normal").array.slice(0, 3))).toEqual([0, 0, 1]);
  expect(() => parseView(data.slice(0, 60))).toThrow("incomplete");
  expect(() => parseView(new ArrayBuffer(20))).toThrow("could not be read");
});

test("heights", () => {
  expect(heightInMm("162,5", "cm")).toBe(1625);
  expect(heightInMm("64", "in")).toBeCloseTo(1625.6);
  for (const bad of ["", " ", "abc", "5", "1620", "-162"]) expect(heightInMm(bad, "cm")).toBeNull();
});

test("the head box sits on top of the scan, wherever the person stands", () => {
  const body = new BoxGeometry(150, 1700, 200, 1, 40, 1).translate(60, 850, -20);
  body.computeBoundingBox();
  const box = headBox(body);
  expect(box.max.y).toBeGreaterThan(1700);
  expect(box.min.y).toBeLessThan(1450);
  expect(box.getCenter(new Vector3()).toArray()).toEqual([60, 1570, -20]);
});

test("sizes are read and written the way people type them", () => {
  expect([numberFrom("12,5"), numberFrom(" 7.25 "), numberFrom(""), numberFrom("-3"), numberFrom("x")]).toEqual([
    12.5, 7.25, null, null, null,
  ]);
  expect([sizeText(1618.7), sizeText(150)]).toEqual(["161.9 cm", "15 cm"]);
  expect([fileSize(236012784), fileSize(995e6), fileSize(1.2e9), fileSize(84)]).toEqual(["236 MB", "995 MB", "1.2 GB", "1 KB"]);
});
