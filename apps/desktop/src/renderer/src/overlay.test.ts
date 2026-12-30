import type { Difference, Photo } from "@scan/api-types";
import { PerspectiveCamera, Vector3 } from "three";
import { expect, test } from "vitest";
import { aim, findings, fit, status, zoom } from "./overlay";
import { setLanguage } from "../../i18n";

setLanguage("en");

const screen = { width: 800, height: 600 };

test("a box is shown whole and centred, and zooming keeps the point under the mouse", () => {
  const frame = fit([100, 200, 300, 500], screen);
  expect(frame.scale).toBe(2);
  expect([frame.x, frame.y]).toEqual([0, 200]);
  const closer = zoom(frame, 3, 80, 90);
  expect(closer.scale).toBe(6);
  expect(closer.x + 80 / 6).toBeCloseTo(frame.x + 80 / 2);
  expect(closer.y + 90 / 6).toBeCloseTo(frame.y + 90 / 2);
});

test("the camera puts the model where the photo has it", () => {
  // Pixels worked out with the engine's own camera (vision/render.py).
  const photo = { width: 900, height: 1200 };
  const from = { eye: [150, 1650, 1300], target: [0, 1560, 0], up: [0.1, 0.99, 0], focal_px: 2200 } as const;
  const pixel = [512.561, 499.826] as const;
  for (const frame of [fit([0, 0, 900, 1200], screen), { x: 300, y: 350, scale: 3.5 }]) {
    const camera = new PerspectiveCamera();
    aim(camera, { ...from, eye: [...from.eye], target: [...from.target], up: [...from.up] }, photo, frame, screen);
    camera.updateMatrixWorld();
    const at = new Vector3(50, 1618, 84).project(camera);
    expect(((at.x + 1) / 2) * screen.width).toBeCloseTo((pixel[0] - frame.x) * frame.scale, 1);
    expect(((1 - at.y) / 2) * screen.height).toBeCloseTo((pixel[1] - frame.y) * frame.scale, 1);
  }
});

test("only differences beyond the measuring error are mentioned", () => {
  const nose: Difference = {
    region: "nose",
    expression: false,
    measures: [
      { kind: "right", mm: 1.9, unsure_mm: 1 },
      { kind: "wider", mm: -2.14, unsure_mm: 1 },
      { kind: "outline", mm: 3, unsure_mm: 0.6 },
    ],
  };
  expect(findings(nose)).toEqual(["2.1 mm narrower (± 1.0)", "3.0 mm further out at the edge (± 0.6)"]);
});

test("a match is out of date after a new merge or another angle", () => {
  const photo = (match: object | null) => ({ tags: { angle: "front" }, match }) as unknown as Photo;
  const match = { merged_revision: "a", angle: "front", sure: true };
  expect(status(photo(null), "a")).toBe("none");
  expect(status(photo(match), "a")).toBe("good");
  expect(status(photo({ ...match, sure: false }), "a")).toBe("unsure");
  expect(status(photo({ ...match, merged_revision: "b" }), "a")).toBe("old");
  expect(status(photo({ ...match, angle: "back" }), "a")).toBe("old");
});
