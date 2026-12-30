import type { Difference, Photo, PhotoCamera } from "@scan/api-types";
import { num, t } from "../../i18n";
import { type PerspectiveCamera, Vector3 } from "three";

export interface Size {
  width: number;
  height: number;
}
/** Part of a photo on screen: the photo pixel in the top left corner, and screen pixels per photo pixel. */
export interface Frame {
  x: number;
  y: number;
  scale: number;
}
export type Box = [x0: number, y0: number, x1: number, y1: number];

/** Shows all of `box`, centred. */
export function fit([x0, y0, x1, y1]: Box, screen: Size): Frame {
  const scale = Math.min(screen.width / (x1 - x0), screen.height / (y1 - y0));
  return { scale, x: (x0 + x1 - screen.width / scale) / 2, y: (y0 + y1 - screen.height / scale) / 2 };
}

/** Zooms so that what is under the screen point (x, y) stays there. */
export function zoom(frame: Frame, by: number, x: number, y: number): Frame {
  const scale = Math.min(Math.max(frame.scale * by, 0.02), 40);
  return { scale, x: frame.x + x / frame.scale - x / scale, y: frame.y + y / frame.scale - y / scale };
}

/** Makes a three.js camera see the model as the photo does, limited to the part on screen. */
export function aim(camera: PerspectiveCamera, from: PhotoCamera, photo: Size, frame: Frame, screen: Size): void {
  camera.position.set(...from.eye);
  camera.up.set(...from.up);
  camera.lookAt(new Vector3(...from.target));
  const distance = camera.position.distanceTo(new Vector3(...from.target));
  camera.near = distance / 50;
  camera.far = 3 * distance + 4000;
  camera.fov = (360 / Math.PI) * Math.atan(photo.height / 2 / from.focal_px);
  camera.aspect = photo.width / photo.height;
  const { x, y, scale } = frame;
  camera.setViewOffset(photo.width, photo.height, x, y, screen.width / scale, screen.height / scale);
}

export type Status = "none" | "old" | "unsure" | "good";

/** `revision` is that of the current model, corrected or not. */
export function status(photo: Photo, revision: string | null): Status {
  const { match } = photo;
  if (!match || !revision) return "none";
  if (match.merged_revision !== revision || match.angle !== photo.tags.angle) return "old";
  return match.sure ? "good" : "unsure";
}

const WORDS = {
  right: ["further right", "further left"],
  up: ["higher|place", "lower|place"],
  wider: ["wider|size", "narrower|size"],
  taller: ["taller", "shorter|size"],
  outline: ["further out at the edge", "further in at the edge"],
} as const;

/** What the photo shows differently, leaving out what could just as well be a measuring error. */
export function findings(difference: Difference): string[] {
  return difference.measures
    .filter((m) => Math.abs(m.mm) > 2 * m.unsure_mm)
    .map((m) =>
      t("{mm} mm {how} (± {unsure})", {
        mm: num(Math.abs(m.mm), 1),
        how: t(WORDS[m.kind][m.mm > 0 ? 0 : 1]),
        unsure: num(m.unsure_mm, 1),
      }),
    );
}
