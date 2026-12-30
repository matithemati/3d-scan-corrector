import type { Axis, MergedModel, Model, Photo, Project, ScanSettings, Texture } from "@scan/api-types";
import { num } from "../../i18n";
import { Box3, BufferAttribute, BufferGeometry, Matrix4, Vector3 } from "three";

/** Reads the engine's mesh format: "SCNV", version, vertex count, face count, float32 xyz, uint32 indices. */
export function parseView(data: ArrayBuffer): BufferGeometry {
  const head = new DataView(data);
  if (data.byteLength < 16 || head.getUint32(0) !== 0x53434e56 || head.getUint32(4, true) !== 1)
    throw new Error("The 3D view could not be read.");
  const vertices = head.getUint32(8, true);
  const faces = head.getUint32(12, true);
  if (data.byteLength !== 16 + 12 * (vertices + faces)) throw new Error("The 3D view is incomplete.");
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new BufferAttribute(new Float32Array(data, 16, vertices * 3), 3));
  geometry.setIndex(new BufferAttribute(new Uint32Array(data, 16 + 12 * vertices, faces * 3), 1));
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  return geometry;
}

type Pose = Pick<ScanSettings, "up" | "facing">;

const vector = (a: Axis) =>
  new Vector3().setComponent("xyz".indexOf(a[1]!), a[0] === "+" ? 1 : -1);

function axis(v: Vector3): Axis {
  const parts = v.toArray();
  const i = parts.findIndex((p) => Math.abs(p) > 0.5);
  return `${parts[i]! > 0 ? "+" : "-"}${"xyz"[i]}` as Axis;
}

/** Rotation from file axes to upright: Y up, facing +Z. Matches `rotation` in the engine. */
export function uprightMatrix({ up, facing }: Pose): Matrix4 {
  const y = vector(up);
  const z = vector(facing);
  return new Matrix4().makeBasis(y.clone().cross(z), y, z).transpose();
}

/** Turns the shown scan before the engine has applied the change. */
export function previewRotation(applied: Pose, draft: Pose): Matrix4 {
  return uprightMatrix(draft).multiply(uprightMatrix(applied).transpose());
}

export type Turn = "left" | "right" | "forward" | "over";

/** New axes after turning the person as seen from the front. */
export function turn(pose: Pose, how: Turn): Pose {
  const up = vector(pose.up);
  const front = vector(pose.facing);
  const side = up.clone().cross(front); // the person's left, on the viewer's right
  // Whatever file direction ends up on top is the new "up", and likewise for the front.
  const next = {
    left: { up, facing: side },
    right: { up, facing: side.clone().negate() },
    forward: { up: front.clone().negate(), facing: up },
    over: { up: up.clone().negate(), facing: front },
  }[how];
  return { up: axis(next.up), facing: axis(next.facing) };
}

/** Accepts "162", "162.5" and "162,5". Returns millimetres, or null if it isn't a sensible height. */
export function heightInMm(text: string, unit: "cm" | "in"): number | null {
  const value = Number(text.trim().replace(",", "."));
  const mm = value * (unit === "cm" ? 10 : 25.4);
  return text.trim() !== "" && mm >= 300 && mm <= 2600 ? mm : null;
}

/** Box around the head of an upright scan: the topmost 26 cm, centred on what is found there. */
export function headBox(geometry: BufferGeometry): Box3 {
  const p = geometry.getAttribute("position").array;
  const top = geometry.boundingBox!.max.y;
  const box = new Box3();
  const at = new Vector3();
  // The upper half of that is only head; below it, shoulders would pull the centre away.
  for (let i = 0; i < p.length; i += 3) if (p[i + 1]! > top - 130) box.expandByPoint(at.fromArray(p, i));
  const middle = box.getCenter(new Vector3()).setY(top - 130);
  return new Box3().setFromCenterAndSize(middle, new Vector3(200, 280, 200));
}

/** A positive number typed with a comma or a point, or null. */
export function numberFrom(text: string): number | null {
  const value = Number(text.trim().replace(",", "."));
  return Number.isFinite(value) && value > 0 ? value : null;
}

export const sizeText = (mm: number) => `${num(mm / 10, 1, 0)} cm`;

export const fileSize = (bytes: number) =>
  bytes < 1e6 ? `${num(Math.max(1, bytes / 1e3))} KB` : bytes < 1e9 ? `${num(bytes / 1e6)} MB` : `${num(bytes / 1e9, 1)} GB`;

export interface CurrentModel {
  model: "merged" | "rebuilt" | "refined";
  revision: string;
}
/** The model that corrections start from: the merged one, or the same with new hair and shoes. */
export function baseModel({ merged, rebuilt }: Project): CurrentModel | null {
  if (!merged) return null;
  return rebuilt ? { model: "rebuilt", revision: rebuilt.revision } : { model: "merged", revision: merged.revision };
}
/** The model to go on with, including the corrections that are switched on. */
export function currentModel(project: Project): CurrentModel | null {
  const base = baseModel(project);
  const { refined } = project;
  return base && refined?.revision ? { model: "refined", revision: refined.revision } : base;
}

/** Photos that can give the model their colours. */
export const paintable = ({ photos }: Project, revision: string): Photo[] =>
  photos.filter((p) => p.match?.merged_revision === revision && p.match.angle === p.tags.angle && p.match.sure);

/** The colours, as long as they belong to the current model and its photos are still there. */
export function currentTexture(project: Project): Texture | null {
  const { texture } = project;
  const current = currentModel(project);
  if (!texture || texture.model_revision !== current?.revision) return null;
  const have = new Set(paintable(project, current.revision).map((p) => p.id));
  return texture.photos.every((id) => have.has(id)) ? texture : null;
}

/** Tells which colours there are for a model on screen, or null. */
export function coloursOf(project: Project | null, model: Model, revision: string | null): string | null {
  if (!project || !revision) return null;
  const { exported } = project;
  if (model === "export") return exported?.revision === revision && exported.settings.textured ? revision : null;
  const current = currentModel(project);
  return current?.model === model && current.revision === revision ? (currentTexture(project)?.revision ?? null) : null;
}

/** The merged model no longer matches the scans it was made from. */
export const outOfDate = (merged: MergedModel, project: Project) =>
  merged.body_revision !== project.body?.revision || merged.face_revision !== project.face?.revision;
