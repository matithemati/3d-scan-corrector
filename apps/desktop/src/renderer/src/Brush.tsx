import type { Touch } from "@scan/api-types";
import { useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  BufferGeometry,
  Float32BufferAttribute,
  FrontSide,
  type Group,
  Plane,
  Quaternion,
  Raycaster,
  Vector2,
  Vector3,
} from "three";
import { MeshBVH } from "three-mesh-bvh";
import type { Point } from "./looks";
import { MOST_POINTS, mostAmount, type Push, Sculptor, type Tool } from "./retouch";

export interface Setting {
  tool: Tool | "pencil"; // the pencil leaves the surface as it is
  radius: number;
  amount: number;
}
interface Hit {
  at: Vector3;
  corners: [number, number, number];
  normal: Point;
}
interface Stroke {
  push: Push | null; // smoothing only shows its result at the end, and the pencil changes nothing
  points: Point[];
  ways: Point[];
  last: { x: number; y: number };
  plane: Plane; // that a moved spot is dragged along
  amount: number;
}

const point = (v: Vector3): Point => [round(v.x), round(v.y), round(v.z)];
const round = (n: number) => Math.round(1000 * n) / 1000;
const ring = new BufferGeometry().setAttribute(
  "position",
  new Float32BufferAttribute(
    Array.from({ length: 64 }, (_, i) => [Math.cos((i * Math.PI) / 32), Math.sin((i * Math.PI) / 32), 0]).flat(),
    3,
  ),
);

/** Building the search tree sorts the triangles, so it has to come before anything that numbers them, and
 * may only happen once for each model. */
const prepared = new WeakMap<BufferGeometry, { tree: MeshBVH; sculptor: Sculptor }>();
function prepare(geometry: BufferGeometry) {
  let found = prepared.get(geometry);
  if (!found) prepared.set(geometry, (found = { tree: new MeshBVH(geometry), sculptor: new Sculptor(geometry) }));
  return found;
}

/** Paints on the model. Anything that doesn't start on its surface still turns the view. */
export function Brush(props: {
  geometry: BufferGeometry;
  /** Null leaves the mouse to the view. */
  setting: Setting | null;
  onReady: (sculptor: Sculptor) => void;
  onStroke?: (touch: Touch) => void;
  /** Where the pencil is, and its whole line once it has been lifted. */
  onPencil?: (at: Point, radius: number) => void;
  onLine?: (points: Point[], radius: number) => void;
}) {
  const { geometry, setting } = props;
  const { gl, camera, invalidate, events } = useThree();
  const cursor = useRef<Group>(null);
  const latest = useRef(props);
  latest.current = props;
  const { tree, sculptor } = useMemo(() => prepare(geometry), [geometry]);
  useEffect(() => {
    latest.current.onReady(sculptor);
    tree.refit();
    invalidate();
  }, [sculptor, tree, invalidate]);

  const { tool, radius } = setting ?? {};
  useEffect(() => {
    const element = (events.connected ?? gl.domElement) as HTMLElement;
    const caster = new Raycaster();
    let stroke: Stroke | null = null;

    const aim = (x: number, y: number) => {
      const box = gl.domElement.getBoundingClientRect();
      const at = new Vector2(((x - box.left) / box.width) * 2 - 1, 1 - ((y - box.top) / box.height) * 2);
      caster.setFromCamera(at, camera);
      return caster.ray;
    };
    const find = (x: number, y: number): Hit | null => {
      const found = tree.raycastFirst(aim(x, y), FrontSide);
      if (!found?.face) return null;
      const { a, b, c, normal } = found.face;
      return { at: found.point.clone(), corners: [a, b, c], normal: normal.toArray() as Point };
    };
    const hover = (hit: Hit | null) => {
      if (!cursor.current) return;
      cursor.current.visible = hit !== null && radius !== undefined;
      if (hit && radius) {
        cursor.current.position.copy(hit.at);
        cursor.current.quaternion.copy(new Quaternion().setFromUnitVectors(new Vector3(0, 0, 1), new Vector3(...hit.normal)));
        cursor.current.scale.setScalar(radius);
      }
      invalidate();
    };
    const extend = (hit: Hit) => {
      const s = stroke!;
      const { push } = s;
      if (s.points.length >= (tool === "pencil" ? 5 * MOST_POINTS : MOST_POINTS)) return;
      // The path belongs to the surface as it was before the stroke raised it.
      const at = hit.at.clone();
      if (push)
        for (const v of hit.corners)
          for (let c = 0; c < 3; c++)
            at.setComponent(c, at.getComponent(c) - (geometry.getAttribute("position").array[3 * v + c]! - push.from[3 * v + c]!) / 3);
      const next = point(at);
      const before = s.points.at(-1);
      if (before && Math.hypot(next[0] - before[0], next[1] - before[1], next[2] - before[2]) < radius! / 5) return;
      s.points.push(next);
      if (tool === "pencil") latest.current.onPencil?.(next, radius!);
      if (!push) return;
      const out = sculptor.facing(next, hit.normal, radius!).map((c) => round(tool === "lower" ? -c : c)) as Point;
      s.ways.push(out);
      push.add(next, out);
    };
    const show = () => {
      const s = stroke!;
      if (s.push) {
        s.push.apply(s.amount);
        sculptor.refresh(s.push.near);
      }
      invalidate();
    };

    const down = (e: PointerEvent) => {
      const { setting } = latest.current;
      if (e.button !== 0 || !setting || stroke || !gl.domElement.contains(e.target as Node)) return;
      const hit = find(e.clientX, e.clientY);
      if (!hit) return;
      e.stopPropagation(); // or the view would turn as well
      gl.domElement.setPointerCapture(e.pointerId);
      stroke = {
        push: setting.tool === "smooth" || setting.tool === "pencil" ? null : sculptor.begin(setting.radius),
        points: [],
        ways: [],
        last: { x: e.clientX, y: e.clientY },
        plane: new Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new Vector3()), hit.at),
        amount: setting.tool === "move" ? 0 : setting.amount,
      };
      if (setting.tool === "move") {
        stroke.points = [point(hit.at)];
        stroke.ways = [[0, 0, 0]];
        stroke.push!.add(stroke.points[0]!, [0, 0, 0]);
      } else extend(hit);
      show();
    };
    const move = (e: PointerEvent) => {
      if (!stroke) return hover(tool && !e.buttons ? find(e.clientX, e.clientY) : null);
      const s = stroke;
      e.stopPropagation();
      if (tool === "move") {
        const to = aim(e.clientX, e.clientY).intersectPlane(s.plane, new Vector3());
        if (!to) return;
        const way = to.sub(new Vector3(...s.points[0]!));
        s.amount = Math.min(way.length(), mostAmount("move", radius!));
        s.ways = [way.normalize().toArray().map(round) as Point];
        s.push!.turn(s.ways[0]!);
      } else {
        // The mouse can skip a lot of surface between two events.
        const { x, y } = s.last;
        const steps = Math.min(40, Math.ceil(Math.hypot(e.clientX - x, e.clientY - y) / 6));
        for (let i = 1; i <= steps; i++) {
          const hit = find(x + ((e.clientX - x) * i) / steps, y + ((e.clientY - y) * i) / steps);
          if (hit) extend(hit);
          if (i === steps) hover(hit);
        }
        s.last = { x: e.clientX, y: e.clientY };
      }
      show();
    };
    const up = (e: PointerEvent) => {
      if (!stroke) return;
      e.stopPropagation();
      const s = stroke;
      stroke = null;
      if (tool === "pencil") return latest.current.onLine?.(s.points, radius!);
      const amount = round(s.amount);
      if (tool === "move" && amount < 0.1) {
        s.push!.apply(0);
        sculptor.refresh(s.push!.near);
        return invalidate();
      }
      const id = crypto.randomUUID();
      const touch: Touch = { id, tool: tool!, points: s.points, ways: s.ways, radius: radius!, amount, on: true };
      if (s.push) sculptor.keep(touch, s.push);
      else sculptor.run(touch);
      tree.refit();
      invalidate();
      latest.current.onStroke?.(touch);
    };
    const leave = () => !stroke && hover(null);
    const capture = { capture: true };
    element.addEventListener("pointerdown", down, capture);
    element.addEventListener("pointermove", move, capture);
    element.addEventListener("pointerup", up, capture);
    element.addEventListener("pointercancel", up, capture);
    element.addEventListener("pointerleave", leave);
    return () => {
      element.removeEventListener("pointerdown", down, capture);
      element.removeEventListener("pointermove", move, capture);
      element.removeEventListener("pointerup", up, capture);
      element.removeEventListener("pointercancel", up, capture);
      element.removeEventListener("pointerleave", leave);
      if (cursor.current) cursor.current.visible = false;
      if (stroke?.push) {
        stroke.push.apply(0);
        sculptor.refresh(stroke.push.near);
      }
    };
  }, [tool, radius, geometry, tree, sculptor, gl, camera, invalidate, events]);

  return (
    <group ref={cursor} visible={false}>
      <lineLoop geometry={ring} raycast={() => null} renderOrder={1}>
        <lineBasicMaterial color="#ffffff" depthTest={false} transparent />
      </lineLoop>
    </group>
  );
}
