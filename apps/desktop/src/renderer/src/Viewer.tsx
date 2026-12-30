import type { Model } from "@scan/api-types";
import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { type ReactNode, type RefObject, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Box3,
  BufferAttribute,
  type BufferGeometry,
  DoubleSide,
  type Group,
  Matrix4,
  type PerspectiveCamera,
  Vector3,
} from "three";
import type { OrbitControls as Controls } from "three-stdlib";
import { fromEngine, num, t } from "../../i18n";
import { coloursOf, headBox, parseView } from "./geometry";
import { areas, CLAY, curvature, insideSeam, type Look, LOOKS, paint, photoColours, type Point, SEAM, THIN, thinShare } from "./looks";
import { useStore } from "./store";

const VIEWS = {
  Front: [0, 0, 1],
  "Left side": [1, 0, 0],
  Back: [0, 0, -1],
  "Right side": [-1, 0, 0],
} as const;
type View = keyof typeof VIEWS;
interface Request {
  view: View;
  head: boolean;
}
export const UPRIGHT = new Matrix4();

/** Loads something for as long as `key` stays the same; null means there is nothing to load. */
export function useLoaded<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>, release?: (value: T) => void) {
  const [state, setState] = useState<{ key: string; value: T } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const latest = useRef({ load, release });
  latest.current = { load, release };
  useEffect(() => {
    setError(null);
    if (key === null) return;
    const control = new AbortController();
    latest.current
      .load(control.signal)
      .then((value) => (control.signal.aborted ? latest.current.release?.(value) : setState({ key, value })))
      .catch((e: Error) => !control.signal.aborted && setError(e.message));
    return () => control.abort();
  }, [key]);
  useEffect(() => () => void (state && latest.current.release?.(state.value)), [state]);
  return { value: state?.value ?? null, ready: key === null || state?.key === key, error };
}

export function useGeometry(model: Model, revision: string | null) {
  const client = useStore((s) => s.client)!;
  return useLoaded(
    revision && `${model} ${revision}`,
    async (signal) => parseView(await client.modelView(model, signal)),
    (g: BufferGeometry) => g.dispose(),
  );
}

/** Points the camera at a box. `request` changes each time a view button is pressed. */
function Framing({ box, request }: { box: Box3; request: Request }) {
  const camera = useThree((s) => s.camera) as PerspectiveCamera;
  const controls = useThree((s) => s.controls) as Controls | null;
  const invalidate = useThree((s) => s.invalidate);
  const aspect = useThree((s) => s.size.width / s.size.height);
  useEffect(() => {
    if (!controls) return;
    const size = box.getSize(new Vector3());
    const wide = Math.hypot(size.x, size.z);
    const half = Math.tan((camera.fov * Math.PI) / 360);
    const distance = 1.12 * Math.max(size.y / (2 * half), wide / (2 * half * aspect)) + wide / 2;
    const middle = box.getCenter(new Vector3());
    camera.position.copy(middle).addScaledVector(new Vector3(...VIEWS[request.view]), distance);
    camera.near = distance / 200;
    camera.far = distance * 20;
    camera.updateProjectionMatrix();
    controls.target.copy(middle);
    controls.update();
    invalidate();
    // Resizing the window must not reset a view the user has chosen, so aspect is left out.
  }, [box, request, camera, controls, invalidate]);
  return null;
}

export function Lights() {
  return (
    <>
      <hemisphereLight args={["#f3efe9", "#4a4540", 1.1]} />
      <directionalLight position={[-900, 2200, 1800]} intensity={1.9} />
      <directionalLight position={[1600, 900, -1200]} intensity={0.8} />
    </>
  );
}

interface SurfaceProps {
  geometry: BufferGeometry;
  matrix: Matrix4;
  look: Look;
  colours: Float32Array | null;
  onPick?: (at: Point) => void;
}

export function Surface({ geometry, matrix, look, colours, onPick }: SurfaceProps) {
  const invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => {
    if (colours) geometry.setAttribute("color", new BufferAttribute(colours, 3));
    invalidate();
  }, [geometry, colours, invalidate]);
  const lines = look === "wireframe" || look === "seam";
  // With lines on the surface, the surface moves back a little so it doesn't bury them.
  const behind = { side: DoubleSide, polygonOffset: lines, polygonOffsetFactor: 1, polygonOffsetUnits: 4 };
  return (
    <group matrix={matrix} matrixAutoUpdate={false}>
      <mesh
        geometry={geometry}
        // A click that moved the mouse was meant to turn the view.
        onClick={onPick && ((e) => e.delta < 4 && onPick(e.point.toArray() as Point))}
      >
        {look === "normals" ? (
          <meshNormalMaterial key="normals" {...behind} />
        ) : look === "photo" && colours ? (
          // Photos already have light in them.
          <meshBasicMaterial key="photo" vertexColors toneMapped={false} {...behind} />
        ) : (
          <meshStandardMaterial
            key={colours ? "coloured" : "plain"}
            color={colours ? "#ffffff" : CLAY}
            vertexColors={colours !== null}
            roughness={0.85}
            {...behind}
          />
        )}
      </mesh>
      {look === "wireframe" && (
        <mesh geometry={geometry} raycast={() => null}>
          <meshBasicMaterial color="#3a2c24" wireframe />
        </mesh>
      )}
    </group>
  );
}

/** Draws the scene twice, each half showing one of the two models. */
function Halves({ left, right, at }: { left: RefObject<Group | null>; right: RefObject<Group | null>; at: number }) {
  const gl = useThree((s) => s.gl);
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => invalidate(), [at, invalidate]);
  useEffect(
    () => () => {
      gl.setScissorTest(false);
      if (left.current) left.current.visible = true;
      invalidate();
    },
    [gl, left, invalidate],
  );
  // A priority above 0 replaces the normal drawing.
  useFrame(({ scene, camera, size }) => {
    if (!left.current || !right.current) return;
    const edge = Math.round(size.width * at);
    gl.setScissorTest(true);
    for (const [shown, x, width] of [[left.current, 0, edge], [right.current, edge, size.width - edge]] as const) {
      left.current.visible = shown === left.current;
      right.current.visible = shown === right.current;
      gl.setScissor(x, 0, width, size.height);
      gl.render(scene, camera);
    }
  }, 1);
  return null;
}

function Divider({ at, onMove, names }: { at: number; onMove: (at: number) => void; names: [string, string] }) {
  const clamp = (x: number) => Math.min(Math.max(x, 0.02), 0.98);
  return (
    <div className="divider" style={{ left: `${100 * at}%` }}>
      <span className="before">{names[0]}</span>
      <div
        role="slider"
        tabIndex={0}
        aria-label={t("Compare {a} with {b}", { a: names[0], b: names[1] })}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(100 * at)}
        onKeyDown={(e) => {
          const step = { ArrowLeft: -0.02, ArrowRight: 0.02 }[e.key];
          if (step) onMove(clamp(at + step));
        }}
        onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
        onPointerMove={(e) => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
          const view = e.currentTarget.closest(".viewer")!.getBoundingClientRect();
          onMove(clamp((e.clientX - view.left) / view.width));
        }}
      />
      <span className="after">{names[1]}</span>
    </div>
  );
}

interface Props {
  model: Model;
  revision: string;
  label?: string;
  /** Turns the scan for a preview; it is then stood on the ground. */
  rotation?: Matrix4;
  /** Where the two scans meet, and the middle of the head. */
  seam?: { line: Point[]; centre: Point };
  /** Resizing to `scale`, walls below `limit` mm can't be printed. */
  thin?: { scale: number; limit: number };
  /** Another version of the same model to compare with, and which side of the divider it goes on. */
  other?: { model: Model; revision: string; name: string; side: "left" | "right" };
  name?: string;
  pins?: { at: Point; colour: string }[];
  onPick?: (at: Point) => void;
  startAtHead?: boolean;
  /** Says how to use the mouse, if it isn't the usual way. */
  hint?: string | null;
  /** More to draw, once there is a model. */
  children?: (geometry: BufferGeometry) => ReactNode;
}

export function Viewer(props: Props) {
  const { model, revision, label = t("3D view of the scan"), rotation = UPRIGHT, seam, thin, other, pins, onPick } = props;
  const [comparing, setComparing] = useState(false);
  const [edge, setEdge] = useState(0.5);
  const [request, setRequest] = useState<Request>({ view: "Front", head: props.startAtHead ?? false });
  const wanted = useStore((s) => s.look);
  const client = useStore((s) => s.client)!;
  const project = useStore((s) => s.project);
  const mark = useStore((s) => s.markFilled);
  const tinted = coloursOf(project, model, revision);
  const choices = (Object.keys(LOOKS) as Look[]).filter(
    (l) => (l !== "seam" || seam) && (l !== "thin" || thin) && (l !== "photo" || tinted),
  );
  const look = choices.includes(wanted) ? wanted : "clay";

  const main = useGeometry(model, revision);
  const compare = comparing && other ? other : null;
  const second = useGeometry(compare?.model ?? model, compare?.revision ?? null);
  const walls = useLoaded(look === "thin" ? revision : null, (signal) => client.thickness(signal));
  const tintedOther = compare && coloursOf(project, compare.model, compare.revision);
  const load = (of: Model) => (signal: AbortSignal) => client.colours(of, signal);
  const photo = useLoaded(look === "photo" ? `${model} ${revision} ${tinted}` : null, load(model));
  const photoOther = useLoaded(
    look === "photo" && tintedOther ? `${compare.model} ${tintedOther}` : null,
    load(compare?.model ?? model),
  );
  const geometry = main.value;
  const sides = { main: useRef<Group>(null), other: useRef<Group>(null) };

  const { whole, matrix } = useMemo(() => {
    const turned = (geometry?.boundingBox ?? new Box3()).clone().applyMatrix4(rotation);
    if (rotation.equals(UPRIGHT)) return { whole: turned, matrix: UPRIGHT };
    const middle = turned.getCenter(new Vector3());
    const shift = new Vector3(-middle.x, -turned.min.y, -middle.z);
    return { whole: turned.translate(shift), matrix: rotation.clone().setPosition(shift) };
  }, [geometry, rotation]);
  const head = useMemo(() => geometry && headBox(geometry), [geometry]);
  const closed = useMemo(() => (seam?.line.length ? [...seam.line, seam.line[0]!] : null), [seam]);

  const thickness = main.ready && walls.value && geometry?.getAttribute("position").count === walls.value.length ? walls.value : null;
  const ready = look !== "photo" || photo.ready;
  const colours = useColours(geometry, look, seam, thickness, thin, ready ? photo.value : null, mark);
  const otherColours = useColours(
    compare ? second.value : null, look, undefined, null, undefined,
    tintedOther && photoOther.ready ? photoOther.value : null, mark,
  );
  const area = useMemo(() => (geometry && thickness ? areas(geometry) : null), [geometry, thickness]);
  const share = area && thickness && thin ? thinShare(area, thickness, thin.limit / thin.scale) : null;
  const look2 = look === "seam" || look === "thin" ? "clay" : look;
  const halves = compare && second.value && second.ready;

  const error = main.error ?? second.error ?? walls.error ?? photo.error ?? photoOther.error;
  const loading = [main, second, walls, photo, photoOther].some((part) => !part.ready);
  const change = (part: Partial<Request>) => setRequest((r) => ({ ...r, ...part }));
  const { legend: usual } = LOOKS[look];
  let legend = usual ? t(usual) : "";
  if (look === "photo" && mark) legend += ` ${t("Violet: in no photo, filled in.")}`;
  if (look === "thin" && thin && share !== null) {
    const values = { limit: num(thin.limit, 2, 0), share: num(Math.max(100 * share, share > 0 ? 0.1 : 0), 1) };
    legend =
      share > 0 && share < 0.001
        ? t("Red: thinner than {limit} mm at this size, under {share}% of the surface.", values)
        : t("Red: thinner than {limit} mm at this size, {share}% of the surface.", values);
  }

  return (
    <div className="viewer">
      {geometry && head && (
        <Canvas
          frameloop="demand"
          dpr={[1, 2]}
          camera={{ fov: 30 }}
          aria-label={label}
          style={onPick && { cursor: "crosshair" }}
        >
          <Lights />
          <group ref={sides.main}>
            <Surface geometry={geometry} matrix={matrix} look={look} colours={colours} onPick={onPick} />
            {look === "seam" && closed && <Line points={closed} color={SEAM} lineWidth={2} />}
          </group>
          {halves && (
            <group ref={sides.other}>
              <Surface geometry={second.value!} matrix={UPRIGHT} look={look2} colours={otherColours} />
            </group>
          )}
          {halves && (
            <Halves
              left={compare.side === "left" ? sides.other : sides.main}
              right={compare.side === "left" ? sides.main : sides.other}
              at={edge}
            />
          )}
          {pins?.map((p) => (
            <mesh key={p.colour} position={p.at}>
              <sphereGeometry args={[2.5, 20, 14]} />
              <meshBasicMaterial color={p.colour} />
            </mesh>
          ))}
          <gridHelper args={[3000, 30, "#4b5057", "#2b2f34"]} position={[0, -1, 0]} />
          {props.children?.(geometry)}
          <OrbitControls makeDefault enableDamping={false} />
          <Framing box={request.head ? head : whole} request={request} />
        </Canvas>
      )}
      {halves && (
        <Divider
          at={edge}
          onMove={setEdge}
          names={compare.side === "left" ? [compare.name, props.name ?? ""] : [props.name ?? "", compare.name]}
        />
      )}
      <div className="views" role="group" aria-label={t("View")}>
        {(Object.keys(VIEWS) as View[]).map((view) => (
          <button key={view} className="quiet" onClick={() => change({ view })}>
            {t(view)}
          </button>
        ))}
        {rotation.equals(UPRIGHT) && (
          <button className="quiet" onClick={() => change({ head: !request.head })}>
            {request.head ? t("Whole scan") : t("Zoom to head")}
          </button>
        )}
        <select
          aria-label={t("Show surface as")}
          value={look}
          onChange={(e) => useStore.setState({ look: e.target.value as Look })}
        >
          {choices.map((l) => (
            <option key={l} value={l}>
              {t(LOOKS[l].name)}
            </option>
          ))}
        </select>
        {other && (
          <button className="quiet" aria-pressed={comparing} onClick={() => setComparing(!comparing)}>
            {comparing ? t("Stop comparing") : t("Compare with {name}", { name: other.name.toLowerCase() })}
          </button>
        )}
      </div>
      {loading && !error && <p className="note">{t("Loading the 3D view…")}</p>}
      {error && <p className="note error">{fromEngine(error)}</p>}
      <p className="legend">
        {legend && `${legend} `}
        {onPick ? `${t("Click to place a pin.")} ` : request.head || legend ? "" : `${t("Grid squares are 10 cm.")} `}
        {props.hint ?? t("Drag to turn, scroll to zoom, right-drag to move.")}
      </p>
    </div>
  );
}

function useColours(
  geometry: BufferGeometry | null,
  look: Look,
  seam: Props["seam"],
  thickness: Float32Array | null,
  thin: Props["thin"],
  photo: Uint8Array | null,
  mark: boolean,
): Float32Array | null {
  const limit = thin ? thin.limit / thin.scale : 0;
  return useMemo(() => {
    if (!geometry) return null;
    const count = geometry.getAttribute("position").count;
    if (look === "curvature") {
      const k = curvature(geometry);
      return paint(count, ["#1f5f9e", "#8b8d90", "#fff0d2"], (i) => 1 + Math.tanh(k[i]! / 0.1));
    }
    if (look === "seam" && seam) {
      const face = insideSeam(geometry, seam.centre, seam.line);
      return paint(count, [CLAY, "#86a9cf"], (i) => face[i]!);
    }
    if (look === "thin" && thickness) return paint(count, [CLAY, THIN], (i) => (thickness[i]! < limit ? 1 : 0));
    if (look === "photo" && photo?.length === 4 * count) return photoColours(photo, mark);
    return null;
  }, [geometry, look, seam, thickness, limit, photo, mark]);
}
