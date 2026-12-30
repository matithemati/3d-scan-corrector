import type { Model, Photo, PhotoCamera, PhotoPin } from "@scan/api-types";
import { Canvas, useThree } from "@react-three/fiber";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { PerspectiveCamera } from "three";
import { fromEngine, num, t, tn } from "../../i18n";
import type { Point } from "./looks";
import { aim, type Box, findings, fit, type Frame, type Size, status, zoom } from "./overlay";
import { useMatching, usePicture } from "./Photos";
import { matchPhotos, useStore } from "./store";
import { Lights, Surface, UPRIGHT, useGeometry, Viewer } from "./Viewer";

type Part = "head" | "body";
type Current = { model: Model; revision: string };
/** Focal lengths of common phone cameras, as they would be on 35 mm film. */
const LENSES = [
  [13, "Ultra wide (0.5×)"],
  [26, "Main camera (1×)"],
  [52, "2× zoom"],
  [77, "3× zoom"],
  [120, "5× zoom"],
] as const;

export function PhotoStage({ photo, current }: { photo: Photo; current: Current }) {
  const [placing, setPlacing] = useState(false);
  if (placing) return <PhotoPins photo={photo} current={current} onClose={() => setPlacing(false)} />;
  return <Overlay photo={photo} current={current} onPins={() => setPlacing(true)} />;
}

function Overlay({ photo, current, onPins }: { photo: Photo; current: Current; onPins: () => void }) {
  const { match } = photo;
  const [part, setPart] = useState<Part>("head");
  const [strength, setStrength] = useState(0.5);
  const [outlines, setOutlines] = useState(true);
  const busy = useMatching();
  const state = status(photo, current.revision);
  const which = match?.body ? part : "head";
  const camera = match && (which === "body" ? match.body! : match.head);
  const lines = usePicture(match && outlines ? photo.id : null, which, camera ? JSON.stringify(camera) : "");
  const whole: Box = [0, 0, photo.width, photo.height];
  const box = match && which === "head" ? match.head_box : whole;
  const again = (lens: number | null, pins: PhotoPin[]) => void matchPhotos(photo.id, lens, pins);
  const lens = match?.lens_35mm ?? null;
  const pins = match && match.merged_revision === current.revision ? match.pins : [];

  return (
    <>
      <main>
        <PhotoView
          photo={photo}
          start={box}
          label={t("{name} with the model on top", { name: photo.source_name })}
          lines={lines.url && match ? { url: lines.url, box } : undefined}
          model={camera ? { ...current, camera, strength } : undefined}
        >
          {match?.body &&
            (["head", "body"] as const).map((p) => (
              <button key={p} className="quiet" aria-pressed={which === p} onClick={() => setPart(p)}>
                {p === "head" ? t("Head") : t("Whole body")}
              </button>
            ))}
        </PhotoView>
      </main>
      <aside aria-label={t("Photo match")}>
        <section aria-label={t("Overlay")}>
          <h2>{photo.source_name}</h2>
          {state === "none" && (
            <p className="hint">
              {t("Matching finds where the camera stood, so the model can be laid over the photo.")}
            </p>
          )}
          {state === "old" && (
            <p className="warning">{t("The model or the angle has changed since this photo was matched.")}</p>
          )}
          {state === "unsure" && (
            <p className="warning">
              {t("The match may be wrong. If the model doesn't lie on the person, check the angle or place pins by hand.")}
            </p>
          )}
          {(state === "none" || state === "old") && (
            <button disabled={busy} onClick={() => again(lens, [])}>
              {state === "none" ? t("Match this photo") : t("Match again")}
            </button>
          )}
          {match && (
            <>
              <label>
                {t("Model over the photo")}
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.02}
                  value={strength}
                  onChange={(e) => setStrength(Number(e.target.value))}
                />
              </label>
              <label className="check">
                <input type="checkbox" checked={outlines} onChange={(e) => setOutlines(e.target.checked)} />
                {t("Show outlines")}
              </label>
              {outlines && (
                <p className="hint">
                  <i className="key" style={{ background: "#46dc6e" }} />
                  {t("Person")}{" "}
                  <i className="key" style={{ background: "#ff463c", marginLeft: 12 }} />{t("Model")}</p>
              )}
              {which === "body" && (
                <p className="hint">
                  {t("The body is placed on its own, because people stand differently in each photo. Arms and clothes rarely line up.")}
                </p>
              )}
              {lines.error && <p className="error">{fromEngine(lines.error)}</p>}
            </>
          )}
        </section>
        {match && <Differences photo={photo} />}
        <section aria-label={t("Camera")}>
          <h2>{t("Camera")}</h2>
          {match && (
            <label>
              {t("Lens")}
              <select
                value={lens ?? ""}
                disabled={busy}
                onChange={(e) => again(e.target.value ? Number(e.target.value) : null, pins)}
              >
                <option value="">
                  {photo.focal_35mm ? t("From the photo ({n} mm)", { n: num(photo.focal_35mm) }) : t("Automatic")}
                </option>
                {LENSES.map(([mm, name]) => (
                  <option key={mm} value={mm}>
                    {t(name)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {match && !photo.focal_35mm && !lens && (
            <p className="hint">
              {t("This file doesn't say which lens was used, so a phone's main camera is assumed.")}
            </p>
          )}
          <button className="quiet" disabled={busy} onClick={onPins}>
            {pins.length ? t("Change pins") : t("Place pins by hand")}
          </button>
          {pins.length > 0 && (
            <button className="link" disabled={busy} onClick={() => again(lens, [])}>
              {t("Go back to automatic matching")}
            </button>
          )}
        </section>
        <section>
          <button className="quiet" onClick={() => useStore.setState({ task: null })}>{t("Close photo")}</button>
        </section>
      </aside>
    </>
  );
}

function Differences({ photo }: { photo: Photo }) {
  const match = photo.match!;
  const found = match.differences.map((d) => ({ ...d, found: findings(d) })).filter((d) => d.found.length);
  const kept = found.some((d) => d.expression);
  return (
    <section aria-label={t("Differences")}>
      <h2>{t("What the photo shows differently")}</h2>
      {match.differences.length === 0 ? (
        <p className="hint">{t("The face can't be measured in this photo.")}</p>
      ) : found.length === 0 ? (
        <p className="hint">{t("Nothing beyond what can be measured in this photo.")}</p>
      ) : (
        <ul className="found">
          {found.map((d) => (
            <li key={d.region}>
              <b>{t(d.region)}</b>
              {d.expression && <small> {t("follows the expression")}</small>}
              {d.found.map((text) => (
                <div key={text}>{text}</div>
              ))}
            </li>
          ))}
        </ul>
      )}
      <p className="hint">
        {t("Left and right are as you see them.")} {kept && `${t("The scan's expression is kept.")} `}
        {t("One pixel of this photo covers {n} mm of the face.", { n: num(1 / match.px_per_mm, 1) })}
      </p>
    </section>
  );
}

function PhotoCam({ from, photo, frame }: { from: PhotoCamera; photo: Size; frame: Frame }) {
  const camera = useThree((s) => s.camera) as PerspectiveCamera & { manual?: boolean };
  const size = useThree((s) => s.size);
  const invalidate = useThree((s) => s.invalidate);
  useLayoutEffect(() => {
    camera.manual = true; // otherwise resizing would overwrite the shape of the picture
    aim(camera, from, photo, frame, size);
    camera.updateMatrixWorld();
    invalidate();
  }, [camera, from, photo, frame, size, invalidate]);
  return null;
}

function Ghost(props: { model: Model; revision: string; camera: PhotoCamera; photo: Size; frame: Frame }) {
  const { value, error } = useGeometry(props.model, props.revision);
  return (
    <>
      {value && (
        <Canvas frameloop="demand" dpr={[1, 2]} aria-label={t("Model as seen in the photo")}>
          <Lights />
          <Surface geometry={value} matrix={UPRIGHT} look="clay" colours={null} />
          <PhotoCam from={props.camera} photo={props.photo} frame={props.frame} />
        </Canvas>
      )}
      {!value && !error && <p className="note">{t("Loading the 3D view…")}</p>}
      {error && <p className="note error">{fromEngine(error)}</p>}
    </>
  );
}

interface ViewProps {
  photo: Photo;
  /** Part of the photo to begin with. */
  start: Box;
  label: string;
  lines?: { url: string; box: Box };
  model?: Current & { camera: PhotoCamera; strength: number };
  pins?: { at: [number, number]; colour: string }[];
  onPick?: (at: [number, number]) => void;
  children?: ReactNode;
}

/** A photo that can be moved and zoomed, with the model and outlines moving along. */
function PhotoView({ photo, start, label, lines, model, pins, onPick, children }: ViewProps) {
  const { url, error } = usePicture(photo.id, "view");
  const area = useRef<HTMLDivElement>(null);
  const [screen, setScreen] = useState<Size | null>(null);
  const [moved, setMoved] = useState<{ frame: Frame; key: string } | null>(null);
  const [dragging, setDragging] = useState(false);
  const press = useRef<{ x: number; y: number; far: number } | null>(null);
  // A view the user has chosen lasts until another part of the photo is asked for.
  const key = start.join();
  const frame = moved?.key === key ? moved.frame : screen && fit(start, screen);
  const now = useRef(frame);
  now.current = frame;
  const show = (next: Frame) => {
    now.current = next;
    setMoved({ frame: next, key });
  };
  const latest = useRef(show);
  latest.current = show;

  useLayoutEffect(() => {
    const element = area.current!;
    const measure = () => setScreen({ width: element.clientWidth, height: element.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    const element = area.current!;
    // React's own wheel events can't stop the page from scrolling.
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const at = element.getBoundingClientRect();
      if (now.current)
        latest.current(zoom(now.current, Math.exp(-e.deltaY / 400), e.clientX - at.left, e.clientY - at.top));
    };
    element.addEventListener("wheel", wheel, { passive: false });
    return () => element.removeEventListener("wheel", wheel);
  }, []);

  const place = ([x0, y0, x1, y1]: Box) =>
    frame
      ? {
          width: (x1 - x0) * frame.scale,
          height: (y1 - y0) * frame.scale,
          transform: `translate(${(x0 - frame.x) * frame.scale}px, ${(y0 - frame.y) * frame.scale}px)`,
        }
      : undefined;
  const step = (by: number) => screen && frame && show(zoom(frame, by, screen.width / 2, screen.height / 2));

  return (
    <div className="viewer">
      <div
        ref={area}
        className={`viewer over-photo ${dragging ? "dragging" : ""} ${onPick ? "picking" : ""}`}
        role="img"
        aria-label={label}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          press.current = { x: e.clientX, y: e.clientY, far: 0 };
          setDragging(true);
        }}
        onPointerMove={(e) => {
          const from = press.current;
          if (!from || !now.current) return;
          const [dx, dy] = [e.clientX - from.x, e.clientY - from.y];
          press.current = { x: e.clientX, y: e.clientY, far: from.far + Math.hypot(dx, dy) };
          const { x, y, scale } = now.current;
          show({ scale, x: x - dx / scale, y: y - dy / scale });
        }}
        onPointerUp={(e) => {
          const from = press.current;
          press.current = null;
          setDragging(false);
          if (!from || from.far >= 4 || !onPick || !now.current) return;
          const at = e.currentTarget.getBoundingClientRect();
          const { x, y, scale } = now.current;
          const spot: [number, number] = [x + (e.clientX - at.left) / scale, y + (e.clientY - at.top) / scale];
          if (spot[0] >= 0 && spot[1] >= 0 && spot[0] <= photo.width && spot[1] <= photo.height) onPick(spot);
        }}
        onPointerCancel={() => {
          press.current = null;
          setDragging(false);
        }}
      >
        {url && frame && <img src={url} alt="" style={place([0, 0, photo.width, photo.height])} />}
        {model && frame && (
          <div className="model" style={{ opacity: model.strength }}>
            <Ghost model={model.model} revision={model.revision} camera={model.camera} photo={photo} frame={frame} />
          </div>
        )}
        {lines && frame && <img src={lines.url} alt="" style={place(lines.box)} />}
        {frame &&
          pins?.map((p) => (
            <i
              key={p.colour}
              className="pin"
              style={{
                background: p.colour,
                left: (p.at[0] - frame.x) * frame.scale,
                top: (p.at[1] - frame.y) * frame.scale,
              }}
            />
          ))}
      </div>
      <div className="views" role="group" aria-label={t("Photo view")}>
        {children}
        <button className="quiet" onClick={() => step(1.5)}>{t("Zoom in")}</button>
        <button className="quiet" onClick={() => step(1 / 1.5)}>{t("Zoom out")}</button>
        <button className="quiet" onClick={() => setMoved(null)}>{t("Reset view")}</button>
      </div>
      {!url && !error && <p className="note">{t("Loading the photo…")}</p>}
      {error && <p className="note error">{fromEngine(error)}</p>}
      <p className="legend">
        {onPick && `${t("Click to place a pin.")} `}
        {t("Drag to move, scroll to zoom.")}
      </p>
    </div>
  );
}

const COLOURS = [
  "#ff6f59", "#4db6ff", "#ffd23f", "#5fd38d", "#ff9de2", "#b79bff",
  "#ff9f43", "#2dd4bf", "#c8e64c", "#e05299", "#7f8cff", "#d9d9d9",
];
interface Pair {
  colour: string;
  model?: Point;
  photo?: [number, number];
}

function PhotoPins({ photo, current, onClose }: { photo: Photo; current: Current; onClose: () => void }) {
  const { match } = photo;
  const [pairs, setPairs] = useState<Pair[]>(() =>
    // Pins sit on the surface of one model, so they are lost when it is made again.
    match?.merged_revision === current.revision ? match.pins.map((p, i) => ({ ...p, colour: COLOURS[i]! })) : [],
  );
  const busy = useMatching();
  const done = pairs.filter((p): p is Required<Pair> => Boolean(p.model && p.photo));
  const open = pairs.find((p) => !p.model || !p.photo);

  function pick(at: Pick<Pair, "model"> | Pick<Pair, "photo">) {
    if (busy) return;
    if (open) return setPairs(pairs.map((p) => (p === open ? { ...p, ...at } : p)));
    const colour = COLOURS.find((c) => pairs.every((p) => p.colour !== c));
    if (colour) setPairs([...pairs, { colour, ...at }]);
  }
  const submit = async () => {
    const pins = done.map(({ model, photo: spot }) => ({ model, photo: spot }));
    if (await matchPhotos(photo.id, match?.lens_35mm ?? null, pins)) onClose();
  };
  const box: Box = match?.head_box ?? [0, 0, photo.width, photo.height];

  return (
    <>
      <main className="pair-of-views">
        <Viewer
          {...current}
          label={t("Model")}
          startAtHead
          onPick={(model) => pick({ model })}
          pins={pairs.flatMap((p) => (p.model ? [{ at: p.model, colour: p.colour }] : []))}
        />
        <PhotoView
          photo={photo}
          start={box}
          label={t("Photo")}
          onPick={(spot) => pick({ photo: spot })}
          pins={pairs.flatMap((p) => (p.photo ? [{ at: p.photo, colour: p.colour }] : []))}
        />
      </main>
      <aside aria-label={t("Photo pins")}>
        <section>
          <h2>{t("Match the photo by hand")}</h2>
          <p className="hint">
            {t("Click a spot on the model, then the same spot in the photo. Place at least 4 pins, spread out and at different depths, such as an ear, the tip of the nose, the chin and an eye corner. Avoid the mouth, which moves with the expression.")}
          </p>
          <ol className="pins">
            {pairs.map((p, i) => (
              <li key={p.colour}>
                <span>
                  <i style={{ background: p.colour }} />
                  {t("Pin {n}", { n: i + 1 })}{" "}
                  <small>{!p.model ? t("Click on the model") : !p.photo ? t("Click in the photo") : ""}</small>
                </span>
                <button className="link" disabled={busy} onClick={() => setPairs(pairs.filter((q) => q !== p))}>
                  {t("Remove")}
                </button>
              </li>
            ))}
          </ol>
          {done.length < 4 && <p className="hint">{tn("morePins", 4 - done.length)}</p>}
          <div className="row">
            <button disabled={done.length < 4 || busy} onClick={() => void submit()}>{t("Match with pins")}</button>
            <button className="quiet" disabled={busy} onClick={onClose}>{t("Cancel")}</button>
          </div>
        </section>
      </aside>
    </>
  );
}
