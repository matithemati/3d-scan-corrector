import type { Project } from "@scan/api-types";
import { useThree } from "@react-three/fiber";
import { useCallback, useEffect, useMemo, useState } from "react";
import { BufferAttribute, BufferGeometry } from "three";
import { fromEngine, t, tn } from "../../i18n";
import { Brush } from "./Brush";
import { baseModel, type CurrentModel } from "./geometry";
import { countMarks, Marks, MOST_MARKS, type PencilStroke } from "./marks";
import { photosOf } from "./parts";
import { useMatching } from "./Photos";
import { Progress } from "./Progress";
import { useRebuilding } from "./RebuildPanel";
import { Pass, useRefining } from "./RefinePanel";
import { money } from "./refinement";
import type { Sculptor } from "./retouch";
import { MODELS } from "./Settings";
import { cancel, correctMarked, useStore } from "./store";
import { useLoaded, Viewer } from "./Viewer";

const INK = "#1f6bff"; // stands out from clay, skin and the lines Claude gets
const MOST_WORDS = 300;

/** Marks a place on the model with the pencil and has only that place corrected. */
export function MarkStage({ project, current }: { project: Project; current: CurrentModel }) {
  const marks = useStore((s) => s.marks);
  const busy = useRefining();
  const [drawing, setDrawing] = useState(true);
  const [radius, setRadius] = useState(6);
  const add = (stroke: PencilStroke) => useStore.setState((s) => ({ marks: [...s.marks, stroke] }));
  const undo = useCallback(() => useStore.setState((s) => ({ marks: s.marks.slice(0, -1) })), []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== "z" || !(e.metaKey || e.ctrlKey) || e.shiftKey || busy) return;
      if (e.target instanceof HTMLTextAreaElement) return; // there it takes back words
      e.preventDefault();
      undo();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [undo, busy]);
  const latest = project.refined?.passes.findLast((p) => p.marked);

  return (
    <>
      <main>
        <Viewer
          {...current}
          label={t("3D view for marking")}
          name={t("Now")}
          other={
            !drawing && current.model === "refined"
              ? { ...baseModel(project)!, name: t("Uncorrected model"), side: "left" }
              : undefined
          }
          startAtHead
          hint={drawing ? t("Drag beside the model to turn the view, scroll to zoom, right-drag to move.") : null}
        >
          {(geometry) => (
            <Pencil geometry={geometry} radius={drawing && !busy ? radius : null} marks={marks} onStroke={add} />
          )}
        </Viewer>
      </main>
      <aside aria-label={t("Marking")}>
        <section aria-label={t("Mark with a pencil")}>
          <h2>{t("Mark with a pencil")}</h2>
          <p className="hint">
            {t("Mark what should be corrected: paint over it, or draw a line around it. Everything outside the mark stays as it is.")}
          </p>
          <div className="tools" role="group" aria-label={t("Tool")}>
            <button className="quiet" aria-pressed={drawing} disabled={busy} onClick={() => setDrawing(true)}>
              {t("Pencil")}
            </button>
            <button className="quiet" aria-pressed={!drawing} onClick={() => setDrawing(false)}>
              {t("Look around")}
            </button>
          </div>
          {drawing && (
            <label>
              <span>
                {t("Thickness of the pencil")} <small>{t("{n} mm across", { n: 2 * radius })}</small>
              </span>
              <input
                type="range"
                aria-label={t("Thickness of the pencil")}
                min={2}
                max={30}
                step={1}
                value={radius}
                onChange={(e) => setRadius(Number(e.target.value))}
              />
            </label>
          )}
          <div className="row">
            <button className="quiet" disabled={busy || !marks.length} onClick={undo}>{t("Undo")}</button>
            <button className="quiet" disabled={busy || !marks.length} onClick={() => useStore.setState({ marks: [] })}>
              {t("Erase all")}
            </button>
          </div>
        </section>
        <Correct project={project} current={current} marks={marks} />
        {latest && !busy && (
          <section aria-label={t("Last marked place")}>
            <h2>{t("Last marked place")}</h2>
            <Pass pass={latest} project={project} />
          </section>
        )}
        <section>
          <button className="quiet" onClick={() => useStore.setState({ task: null })}>{t("Close")}</button>
        </section>
      </aside>
    </>
  );
}

/** What can be done with the marked place. */
function Correct({ project, current, marks }: { project: Project; current: CurrentModel; marks: PencilStroke[] }) {
  const { client, hasKey, claude } = useStore();
  const job = useStore((s) => s.jobs.refine);
  const busy = useRefining();
  const blocked = [useMatching(), useRebuilding()].some(Boolean) || !marks.length;
  const [wish, setWish] = useState("");
  const { model, fallback } = claude;
  const matches = project.photos.map((p) => `${p.id} ${p.tags.angle} ${p.match?.merged_revision} ${p.match?.sure}`);
  const key = [current.revision, model, fallback, ...matches].join();
  const { value: cost, ready, error } = useLoaded(key, (signal) => client!.estimate(model, 1, fallback, true, signal));
  const settings = () => useStore.setState({ settingsOpen: true });
  const tooMuch = countMarks(marks) > MOST_MARKS;
  const failed = job?.state === "failed" ? job.error : null;

  if (busy)
    return (
      <section aria-label={t("Correct the marked place")}>
        <h2>{t("Correct the marked place")}</h2>
        <Progress job={job!} label={t("Correct the marked place")} onCancel={() => cancel("refine")} />
      </section>
    );
  return (
    <section aria-label={t("Correct the marked place")}>
      <h2>{t("Correct the marked place")}</h2>
      {!marks.length && <p className="hint">{t("Nothing is marked yet.")}</p>}
      {tooMuch && <p className="warning">{t("That is too much at once. Use a thicker pencil or mark a smaller place.")}</p>}
      {failed && <p className="error">{fromEngine(failed)}</p>}
      <h3>{t("From the photos, with Claude")}</h3>
      <p className="hint">{t("Claude compares this place with your photos and decides how its shape has to change.")}</p>
      {error && <p className="error">{fromEngine(error)}</p>}
      {cost && cost.photos === 0 && (
        <p className="warning">
          {photosOf(project, "person").length === 0
            ? t("Add photos of the person first.")
            : t("No photo is matched well enough yet. Match the photos first.")}
        </p>
      )}
      {cost && cost.photos > 0 && (
        <>
          <label>
            {t("What is wrong there? (optional)")}
            <textarea
              rows={2}
              maxLength={MOST_WORDS}
              placeholder={t("For example: the nose is too wide")}
              value={wish}
              onChange={(e) => setWish(e.target.value)}
            />
          </label>
          <dl>
            <dt>{t("Usual cost")}</dt>
            <dd>{ready ? t("about {money}", { money: money(cost.usual_dollars) }) : "…"}</dd>
            <dt>{t("Limit")}</dt>
            <dd>{ready ? t("{money}, never more", { money: money(cost.most_dollars, true) }) : "…"}</dd>
            <dt>{t("Model")}</dt>
            <dd>
              {MODELS[model].name}{" "}
              <button className="link" onClick={settings}>{t("Change")}</button>
            </dd>
          </dl>
          <p className="hint">
            {tn("sentMarked", cost.photos)}
            {model === "claude-opus-5-6" && ` ${t("With this model Anthropic keeps them for 30 days.")}`}
          </p>
          <div className="row">
            {hasKey === false ? (
              <button onClick={settings}>{t("Add your API key")}</button>
            ) : (
              <button
                disabled={!hasKey || !ready || blocked || tooMuch}
                onClick={() => void correctMarked({ most_dollars: Math.ceil(cost.most_dollars * 100) / 100, wish: wish.trim() })}
              >
                {t("Correct with Claude")}
              </button>
            )}
          </div>
        </>
      )}
      <h3>{t("On this computer, free")}</h3>
      <p className="hint">
        {t("Draws the surface afresh from what is around it. Good for lumps, pits and torn places. Fine detail inside the mark is lost.")}
      </p>
      <div className="row">
        <button className="quiet" disabled={blocked || tooMuch} onClick={() => void correctMarked(null)}>
          {t("Even out")}
        </button>
      </div>
      {job?.state === "succeeded" && job.notes.map((n) => <p key={n} className="warning">{fromEngine(n)}</p>)}
    </section>
  );
}

/** The pencil and what it has marked, as a layer of ink on the model. */
function Pencil(props: {
  geometry: BufferGeometry;
  radius: number | null; // null only shows the marks
  marks: PencilStroke[];
  onStroke: (stroke: PencilStroke) => void;
}) {
  const { geometry, radius, marks, onStroke } = props;
  const invalidate = useThree((s) => s.invalidate);
  const [sculptor, setSculptor] = useState<Sculptor | null>(null);
  const ink = useMemo(() => sculptor && new Ink(sculptor), [sculptor]);
  useEffect(() => () => ink?.layer.dispose(), [ink]);
  useEffect(() => {
    if (!ink) return;
    ink.marks.show(marks);
    ink.draw();
    invalidate();
  }, [ink, marks, invalidate]);

  return (
    <>
      <Brush
        geometry={geometry}
        setting={radius === null ? null : { tool: "pencil", radius, amount: 0 }}
        onReady={setSculptor}
        onPencil={(at, r) => {
          ink?.marks.add(at, r);
          ink?.draw();
          invalidate();
        }}
        onLine={(points, r) => ink && onStroke({ points: ink.marks.filled(points, r), radius: r })}
      />
      {ink && (
        <mesh geometry={ink.layer} raycast={() => null}>
          <meshBasicMaterial color={INK} toneMapped={false} vertexColors transparent depthWrite={false} polygonOffset polygonOffsetFactor={-1} polygonOffsetUnits={-4} />
        </mesh>
      )}
    </>
  );
}

/** Shares the points of the model, and has only the triangles that are marked. */
class Ink {
  readonly marks: Marks;
  readonly layer = new BufferGeometry();
  private readonly colours: BufferAttribute;
  private readonly index: BufferAttribute;

  constructor(private readonly model: Sculptor) {
    this.marks = new Marks(model);
    const count = model.positions.length / 3;
    this.colours = new BufferAttribute(new Uint8Array(4 * count).fill(255), 4, true); // only its opacity changes
    this.index = new BufferAttribute(new Uint32Array(model.index.length), 1);
    this.layer.setAttribute("position", model.geometry.getAttribute("position").clone());
    this.layer.setAttribute("color", this.colours);
    this.layer.setIndex(this.index);
    this.layer.setDrawRange(0, 0);
    this.layer.boundingSphere = model.geometry.boundingSphere ?? null;
  }

  draw(): void {
    const { under } = this.marks;
    const colours = this.colours.array;
    for (let i = 0; i < under.length; i++) colours[4 * i + 3] = under[i]! > 0 ? 150 : 0;
    const all = this.model.index;
    const marked = this.index.array;
    let n = 0;
    for (let i = 0; i < all.length; i += 3) {
      if (!under[all[i]!] && !under[all[i + 1]!] && !under[all[i + 2]!]) continue;
      marked[n++] = all[i]!;
      marked[n++] = all[i + 1]!;
      marked[n++] = all[i + 2]!;
    }
    this.colours.needsUpdate = true;
    this.index.clearUpdateRanges();
    this.index.addUpdateRange(0, n);
    this.index.needsUpdate = n > 0;
    this.layer.setDrawRange(0, n);
  }
}
