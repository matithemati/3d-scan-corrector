import type { Project, Touch } from "@scan/api-types";
import { useCallback, useEffect, useRef, useState } from "react";
import { fromEngine, num, t, type Text, tn } from "../../i18n";
import { Brush, type Setting } from "./Brush";
import { baseModel, currentModel } from "./geometry";
import { Progress } from "./Progress";
import { mostAmount, type Sculptor, type Tool, touchTitle } from "./retouch";
import { adjust, cancel, useStore } from "./store";
import { Viewer } from "./Viewer";

const TOOLS: Record<Tool, { name: Text; hint: Text }> = {
  move: { name: "Pin", hint: "Press on a spot and drag it to where it should be. The surface around it follows." },
  raise: { name: "Raise", hint: "Paint over places that should stand out more." },
  lower: { name: "Lower", hint: "Paint over places that stand out too much." },
  smooth: { name: "Smooth", hint: "Paint over bumps and scanner noise. A larger brush removes larger bumps." },
};

export function RetouchStage({ project }: { project: Project }) {
  const current = currentModel(project)!;
  const { done, undone } = useStore((s) => s.strokes);
  const job = useStore((s) => s.jobs.refine);
  const busy = job?.state === "running" || job?.state === "queued";
  const [tool, setTool] = useState<Tool | null>("move");
  const [radius, setRadius] = useState(12);
  const [strength, setStrength] = useState(0.4); // share of the most this brush can do
  const sculptor = useRef<Sculptor | null>(null);
  const applied = project.refined?.touches ?? [];

  const most = tool ? mostAmount(tool, radius) : 0;
  const amount = Math.max(0.1, Math.round(100 * strength * most) / 100);
  const setting: Setting | null = tool && !busy ? { tool, radius, amount } : null;

  // Strokes that haven't been applied yet survive looking at something else in between.
  const ready = useCallback((s: Sculptor) => {
    sculptor.current = s;
    for (const touch of useStore.getState().strokes.done.slice(s.count)) s.run(touch);
  }, []);
  const undo = useCallback(() => {
    const { done, undone } = useStore.getState().strokes;
    const last = done.at(-1);
    if (!last || !sculptor.current) return;
    sculptor.current.undo();
    useStore.setState({ strokes: { done: done.slice(0, -1), undone: [...undone, last] } });
  }, []);
  const redo = useCallback(() => {
    const { done, undone } = useStore.getState().strokes;
    const next = undone.at(-1);
    if (!next || !sculptor.current) return;
    sculptor.current.run(next);
    useStore.setState({ strokes: { done: [...done, next], undone: undone.slice(0, -1) } });
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() !== "z" || !(e.metaKey || e.ctrlKey) || busy) return;
      e.preventDefault();
      if (e.shiftKey) redo();
      else undo();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [undo, redo, busy]);

  return (
    <>
      <main>
        <Viewer
          {...current}
          label={t("3D view for retouching")}
          name={t("Now")}
          other={
            !tool && current.model === "refined"
              ? { ...baseModel(project)!, name: t("Uncorrected model"), side: "left" }
              : undefined
          }
          startAtHead
          hint={tool && t("Drag beside the model to turn the view, scroll to zoom, right-drag to move.")}
        >
          {(geometry) => (
            <Brush
              geometry={geometry}
              setting={setting}
              onReady={ready}
              onStroke={(touch) => useStore.setState((s) => ({ strokes: { done: [...s.strokes.done, touch], undone: [] } }))}
            />
          )}
        </Viewer>
      </main>
      <aside aria-label={t("Retouching")}>
        <section aria-label={t("Retouch by hand")}>
          <h2>{t("Retouch by hand")}</h2>
          <div className="tools" role="group" aria-label={t("Tool")}>
            {(Object.keys(TOOLS) as Tool[]).map((one) => (
              <button key={one} className="quiet" aria-pressed={tool === one} disabled={busy} onClick={() => setTool(one)}>
                {t(TOOLS[one].name)}
              </button>
            ))}
            <button className="quiet" aria-pressed={tool === null} onClick={() => setTool(null)}>
              {t("Look around")}
            </button>
          </div>
          <p className="hint">{tool ? t(TOOLS[tool].hint) : t("The mouse only moves the view.")}</p>
          {tool && (
            <>
              <label>
                <span>
                  {t("Size of the brush")} <small>{t("{n} mm across", { n: 2 * radius })}</small>
                </span>
                <input
                  type="range"
                  aria-label={t("Size of the brush")}
                  min={3}
                  max={40}
                  step={1}
                  value={radius}
                  onChange={(e) => setRadius(Number(e.target.value))}
                />
              </label>
              {tool === "move" ? (
                <p className="hint">
                  {t("Moves a spot by up to {n} mm. A larger brush can move it further.", { n: num(most, 1) })}
                </p>
              ) : (
                <label>
                  <span>
                    {t("Strength")} <small>{tool === "smooth" ? `${num(100 * amount)}%` : `${num(amount, 1)} mm`}</small>
                  </span>
                  <input
                    type="range"
                    aria-label={t("Strength")}
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={strength}
                    onChange={(e) => setStrength(Number(e.target.value))}
                  />
                </label>
              )}
            </>
          )}
          {busy ? (
            <Progress job={job} label={t("Retouching")} onCancel={() => cancel("refine")} />
          ) : (
            <>
              <div className="row">
                <button className="quiet" disabled={!done.length} onClick={undo}>{t("Undo")}</button>
                <button className="quiet" disabled={!undone.length} onClick={redo}>{t("Redo")}</button>
              </div>
              {done.length > 0 && (
                <>
                  <p className="warning">
                    {tn("previews", done.length)}
                  </p>
                  <div className="row">
                    <button onClick={() => void adjust({ touches: [...applied, ...done] })}>
                      {t("Apply to model")}
                    </button>
                    <button
                      className="quiet"
                      onClick={() => {
                        for (const _ of done) sculptor.current?.undo();
                        useStore.setState({ strokes: { done: [], undone: [] } });
                      }}
                    >
                      {t("Discard")}
                    </button>
                  </div>
                </>
              )}
            </>
          )}
          {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
        </section>
        {applied.length > 0 && <Applied touches={applied} locked={busy || done.length > 0} waiting={done.length > 0} />}
        <section>
          <button className="quiet" onClick={() => useStore.setState({ task: null })}>{t("Close")}</button>
        </section>
      </aside>
    </>
  );
}

function Applied({ touches, locked, waiting }: { touches: Touch[]; locked: boolean; waiting: boolean }) {
  const change = (next: Touch[]) => void adjust({ touches: next });
  return (
    <section aria-label={t("Made by hand")}>
      <h2>{t("Made by hand")}</h2>
      {waiting && <p className="hint">{t("Apply or discard the preview before you change these.")}</p>}
      <ol className="touches" reversed>
        {touches.toReversed().map((touch) => (
          <li key={touch.id}>
            <label className="check">
              <input
                type="checkbox"
                checked={touch.on}
                disabled={locked}
                onChange={(e) => change(touches.map((o) => (o.id === touch.id ? { ...touch, on: e.target.checked } : o)))}
              />
              {touchTitle(touch)}
            </label>
            <button
              className="link"
              aria-label={t("Remove {name}", { name: touchTitle(touch) })}
              disabled={locked}
              onClick={() => change(touches.filter((o) => o.id !== touch.id))}
            >
              {t("Remove")}
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
