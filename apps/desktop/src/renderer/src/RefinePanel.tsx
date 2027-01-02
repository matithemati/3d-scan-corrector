import type { Fix, Project, RefinePass } from "@scan/api-types";
import { useState } from "react";
import { fromEngine, num, t, tn } from "../../i18n";
import { baseModel, currentModel } from "./geometry";
import { photosOf } from "./parts";
import { ANGLES, useMatching } from "./Photos";
import { Progress } from "./Progress";
import { useRebuilding } from "./RebuildPanel";
import { amountOf, changesText, madeHere, money, mostMm, passSummary, possible, single, title, wantedMm, whyOff } from "./refinement";
import { MODELS } from "./Settings";
import { adjust, cancel, changeClaude, refine, useStore } from "./store";
import { useLoaded, Viewer } from "./Viewer";

export function useRefining() {
  const job = useStore((s) => s.jobs.refine);
  return job?.state === "running" || job?.state === "queued";
}

/** Sidebar entry. */
export function RefineCard({ project }: { project: Project }) {
  const { task, jobs } = useStore();
  // Both are about the shape, which the colours of the photos hide.
  const open = (task: "refine" | "mark" | "retouch") =>
    useStore.setState((s) => ({ shown: "merged", task, look: s.look === "photo" ? "clay" : s.look }));
  const busy = useRefining();
  const changes = changesText(project);
  const tried = Boolean(project.refined?.passes.length);
  return (
    <section aria-label={t("Corrections")} className={task === "refine" || task === "mark" || task === "retouch" ? "shown" : ""}>
      <h2>{t("Corrections")}</h2>
      {busy ? (
        <Progress job={jobs.refine!} label={t("Corrections")} onCancel={() => cancel("refine")} />
      ) : (
        <p className="hint">
          {changes
            ? single(project)
              ? t("{changes} is part of the model.", { changes })
              : t("{changes} are part of the model.", { changes })
            : tried
              ? t("No correction is switched on.")
              : t("Claude compares the face with your photos and corrects its proportions.")}
        </p>
      )}
      <div className="row wrap">
        {task !== "refine" && (
          <button
            className={tried ? "quiet" : ""}
            onClick={() => open("refine")}
          >
            {tried ? t("Show corrections") : t("Refine with Claude")}
          </button>
        )}
        {task !== "mark" && (
          <button className="quiet" onClick={() => open("mark")}>
            {t("Mark with a pencil")}
          </button>
        )}
        {task !== "retouch" && (
          <button className="quiet" onClick={() => open("retouch")}>
            {t("Retouch by hand")}
          </button>
        )}
      </div>
    </section>
  );
}

export function RefineStage({ project }: { project: Project }) {
  const current = currentModel(project)!;
  const { refined } = project;
  const busy = useRefining();
  return (
    <>
      <main>
        <Viewer
          {...current}
          label={t("3D view of the corrected model")}
          name={t("Corrected")}
          other={
            current.model === "refined"
              ? { ...baseModel(project)!, name: t("Uncorrected model"), side: "left" }
              : undefined
          }
          startAtHead
        />
      </main>
      <aside aria-label={t("Refinement")}>
        <Start project={project} />
        {refined && refined.passes.length > 0 && (
          <section aria-label={t("History")}>
            <h2>{t("History")}</h2>
            {!busy && refined.stopped && <p className="hint">{fromEngine(refined.stopped)}</p>}
            <p className="hint">{t("Cost so far: {money}.", { money: money(refined.dollars) })}</p>
            {refined.passes.toReversed().map((p) => (
              <Pass key={p.number} pass={p} project={project} />
            ))}
          </section>
        )}
        <section>
          <button className="quiet" onClick={() => useStore.setState({ task: null })}>{t("Close")}</button>
        </section>
      </aside>
    </>
  );
}

function Start({ project }: { project: Project }) {
  const { client, hasKey, claude } = useStore();
  const job = useStore((s) => s.jobs.refine);
  const busy = useRefining();
  const matching = useMatching();
  const rebuilding = useRebuilding();
  const { model, passes, fallback } = claude;
  // The photos decide the price, so it is asked for again when their matches change.
  const matches = project.photos.map((p) => `${p.id} ${p.tags.angle} ${p.match?.merged_revision} ${p.match?.sure}`);
  const key = [currentModel(project)!.revision, model, passes, fallback, ...matches].join();
  const { value: cost, ready, error } = useLoaded(key, (signal) => client!.estimate(model, passes, fallback, false, signal));
  const photos = cost?.photos ?? 0;
  const settings = () => useStore.setState({ settingsOpen: true });
  return (
    <section aria-label={t("Refine with Claude")}>
      <h2>{t("Refine with Claude")}</h2>
      <p className="hint">
        {t("Claude says which parts of the face look different in the photos. Your computer measures how much, and keeps only what makes the model fit better. The expression stays as scanned.")}
      </p>
      {busy ? (
        <Progress job={job!} label={t("Refinement")} onCancel={() => cancel("refine")} />
      ) : (
        <>
          <label>
            {t("Passes, at most")}
            <select value={passes} onChange={(e) => changeClaude({ passes: Number(e.target.value) })}>
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>
          {error && <p className="error">{fromEngine(error)}</p>}
          {cost && photos === 0 && (
            <p className="warning">
              {photosOf(project, "person").length === 0
                ? t("Add photos of the person first.")
                : t("No photo is matched well enough yet. Match the photos first.")}
            </p>
          )}
          {cost && photos > 0 && (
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
          )}
          {photos > 0 && (
            <p className="hint">
              {tn("sent", photos)}
              {model === "claude-opus-5-6" && ` ${t("With this model Anthropic keeps them for 30 days.")}`}
            </p>
          )}
          {hasKey === false && (
            <div className="row">
              <button onClick={settings}>{t("Add your API key")}</button>
            </div>
          )}
          {hasKey && (
            <div className="row">
              <button
                disabled={!ready || photos === 0 || matching || rebuilding}
                onClick={() => void refine(Math.ceil(cost!.most_dollars * 100) / 100)}
              >
                {project.refined?.passes.length ? t("Refine further") : t("Start")}
              </button>
            </div>
          )}
        </>
      )}
      {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
      {job?.state === "succeeded" &&
        job.notes.map((n) => (
          <p key={n} className="warning">
            {fromEngine(n)}
          </p>
        ))}
    </section>
  );
}

export function Pass({ pass, project }: { pass: RefinePass; project: Project }) {
  const busy = [useRefining(), useRebuilding()].some(Boolean);
  const later = project.refined!.passes.filter((p) => p.number >= pass.number).flatMap((p) => p.fixes).filter((f) => f.on);
  const by = Object.entries(MODELS).find(([id]) => pass.model.startsWith(id))?.[1].name ?? pass.model;
  return (
    <div className="pass" role="group" aria-label={t("Pass {n}", { n: pass.number })}>
      <h3>
        {pass.marked ? t("Pass {n}, marked place", { n: pass.number }) : t("Pass {n}", { n: pass.number })}{" "}
        {!madeHere(pass) && <small>{`${by}, ${money(pass.dollars)}`}</small>}
      </h3>
      {pass.wish && <p className="hint">{t("You wrote: “{wish}”", { wish: pass.wish })}</p>}
      <p className="hint">
        {passSummary(pass)}
        {pass.verdict_reason && ` “${pass.verdict_reason}”`}
      </p>
      {pass.fixes.map((f) => (
        <Correction key={f.id} fix={f} project={project} />
      ))}
      {later.length > 0 && (
        <button
          className="link"
          disabled={busy}
          onClick={() => void adjust({ fixes: Object.fromEntries(later.map((f) => [f.id, { on: false, mm: f.user_mm }])) })}
        >
          {t("Go back to before this pass")}
        </button>
      )}
      {pass.scores.length > 0 && (
        <details>
          <summary>{t("Claude's impression before this pass")}</summary>
          <dl>
            {pass.scores.map((s) => (
              <div key={s.region} className="score">
                <dt>{s.region === "area" ? t("marked place") : t(s.region as "overall")}</dt>
                <dd>
                  {t("{n} of 10", { n: s.score })} <small>{s.note}</small>
                </dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </div>
  );
}

function Correction({ fix, project }: { fix: Fix; project: Project }) {
  const busy = [useRefining(), useRebuilding()].some(Boolean);
  const photo = project.photos.find((p) => p.id === fix.photo);
  const off = whyOff(fix);
  return (
    <div className="correction">
      <label className="check">
        <input
          type="checkbox"
          checked={fix.on}
          disabled={busy || !possible(fix)}
          onChange={(e) => {
            const on = e.target.checked;
            void adjust({ fixes: { [fix.id]: { on, mm: on && fix.mm === 0 ? wantedMm(fix) : fix.user_mm } } });
          }}
        />
        <span>
          {title(fix)}
          <small>
            {fix.reason}
            {photo && ` ${t("Seen in: {angle}.", { angle: t(ANGLES[photo.tags.angle]).toLowerCase() })}`}
          </small>
          {off ? <small>{off}</small> : fix.on && !fix.measured && fix.change !== "even" && <small>{t("Can't be confirmed by measuring.")}</small>}
        </span>
      </label>
      {fix.on && <Strength key={project.refined!.revision} fix={fix} busy={busy} />}
    </div>
  );
}

/** The model only changes when the slider is let go, because that takes a few seconds. */
function Strength({ fix, busy }: { fix: Fix; busy: boolean }) {
  const now = amountOf(fix);
  const [mm, setMm] = useState(now);
  const set = async (value: number | null) => {
    if (!(await adjust({ fixes: { [fix.id]: { on: true, mm: value } } }))) setMm(now);
  };
  const done = () => mm !== now && !busy && void set(mm);
  return (
    <div className="strength">
      <input
        type="range"
        aria-label={t("Strength of {name}", { name: title(fix) })}
        aria-valuetext={`${num(mm, 1)} mm`}
        min={0.1}
        max={mostMm(fix)}
        step={0.1}
        value={mm}
        disabled={busy}
        onChange={(e) => setMm(Number(e.target.value))}
        onPointerUp={done}
        onKeyUp={done}
        onBlur={done}
      />
      <small>{num(mm, 1)} mm</small>
      {fix.user_mm !== null && fix.mm > 0 && (
        <button className="link" disabled={busy} onClick={() => void set(null)}>
          {t("Back to {n} mm, as measured", { n: num(fix.mm, 1) })}
        </button>
      )}
    </div>
  );
}
