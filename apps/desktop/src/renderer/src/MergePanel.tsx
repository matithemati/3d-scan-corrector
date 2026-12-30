import type { MergedModel, Pin, PinName, Project } from "@scan/api-types";
import { useMemo, useState } from "react";
import { fromEngine, num, t, type Text } from "../../i18n";
import { outOfDate } from "./geometry";
import { Progress } from "./Progress";
import { cancel, mergeScans, useStore } from "./store";
import type { Point } from "./looks";
import { Viewer } from "./Viewer";

export function useMerging() {
  const job = useStore((s) => s.jobs.merged);
  return job?.state === "running" || job?.state === "queued";
}

/** Sidebar entry: starts the merge, shows its progress and what to do if it fails. */
export function MergeCard({ project }: { project: Project }) {
  const { shown, task, jobs } = useStore();
  const { merged } = project;
  const ready = project.body && project.face;
  const job = jobs.merged;
  const busy = useMerging();
  const stale = merged && outOfDate(merged, project);
  const importing = [jobs.body, jobs.face].some((j) => j?.state === "running" || j?.state === "queued");
  const refined = project.refined?.passes.length || project.refined?.touches.length;
  const rebuilt = Boolean(project.rebuilt);
  const again = () => void mergeScans(merged?.settings.seam_offset_mm ?? 0, stale ? null : (merged?.settings.pins ?? null));
  return (
    <section aria-label={t("Merged model")} className={merged && shown === "merged" && !task ? "shown" : ""}>
      <h2>{t("Merged model")}</h2>
      {!stale && !busy && (
        <p className="hint">
          {merged
            ? t("The face scan joined to the body scan.")
            : ready
              ? t("Puts the detailed face onto the body and repairs the result.")
              : t("Needs both the body and the face scan.")}
        </p>
      )}
      {stale && !busy && <p className="warning">{t("The scans have changed since this was made.")}</p>}
      {stale && !busy && refined && <p className="warning">{t("Merging again removes all corrections and changes made by hand.")}</p>}
      {stale && !busy && rebuilt && <p className="warning">{t("Merging again returns hair, shoes and hands to how they were scanned.")}</p>}
      {busy && <Progress job={job!} label={t("Merged model")} onCancel={() => cancel("merged")} />}
      {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
      {!busy && !task && (merged || ready) && (
        <div className="row">
          {merged && shown !== "merged" && (
            <button className="quiet" onClick={() => useStore.setState({ shown: "merged" })}>{t("Show")}</button>
          )}
          {merged && (
            <button className={stale ? "quiet" : ""} onClick={() => useStore.setState({ shown: "merged", task: "export" })}>
              {t("Export")}
            </button>
          )}
          {ready && (!merged || stale) && (
            <button disabled={importing} onClick={again}>
              {merged ? t("Merge again") : t("Merge scans")}
            </button>
          )}
          {ready && job?.state === "failed" && (
            <button className="quiet" onClick={() => useStore.setState({ task: "pins" })}>{t("Place pins")}</button>
          )}
        </div>
      )}
    </section>
  );
}

export function MergedStage({ merged }: { merged: MergedModel }) {
  const look = useStore((s) => s.look);
  const seam = useMemo(() => ({ line: merged.seam, centre: merged.head }), [merged]);
  const [offset, setOffset] = useState(merged.settings.seam_offset_mm);
  const busy = useMerging();
  const refined = useStore((s) => Boolean(s.project?.refined?.passes.length || s.project?.refined?.touches.length));
  const fit = merged.fit_mm;
  const poor = fit > 0.8 || merged.fit_most_mm > 3;
  return (
    <>
      <main>
        <Viewer
          model="merged"
          revision={merged.revision}
          label={t("3D view of the merged model")}
          name={t("Merged model")}
          seam={seam}
          other={{ model: "before", revision: merged.revision, name: t("Body scan"), side: "left" }}
          startAtHead
        />
      </main>
      <aside aria-label={t("Merge details")}>
        <section aria-label={t("Seam")}>
          <h2>{t("Seam")}</h2>
          <p className="hint">
            {t("Look closely around the edge of the face. The surface should continue without a visible line or step.")}
          </p>
          <label className="check">
            <input
              type="checkbox"
              checked={look === "seam"}
              onChange={(e) => useStore.setState({ look: e.target.checked ? "seam" : "clay" })}
            />
            {t("Show where the two scans meet")}
          </label>
          <label>
            {t("Area taken from the face scan")}
            <input
              type="range"
              min={-15}
              max={10}
              step={1}
              value={offset}
              disabled={busy}
              onChange={(e) => setOffset(Number(e.target.value))}
            />
          </label>
          <p className="hint">
            {offset === 0
              ? t("Standard: from the forehead to under the chin, in front of the ears.")
              : offset > 0
                ? t("{n} mm further out than standard, where the scans allow it.", { n: offset })
                : t("{n} mm further in than standard, where the scans allow it.", { n: -offset })}
          </p>
          {offset !== merged.settings.seam_offset_mm && refined && (
            <p className="warning">{t("Merging again removes all corrections and changes made by hand.")}</p>
          )}
          {offset !== merged.settings.seam_offset_mm && (
            <div className="row">
              <button disabled={busy} onClick={() => void mergeScans(offset, merged.settings.pins ?? null)}>
                {t("Merge again")}
              </button>
              <button className="quiet" disabled={busy} onClick={() => setOffset(merged.settings.seam_offset_mm)}>
                {t("Discard")}
              </button>
            </div>
          )}
        </section>
        <section aria-label={t("Fit")}>
          <h2>{t("Fit")}</h2>
          <p className={poor ? "warning" : "hint"}>
            {poor
              ? t("The two faces differ noticeably. If the face looks tilted or shifted, place the pins by hand.")
              : t("The two faces match well.")}
          </p>
          <dl>
            <dt>{t("Typical difference")}</dt>
            <dd>{num(fit, 2)} mm</dd>
            <dt>{t("Most of the face")}</dt>
            <dd>{t("within {n} mm", { n: num(merged.fit_most_mm, 2) })}</dd>
            <dt>{t("Step at the seam")}</dt>
            <dd>
              {num(merged.seam_step_mm, 2)} mm <small>{t("before blending")}</small>
            </dd>
            {Math.abs(merged.face_scale - 1) > 0.001 && (
              <>
                <dt>{t("Face scan resized")}</dt>
                <dd>{t("to {n}%", { n: num(100 * merged.face_scale, 1) })}</dd>
              </>
            )}
            <dt>{t("Lined up")}</dt>
            <dd>{merged.settings.pins ? t("with your pins") : t("automatically")}</dd>
          </dl>
          <button className="quiet" disabled={busy} onClick={() => useStore.setState({ task: "pins" })}>
            {merged.settings.pins ? t("Change pins") : t("Place pins by hand")}
          </button>
        </section>
        <section aria-label={t("Result")}>
          <h2>{t("Result")}</h2>
          <p className="hint">{t("One closed surface without crossings, ready for printing.")}</p>
          <dl>
            <dt>{t("Height")}</dt>
            <dd>{num(merged.size[1] / 10, 1)} cm</dd>
            <dt>{t("Triangles")}</dt>
            <dd>{num(merged.triangles)}</dd>
            <dt>{t("Holes closed")}</dt>
            <dd>{num(merged.holes_filled)}</dd>
            <dt>{t("Crossing triangles fixed")}</dt>
            <dd>{num(merged.crossings_fixed)}</dd>
          </dl>
        </section>
      </aside>
    </>
  );
}

const PINS: { name: PinName; label: Text; colour: string; optional?: true }[] = [
  { name: "eye_right", label: "Right eye, outer corner", colour: "#ff6f59" },
  { name: "eye_left", label: "Left eye, outer corner", colour: "#4db6ff" },
  { name: "nose", label: "Tip of the nose", colour: "#ffd23f" },
  { name: "chin", label: "Lowest point of the chin", colour: "#5fd38d" },
  { name: "mouth_right", label: "Right corner of the mouth", colour: "#ff9de2", optional: true },
  { name: "mouth_left", label: "Left corner of the mouth", colour: "#b79bff", optional: true },
];
type Side = "face" | "body";
type Placed = Partial<Record<PinName, Partial<Record<Side, Point>>>>;

export function PinStage({ project }: { project: Project }) {
  const { body, face, merged } = project;
  const [placed, setPlaced] = useState<Placed>(() => {
    // Earlier pins only fit the scans they were placed on.
    const pins = merged && !outOfDate(merged, project) ? (merged.settings.pins ?? []) : [];
    return Object.fromEntries(pins.map((p) => [p.name, { face: p.face, body: p.body }]));
  });
  const [chosen, setChosen] = useState<PinName | null>(null);
  const busy = useMerging();
  if (!body || !face) return null;

  const done = (name: PinName) => Boolean(placed[name]?.face && placed[name]?.body);
  const active = chosen ?? PINS.find((p) => !done(p.name))?.name ?? null;
  const pins: Pin[] = PINS.filter((p) => done(p.name)).map(({ name }) => ({
    name,
    face: placed[name]!.face!,
    body: placed[name]!.body!,
  }));
  const complete = PINS.every((p) => p.optional || done(p.name));

  function pick(side: Side, at: Point) {
    if (!active || busy) return;
    const pair = { ...placed[active], [side]: at };
    setPlaced({ ...placed, [active]: pair });
    // Stay on this pin until it is on both scans, then move to the next open one.
    setChosen(pair.face && pair.body ? null : active);
  }
  const view = (side: Side, revision: string, label: string) => (
    <Viewer
      model={side}
      revision={revision}
      label={label}
      startAtHead
      onPick={(at) => pick(side, at)}
      pins={PINS.flatMap((p) => {
        const at = placed[p.name]?.[side];
        return at ? [{ at, colour: p.colour }] : [];
      })}
    />
  );

  return (
    <>
      <main className="pair-of-views">
        {view("face", face.revision, t("Face scan"))}
        {view("body", body.revision, t("Body scan"))}
      </main>
      <aside aria-label={t("Pins")}>
        <section>
          <h2>{t("Match the two scans")}</h2>
          <p className="hint">
            {t("Click the same spot on both scans: the face scan on the left, the body scan on the right. A few millimetres off is fine, the app refines the fit. Right and left are the person's own.")}
          </p>
          <ol className="pins">
            {PINS.map((p) => (
              <li key={p.name}>
                <button
                  className="link"
                  aria-current={active === p.name ? "step" : undefined}
                  onClick={() => setChosen(p.name)}
                >
                  <i style={{ background: p.colour }} />
                  {t(p.label)}
                </button>
                <small>{done(p.name) ? t("Done") : active === p.name ? t("Click on both") : p.optional ? t("Optional") : ""}</small>
              </li>
            ))}
          </ol>
          <div className="row">
            <button
              disabled={!complete || busy}
              onClick={() => void mergeScans(merged?.settings.seam_offset_mm ?? 0, pins)}
            >
              {t("Merge with pins")}
            </button>
            <button className="quiet" disabled={busy} onClick={() => useStore.setState({ task: null })}>
              {t("Close")}
            </button>
          </div>
          {merged?.settings.pins && (
            <button className="link" disabled={busy} onClick={() => void mergeScans(merged.settings.seam_offset_mm, null)}>
              {t("Go back to automatic matching")}
            </button>
          )}
        </section>
      </aside>
    </>
  );
}
