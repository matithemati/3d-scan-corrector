import type { Project, RebuildSettings } from "@scan/api-types";
import { useState } from "react";
import { fromEngine, num, t, type Text } from "../../i18n";
import { currentModel, type CurrentModel, paintable } from "./geometry";
import { useMatching } from "./Photos";
import { Progress } from "./Progress";
import { cancel, rebuild, useStore } from "./store";
import { Viewer } from "./Viewer";

const HAIR: { value: number; name: Text }[] = [
  { value: 0, name: "As scanned" },
  { value: 0.6, name: "Fine strands" },
  { value: 1, name: "Clear strands" },
  { value: 1.6, name: "Deep strands, for miniatures" },
];
const SCANNED: RebuildSettings = { hair: 0, shoes: false };

export function useRebuilding() {
  const job = useStore((s) => s.jobs.rebuild);
  return job?.state === "running" || job?.state === "queued";
}

/** Sidebar entry. */
export function RebuildCard({ project }: { project: Project }) {
  const task = useStore((s) => s.task);
  const job = useStore((s) => s.jobs.rebuild);
  const busy = useRebuilding();
  const { rebuilt } = project;
  const open = () =>
    useStore.setState((s) => ({ shown: "merged", task: "rebuild", look: s.look === "photo" ? "clay" : s.look }));
  return (
    <section aria-label={t("Hair and shoes")} className={task === "rebuild" ? "shown" : ""}>
      <h2>{t("Hair and shoes")}</h2>
      {busy ? (
        <Progress job={job!} label={t("Hair and shoes")} onCancel={() => cancel("rebuild")} />
      ) : (
        <p className="hint">
          {!rebuilt
            ? t("Optional. Gives the hair strands and makes the shoes anew, as in your photos.")
            : rebuilt.settings.hair && rebuilt.settings.shoes
              ? t("Hair and shoes are made from your photos.")
              : rebuilt.settings.hair
                ? t("The hair is made from your photos.")
                : t("The shoes are made from your photos.")}
        </p>
      )}
      {task !== "rebuild" && (
        <div className="row">
          <button className="quiet" onClick={open}>
            {rebuilt ? t("Show hair and shoes") : t("Improve hair and shoes")}
          </button>
        </div>
      )}
    </section>
  );
}

export function RebuildStage({ project, current }: { project: Project; current: CurrentModel }) {
  const applied = project.rebuilt?.settings ?? SCANNED;
  // Someone who opens this for the first time most likely wants both.
  const [wanted, setWanted] = useState<RebuildSettings>(project.rebuilt?.settings ?? { hair: 1, shoes: true });
  const job = useStore((s) => s.jobs.rebuild);
  const refining = useStore((s) => s.jobs.refine?.state === "running" || s.jobs.refine?.state === "queued");
  const matching = useMatching();
  const busy = useRebuilding();
  const usable = paintable(project, current.revision);
  const off = !wanted.hair && !wanted.shoes;
  const same = wanted.hair === applied.hair && wanted.shoes === applied.shoes;
  const { rebuilt, merged } = project;
  return (
    <>
      <main>
        <Viewer
          {...currentModel(project)!}
          label={t("3D view of hair and shoes")}
          name={t("Now")}
          other={rebuilt ? { model: "merged", revision: merged!.revision, name: t("Scanned model"), side: "left" } : undefined}
          startAtHead
        />
      </main>
      <aside aria-label={t("Hair and shoes")}>
        <section aria-label={t("Hair and shoes from the photos")}>
          <h2>{t("Hair and shoes from the photos")}</h2>
          <p className="hint">
            {t("Scanners blur hair and shoes. This computer reads their details from your photos and shapes them on the model. Nothing is sent anywhere.")}
          </p>
          {usable.length === 0 && (
            <p className="warning">
              {project.photos.length === 0
                ? t("Add photos of the person first.")
                : t("No photo is matched well enough yet. Match the photos first.")}
            </p>
          )}
          <fieldset disabled={busy}>
            <label>
              {t("Hair")}
              <select value={wanted.hair} onChange={(e) => setWanted({ ...wanted, hair: Number(e.target.value) })}>
                {HAIR.map((h) => (
                  <option key={h.value} value={h.value}>
                    {t(h.name)}
                  </option>
                ))}
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={wanted.shoes}
                onChange={(e) => setWanted({ ...wanted, shoes: e.target.checked })}
              />
              <span>
                {t("Make the shoes anew")}
                <small>{t("Replaces the scanned shoes with ones built from the photos. The trousers stay.")}</small>
              </span>
            </label>
          </fieldset>
          {busy ? (
            <Progress job={job!} label={t("Hair and shoes")} onCancel={() => cancel("rebuild")} />
          ) : (
            <div className="row">
              <button
                disabled={same || (!off && usable.length === 0) || matching || refining}
                onClick={() => void rebuild(wanted)}
              >
                {off && rebuilt ? t("Return to the scan") : t("Apply")}
              </button>
              <button className="quiet" onClick={() => useStore.setState({ task: null })}>
                {t("Close")}
              </button>
            </div>
          )}
          {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
          {job?.state === "succeeded" &&
            job.notes.map((n) => (
              <p key={n} className="warning">
                {fromEngine(n)}
              </p>
            ))}
          <p className="hint">{t("Takes about a minute or two. Your corrections are kept and applied to the new shape.")}</p>
        </section>
        {rebuilt && !busy && (
          <section aria-label={t("Result")}>
            <h2>{t("Result")}</h2>
            {rebuilt.hair_seen !== null && (
              <dl>
                <dt>{t("Hair in the photos")}</dt>
                <dd>{num(100 * rebuilt.hair_seen)}%</dd>
              </dl>
            )}
            {rebuilt.hair_seen !== null && (
              <p className="hint">{t("Where no photo shows the hair, its strands go on from their surroundings.")}</p>
            )}
            {rebuilt.settings.shoes && (
              <p className="hint">
                {t("What no photo shows of the shoes is taken from the other shoe or from an ordinary one. Sharp close-ups of the shoes give more detail.")}
              </p>
            )}
          </section>
        )}
      </aside>
    </>
  );
}
