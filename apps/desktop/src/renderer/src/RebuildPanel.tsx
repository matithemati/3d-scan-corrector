import type { Project, RebuildSettings } from "@scan/api-types";
import { useState } from "react";
import { fromEngine, num, t, type Text } from "../../i18n";
import { CloseUps } from "./CloseUps";
import { currentModel, type CurrentModel, paintable } from "./geometry";
import { mostCredits, needsPhotos, otherPhotos, photosOf } from "./parts";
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
type Source = RebuildSettings["hands"];
const SOURCES: { value: Source; name: Text }[] = [
  { value: "scan", name: "As scanned" },
  { value: "local", name: "Made on this computer, free" },
  { value: "meshy", name: "From Meshy, for credits" },
];
const SCANNED: RebuildSettings = { hair: 0, hair_from: "local", shoes: "scan", hands: "scan" };
const FIRST: RebuildSettings = { hair: 1, hair_from: "local", shoes: "local", hands: "local" };

function made(s: RebuildSettings): string {
  const parts: Text[] = [];
  if (s.hair) parts.push("hair");
  if (s.shoes !== "scan") parts.push("shoes");
  if (s.hands !== "scan") parts.push("hands");
  return parts.map((p) => t(p)).join(", ");
}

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
    <section aria-label={t("Hair, shoes and hands")} className={task === "rebuild" ? "shown" : ""}>
      <h2>{t("Hair, shoes and hands")}</h2>
      {busy ? (
        <Progress job={job!} label={t("Hair, shoes and hands")} onCancel={() => cancel("rebuild")} />
      ) : (
        <p className="hint">
          {rebuilt
            ? t("Made anew: {parts}.", { parts: made(rebuilt.settings) })
            : t("Optional. Makes the hair, shoes and hands anew, because scanners blur them.")}
        </p>
      )}
      {task !== "rebuild" && (
        <div className="row">
          <button className="quiet" onClick={open}>
            {rebuilt ? t("Show the new parts") : t("Improve hair, shoes and hands")}
          </button>
        </div>
      )}
    </section>
  );
}

export function RebuildStage({ project, current }: { project: Project; current: CurrentModel }) {
  const applied = project.rebuilt?.settings ?? SCANNED;
  // Someone who opens this for the first time most likely wants everything that is free.
  const [wanted, setWanted] = useState<RebuildSettings>(project.rebuilt?.settings ?? FIRST);
  const [agreed, setAgreed] = useState(false);
  const hasMeshyKey = useStore((s) => s.hasMeshyKey);
  const job = useStore((s) => s.jobs.rebuild);
  const adding = useStore((s) => [s.jobs.shoes, s.jobs.hands].some((j) => j?.state === "running" || j?.state === "queued"));
  const refining = useStore((s) => s.jobs.refine?.state === "running" || s.jobs.refine?.state === "queued");
  const matching = useMatching();
  const busy = useRebuilding();
  const usable = paintable(project, current.revision);
  const off = !made(wanted);
  const [sides, setSides] = useState(false); // that were corrected since the parts were made
  const asApplied = (Object.keys(SCANNED) as (keyof RebuildSettings)[]).every((k) => wanted[k] === applied[k]);
  const same = asApplied && !sides && !otherPhotos(wanted, project);
  const credits = mostCredits(wanted);
  const missing = needsPhotos(wanted, project) && usable.length === 0;
  const change = (part: Partial<RebuildSettings>) => {
    setWanted({ ...wanted, ...part });
    setAgreed(false); // a yes holds only for what it was given for
  };
  const { rebuilt, merged } = project;
  return (
    <>
      <main>
        <Viewer
          {...currentModel(project)!}
          label={t("3D view of hair, shoes and hands")}
          name={t("Now")}
          other={rebuilt ? { model: "merged", revision: merged!.revision, name: t("Scanned model"), side: "left" } : undefined}
          startAtHead
        />
      </main>
      <aside aria-label={t("Hair, shoes and hands")}>
        <section aria-label={t("Choose what to make anew")}>
          <h2>{t("Choose what to make anew")}</h2>
          <p className="hint">
            {t("Choose for each part whether it stays as scanned, is made on this computer, or comes from Meshy, a paid online service.")}
          </p>
          {missing && (
            <p className="warning">
              {photosOf(project, "person").length === 0
                ? t(wanted.hair > 0 ? "Add photos of the person first." : "Add photos of this part alone below, or photos of the person.")
                : t("No photo is matched well enough yet. Match the photos first.")}
            </p>
          )}
          <fieldset disabled={busy}>
            <label>
              {t("Hair")}
              <select value={wanted.hair} onChange={(e) => change({ hair: Number(e.target.value) })}>
                {HAIR.map((h) => (
                  <option key={h.value} value={h.value}>
                    {t(h.name)}
                  </option>
                ))}
              </select>
            </label>
            {wanted.hair > 0 && (
              <label>
                {t("Strands of the hair")}
                <select
                  value={wanted.hair_from}
                  onChange={(e) => change({ hair_from: e.target.value as RebuildSettings["hair_from"] })}
                >
                  {SOURCES.slice(1).map((o) => (
                    <option key={o.value} value={o.value}>
                      {t(o.name)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {(["shoes", "hands"] as const).map((part) => (
              <div key={part} className="stack">
                <label>
                  {t(part === "shoes" ? "Shoes" : "Hands")}
                  <select value={wanted[part]} onChange={(e) => change({ [part]: e.target.value as Source })}>
                    {SOURCES.map((o) => (
                      <option key={o.value} value={o.value}>
                        {t(o.name)}
                      </option>
                    ))}
                  </select>
                </label>
                {wanted[part] !== "scan" && (
                  <CloseUps
                    of={part}
                    project={project}
                    disabled={busy}
                    onAdd={() => setAgreed(false)} // the yes was for the photos that were there
                    onSide={() => {
                      setSides(true);
                      setAgreed(false);
                    }}
                  />
                )}
              </div>
            ))}
            <p className="hint">
              {t("New hands keep the pose and size of the scanned ones. A hand in a pocket or behind the body stays as scanned.")}
            </p>
            {credits > 0 && (
              <div role="group" className="stack" aria-label={t("Sending to Meshy")}>
                <p className="warning">
                  {t("Cut-outs of these parts leave this computer and go to Meshy. For hair that is the whole head with the face. Unless you object to it at Meshy, they may use what you send to train their models. The person in the photos has to agree.")}
                </p>
                <p className="hint">
                  {t("Costs up to {credits} credits. A part that was paid for is kept in the project and is free when made again.", { credits: num(credits) })}
                </p>
                {hasMeshyKey ? (
                  <label className="check">
                    <input type="checkbox" checked={agreed} onChange={(e) => setAgreed(e.target.checked)} />
                    <span>{t("Send the cut-outs to Meshy this time")}</span>
                  </label>
                ) : (
                  <button type="button" onClick={() => useStore.setState({ settingsOpen: true })}>
                    {t("Add your Meshy key")}
                  </button>
                )}
              </div>
            )}
          </fieldset>
          {busy ? (
            <Progress job={job!} label={t("Hair, shoes and hands")} onCancel={() => cancel("rebuild")} />
          ) : (
            <div className="row">
              <button
                disabled={same || missing || adding || matching || refining || (credits > 0 && !(agreed && hasMeshyKey))}
                onClick={() => {
                  setAgreed(false);
                  setSides(false);
                  void rebuild(wanted, credits > 0 && agreed);
                }}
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
          <p className="hint">{t("Takes a few minutes. Your corrections are kept and applied to the new shape.")}</p>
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
            {rebuilt.credits > 0 && (
              <dl>
                <dt>{t("Credits used at Meshy")}</dt>
                <dd>{num(rebuilt.credits)}</dd>
              </dl>
            )}
            {rebuilt.settings.shoes !== "scan" && (
              <p className="hint">
                {t("What no photo shows of the shoes is taken from the other shoe or from an ordinary one. Photos of the shoes alone give more detail.")}
              </p>
            )}
          </section>
        )}
      </aside>
    </>
  );
}
