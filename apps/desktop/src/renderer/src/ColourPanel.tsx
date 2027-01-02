import type { Project } from "@scan/api-types";
import { useEffect, useState } from "react";
import { fromEngine, num, t } from "../../i18n";
import { type CurrentModel, currentTexture, paintable } from "./geometry";
import { photosOf } from "./parts";
import { ANGLES } from "./Photos";
import { Progress } from "./Progress";
import { cancel, paintModel, useStore } from "./store";
import { Viewer } from "./Viewer";

function usePainting() {
  const job = useStore((s) => s.jobs.paint);
  return { job, busy: job?.state === "running" || job?.state === "queued" };
}

/** Sidebar entry. */
export function ColourCard({ project }: { project: Project }) {
  const task = useStore((s) => s.task);
  const { job, busy } = usePainting();
  const texture = currentTexture(project);
  const old = project.texture && !texture;
  const open = () => useStore.setState({ shown: "merged", task: "colours", ...(texture && { look: "photo" }) });
  return (
    <section aria-label={t("Colours")} className={task === "colours" ? "shown" : ""}>
      <h2>{t("Colours")}</h2>
      {busy ? (
        <Progress job={job!} label={t("Colours")} onCancel={() => cancel("paint")} />
      ) : old ? (
        <p className="warning">{t("The model or its photos have changed since it was coloured.")}</p>
      ) : (
        <p className="hint">
          {texture
            ? t("The model has the colours of your photos.")
            : t("Optional. Puts the colours of your photos onto the model.")}
        </p>
      )}
      {task !== "colours" && (
        <div className="row">
          <button className="quiet" onClick={open}>
            {texture ? t("Show colours") : t("Colour the model")}
          </button>
        </div>
      )}
    </section>
  );
}

export function ColourStage({ project, current }: { project: Project; current: CurrentModel }) {
  const texture = currentTexture(project);
  const usable = paintable(project, current.revision);
  // Photos that arrive later are used unless the user leaves them out.
  const [left, setLeft] = useState<string[]>(() =>
    texture ? usable.map((p) => p.id).filter((id) => !texture.photos.includes(id)) : [],
  );
  const chosen = usable.map((p) => p.id).filter((id) => !left.includes(id));
  const mark = useStore((s) => s.markFilled);
  const { job, busy } = usePainting();
  const back = usable.some((p) => p.tags.angle === "back");

  // The mark belongs to this step only.
  useEffect(() => () => useStore.setState({ markFilled: false }), []);

  return (
    <>
      <main>
        <Viewer {...current} label={t("3D view of the coloured model")} name={t("Now")} />
      </main>
      <aside aria-label={t("Colours")}>
        <section aria-label={t("Colours from the photos")}>
          <h2>{t("Colours from the photos")}</h2>
          <p className="hint">
            {t(
              "The light in the photos is evened out and their edges are blended. The shape doesn't change, and nothing leaves this computer.",
            )}
          </p>
          {project.texture && !texture && !busy && (
            <p className="warning">{t("The model or its photos have changed since it was coloured.")}</p>
          )}
          {usable.length === 0 ? (
            <p className="warning">
              {photosOf(project, "person").length === 0
                ? t("Add photos of the person first.")
                : t("No photo is matched well enough yet. Match the photos first.")}
            </p>
          ) : (
            <fieldset disabled={busy}>
              <legend>{t("Photos to use")}</legend>
              {usable.map((p) => (
                <label className="check" key={p.id}>
                  <input
                    type="checkbox"
                    checked={!left.includes(p.id)}
                    onChange={(e) => setLeft(e.target.checked ? left.filter((id) => id !== p.id) : [...left, p.id])}
                  />
                  <span>
                    {t(ANGLES[p.tags.angle])} <small>{p.source_name}</small>
                  </span>
                </label>
              ))}
              {usable.length < photosOf(project, "person").length && (
                <p className="hint">{t("Only photos that match the model well can be used.")}</p>
              )}
            </fieldset>
          )}
          {busy ? (
            <Progress job={job!} label={t("Colours")} onCancel={() => cancel("paint")} />
          ) : (
            <div className="row">
              <button
                className={texture ? "quiet" : ""}
                disabled={!chosen.length}
                onClick={() => void paintModel(chosen)}
              >
                {project.texture ? t("Create again") : t("Create colours")}
              </button>
              <button className="quiet" onClick={() => useStore.setState({ task: null })}>
                {t("Close")}
              </button>
            </div>
          )}
          {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
        </section>
        {texture && !busy && (
          <section aria-label={t("Result")}>
            <h2>{t("Result")}</h2>
            <dl>
              <dt>{t("Surface in the photos")}</dt>
              <dd>{num(100 - Math.round(100 * texture.filled))}%</dd>
              <dt>{t("Filled in")}</dt>
              <dd>{num(100 * texture.filled)}%</dd>
            </dl>
            <p className="hint">
              {back
                ? t("What no photo shows takes on the colours around it.")
                : t(
                    "What no photo shows takes on the colours around it. A photo from behind would show the back as it is.",
                  )}
            </p>
            <label className="check">
              <input
                type="checkbox"
                checked={mark}
                onChange={(e) => useStore.setState({ markFilled: e.target.checked, look: "photo" })}
              />
              {t("Mark what is filled in")}
            </label>
            <button onClick={() => useStore.setState({ task: "export" })}>{t("Export with colours")}</button>
          </section>
        )}
      </aside>
    </>
  );
}
