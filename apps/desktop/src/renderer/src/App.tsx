import type { Project, Role, Scan, ScanSettings } from "@scan/api-types";
import { useEffect, useMemo, useState } from "react";
import { fromEngine, t, type Text } from "../../i18n";
import { ColourCard, ColourStage } from "./ColourPanel";
import { ExportStage } from "./ExportPanel";
import { baseModel, currentModel, previewRotation } from "./geometry";
import { MergeCard, MergedStage, PinStage } from "./MergePanel";
import { MarkStage } from "./MarkPanel";
import { Photos } from "./Photos";
import { PhotoStage } from "./PhotoStage";
import { Progress } from "./Progress";
import { RebuildCard, RebuildStage } from "./RebuildPanel";
import { RefineCard, RefineStage } from "./RefinePanel";
import { RetouchStage } from "./RetouchPanel";
import { ScanPanel } from "./ScanPanel";
import { Settings } from "./Settings";
import { cancel, connect, importScan, openProject, useStore } from "./store";
import { Viewer } from "./Viewer";

export function App() {
  // Listens to everything, so that a change of the language draws the whole page again.
  const { client, engineError, project, problem, settingsOpen } = useStore();
  useEffect(() => void connect(), []);
  return (
    <div className="app">
      <header>
        <h1>{project ? project.name : "3D Scan Corrector"}</h1>
        {project && (
          <nav>
            <button className="quiet" onClick={() => void openProject(true)}>{t("New project")}</button>
            <button className="quiet" onClick={() => void openProject(false)}>{t("Open project")}</button>
          </nav>
        )}
        <p className={`status ${engineError ? "error" : ""}`} role="status">
          {engineError ? t("Engine failed to start") : client ? t("Engine ready") : t("Starting the 3D engine…")}
        </p>
        <button className="quiet" disabled={!client} onClick={() => useStore.setState({ settingsOpen: true })}>
          {t("Settings")}
        </button>
      </header>
      {settingsOpen && <Settings />}
      {(engineError ?? problem) && (
        <p className="banner error" role="alert">
          {fromEngine(engineError ?? problem ?? "")}
        </p>
      )}
      {project ? <Workspace /> : <Start ready={client !== null} />}
    </div>
  );
}

function Start({ ready }: { ready: boolean }) {
  return (
    <main className="start">
      <h2>{t("Start with a project")}</h2>
      <p className="hint">
        {t("A project keeps copies of your scans and photos in one folder on this computer. The original files are never changed.")}
      </p>
      <div className="row">
        <button disabled={!ready} onClick={() => void openProject(true)}>{t("New project")}</button>
        <button className="quiet" disabled={!ready} onClick={() => void openProject(false)}>{t("Open project")}</button>
      </div>
    </main>
  );
}

function Workspace() {
  const project = useStore((s) => s.project)!;
  return (
    <div className="workspace">
      <aside aria-label={t("Project files")}>
        <ScanCard role="body" label="Body scan" hint="The full-body STL" scan={project.body} />
        <ScanCard role="face" label="Face scan" hint="The higher-detail STL of the head" scan={project.face} />
        <MergeCard project={project} />
        <Photos />
        {project.merged && <RebuildCard project={project} />}
        {project.merged && <RefineCard project={project} />}
        {project.merged && <ColourCard project={project} />}
      </aside>
      <Stage project={project} />
    </div>
  );
}

/** What is shown next to the project files. A new revision starts from a fresh state. */
function Stage({ project }: { project: Project }) {
  const { shown, task, photo: id } = useStore();
  const photo = project.photos.find((p) => p.id === id);
  const current = currentModel(project);
  if (task === "pins" && project.body && project.face)
    return <PinStage key={`${project.body.revision} ${project.face.revision}`} project={project} />;
  if (task === "photo" && photo && current)
    return <PhotoStage key={`${photo.id} ${current.revision}`} photo={photo} current={current} />;
  if (task === "export" && project.merged && current)
    return <ExportStage key={current.revision} project={project} merged={project.merged} />;
  // Not tied to a revision, so that the choice stays when the model has been made anew.
  if (task === "rebuild" && project.merged && current)
    return <RebuildStage key={project.merged.revision} project={project} current={current} />;
  if (task === "refine" && project.merged && current)
    return <RefineStage key={project.merged.revision} project={project} />;
  if (task === "mark" && project.merged && current)
    return <MarkStage key={project.merged.revision} project={project} current={current} />;
  if (task === "colours" && project.merged && current)
    return <ColourStage key={current.revision} project={project} current={current} />;
  if (task === "retouch" && project.merged && current)
    return <RetouchStage key={baseModel(project)!.revision} project={project} />;
  if (shown === "merged" && project.merged) return <MergedStage key={project.merged.revision} merged={project.merged} />;
  const scan = shown === "merged" ? project.body : project[shown];
  if (scan) return <ScanStage key={`${scan.role} ${scan.revision}`} scan={scan} />;
  return (
    <main className="empty">
      <p className="hint">
        {shown === "face" ? t("Add the face scan to see it here.") : t("Add the body scan to see it here.")}
      </p>
    </main>
  );
}

function ScanStage({ scan }: { scan: Scan }) {
  const [draft, setDraft] = useState<ScanSettings>(scan.settings);
  const rotation = useMemo(() => previewRotation(scan.settings, draft), [scan.settings, draft]);
  return (
    <>
      <main>
        <Viewer model={scan.role} revision={scan.revision} rotation={rotation} />
      </main>
      <ScanPanel scan={scan} draft={draft} onDraft={setDraft} />
    </>
  );
}

function ScanCard(props: { role: Role; label: Text; hint: Text; scan: Scan | null }) {
  const { role, scan } = props;
  const [label, hint] = [t(props.label), t(props.hint)];
  const shown = useStore((s) => s.shown === role && !s.task);
  const job = useStore((s) => s.jobs[role]);
  const busy = job?.state === "running" || job?.state === "queued";
  return (
    <section aria-label={label} className={shown && scan ? "shown" : ""}>
      <h2>{label}</h2>
      <p className="hint">{scan?.source_name ?? hint}</p>
      {busy && <Progress job={job} label={label} onCancel={() => cancel(role)} />}
      {job?.state === "failed" && <p className="error">{fromEngine(job.error ?? "")}</p>}
      {!busy && (
        <div className="row">
          {scan && !shown && <button className="quiet" onClick={() => useStore.setState({ shown: role, task: null })}>{t("Show")}</button>}
          <button className={scan ? "quiet" : ""} onClick={() => void importScan(role)}>
            {scan ? t("Replace") : t("Choose STL")}
          </button>
        </div>
      )}
    </section>
  );
}
