import type { ClaudeModel, ExportSettings, FixSetting, JobRequest, JobStatus, MarkedArea, PhotoPin, Pin, Project, RebuildSettings, Role, Subject, Touch } from "@scan/api-types";
import { create } from "zustand";
import { getLanguage, type Language, readLanguage, setLanguage } from "../../i18n";
import { EngineClient } from "./engine";
import type { Look } from "./looks";

type Shown = Role | "merged";
export type JobSlot = Shown | "export" | "photos" | "shoes" | "hands" | "match" | "refine" | "rebuild" | "paint" | `${Role}-check`;

interface State {
  client: EngineClient | null;
  engineError: string | null;
  project: Project | null;
  shown: Shown;
  task: "pins" | "export" | "photo" | "refine" | "mark" | "retouch" | "colours" | "rebuild" | null; // what the main area is used for instead of a scan
  photo: string | null; // which one
  look: Look;
  markFilled: boolean; // shows which colours no photo has
  language: Language;
  hasKey: boolean | null; // null until the engine has said so
  hasMeshyKey: boolean | null;
  settingsOpen: boolean;
  claude: ClaudeSettings;
  strokes: { done: Touch[]; undone: Touch[] }; // made by hand, but not applied to the model yet
  marks: MarkedArea["strokes"]; // made with the pencil, for the current model
  jobs: Partial<Record<JobSlot, JobStatus>>;
  problem: string | null;
}

/** Everything about Claude except the key, which only the engine handles. */
export interface ClaudeSettings {
  model: ClaudeModel;
  passes: number;
  fallback: boolean;
}

export function readSettings(text: string | null): ClaudeSettings {
  let from: Partial<ClaudeSettings> = {};
  try {
    from = (JSON.parse(text ?? "{}") as Partial<ClaudeSettings> | null) ?? {};
  } catch {
    // Start over with the usual settings.
  }
  const passes = Math.round(Number(from.passes));
  return {
    model: from.model === "claude-opus-5-6" ? from.model : "claude-sonnet-5-6",
    passes: passes >= 1 && passes <= 5 ? passes : 3,
    fallback: from.fallback !== false,
  };
}
const SETTINGS = "claude";
function savedSettings() {
  return readSettings(typeof localStorage === "undefined" ? null : localStorage.getItem(SETTINGS));
}

const LANGUAGE = "language";
setLanguage(readLanguage(typeof localStorage === "undefined" ? null : localStorage.getItem(LANGUAGE)));

export const useStore = create<State>(() => ({
  client: null,
  engineError: null,
  project: null,
  shown: "body",
  task: null,
  photo: null,
  look: "clay",
  markFilled: false,
  language: getLanguage(),
  hasKey: null,
  hasMeshyKey: null,
  settingsOpen: false,
  claude: savedSettings(),
  strokes: { done: [], undone: [] },
  marks: [],
  jobs: {},
  problem: null,
}));

const { getState: get, setState: set } = useStore;
const running = new Map<JobSlot, AbortController>();
const text = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function changeClaude(part: Partial<ClaudeSettings>): void {
  const claude = { ...get().claude, ...part };
  localStorage.setItem(SETTINGS, JSON.stringify(claude));
  set({ claude });
}

/** The whole page is drawn again, because `App` listens to the language. */
export function changeLanguage(language: Language): void {
  localStorage.setItem(LANGUAGE, language);
  setLanguage(language);
  showLanguage();
  set({ language });
}
function showLanguage(): void {
  document.documentElement.lang = getLanguage();
  void window.scan.setLanguage(getLanguage());
}

export async function connect(): Promise<void> {
  showLanguage();
  try {
    const client = new EngineClient(await window.scan.engine());
    await client.health();
    set({ client });
    // Without access to the key everything else still works; the settings then show the reason.
    const { saved } = await client.hasKey().catch(() => ({ saved: false }));
    const meshy = await client.hasMeshyKey().catch(() => ({ saved: false }));
    set({ hasKey: saved, hasMeshyKey: meshy.saved });
  } catch (e) {
    // Electron prefixes errors that cross from the main process.
    set({ engineError: text(e).replace(/^Error invoking remote method '[^']+': (Error: )?/, "") });
  }
}

/** Runs something that returns the updated project, and shows the reason if it fails. */
export async function update(action: (client: EngineClient) => Promise<Project>): Promise<boolean> {
  const { client } = get();
  if (!client) return false;
  try {
    const project = await action(client);
    set({ project, problem: null });
    return true;
  } catch (e) {
    set({ problem: text(e) });
    return false;
  }
}

export async function openProject(create: boolean): Promise<void> {
  const path = await (create ? window.scan.chooseNewProject() : window.scan.chooseProject());
  if (!path) return;
  for (const control of running.values()) control.abort();
  if (await update((c) => c.openProject(path, create))) {
    const { project } = get();
    const shown = project?.merged ? "merged" : project?.body || !project?.face ? "body" : "face";
    set({ jobs: {}, shown, task: null, strokes: { done: [], undone: [] }, marks: [] });
  }
}

export const cancel = (slot: JobSlot) => running.get(slot)?.abort();

/** Resolves to true when the job succeeded and the project has been reloaded. */
export async function run(slot: JobSlot, request: JobRequest): Promise<boolean> {
  const { client } = get();
  if (!client) return false;
  cancel(slot);
  const control = new AbortController();
  running.set(slot, control);
  const current = () => running.get(slot) === control;
  const show = (job: JobStatus) => current() && set((s) => ({ jobs: { ...s.jobs, [slot]: job } }));
  try {
    const last = await client.run(request, show, control.signal);
    return last.state === "succeeded" && !control.signal.aborted && (await update((c) => c.getProject()));
  } catch (e) {
    if (!control.signal.aborted) set({ problem: text(e) });
    return false;
  } finally {
    if (current()) running.delete(slot);
  }
}

export async function importScan(role: Role): Promise<void> {
  const path = await window.scan.chooseStl(role);
  if (!path) return;
  cancel(`${role}-check`);
  if (await run(role, { kind: "import_scan", role, path, weld_tolerance_mm: 0.01 })) {
    set({ shown: role, task: null });
    // The slow checks follow on their own, so the scan can be looked at in the meantime.
    void run(`${role}-check`, { kind: "check_scan", role });
  }
}

/** `of` says whether they show the whole person, or nothing but hands or shoes. */
export async function importPhotos(of: Subject = "person"): Promise<void> {
  const paths = await window.scan.choosePhotos();
  if (paths) await run(of === "person" ? "photos" : of, { kind: "import_photos", paths, of });
}

/** Without a photo, matches all that need it. */
export async function matchPhotos(photo?: string, lens_35mm: number | null = null, pins: PhotoPin[] = []): Promise<boolean> {
  return run("match", { kind: "match_photos", photo: photo ?? null, lens_35mm, pins });
}

export async function mergeScans(seam_offset_mm: number, pins: Pin[] | null): Promise<void> {
  if (await run("merged", { kind: "merge", settings: { seam_offset_mm, pins } }))
    set({ shown: "merged", task: null, strokes: { done: [], undone: [] }, marks: [] });
}

/** `most` is the price limit that was on screen when the user pressed the button. */
export async function refine(most_dollars: number): Promise<void> {
  await run("refine", { kind: "refine", ...get().claude, most_dollars, language: get().language, area: null, wish: "" });
  // A run that fails or is cancelled may still have saved some passes.
  await update((c) => c.getProject());
}

/** Corrects only what the pencil has marked: with Claude if there is a price limit, else on this computer. */
export async function correctMarked(claude: { most_dollars: number; wish: string } | null): Promise<void> {
  const area = { strokes: get().marks };
  const { model, fallback } = get().claude;
  const ok = await run(
    "refine",
    claude
      ? { kind: "refine", model, fallback, passes: 1, language: get().language, area, ...claude }
      : { kind: "even", area },
  );
  if (ok) set({ marks: [] });
  else if (claude) await update((c) => c.getProject());
}

/** Changes which corrections apply and how strongly, or what was done by hand. */
export async function adjust(change: { fixes?: Record<string, FixSetting>; touches?: Touch[] }): Promise<boolean> {
  const ok = await run("refine", { kind: "adjust", fixes: change.fixes ?? {}, touches: change.touches ?? null });
  if (ok && change.touches) set({ strokes: { done: [], undone: [] } });
  return ok;
}

/** `maySend` is the user's yes to sending pictures to Meshy, given anew each time. */
export async function rebuild(settings: RebuildSettings, maySend: boolean): Promise<void> {
  await run("rebuild", { kind: "rebuild", settings, may_send: maySend });
}

export async function paintModel(photos: string[]): Promise<void> {
  if (await run("paint", { kind: "paint", photos })) set({ look: "photo" });
}

export async function exportModel(name: string, settings: ExportSettings): Promise<void> {
  const path = await window.scan.chooseExport(name, settings.format);
  if (path) await run("export", { kind: "export", path, settings });
}
