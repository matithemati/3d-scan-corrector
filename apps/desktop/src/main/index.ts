import { app, BrowserWindow, dialog, ipcMain, net, protocol, session, shell } from "electron";
import { appendFileSync, existsSync, mkdirSync } from "node:fs";
import { basename, join, normalize, sep } from "node:path";
import { pathToFileURL } from "node:url";
import { readLanguage, setLanguage, t } from "../i18n";
import type { EngineConnection } from "../shared";
import { Engine } from "./engine";
import { setMenu } from "./menu";

const APP_ORIGIN = "app://scan";
const devUrl = app.isPackaged ? undefined : process.env.ELECTRON_RENDERER_URL;
const rendererDir = join(import.meta.dirname, "../renderer");

protocol.registerSchemesAsPrivileged([
  { scheme: "app", privileges: { standard: true, secure: true, supportFetchAPI: true } },
]);

if (!app.requestSingleInstanceLock()) app.quit();

function log(line: string): void {
  const dir = app.getPath("logs");
  mkdirSync(dir, { recursive: true });
  appendFileSync(join(dir, "engine.log"), `${new Date().toISOString()} ${line}\n`);
}

const engine = new Engine({
  runtimeDir: app.isPackaged ? join(process.resourcesPath, "runtime") : null,
  engineDir: app.isPackaged
    ? join(process.resourcesPath, "engine")
    : join(import.meta.dirname, "../../../../engine"),
  origins: [devUrl ? new URL(devUrl).origin : APP_ORIGIN],
  log,
  onExit: (code) =>
    dialog.showErrorBox(t("The 3D engine stopped"), t("Please restart the app. (Code {code})", { code: code ?? "?" })),
});

function createWindow(): void {
  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1080,
    minHeight: 640,
    show: false,
    backgroundColor: "#17191c",
    webPreferences: {
      preload: join(import.meta.dirname, "../preload/index.cjs"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });
  win.once("ready-to-show", () => win.show());
  // The window only ever shows our own page. Web links open in the browser.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("https://")) void shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    if (new URL(url).origin !== new URL(win.webContents.getURL()).origin) e.preventDefault();
  });
  void win.loadURL(devUrl ?? `${APP_ORIGIN}/index.html`);
}

void app.whenReady().then(() => {
  protocol.handle("app", (request) => {
    const file = normalize(join(rendererDir, decodeURIComponent(new URL(request.url).pathname)));
    if (!file.startsWith(rendererDir + sep)) return new Response("Not found", { status: 404 });
    return net.fetch(pathToFileURL(file).toString());
  });
  session.defaultSession.setPermissionRequestHandler((_wc, _permission, done) => done(false));

  const started: Promise<EngineConnection> = engine.start();
  started.catch((e: Error) => log(e.message)); // the page shows it too, through scan:engine
  ipcMain.handle("scan:engine", () => started);
  const choose = async (event: Electron.IpcMainInvokeEvent, options: Electron.OpenDialogOptions) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const r = await (win ? dialog.showOpenDialog(win, options) : dialog.showOpenDialog(options));
    return r.canceled || r.filePaths.length === 0 ? null : r.filePaths;
  };
  setMenu(app.name);
  ipcMain.handle("scan:set-language", (_event, language: unknown) => {
    setLanguage(readLanguage(String(language)));
    setMenu(app.name);
  });
  ipcMain.handle("scan:choose-stl", async (event, role: unknown) => {
    const filters = [{ name: t("STL mesh"), extensions: ["stl"] }];
    const title = role === "face" ? t("Choose the face scan") : t("Choose the body scan");
    return (await choose(event, { title, properties: ["openFile"], filters }))?.[0] ?? null;
  });
  ipcMain.handle("scan:choose-photos", (event) => {
    const filters = [{ name: t("Photos"), extensions: ["jpg", "jpeg", "png", "heic", "heif", "webp"] }];
    return choose(event, { title: t("Choose photos"), properties: ["openFile", "multiSelections"], filters });
  });
  ipcMain.handle("scan:choose-project", async (event) => {
    return (await choose(event, { title: t("Open project"), properties: ["openDirectory"] }))?.[0] ?? null;
  });
  ipcMain.handle("scan:choose-new-project", async (event) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const options: Electron.SaveDialogOptions = {
      title: t("New project"),
      buttonLabel: t("Create"),
      nameFieldLabel: t("Project name"),
      defaultPath: join(app.getPath("documents"), t("Untitled scan")),
    };
    const r = await (win ? dialog.showSaveDialog(win, options) : dialog.showSaveDialog(options));
    if (r.canceled || !r.filePath) return null;
    return r.filePath.endsWith(".scanproj") ? r.filePath : `${r.filePath}.scanproj`;
  });
  ipcMain.handle("scan:choose-export", async (event, name: string, wanted: unknown) => {
    const win = BrowserWindow.fromWebContents(event.sender);
    const format = wanted === "obj" || wanted === "glb" ? wanted : "stl";
    const ending = `.${format}`;
    let suggested = join(app.getPath("documents"), basename(String(name)) + ending);
    for (;;) {
      const filters = [{ name: format === "stl" ? t("STL mesh") : t("3D model"), extensions: [format] }];
      const title = t("Save {format}", { format: format.toUpperCase() });
      const options: Electron.SaveDialogOptions = { title, defaultPath: suggested, filters };
      const r = await (win ? dialog.showSaveDialog(win, options) : dialog.showSaveDialog(options));
      if (r.canceled || !r.filePath) return null;
      if (r.filePath.toLowerCase().endsWith(ending)) return r.filePath;
      // The dialog only asked about replacing the name as typed, so ask again if adding the ending hits a file.
      suggested = r.filePath + ending;
      if (!existsSync(suggested)) return suggested;
    }
  });
  ipcMain.handle("scan:show-file", (_event, path: string) => shell.showItemInFolder(normalize(String(path))));

  createWindow();
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("second-instance", () => {
  const win = BrowserWindow.getAllWindows()[0];
  if (win?.isMinimized()) win.restore();
  win?.focus();
});
app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
app.on("will-quit", () => engine.stop());
