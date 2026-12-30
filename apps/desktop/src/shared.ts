import type { Language } from "./i18n";

export type ModelFormat = "stl" | "obj" | "glb";

/** The only surface the page gets from Electron. Everything else goes through the engine's HTTP API. */
export interface EngineConnection {
  baseUrl: string;
  token: string;
}

/** Each chooser opens a native dialog and resolves to null when the user cancels. */
export interface Bridge {
  engine(): Promise<EngineConnection>;
  /** For everything the main process shows itself. */
  setLanguage(language: Language): Promise<void>;
  chooseStl(role: "body" | "face"): Promise<string | null>;
  choosePhotos(): Promise<string[] | null>;
  chooseNewProject(): Promise<string | null>;
  chooseProject(): Promise<string | null>;
  /** `name` without an ending. */
  chooseExport(name: string, format: ModelFormat): Promise<string | null>;
  /** Shows a file in Finder or Explorer. */
  showFile(path: string): Promise<void>;
}

declare global {
  interface Window {
    scan: Bridge;
  }
}
