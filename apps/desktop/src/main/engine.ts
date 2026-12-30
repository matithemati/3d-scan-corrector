import { type ChildProcessByStdio, spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { join } from "node:path";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import type { EngineConnection } from "../shared";

const START_TIMEOUT_MS = 60_000; // the first start after installing is slow while the OS scans libraries

export interface EngineOptions {
  /** Folder of the bundled Python runtime, or null to use the development environment. */
  runtimeDir: string | null;
  engineDir: string;
  origins: string[];
  log(line: string): void;
  onExit(code: number | null): void;
}

export function pythonPath(o: Pick<EngineOptions, "runtimeDir" | "engineDir">, platform = process.platform) {
  const win = platform === "win32";
  if (o.runtimeDir) return win ? join(o.runtimeDir, "python.exe") : join(o.runtimeDir, "bin", "python3");
  return win
    ? join(o.engineDir, ".venv", "Scripts", "python.exe")
    : join(o.engineDir, ".venv", "bin", "python");
}

export class Engine {
  private child: ChildProcessByStdio<Writable, Readable, Readable> | null = null;
  private stopping = false;

  constructor(private readonly options: EngineOptions) {}

  start(): Promise<EngineConnection> {
    const { options } = this;
    // -I ignores the user's own Python setup. -B stops Python writing into the signed app bundle.
    const token = randomBytes(32).toString("hex");
    const child = spawn(pythonPath(options), ["-I", "-B", "-m", "scan_engine", "serve"], {
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      env: {
        ...process.env,
        SCAN_ENGINE_TOKEN: token,
        SCAN_ENGINE_ORIGINS: options.origins.join(","),
        SCAN_ENGINE_MODELS: join(options.engineDir, "models"),
      },
    });
    this.child = child;
    createInterface({ input: child.stderr }).on("line", options.log);

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new Error("The 3D engine did not start in time."));
        this.stop();
      }, START_TIMEOUT_MS);
      createInterface({ input: child.stdout }).on("line", (line) => {
        const port = readyPort(line);
        if (port === null) return options.log(line);
        clearTimeout(timer);
        resolve({ baseUrl: `http://127.0.0.1:${port}`, token });
      });
      child.once("error", (e) => {
        clearTimeout(timer);
        reject(new Error(`The 3D engine could not be started (${e.message}).`));
      });
      child.once("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`The 3D engine stopped while starting (code ${code}).`));
        if (!this.stopping) options.onExit(code);
      });
    });
  }

  /** Closing stdin asks the engine to finish. If this process crashes, the OS closes it for us. */
  stop(): void {
    this.stopping = true;
    this.child?.stdin.end();
  }
}

export function readyPort(line: string): number | null {
  try {
    const m = JSON.parse(line) as { event?: string; port?: number };
    return m.event === "ready" && typeof m.port === "number" ? m.port : null;
  } catch {
    return null;
  }
}
