import type { ClaudeModel, Estimate, Health, JobRequest, JobStatus, KeyStatus, MeshyBalance, Model, PhotoTags, Project, Role } from "@scan/api-types";
import type { EngineConnection } from "../../shared";

/** Splits a server-sent-event byte stream into JSON messages, whatever the chunk boundaries. */
export async function* readEvents<T>(body: ReadableStream<Uint8Array>): AsyncGenerator<T> {
  const decoder = new TextDecoder();
  const reader = body.getReader();
  let buffer = "";
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let end: number;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const event = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        if (event.startsWith("data: ")) yield JSON.parse(event.slice(6)) as T;
      }
      if (done) return;
    }
  } finally {
    void reader.cancel().catch(() => undefined);
  }
}

/** The outlines, `head` and `body`, exist once a photo has been matched. */
export type PhotoImage = "thumb" | "view" | "head" | "body";

export class EngineClient {
  constructor(private readonly connection: EngineConnection) {}

  private async send(path: string, init: RequestInit = {}): Promise<Response> {
    const r = await fetch(this.connection.baseUrl + path, {
      ...init,
      headers: { authorization: `Bearer ${this.connection.token}`, "content-type": "application/json" },
    });
    if (!r.ok) {
      const detail = await r.json().then((b: { detail?: unknown }) => b.detail, () => null);
      throw new Error(typeof detail === "string" ? detail : `The 3D engine refused the request (${r.status}).`);
    }
    return r;
  }

  async health(): Promise<Health> {
    return (await this.send("/health")).json() as Promise<Health>;
  }

  private async project(path: string, method = "GET", body?: unknown): Promise<Project> {
    const init = body === undefined ? { method } : { method, body: JSON.stringify(body) };
    return (await this.send(`/project${path}`, init)).json() as Promise<Project>;
  }

  openProject = (path: string, create: boolean) => this.project("", "PUT", { path, create });
  getProject = () => this.project("");
  removeScan = (role: Role) => this.project(`/scans/${role}`, "DELETE");
  tagPhoto = (id: string, tags: PhotoTags) => this.project(`/photos/${id}/tags`, "PUT", tags);
  removePhoto = (id: string) => this.project(`/photos/${id}`, "DELETE");

  private async key(path: string, method: string, body?: unknown): Promise<KeyStatus> {
    const init = body === undefined ? { method } : { method, body: JSON.stringify(body) };
    return (await this.send(path, init)).json() as Promise<KeyStatus>;
  }

  /** The key only travels towards the engine. All that comes back is whether there is one. */
  hasKey = () => this.key("/key", "GET");
  saveKey = (key: string) => this.key("/key", "PUT", { key });
  removeKey = () => this.key("/key", "DELETE");
  testKey = (model: ClaudeModel) => this.key("/key/test", "POST", { model });

  hasMeshyKey = () => this.key("/meshy/key", "GET");
  saveMeshyKey = (key: string) => this.key("/meshy/key", "PUT", { key });
  removeMeshyKey = () => this.key("/meshy/key", "DELETE");
  /** Free, and shows that the key works. */
  async meshyBalance(): Promise<number> {
    const { credits } = (await (await this.send("/meshy/balance")).json()) as MeshyBalance;
    return credits;
  }

  /** `marked` asks about a place marked with the pencil instead of the whole face. */
  async estimate(model: ClaudeModel, passes: number, fallback: boolean, marked: boolean, signal: AbortSignal): Promise<Estimate> {
    const query = `model=${model}&passes=${passes}&fallback=${fallback}&marked=${marked}`;
    return (await this.send(`/project/refinement/estimate?${query}`, { signal })).json() as Promise<Estimate>;
  }

  async modelView(model: Model, signal: AbortSignal): Promise<ArrayBuffer> {
    return (await this.send(`/project/models/${model}/view`, { signal })).arrayBuffer();
  }

  /** Wall thickness in mm at each vertex of the current model. */
  async thickness(signal: AbortSignal): Promise<Float32Array> {
    return new Float32Array(await (await this.send("/project/merged/thickness", { signal })).arrayBuffer());
  }

  /** Red, green, blue and how well the photos show it, for each vertex of the view. */
  async colours(model: Model, signal: AbortSignal): Promise<Uint8Array> {
    return new Uint8Array(await (await this.send(`/project/models/${model}/colours`, { signal })).arrayBuffer());
  }

  async photo(id: string, size: PhotoImage, signal: AbortSignal): Promise<Blob> {
    return (await this.send(`/project/photos/${id}/${size}`, { signal })).blob();
  }

  /** Starts a job and reports every status until it ends. */
  async run(request: JobRequest, onStatus: (s: JobStatus) => void, signal?: AbortSignal) {
    const job = (await (
      await this.send("/jobs", { method: "POST", body: JSON.stringify(request) })
    ).json()) as JobStatus;
    const cancel = () => void this.send(`/jobs/${job.id}`, { method: "DELETE" }).catch(() => undefined);
    signal?.addEventListener("abort", cancel, { once: true });
    if (signal?.aborted) cancel();
    try {
      let last = job;
      const events = await this.send(`/jobs/${job.id}/events`);
      if (!events.body) throw new Error("The 3D engine sent no progress.");
      for await (const s of readEvents<JobStatus>(events.body)) onStatus((last = s));
      return last;
    } finally {
      signal?.removeEventListener("abort", cancel);
    }
  }
}
