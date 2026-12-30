import { normalize } from "node:path";
import { expect, test } from "vitest";
import { pythonPath, readyPort } from "../../main/engine";
import { readEvents } from "./engine";

function streamOf(bytes: Uint8Array, size: number): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(c) {
      for (let i = 0; i < bytes.length; i += size) c.enqueue(bytes.slice(i, i + size));
      c.close();
    },
  });
}

test.each([1, 7, 1000])("events survive chunks of %i bytes, keep-alives and split characters", async (size) => {
  const text = 'data: {"m":"żółw"}\n\n: keep-alive\n\ndata: {"m":"b"}\n\n';
  const got: unknown[] = [];
  for await (const e of readEvents(streamOf(new TextEncoder().encode(text), size))) got.push(e);
  expect(got).toEqual([{ m: "żółw" }, { m: "b" }]);
});

test("ready line is recognised among other output", () => {
  expect(readyPort('{"event":"ready","port":5123}')).toBe(5123);
  expect(readyPort("[Open3D INFO] hello")).toBeNull();
  expect(readyPort('{"event":"other"}')).toBeNull();
});

test("python location per platform", () => {
  const o = { runtimeDir: "/r", engineDir: "/e" };
  expect(pythonPath(o, "darwin")).toBe(normalize("/r/bin/python3"));
  expect(pythonPath(o, "win32")).toMatch(/python\.exe$/);
  expect(pythonPath({ ...o, runtimeDir: null }, "darwin")).toBe(normalize("/e/.venv/bin/python"));
});
