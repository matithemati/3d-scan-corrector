import type { Fix, Project, RefinePass } from "@scan/api-types";
import { expect, test } from "vitest";
import { baseModel, currentModel } from "./geometry";
import { amountOf, changesText, money, passSummary, possible, title, wantedMm, whyOff } from "./refinement";
import { readSettings } from "./store";
import { setLanguage } from "../../i18n";

setLanguage("en");

const fix = { region: "brows", change: "raise", side: "left", mm: 1.24, on: true, outcome: "kept" } as Fix;

test("corrections read like sentences", () => {
  expect(title(fix)).toBe("Left brow higher, 1.2 mm");
  expect(title({ ...fix, region: "nose_tip", side: "both", change: "forward", mm: 0 })).toBe("Tip of the nose further forward");
  expect(title({ ...fix, region: "jaw", side: "both", change: "apart" })).toBe("Jaw wider, 1.2 mm");
  expect(whyOff(fix)).toBe("");
  expect(whyOff({ ...fix, on: false })).toBe(""); // switched off by hand
  expect(whyOff({ ...fix, on: false, outcome: "contradicted" })).toContain("opposite");
});

test("the user's amount counts instead of the measured one", () => {
  expect(amountOf(fix)).toBe(1.24);
  expect(title({ ...fix, user_mm: 0.5 })).toBe("Left brow higher, 0.5 mm");
  // A suggestion that was left out has no measured amount, so Claude's is the start, within limits.
  const left = { ...fix, mm: 0, asked_mm: 9, on: false, outcome: "contradicted", points: [] } as Fix;
  expect(wantedMm(left)).toBe(4);
  expect(possible(left)).toBe(true);
  expect(possible({ ...left, outcome: "impossible" })).toBe(false);
  expect(possible({ ...left, change: "match_outline" })).toBe(false);
});

test("counts what is part of the model", () => {
  const touch = { on: true };
  const of = (fixes: Partial<Fix>[], touches: { on: boolean }[]) =>
    changesText({ refined: { passes: [{ fixes }], touches } } as unknown as Project);
  expect(of([fix, { ...fix, on: false }], [])).toBe("1 correction");
  expect(of([fix, fix], [touch])).toBe("2 corrections and 1 change by hand");
  expect(of([], [touch, touch, { on: false }])).toBe("2 changes by hand");
  expect(changesText({ refined: null })).toBe("");
});

test("a pass says what became of it", () => {
  const pass = { fixes: [fix], verdict: "same" } as RefinePass;
  expect(passSummary(pass)).toContain("fits the measurements better");
  expect(passSummary({ ...pass, fixes: [{ ...fix, on: false, outcome: "not_better" }] })).toContain("undone");
  expect(passSummary({ ...pass, fixes: [] })).toContain("nothing to correct");
  expect(passSummary({ ...pass, verdict: null })).toContain("None");
});

test("a price limit is rounded up", () => {
  expect(money(0.3412)).toBe("$0.34");
  expect(money(0.3412, true)).toBe("$0.35");
  expect(money(0.35, true)).toBe("$0.35");
  expect(money(0.001)).toBe("under $0.01");
  expect(money(0)).toBe("$0");
});

test("the current model includes corrections only while one is on", () => {
  const project = { merged: { revision: "a" }, refined: { revision: "b" } } as Project;
  expect(currentModel(project)).toEqual({ model: "refined", revision: "b" });
  expect(currentModel({ ...project, refined: { ...project.refined!, revision: null } })?.revision).toBe("a");
  expect(currentModel({ ...project, merged: null })).toBeNull();
});

test("corrections go on top of new hair and shoes", () => {
  const project = { merged: { revision: "a" }, rebuilt: { revision: "c" }, refined: null } as Project;
  expect(currentModel(project)).toEqual({ model: "rebuilt", revision: "c" });
  const both = { ...project, refined: { revision: "b" } } as Project;
  expect(currentModel(both)).toEqual({ model: "refined", revision: "b" });
  expect(baseModel(both)).toEqual({ model: "rebuilt", revision: "c" });
  expect(baseModel({ ...both, rebuilt: null })).toEqual({ model: "merged", revision: "a" });
});

test("damaged settings fall back to the usual ones", () => {
  const usual = { model: "claude-sonnet-5-6", passes: 3, fallback: true };
  for (const text of [null, "", "{", "null", "[]", '{"model":"x","passes":99}']) expect(readSettings(text)).toEqual(usual);
  const chosen = { model: "claude-opus-5-6", passes: 1, fallback: false };
  expect(readSettings(JSON.stringify(chosen))).toEqual(chosen);
});
