import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, expect, test } from "vitest";
import { fromEngine, num, readLanguage, setLanguage, t, tn } from ".";
import ENGINE from "./engine.pl.json";
import { COUNTS, PL } from "./pl";

afterEach(() => setLanguage("pl"));

test("Polish unless English was chosen", () => {
  expect([readLanguage(null), readLanguage("de"), readLanguage("en")]).toEqual(["pl", "pl", "en"]);
  expect(t("Settings")).toBe("Ustawienia");
  setLanguage("en");
  expect(t("Settings")).toBe("Settings");
  expect(t("higher|change")).toBe("higher");
});

test("counts and numbers follow the grammar", () => {
  const holes = (...all: number[]) => all.map((n) => tn("holes", n));
  expect(holes(1, 2, 5, 12, 22, 25)).toEqual(["1 dziura", "2 dziury", "5 dziur", "12 dziur", "22 dziury", "25 dziur"]);
  expect(num(1.25, 1)).toBe("1,3");
  expect(num(1234567)).toMatch(/^1\s234\s567$/);
  setLanguage("en");
  expect(holes(1, 2)).toEqual(["1 hole", "2 holes"]);
  expect(num(1234567)).toBe("1,234,567");
});

test("what the engine says is translated, with the values in it", () => {
  const all = Object.entries(ENGINE as Record<string, string>);
  for (const [english, polish] of all) {
    // Each value has to find its way into the translation. Letters stand in for whatever the engine puts there.
    const filled = (text: string) => text.replace(/\{(\w+)\}/g, (_, name: string) => `‹${name}›`);
    if (/^(\{\w+\}\W*)+$/.test(english)) continue; // made of nothing but values
    expect(fromEngine(filled(english)), english).toBe(filled(polish));
  }
  const simple = all.find(([english]) => !english.includes("{"))!;
  expect(fromEngine(`${simple[0]}\n${simple[0]}`)).toBe(`${simple[1]}\n${simple[1]}`);
  expect(fromEngine("Something new.")).toBe("Something new.");
  setLanguage("en");
  expect(fromEngine(simple[0])).toBe(simple[0]);
});

test("translations have the same gaps as the originals", () => {
  const gaps = (text: string) => [...new Set(text.match(/\{\w+\}/g))].sort().join();
  for (const [english, polish] of [...Object.entries(PL), ...Object.entries(ENGINE)])
    expect(gaps(polish), english).toBe(gaps(english));
  for (const { en, pl } of Object.values(COUNTS)) for (const text of [...en, ...pl]) expect(gaps(text)).toBe("{n}");
});

const source = join(import.meta.dirname, "..");
const files = readdirSync(source, { recursive: true, encoding: "utf8" })
  .filter((f) => /\.tsx?$/.test(f) && !/test\.ts$|i18n/.test(f))
  .map((name) => ({ name, text: readFileSync(join(source, name), "utf8") }));

test("no translation is left over", () => {
  const all = files.map((f) => f.text).join("\n");
  const unused = Object.keys(PL).filter((key) => !all.includes(JSON.stringify(key)) && !new RegExp(`\\b${key}:`).test(all));
  expect(unused).toEqual(["cheeks", "mouth"]); // only the engine names these
  expect(Object.keys(COUNTS).filter((key) => !all.includes(`"${key}"`))).toEqual([]);
});

test("nothing on the page is written in one language only", () => {
  const found: string[] = [];
  for (const { name, text } of files.filter((f) => f.name.endsWith(".tsx"))) {
    const add = (what: string) => found.push(`${name}: ${what.trim()}`);
    for (const [, inside] of text.matchAll(/(?<![=\s])>([^<>{}();=]*[A-Za-z]{2}[^<>{}();=]*)[<{]/g)) add(inside!);
    for (const [, value] of text.matchAll(/\b(?:aria-label|aria-valuetext|label|title|alt|placeholder|hint)="([^"]*[A-Za-z]{2}[^"]*)"/g))
      add(value!);
    // Sentences in the code that don't go through a translation; tables of texts are checked by their type.
    for (const line of text.split("\n")) {
      if (/^\s*(\/\/|\*|\/\*|import )/.test(line)) continue;
      for (const [whole, value] of line.matchAll(/(?<!t\()"([A-Z][a-z]+ [^"]*)"/g))
        if (!Object.hasOwn(PL, value!)) add(whole);
      for (const [whole] of line.matchAll(/`[^`]*\b[a-z]{3,} [a-z]{2,}\b[^`]*`/g)) if (!whole.includes("t(")) add(whole);
    }
  }
  // Props that hold a key and are translated inside, code that looks like text, and names that stay as they are.
  const fine =
    /: (cm|Polski|English|sk-ant-…|"Claude \w+ 5\.6"|\| Pick|: fix\.on .*|`viewer over-photo .*|Body scan|Face scan|The full-body STL|The higher-detail STL of the head)$/;
  expect(found.filter((f) => !fine.test(f))).toEqual([]);
});
