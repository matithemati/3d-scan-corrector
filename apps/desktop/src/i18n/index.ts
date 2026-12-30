/** Texts in the language the user has chosen. In the code they are written in English, and `pl.ts` holds the
 * Polish ones. A text without a translation doesn't compile. */
import ENGINE from "./engine.pl.json";
import { COUNTS, PL } from "./pl";

export type Language = "pl" | "en";
/** What comes after a "|" only tells apart texts that are the same in English but not in Polish. */
export type Text = keyof typeof PL;
type Values = Record<string, string | number>;

let language: Language = "pl";
export const getLanguage = () => language;
export function setLanguage(to: Language): void {
  language = to;
}
export const readLanguage = (text: string | null): Language => (text === "en" ? "en" : "pl");

const fill = (text: string, values: Values) =>
  text.replace(/\{(\w+)\}/g, (whole, name: string) => String(values[name] ?? whole));

export const t = (text: Text, values: Values = {}): string =>
  fill(language === "pl" ? PL[text] : text.replace(/\|.*$/, ""), values);

/** Numbers as they are written in the language, with up to or exactly this many digits after the comma. */
export function num(value: number, digits = 0, least = digits): string {
  const options = { minimumFractionDigits: least, maximumFractionDigits: digits };
  return new Intl.NumberFormat(language === "pl" ? "pl-PL" : "en-GB", options).format(value);
}

/** "1 hole", "2 holes"; Polish has three forms. */
export function tn(what: keyof typeof COUNTS, n: number, values: Values = {}): string {
  const { en, pl } = COUNTS[what];
  const form = new Intl.PluralRules(language).select(n);
  const text = language === "en" ? en[form === "one" ? 0 : 1] : pl[form === "one" ? 0 : form === "few" ? 1 : 2];
  return fill(text!, { n: num(n), ...values });
}

const literal = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const table = ENGINE as Record<string, string>;
const patterns = Object.entries(table)
  .filter(([english]) => english.includes("{"))
  .map(([english, polish]) => {
    const parts = english.split(/\{\w+\}/);
    return {
      match: new RegExp(`^${parts.map(literal).join("(.+?)")}$`, "s"),
      names: [...english.matchAll(/\{(\w+)\}/g)].map((m) => m[1]!),
      polish,
      fixed: parts.join("").length,
    };
  })
  .sort((a, b) => b.fixed - a.fixed); // the most specific first

/** The engine always speaks English, so that its log and saved projects don't depend on a setting. */
export function fromEngine(text: string): string {
  if (language === "en") return text;
  const same = table[text];
  if (same) return same;
  if (text.includes("\n")) return text.split("\n").map(fromEngine).join("\n");
  const cost = /^\$(\d+)\.(\d+)$/.exec(text);
  if (cost) return `${cost[1]},${cost[2]} $`;
  if (/^\d+\.\d+$/.test(text)) return text.replace(".", ",");
  for (const { match, names, polish } of patterns) {
    const found = match.exec(text);
    if (found) return fill(polish, Object.fromEntries(names.map((name, i) => [name, fromEngine(found[i + 1]!)])));
  }
  return text;
}
