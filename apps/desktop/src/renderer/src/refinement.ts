import type { Fix, Project, RefinePass } from "@scan/api-types";
import { getLanguage, num, t, type Text, tn } from "../../i18n";

/** The whole region, and its left and right half where there are any. */
const REGIONS: Record<Fix["region"], { both: Text; left?: Text; right?: Text }> = {
  forehead: { both: "forehead" },
  brows: { both: "brows", left: "left brow", right: "right brow" },
  eyes: { both: "eyes", left: "left eye", right: "right eye" },
  nose: { both: "nose" },
  nose_bridge: { both: "bridge of the nose" },
  nose_tip: { both: "tip of the nose" },
  nostrils: { both: "nostrils", left: "left nostril", right: "right nostril" },
  jaw: { both: "jaw", left: "left jaw", right: "right jaw" },
  chin: { both: "chin" },
  spot: { both: "a small spot" },
  seam: { both: "the seam" },
  area: { both: "marked place" },
};
const CHANGES: Record<Fix["change"], Text> = {
  raise: "higher|change",
  lower: "lower|change",
  forward: "further forward",
  back: "further back",
  to_persons_left: "to the person's left",
  to_persons_right: "to the person's right",
  apart: "further apart",
  together: "closer together",
  widen: "wider|change",
  narrow: "narrower|change",
  lengthen: "longer",
  shorten: "shorter|change",
  fuller: "fuller",
  flatter: "flatter",
  match_outline: "outline moved to the photo's",
  smooth: "smoother",
  sharpen: "sharper",
  even: "evened out",
};
const OUTCOMES: Record<Fix["outcome"], Text | null> = {
  kept: null,
  too_small: "Left out: too small to see.",
  contradicted: "Left out: the photos measure the opposite.",
  worse: "Left out: it fitted the photos less well.",
  not_better: "Undone: no visible improvement.",
  unchecked: "Left out: it could not be checked.",
  impossible: "Left out: not possible here.",
  too_far: "Left out: it would change the face too much.",
};

const capital = (text: string) => text[0]!.toUpperCase() + text.slice(1);

/** "Left brow higher, 1.2 mm" */
export function title(fix: Fix): string {
  const { region, change, side } = fix;
  const mm = amountOf(fix);
  const where = REGIONS[region][side] ?? REGIONS[region].both;
  // Only pairs can be apart; the jaw is a pair of sides to the engine, but not to a reader.
  const jaw = region === "jaw" ? ({ apart: "widen", together: "narrow" } as const)[change as string] : undefined;
  const values = { where: capital(t(where)), how: t(CHANGES[jaw ?? change]), mm: num(mm, 1) };
  return mm > 0 ? t("{where} {how}, {mm} mm", values) : t("{where} {how}", values);
}

/** How far a correction goes now: as measured, unless the user has decided otherwise. */
export const amountOf = (fix: Fix) => fix.user_mm ?? fix.mm;

/** The engine has the same limits, and lower ones where the surface would fold. */
export const mostMm = (fix: Fix) => (fix.change === "even" ? Math.min(15, Math.max(fix.mm, 1)) : fix.area ? 8 : 4);

/** What to start with when the user wants a correction that was left out. */
export const wantedMm = (fix: Fix) => amountOf(fix) || Math.min(Math.max(fix.asked_mm, 0.1), mostMm(fix));

/** Some suggestions can't be carried out at all, such as moving an outline that no photo shows. */
export const possible = (fix: Fix) =>
  fix.outcome !== "impossible" && (fix.change !== "match_outline" || fix.points.length > 0);

/** "1 correction and 2 changes by hand", or nothing. */
export function changesText({ refined }: Pick<Project, "refined">): string {
  const fixes = (refined?.passes ?? []).flatMap((p) => p.fixes).filter((f) => f.on).length;
  const touches = (refined?.touches ?? []).filter((t) => t.on).length;
  const a = fixes ? tn("corrections", fixes) : "";
  const b = touches ? tn("byHand", touches) : "";
  return a && b ? t("{a} and {b}", { a, b }) : a || b;
}

/** Whether that is just one, for the grammar. */
export const single = ({ refined }: Pick<Project, "refined">) =>
  [...(refined?.passes ?? []).flatMap((p) => p.fixes), ...(refined?.touches ?? [])].filter((c) => c.on).length === 1;

/** Why a correction is off. The user's own choice needs no explanation. */
export function whyOff(fix: Fix): string {
  const why = fix.on ? null : OUTCOMES[fix.outcome];
  return why ? t(why) : "";
}

/** Nobody was asked: the place was evened out on this computer. */
export const madeHere = (pass: RefinePass) => pass.model === "";

export function passSummary(pass: RefinePass): string {
  if (madeHere(pass)) return t("Made on this computer, free of charge.");
  if (!pass.fixes.length) return pass.marked ? t("Claude found this place right as it is.") : t("Claude saw nothing to correct.");
  if (pass.verdict === "after") return t("Claude found the corrected version closer to the photos.");
  if (pass.verdict === "before") return t("Claude found the earlier version closer to the photos.");
  if (pass.verdict === "same") {
    const kept = pass.fixes.some((f) => f.outcome === "kept");
    return kept
      ? t("No visible difference, but it fits the measurements better.")
      : t("No visible difference, so it was undone.");
  }
  return t("None of the suggestions held up.");
}

/** Rounded up, since a limit should never look lower than it is. */
export function money(dollars: number, up = false): string {
  if (dollars > 0 && dollars < 0.01) return t("under $0.01");
  const cents = up ? Math.ceil(dollars * 100 - 1e-6) : Math.round(dollars * 100);
  const text = num(Math.max(0, cents) / 100, dollars > 0 ? 2 : 0);
  return getLanguage() === "pl" ? `${text} $` : `$${text}`;
}
