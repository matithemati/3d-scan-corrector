import type { RebuildSettings } from "@scan/api-types";

const CREDITS = 20; // for each part, and for each hand

/** The most that Meshy can charge. 0 if nothing is sent. */
export function mostCredits(s: RebuildSettings): number {
  const hair = s.hair > 0 && s.hair_from === "meshy" ? 1 : 0;
  return CREDITS * (hair + (s.shoes === "meshy" ? 1 : 0) + (s.hands === "meshy" ? 2 : 0));
}

/** Hands made here come from the scan alone. */
export function needsPhotos(s: RebuildSettings): boolean {
  return s.hair > 0 || s.shoes !== "scan" || s.hands === "meshy";
}
