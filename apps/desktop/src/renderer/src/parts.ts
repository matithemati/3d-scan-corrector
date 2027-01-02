import type { Photo, Project, RebuildSettings, Subject } from "@scan/api-types";

const CREDITS = 20; // for each part, and for each hand
export type Part = Exclude<Subject, "person">;

/** The most that Meshy can charge. 0 if nothing is sent. */
export function mostCredits(s: RebuildSettings): number {
  const hair = s.hair > 0 && s.hair_from === "meshy" ? 1 : 0;
  return CREDITS * (hair + (s.shoes === "meshy" ? 1 : 0) + (s.hands === "meshy" ? 2 : 0));
}

export const photosOf = ({ photos }: Pick<Project, "photos">, of: Subject): Photo[] => photos.filter((p) => p.of === of);

/** Whether photos of the whole person are needed. Hands made here can do with the scan alone. */
export function needsPhotos(s: RebuildSettings, project: Pick<Project, "photos">): boolean {
  const none = (part: Part) => photosOf(project, part).length === 0;
  return s.hair > 0 || (s.shoes !== "scan" && none("shoes")) || (s.hands === "meshy" && none("hands"));
}

/** Whether the parts would be made from other photos than last time: some were added, or are gone. */
export function otherPhotos(s: RebuildSettings, { photos, rebuilt }: Pick<Project, "photos" | "rebuilt">): boolean {
  const used = new Set(rebuilt?.photos);
  const added = photos.some((p) => p.of !== "person" && s[p.of] !== "scan" && !used.has(p.id));
  const there = new Set(photos.map((p) => p.id));
  return added || [...used].some((id) => !there.has(id));
}
