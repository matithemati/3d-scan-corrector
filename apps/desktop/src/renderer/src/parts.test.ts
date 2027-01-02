import type { Photo, Rebuilt, RebuildSettings } from "@scan/api-types";
import { expect, test } from "vitest";
import { mostCredits, needsPhotos, otherPhotos } from "./parts";

const scanned: RebuildSettings = { hair: 0, hair_from: "local", shoes: "scan", hands: "scan" };

test("only what comes from Meshy costs credits", () => {
  expect(mostCredits({ hair: 1, hair_from: "local", shoes: "local", hands: "local" })).toBe(0);
  expect(mostCredits({ ...scanned, hands: "meshy" })).toBe(40); // two hands
  expect(mostCredits({ hair: 1, hair_from: "meshy", shoes: "meshy", hands: "meshy" })).toBe(80);
  expect(mostCredits({ ...scanned, hair_from: "meshy" })).toBe(0); // the hair stays as scanned
});

const photos = (...of: Photo["of"][]) => ({ photos: of.map((o, i) => ({ id: `${o}${i}`, of: o }) as Photo) });

test("photos of the whole person are needed only where nothing else helps", () => {
  const none = photos();
  expect(needsPhotos({ ...scanned, hands: "local" }, none)).toBe(false);
  expect(needsPhotos({ ...scanned, hands: "meshy" }, none)).toBe(true);
  expect(needsPhotos({ ...scanned, hands: "meshy" }, photos("hands"))).toBe(false);
  expect(needsPhotos({ ...scanned, shoes: "local" }, photos("hands"))).toBe(true);
  expect(needsPhotos({ ...scanned, shoes: "local" }, photos("shoes"))).toBe(false);
  expect(needsPhotos({ ...scanned, hair: 1 }, photos("shoes", "hands"))).toBe(true);
});

test("new or removed photos are a reason to make the parts again", () => {
  const s: RebuildSettings = { ...scanned, shoes: "local" };
  const rebuilt = (...ids: string[]) => ({ rebuilt: { photos: ids } as Rebuilt });
  expect(otherPhotos(s, { ...photos("person", "shoes"), ...rebuilt("person0", "shoes1") })).toBe(false);
  expect(otherPhotos(s, { ...photos("person", "shoes", "shoes"), ...rebuilt("person0", "shoes1") })).toBe(true);
  expect(otherPhotos(s, { ...photos("person", "shoes", "hands"), ...rebuilt("person0", "shoes1") })).toBe(false);
  expect(otherPhotos(s, { ...photos("person"), ...rebuilt("person0", "shoes1") })).toBe(true);
});
