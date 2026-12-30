import type { RebuildSettings } from "@scan/api-types";
import { expect, test } from "vitest";
import { mostCredits, needsPhotos } from "./parts";

const scanned: RebuildSettings = { hair: 0, hair_from: "local", shoes: "scan", hands: "scan" };

test("only what comes from Meshy costs credits", () => {
  expect(mostCredits({ hair: 1, hair_from: "local", shoes: "local", hands: "local" })).toBe(0);
  expect(mostCredits({ ...scanned, hands: "meshy" })).toBe(40); // two hands
  expect(mostCredits({ hair: 1, hair_from: "meshy", shoes: "meshy", hands: "meshy" })).toBe(80);
  expect(mostCredits({ ...scanned, hair_from: "meshy" })).toBe(0); // the hair stays as scanned
});

test("hands made on this computer need no photos", () => {
  expect(needsPhotos({ ...scanned, hands: "local" })).toBe(false);
  expect(needsPhotos({ ...scanned, hands: "meshy" })).toBe(true);
  expect(needsPhotos({ ...scanned, shoes: "local" })).toBe(true);
  expect(needsPhotos({ ...scanned, hair: 1 })).toBe(true);
});
