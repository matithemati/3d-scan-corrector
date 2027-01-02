import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type ElectronApplication, _electron, type Page } from "playwright";
import { afterAll, beforeAll, beforeEach, expect, test } from "vitest";

const desktop = join(import.meta.dirname, "..");
const dir = mkdtempSync(join(tmpdir(), "scan-app-"));
let app: ElectronApplication;
let page: Page;
const problems: string[] = [];

const engineDir = join(desktop, "../../engine");
const body = join(dir, "body ż.stl");
const face = join(dir, "face.stl");
const photo = join(dir, "front.png");
const wider = join(dir, "wider.png");
const shoe = join(dir, "but.png");
const palm = join(dir, "dłoń.png");
/** A person scanned upside down in centimetres, standing on a fused floor, a matching front "photo", one of a wider jaw, and
 * close-ups of a shoe and of a hand. */
const makeInput = `
import sys, numpy as np
from PIL import Image
from scan_engine.geometry.io import write_stl
from scan_engine.vision.render import Camera, Renderer, shade_clay
from tests.fixtures import synthetic as syn
mesh = syn.add_islands(syn.body_scan(floor=True, step=6.0), 3)
write_stl(sys.argv[1], mesh.transformed(syn.UPSIDE_DOWN @ syn.transform(scale=0.1)))
move = syn.UPSIDE_DOWN @ syn.transform(scale=0.1, euler_deg=(4, 5, 3), offset=(2, 1, 1))
write_stl(sys.argv[3], syn.face_scan(step=3.0).transformed(move))
camera = Camera(np.array([40.0, 1580, 900]), np.array([0, 1540, 0.0]), 900, 1200, focal_px=1000)
for path, jaw in ((sys.argv[2], 52.0), (sys.argv[4], 60.0)):
    rays = Renderer(syn.body_scan(step=5.0, jaw_width=jaw))
    Image.fromarray(shade_clay(rays.cast(camera), camera)).save(path)
from tests.fixtures.close_ups import LEFT, hand_photo, shoe_photo
from tests.fixtures.hands import hand
Image.fromarray(shoe_photo(90, 20, [LEFT])[0]).save(sys.argv[5])
Image.fromarray(hand_photo(hand(curl=0.03))[0]).save(sys.argv[6])
`;

/** Native dialogs can't be driven, so answer them directly. */
async function answer(...paths: string[]) {
  await app.evaluate(({ dialog }, filePaths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths });
    dialog.showSaveDialog = async () => ({ canceled: false, filePath: filePaths[0]! });
  }, paths);
}
const region = (name: string) => page.getByRole("region", { name });
const press = (name: string) => page.getByRole("button", { name, exact: true }).click();

/** Answers like Claude would. With it, the engine neither reaches Anthropic nor the system's key store. */
const standIns: ChildProcess[] = [];
const KEY = "sk-ant-test-0123456789-good";
const MESHY_KEY = "msy_stand_in_key_for_tests";
async function standIn(name: "claude" | "meshy"): Promise<string> {
  const child = spawn("uv", ["run", "python", "-m", `tests.fixtures.fake_${name}`], {
    cwd: engineDir,
    stdio: ["pipe", "pipe", "inherit"],
  });
  standIns.push(child);
  return new Promise((done, failed) => {
    child.stdout!.once("data", (d: Buffer) => done(d.toString().trim()));
    child.once("exit", () => failed(new Error(`The stand-in for ${name} did not start.`)));
  });
}

beforeAll(async () => {
  execFileSync("uv", ["run", "python", "-c", makeInput, body, photo, face, wider, shoe, palm], {
    cwd: engineDir,
    env: { ...process.env, PYTHONPATH: engineDir },
  });
  // Set SCAN_APP to test a packaged app instead of the development build.
  const packaged = process.env.SCAN_APP;
  const profile = `--user-data-dir=${join(dir, "profile")}`;
  const [claude, meshy] = await Promise.all([standIn("claude"), standIn("meshy")]);
  const env = { ...process.env, SCAN_ENGINE_TEST_API: claude, SCAN_ENGINE_TEST_MESHY: meshy } as Record<string, string>;
  app = await _electron.launch(
    packaged ? { executablePath: packaged, args: [profile], env } : { args: [desktop, profile], env },
  );
  page = await app.firstWindow();
  if (process.env.CI) page.setDefaultTimeout(180_000); // GitHub's machines take four times as long as a Mac
  // React Three Fiber 9 still uses a class that Three.js has renamed.
  const known = "THREE.Clock: This module has been deprecated.";
  page.on("console", (m) => {
    if (/\/(key|meshy\/balance)$/.test(m.location().url)) return; // Chromium reports the wrong keys typed on purpose
    if (m.text().includes("GPU stall due to ReadPixels")) return; // screenshots on a computer without a graphics card
    if (["error", "warning"].includes(m.type()) && !m.text().startsWith(known)) problems.push(m.text());
  });
  page.on("pageerror", (e) => problems.push(e.message));
  await page.getByText("Silnik 3D gotowy").waitFor({ timeout: 45_000 });
});
// The log on GitHub then tells what the app was showing. The people and files in these tests are made up.
beforeEach(({ onTestFailed }) => {
  onTestFailed(async () => {
    console.log(`On screen:\n${await page.locator("body").innerText()}\nProblems: ${problems.join("\n")}`);
  });
});
afterAll(async () => {
  for (const child of standIns) child.stdin!.end();
  await app?.close();
});

test("is in Polish until English is chosen", async () => {
  const menus = () => app.evaluate(({ Menu }) => Menu.getApplicationMenu()!.items.map((i) => i.label));
  const lang = () => page.evaluate(() => document.documentElement.lang);
  await page.getByRole("button", { name: "Nowy projekt" }).first().waitFor();
  expect(await lang()).toBe("pl");
  expect(await menus()).toContain("Edycja");
  await app.evaluate(({ dialog }) => {
    dialog.showSaveDialog = dialog.showOpenDialog = async (...all: unknown[]) => {
      (globalThis as Record<string, unknown>).title = (all.at(-1) as { title: string }).title;
      return { canceled: true, filePath: "", filePaths: [] };
    };
  });
  await press("Otwórz projekt");
  await expect.poll(() => app.evaluate(() => (globalThis as Record<string, unknown>).title)).toBe("Otwórz projekt");

  await press("Ustawienia");
  await page.getByLabel("Język (Language)").last().selectOption("English");
  await page.getByRole("dialog", { name: "Settings" }).getByRole("button", { name: "Close" }).click();
  expect(await lang()).toBe("en");
  await expect.poll(menus).toContain("Edit");
  // It stays that way the next time.
  await page.reload();
  await page.getByText("Engine ready").waitFor();
  await expect.poll(menus).toContain("Edit");
});

test("creates a project", async () => {
  await answer(join(dir, "Test ż"));
  await press("New project");
  await page.getByRole("heading", { name: "Test ż", exact: true }).waitFor();
});

test("imports a body scan upright, in the right unit and without its floor", async () => {
  await answer(body);
  await region("Body scan").getByRole("button", { name: "Choose STL" }).click();
  await region("Cleaned scan").waitFor();
  const height = Number.parseFloat(await region("Size").getByRole("definition").first().innerText());
  expect(height).toBeGreaterThan(168.5);
  expect(height).toBeLessThan(171);
  expect(await region("Cleaned scan").innerText()).toMatch(/Closed[\s\S]*Floor\s*Removed[\s\S]*3 removed/);
  expect(await region("Original file").innerText()).toContain("3 floating pieces");
  await page.getByText("Still checking").waitFor({ state: "detached" });
});

/** Share of the 3D view drawn in one exact colour, give or take antialiasing. */
async function colourShare(colour: [number, number, number], half?: "left" | "right") {
  const box = (await page.locator("canvas").boundingBox())!;
  const width = half ? box.width / 2 - 20 : box.width;
  const clip = { ...box, width, x: half === "right" ? box.x + box.width - width : box.x };
  const png = (await page.screenshot({ clip })).toString("base64");
  return page.evaluate(
    async ([data, [r, g, b]]) => {
      const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
      const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
      const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
      context.drawImage(image, 0, 0);
      const p = context.getImageData(0, 0, image.width, image.height).data;
      let n = 0;
      for (let i = 0; i < p.length; i += 4)
        if (Math.abs(p[i]! - r) + Math.abs(p[i + 1]! - g) + Math.abs(p[i + 2]! - b) < 60) n++;
      return (4 * n) / p.length;
    },
    [png, colour] as const,
  );
}

/** Share of the 3D view covered by the clay-coloured scan, and how wide it is relative to its height. */
async function seen() {
  await page.getByText("Loading the 3D view").waitFor({ state: "detached" });
  await page.waitForTimeout(300);
  const png = (await page.locator("canvas").screenshot()).toString("base64");
  return page.evaluate(async (data) => {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
    const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
    context.drawImage(image, 0, 0);
    const p = context.getImageData(0, 0, image.width, image.height).data;
    let n = 0;
    let [x0, x1, y0, y1] = [1e9, 0, 1e9, 0];
    for (let i = 0; i < p.length; i += 4) {
      if (p[i]! < 60 || p[i]! - p[i + 2]! < 15) continue;
      const [x, y] = [(i / 4) % image.width, Math.floor(i / 4 / image.width)];
      [x0, x1, y0, y1, n] = [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y), n + 1];
    }
    return { share: (4 * n) / p.length, shape: (x1 - x0) / (y1 - y0) };
  }, png);
}

test("shows the scan, and turns it before the engine is asked to", async () => {
  const front = await seen();
  expect(front.share).toBeGreaterThan(0.05);
  expect(front.shape).toBeGreaterThan(0.25);
  expect(front.shape).toBeLessThan(0.5);
  await press("Tip forward");
  await page.getByRole("button", { name: "Apply changes" }).waitFor();
  expect((await seen()).shape).toBeGreaterThan(1);
  await press("Discard");
  expect((await seen()).shape).toBeCloseTo(front.shape, 1);
});

test("keeps the floor when asked, and goes back", async () => {
  await page.getByLabel("Remove the floor").uncheck();
  await press("Apply changes");
  await region("Cleaned scan").getByText("Floor").waitFor({ state: "detached" });
  await page.getByLabel("Remove the floor").check();
  await press("Apply changes");
  await region("Cleaned scan").getByText("Floor").waitFor();
});

test("rescales to a known height", async () => {
  await page.getByLabel("Person's real height").fill("180,0");
  await press("Rescale");
  await region("Size").getByText("180.0 cm").waitFor();
});

test("adds photos with a suggested angle that can be corrected", async () => {
  await answer(photo);
  await press("Add photos");
  const row = page.getByRole("group", { name: "front.png" });
  await row.locator("img").waitFor();
  expect(await row.getByLabel("Angle").inputValue()).toBe("front");
  await row.getByLabel("Angle").selectOption("Right 3/4");
  await expect.poll(() => row.getByLabel("Angle").inputValue()).toBe("right_three_quarter");
  await row.getByText("Not sure").waitFor({ state: "detached" });
});

test("shows a readable error for a broken file and keeps working", async () => {
  const file = join(dir, "broken.stl");
  writeFileSync(file, "nonsense");
  await answer(file);
  await region("Face scan").getByRole("button").click();
  await page.getByText("not a valid STL").waitFor();
});

const RED: [number, number, number] = [226, 70, 59];
async function drawn() {
  await page.getByText("Loading the 3D view").waitFor({ state: "detached" });
  await page.waitForTimeout(400);
}

test("merges the two scans and shows the seam", async () => {
  expect(await region("Merged model").innerText()).toContain("Needs both");
  await answer(face);
  await region("Face scan").getByRole("button").click();
  await region("Merged model").getByRole("button", { name: "Merge scans" }).click();
  await region("Fit").getByText("match well").waitFor();
  expect(await region("Result").innerText()).toMatch(/Height\s*180\.0 cm/);
  await drawn();
  expect(await colourShare(RED)).toBe(0);
  await page.getByLabel("Show where the two scans meet").check();
  await drawn();
  expect(await colourShare(RED)).toBeGreaterThan(0.0005);
});

test("shows the surface in different ways", async () => {
  const show = page.getByLabel("Show surface as");
  expect(await show.inputValue()).toBe("seam");
  const pictures = new Set<string>();
  for (const look of ["clay", "normals", "curvature", "wireframe", "seam"]) {
    await show.selectOption(look);
    await drawn();
    pictures.add((await page.locator("canvas").screenshot()).toString("base64"));
    if (look === "normals") expect(await colourShare([128, 128, 255])).toBeGreaterThan(0.01);
  }
  expect(pictures.size).toBe(5);
  expect(await page.getByLabel("Show where the two scans meet").isChecked()).toBe(true);
});

test("compares before and after with a slider", async () => {
  // The seam is only drawn on the merged model, which tells the halves apart.
  await press("Compare with body scan");
  const slider = page.getByRole("slider", { name: "Compare Body scan with Merged model" });
  await slider.waitFor();
  await drawn();
  const both = [await colourShare(RED, "left"), await colourShare(RED, "right")];
  expect(both[0]).toBe(0);
  expect(both[1]).toBeGreaterThan(0.0005);

  const box = (await page.locator("canvas").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + 200);
  await page.mouse.down();
  await page.mouse.move(box.x + 5, box.y + 200, { steps: 5 });
  await page.mouse.up();
  expect(Number(await slider.getAttribute("aria-valuenow"))).toBeLessThan(5);
  await drawn();
  expect(await colourShare(RED, "left")).toBeGreaterThan(0.0005);
  for (let i = 0; i < 60; i++) await slider.press("ArrowRight");
  await drawn();
  expect(await colourShare(RED)).toBe(0);
  await press("Stop comparing");
  await drawn();
  expect(await colourShare(RED)).toBeGreaterThan(0.001);
});

test("merges with pins placed by hand", async () => {
  await press("Place pins by hand");
  const names = ["Right eye", "Left eye", "Tip of the nose", "Lowest point of the chin"];
  // Positions within the zoomed-in head, as a share of the view's height from its centre.
  const places = [[-0.13, 0.08], [0.13, 0.08], [0, 0.0], [0, -0.23]] as const;
  await page.getByText("Loading the 3D view").first().waitFor({ state: "detached" });
  await page.waitForTimeout(1000);
  for (const [i, name] of names.entries()) {
    for (const canvas of await page.locator("canvas").all()) {
      const box = (await canvas.boundingBox())!;
      const [x, y] = places[i]!;
      const unit = Math.min(box.height, box.width);
      await page.mouse.click(box.x + box.width / 2 + x * unit, box.y + box.height / 2 - y * unit);
    }
    await expect
      .poll(() => page.getByRole("listitem").filter({ hasText: name }).innerText())
      .toContain("Done");
  }
  await press("Merge with pins");
  await region("Fit").getByText("with your pins").waitFor();
  expect(await region("Fit").innerText()).toContain("match well");
});

/** How well two pictures of the photo view agree on where the person is: 1 is perfect. */
async function overlap(pictures: { png: string; background: [number, number, number] }[]) {
  return page.evaluate(async (all) => {
    const masks = await Promise.all(
      all.map(async ({ png, background: [r, g, b] }) => {
        const bytes = Uint8Array.from(atob(png), (c) => c.charCodeAt(0));
        const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
        const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
        context.drawImage(image, 0, 0);
        const p = context.getImageData(0, 0, image.width, image.height).data;
        return Array.from({ length: p.length / 4 }, (_, i) => {
          const off = Math.abs(p[4 * i]! - r) + Math.abs(p[4 * i + 1]! - g) + Math.abs(p[4 * i + 2]! - b);
          return off > 30;
        });
      }),
    );
    let [both, any] = [0, 0];
    masks[0]!.forEach((a, i) => {
      if (a && masks[1]![i]) both++;
      if (a || masks[1]![i]) any++;
    });
    return both / any;
  }, pictures);
}

test("lays the model over a photo", async () => {
  const row = page.getByRole("group", { name: "front.png" });
  await row.getByLabel("Angle").selectOption("Front");
  await press("Match photos");
  await row.getByText("Matched", { exact: true }).waitFor();
  await press("Compare front.png with the model");
  await region("Differences").waitFor();
  const view = page.getByRole("img", { name: "front.png with the model on top" });
  await view.locator("canvas").waitFor();
  await drawn();
  const [green, red] = [[70, 220, 110], [255, 70, 60]] as [number, number, number][];
  expect(await colourShare(green!)).toBeGreaterThan(0.0003);
  expect(await colourShare(red!)).toBeGreaterThan(0.0003);

  await page.getByLabel("Show outlines").uncheck();
  // The person ends at the edge of the photo and the model doesn't, so look at the inside of the photo only.
  const picture = (await view.locator("img").boundingBox())!;
  const frame = (await view.boundingBox())!;
  const [x, y] = [Math.max(picture.x, frame.x) + 2, Math.max(picture.y, frame.y) + 50];
  const right = Math.min(picture.x + picture.width, frame.x + frame.width) - 2;
  const bottom = Math.min(picture.y + picture.height, frame.y + frame.height) - 60;
  const clip = { x, y, width: right - x, height: bottom - y };
  const shot = async () => (await page.screenshot({ clip })).toString("base64");
  const strength = page.getByLabel("Model over the photo");
  await strength.fill("0");
  await drawn();
  const person = await shot();
  await strength.fill("1");
  await view.locator("img").evaluate((e) => (e.style.visibility = "hidden"));
  await drawn();
  const model = await shot();
  await view.locator("img").evaluate((e) => (e.style.visibility = ""));
  const share = await overlap([
    { png: person, background: [255, 255, 255] },
    { png: model, background: [23, 25, 28] },
  ]);
  expect(share).toBeGreaterThan(0.95);

  // The photo and the model move together.
  const before = await view.locator("img").boundingBox();
  await press("Zoom in");
  await page.mouse.move(frame.x + 300, frame.y + 300);
  await page.mouse.down();
  await page.mouse.move(frame.x + 340, frame.y + 330, { steps: 4 });
  await page.mouse.up();
  expect((await view.locator("img").boundingBox())!.width).toBeCloseTo(1.5 * before!.width, 0);
  await press("Reset view");
  expect(await view.locator("img").boundingBox()).toEqual(before);

  await row.getByLabel("Angle").selectOption("Left 3/4");
  await row.getByText("out of date").waitFor();
  await row.getByLabel("Angle").selectOption("Front");
  await row.getByText("Matched", { exact: true }).waitFor();
});

test("matches a photo with pins placed by hand", async () => {
  await press("Place pins by hand");
  await page.getByText("Loading the").first().waitFor({ state: "detached" });
  await page.waitForTimeout(800);
  const model = (await page.locator("canvas").boundingBox())!;
  const picture = (await page.getByRole("img", { name: "Photo" }).locator("img").boundingBox())!;
  const unit = Math.min(model.height, model.width);
  // The eye corners, nose and chin: shares of the model view, and pixels of the photo.
  const places = [[-0.13, 0.08, 390, 521], [0.13, 0.08, 501, 521], [0, 0, 443, 556], [0, -0.23, 446, 653]] as const;
  const scale = picture.height / 1200;
  for (const [u, v, x, y] of places) {
    await page.mouse.click(model.x + model.width / 2 + u * unit, model.y + model.height / 2 - v * unit);
    await page.mouse.click(picture.x + x * scale, picture.y + y * scale);
  }
  expect(await page.getByRole("listitem").filter({ hasText: "Pin " }).count()).toBe(4);
  await press("Match with pins");
  await page.getByRole("button", { name: "Change pins" }).waitFor();
  await press("Go back to automatic matching");
  await page.getByRole("button", { name: "Place pins by hand" }).waitFor();
  await press("Close photo");
  await region("Fit").waitFor();
});

test("goes on with a photo that shows a wider jaw", async () => {
  await page.getByRole("group", { name: "front.png" }).getByRole("button", { name: /Remove/ }).click();
  await page.getByRole("group", { name: "front.png" }).waitFor({ state: "detached" });
  await answer(wider);
  await press("Add photos");
  const row = page.getByRole("group", { name: "wider.png" });
  await row.getByLabel("Angle").selectOption("Front");
  await press("Match photos");
  await row.getByText("Matched", { exact: true }).waitFor();
});

test("keeps the API key out of the page", async () => {
  await region("Corrections").getByRole("button", { name: "Refine with Claude" }).click();
  await region("Refine with Claude").getByRole("button", { name: "Add your API key" }).click();
  const settings = page.getByRole("dialog", { name: "Settings" });
  const claude = settings.getByRole("region", { name: "Anthropic API key" });
  await claude.getByLabel("Paste your key").fill("hello");
  await claude.getByRole("button", { name: "Save and test" }).click();
  await claude.getByRole("status").getByText("sk-ant-").waitFor();
  await claude.getByLabel("Paste your key").fill(KEY);
  await claude.getByRole("button", { name: "Save and test" }).click();
  await claude.getByText("It works with this model").waitFor();
  await claude.getByRole("button", { name: "Test connection" }).click();
  await claude.getByText("Connected.").waitFor();
  await settings.getByLabel("Claude Opus 5.6").check();
  expect(await settings.innerText()).toContain("30 days");
  const kept = await page.evaluate(() => document.documentElement.outerHTML + JSON.stringify(localStorage));
  expect(kept).not.toContain(KEY);
  await settings.getByRole("button", { name: "Close" }).click();
  await region("Refine with Claude").getByText("Claude Opus 5.6").waitFor();
  await region("Refine with Claude").getByRole("button", { name: "Change" }).click();
  await settings.getByLabel("Claude Sonnet 5.6").check();
  await settings.getByRole("button", { name: "Close" }).click();
});

test("refines the face, and each correction can be switched off", async () => {
  const start = region("Refine with Claude");
  await start.getByText("Claude Sonnet 5.6").waitFor();
  expect(await start.innerText()).toMatch(/about \$0\.\d\d[\s\S]*\$\d\.\d\d, never more[\s\S]*1 photo, without the background/);
  await start.getByRole("button", { name: "Start", exact: true }).click();
  const first = page.getByRole("group", { name: "Pass 1" });
  await region("History").getByText("nothing more to correct").waitFor();
  expect(await first.innerText()).toMatch(/closer to the photos/);
  const fix = first.getByLabel(/^Jaw wider, \d\.\d mm/);
  expect(await fix.isChecked()).toBe(true);
  await region("Corrections").getByText("1 correction is part of the model.").waitFor();
  await press("Compare with uncorrected model");
  await page.getByRole("slider", { name: "Compare Uncorrected model with Corrected" }).waitFor();
  await drawn();

  await fix.click();
  await region("Corrections").getByText("No correction is switched on.").waitFor();
  await page.getByRole("slider", { name: /^Compare/ }).waitFor({ state: "detached" });
  await fix.click();
  await region("Corrections").getByText("1 correction is part of the model.").waitFor();

  // The user can make it weaker, and go back.
  const strength = first.getByRole("slider", { name: /^Strength of Jaw wider/ });
  await strength.fill("0.5");
  await strength.press("ArrowRight");
  await first.getByLabel(/^Jaw wider, 0\.6 mm/).waitFor();
  await first.getByRole("button", { name: /^Back to \d\.\d mm, as measured/ }).click();
  await first.getByRole("button", { name: /^Back to/ }).waitFor({ state: "detached" });
  await first.getByRole("button", { name: "Go back to before this pass" }).click();
  await region("Corrections").getByText("No correction is switched on.").waitFor();
  await fix.click();
  await region("Corrections").getByText("1 correction is part of the model.").waitFor();
  await page.getByRole("group", { name: "wider.png" }).getByText("Matched", { exact: true }).waitFor();
  await page.getByRole("complementary", { name: "Refinement" }).getByRole("button", { name: "Close" }).click();
  await region("Fit").waitFor();
  // Neither the project nor the app's own files hold the key.
  for (const entry of readdirSync(dir, { recursive: true, withFileTypes: true }))
    if (entry.isFile()) expectNoKey(join(entry.parentPath, entry.name), () => locked.push(join(entry.parentPath, entry.name)));
});

const locked: string[] = []; // On Windows nobody can read these until the app has ended
function expectNoKey(file: string, busy: () => void) {
  let content: Buffer;
  try {
    content = readFileSync(file);
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "EBUSY") throw e;
    return busy();
  }
  expect(content.includes(KEY), file).toBe(false);
}

/** Pixels of the 3D view, without what lies on top of it, and how much two of them differ. */
async function view3d(): Promise<string> {
  await page.getByText("Loading the 3D view").waitFor({ state: "detached" });
  await page.mouse.move(5, 5);
  await page.waitForTimeout(400);
  return (await page.locator("canvas").screenshot()).toString("base64");
}
const apart = (a: string, b: string) =>
  page.evaluate(
    async (shots) => {
      const [one, two] = await Promise.all(
        shots.map(async (data) => {
          const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
          const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
          const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
          context.drawImage(image, 0, 0);
          return context.getImageData(0, 0, image.width, image.height).data;
        }),
      );
      let sum = 0;
      for (let i = 0; i < one!.length; i++) sum += Math.abs(one![i]! - two![i]!);
      return sum;
    },
    [a, b],
  );

test("retouches by hand, with a preview that matches the result", async () => {
  await region("Corrections").getByRole("button", { name: "Retouch by hand" }).click();
  const panel = region("Retouch by hand");
  const original = await view3d();
  const box = (await page.locator("canvas").boundingBox())!;
  const drag = async (from: [number, number], to: [number, number]) => {
    const at = ([u, v]: [number, number]) => [box.x + box.width / 2 + u * box.height, box.y + box.height / 2 - v * box.height] as const;
    await page.mouse.move(...at(from));
    await page.mouse.down();
    await page.mouse.move(...at(to), { steps: 8 });
    await page.mouse.up();
  };

  await panel.getByRole("button", { name: "Raise" }).click();
  await panel.getByRole("slider", { name: "Strength" }).fill("1");
  await drag([-0.1, 0.17], [0.1, 0.17]);
  await panel.getByText("1 change is only a preview so far.").waitFor();
  const raised = await view3d();
  const effect = await apart(original, raised);
  expect(effect).toBeGreaterThan(10_000);

  await panel.getByRole("button", { name: "Undo" }).click();
  expect(await apart(original, await view3d())).toBeLessThan(effect / 100);
  await page.keyboard.press("ControlOrMeta+Shift+z");
  expect(await apart(raised, await view3d())).toBeLessThan(effect / 100);

  await panel.getByRole("button", { name: "Pin" }).click();
  await drag([0, 0], [0.03, 0.02]);
  await panel.getByRole("button", { name: "Smooth" }).click();
  await drag([-0.05, -0.2], [0.05, -0.2]);
  await panel.getByText("3 changes are only a preview so far.").waitFor();
  const preview = await view3d();
  expect(await apart(raised, preview)).toBeGreaterThan(effect / 10);

  // What isn't applied yet survives a look at something else.
  await region("Corrections").getByRole("button", { name: "Show corrections" }).click();
  await region("Corrections").getByRole("button", { name: "Retouch by hand" }).click();
  expect(await apart(preview, await view3d())).toBeLessThan(effect / 50);

  await panel.getByRole("button", { name: "Apply to model" }).click();
  await region("Corrections").getByText("1 correction and 3 changes by hand are part of the model.").waitFor();
  await page.waitForTimeout(500);
  const result = await view3d();
  expect(await apart(preview, result)).toBeLessThan(effect / 5);

  // Beside the model, the mouse turns the view instead.
  await panel.getByRole("button", { name: "Lower" }).click();
  const edge = Math.max(-0.48, (15 - box.width / 2) / box.height); // the window is narrow on a small screen
  await drag([edge, 0.3], [edge + 0.08, 0.3]);
  expect(await apart(result, await view3d())).toBeGreaterThan(effect);
  expect(await panel.getByRole("button", { name: "Undo" }).isDisabled()).toBe(true);

  const list = region("Made by hand");
  expect(await list.getByRole("listitem").allInnerTexts()).toHaveLength(3);
  await list.getByRole("checkbox", { name: /^Smoothed/ }).click();
  await region("Corrections").getByText("1 correction and 2 changes by hand are part of the model.").waitFor();
  await list.getByRole("button", { name: /^Remove Moved/ }).click();
  await region("Corrections").getByText("1 correction and 1 change by hand are part of the model.").waitFor();
  await panel.getByRole("button", { name: "Look around" }).click();
  await press("Compare with uncorrected model");
  await page.getByRole("slider", { name: "Compare Uncorrected model with Now" }).waitFor();
  await page.getByRole("complementary", { name: "Retouching" }).getByRole("button", { name: "Close" }).click();
  await region("Fit").waitFor();
});

test("corrects only what the pencil has marked", async () => {
  await region("Corrections").getByRole("button", { name: "Mark with a pencil" }).click();
  const original = await view3d();
  const pencil = region("Mark with a pencil");
  const correct = region("Correct the marked place");
  await correct.getByText("Nothing is marked yet.").waitFor();
  expect(await correct.getByRole("button", { name: "Even out" }).isDisabled()).toBe(true);
  const box = (await page.locator("canvas").boundingBox())!;
  /** A line around a place, in shares of the height of the view. */
  const around = async (u: number, v: number, r: number) => {
    const at = (a: number) => [box.x + box.width / 2 + (u + r * Math.cos(a)) * box.height, box.y + box.height / 2 - (v + r * Math.sin(a)) * box.height] as const;
    await page.mouse.move(...at(0));
    await page.mouse.down();
    for (let i = 1; i <= 24; i++) await page.mouse.move(...at((2 * Math.PI * i) / 24), { steps: 2 });
    await page.mouse.up();
  };
  await around(0, 0, 0.08);
  const marked = await view3d();
  const ink = await apart(original, marked);
  expect(ink).toBeGreaterThan(10_000);
  // The inside is marked as well, not only the line.
  const inside = { x: box.x + box.width / 2 - 20, y: box.y + box.height / 2 - 20, width: 40, height: 40 };
  const blue = await page.evaluate(async (data) => {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const image = await createImageBitmap(new Blob([bytes], { type: "image/png" }));
    const context = new OffscreenCanvas(image.width, image.height).getContext("2d")!;
    context.drawImage(image, 0, 0);
    const p = context.getImageData(0, 0, image.width, image.height).data;
    let n = 0;
    for (let i = 0; i < p.length; i += 4) if (p[i + 2]! > p[i]! + 20) n++;
    return (4 * n) / p.length;
  }, (await page.screenshot({ clip: inside })).toString("base64"));
  expect(blue).toBeGreaterThan(0.95);
  await pencil.getByRole("button", { name: "Undo" }).click();
  expect(await apart(original, await view3d())).toBeLessThan(ink / 100);

  await around(0, 0.18, 0.05);
  await correct.getByRole("button", { name: "Even out" }).click();
  const last = region("Last marked place");
  await last.getByLabel(/^Marked place evened out, \d+\.\d mm/).waitFor();
  await correct.getByText("Nothing is marked yet.").waitFor();
  await region("Corrections").getByText("2 corrections and 1 change by hand are part of the model.").waitFor();
  expect(await last.innerText()).toContain("free of charge");
  await last.getByLabel(/^Marked place evened out/).click();
  await region("Corrections").getByText("1 correction and 1 change by hand are part of the model.").waitFor();

  // Not the nose: what the detector measures on this face differs between computers, and could speak against it.
  await around(0, 0.18, 0.05);
  await correct.getByLabel("What is wrong there? (optional)").fill("The forehead is too flat");
  expect(await correct.innerText()).toMatch(/about \$0\.\d\d[\s\S]*never more[\s\S]*close-up of the marked place from 1 photo/);
  await correct.getByRole("button", { name: "Correct with Claude" }).click();
  const fix = last.getByLabel(/^Marked place fuller, \d\.\d mm/);
  await fix.waitFor();
  expect(await last.innerText()).toContain("The forehead is too flat");
  expect(await fix.isChecked()).toBe(true);
  const after = await view3d();
  expect(await apart(original, after)).toBeGreaterThan(1000);
  await fix.click();
  await region("Corrections").getByText("1 correction and 1 change by hand are part of the model.").waitFor();
  await page.getByRole("complementary", { name: "Marking" }).getByRole("button", { name: "Close" }).click();
  await region("Fit").waitFor();
});

test("offers new hair, shoes and hands, and keeps the model when they can't be made", async () => {
  await press("Improve hair, shoes and hands");
  const before = await view3d();
  const panel = region("Choose what to make anew");
  const hair = panel.getByLabel(/^Hair/);
  const shoes = panel.getByLabel(/^Shoes/);
  const hands = panel.getByLabel(/^Hands/);
  const apply = panel.getByRole("button", { name: "Apply" });
  expect(await hair.inputValue()).toBe("1");
  for (const part of [shoes, hands]) expect(await part.inputValue()).toBe("local");
  expect(await apply.isEnabled()).toBe(true);
  // With everything as scanned there is nothing to do.
  for (const part of [hair, shoes, hands]) await part.selectOption("As scanned");
  expect(await apply.isDisabled()).toBe(true);

  // The figure has no shoes, and its photo shows only the upper half.
  await shoes.selectOption("Made on this computer, free");
  await apply.click();
  await panel.getByText(/The two shoes can't be told apart|No photo shows both shoes/).waitFor();
  expect(await apart(before, await view3d())).toBe(0);
  await region("Corrections").getByText("1 correction and 1 change by hand are part of the model.").waitFor();
  await shoes.selectOption("As scanned");
});

test("takes photos of nothing but shoes and hands", async () => {
  const panel = region("Choose what to make anew");
  const shoes = panel.getByRole("group", { name: "Photos of the shoes" });
  const hands = panel.getByRole("group", { name: "Photos of the hands" });
  expect(await shoes.count() + (await hands.count())).toBe(0); // both stay as scanned
  await panel.getByLabel(/^Shoes/).selectOption("Made on this computer, free");
  await answer(shoe);
  await shoes.getByRole("button", { name: "Add photos of the shoes" }).click();
  const row = shoes.getByRole("group", { name: "but.png" });
  await row.locator("img").waitFor();
  expect(await row.getByLabel("What it shows").inputValue()).toBe("left"); // its outer side

  await panel.getByLabel(/^Hands/).selectOption("Made on this computer, free");
  await hands.getByRole("button", { name: "Add photos of the hands" }).click(); // still the shoe
  await hands.getByText("but.png: no hand can be made out").waitFor();
  await answer(palm);
  await hands.getByRole("button", { name: "Add photos of the hands" }).click();
  const mine = hands.getByRole("group", { name: "dłoń.png" });
  await mine.locator("img").waitFor();
  await mine.getByLabel("What it shows").selectOption("Right hand");
  await expect.poll(() => mine.getByLabel("What it shows").inputValue()).toBe("right");
  // They are kept apart from the photos of the whole person, which are all matched.
  expect(await region("Photos").getByRole("group").count()).toBe(1);
  expect(await region("Photos").getByRole("button", { name: "Match photos" }).count()).toBe(0);
  for (const r of [row, mine]) await r.getByRole("button", { name: "Remove" }).click();
  await expect.poll(() => panel.locator(".photo").count()).toBe(0);
  for (const part of [/^Shoes/, /^Hands/]) await panel.getByLabel(part).selectOption("As scanned");
});

test("sends nothing to Meshy without a key and a yes", async () => {
  const panel = region("Choose what to make anew");
  const sending = panel.getByRole("group", { name: "Sending to Meshy" });
  const apply = panel.getByRole("button", { name: "Apply" });
  expect(await sending.count()).toBe(0);
  await panel.getByLabel(/^Hands/).selectOption("From Meshy, for credits");
  await sending.getByText("Costs up to 40 credits.").waitFor();
  expect(await apply.isDisabled()).toBe(true);

  await sending.getByRole("button", { name: "Add your Meshy key" }).click();
  const settings = page.getByRole("dialog", { name: "Settings" });
  const meshy = settings.getByRole("region", { name: "Meshy API key" });
  await meshy.getByLabel("Paste your key").fill("msy_a_wrong_key_for_tests");
  await meshy.getByRole("button", { name: "Save and test" }).click();
  await meshy.getByText("Meshy didn't accept the API key.").waitFor();
  await meshy.getByRole("button", { name: "Replace" }).click();
  await meshy.getByLabel("Paste your key").fill(MESHY_KEY);
  await meshy.getByRole("button", { name: "Save and test" }).click();
  await meshy.getByText("Credits on your account: 100.").waitFor();
  const kept = await page.evaluate(() => document.documentElement.outerHTML + JSON.stringify(localStorage));
  expect(kept).not.toContain(MESHY_KEY);
  await settings.getByRole("button", { name: "Close" }).click();

  const yes = sending.getByRole("checkbox", { name: "Send the cut-outs to Meshy this time" });
  expect(await apply.isDisabled()).toBe(true);
  await yes.check();
  expect(await apply.isEnabled()).toBe(true);
  // A yes doesn't cover what is chosen afterwards.
  await panel.getByLabel(/^Shoes/).selectOption("From Meshy, for credits");
  expect(await yes.isChecked()).toBe(false);
  await panel.getByLabel(/^Shoes/).selectOption("As scanned");
  await yes.check();
  await apply.click();
  // The arms of the figure end without hands, so there is nothing to send.
  await panel.getByText("No hand can be made out in the scan, so the hands can't be made anew.").waitFor();
  expect(await yes.isChecked()).toBe(false);
  await panel.getByRole("button", { name: "Close" }).click();
  await region("Fit").waitFor();
});

test("puts the colours of the photos onto the model", async () => {
  await region("Merged model").getByRole("button", { name: "Export" }).click();
  await page.getByLabel("Format").selectOption("GLB, everything in one file");
  expect(await page.getByLabel("With the colours of the photos").isDisabled()).toBe(true);
  await press("Close");

  await press("Colour the model");
  const clay = await view3d();
  const panel = region("Colours from the photos");
  expect(await panel.getByRole("checkbox").count()).toBe(1);
  await panel.getByRole("checkbox").uncheck();
  expect(await panel.getByRole("button", { name: "Create colours" }).isDisabled()).toBe(true);
  await panel.getByRole("checkbox").check();
  await panel.getByRole("button", { name: "Create colours" }).click();
  await region("Result").getByText("Filled in", { exact: true }).waitFor();
  const share = await region("Result").getByRole("definition").allInnerTexts();
  expect(share.map((s) => Number.parseInt(s, 10)).reduce((a, b) => a + b)).toBe(100);
  expect(await page.getByLabel("Show surface as").inputValue()).toBe("photo");
  const coloured = await view3d();
  expect(await apart(clay, coloured)).toBeGreaterThan(100_000);
  // From behind there is only what was filled in.
  await press("Back");
  const back = await view3d();
  await page.getByLabel("Mark what is filled in").check();
  await page.getByText("Violet: in no photo").waitFor();
  expect(await apart(back, await view3d())).toBeGreaterThan(100_000);

  await press("Export with colours");
  await page.getByLabel("Format").selectOption("OBJ, for most 3D programs");
  expect(await page.getByLabel("With the colours of the photos").isChecked()).toBe(true);
  await page.getByLabel("Triangles").selectOption("100,000");
  await page.getByLabel("Image with the colours").selectOption("2048 × 2048 pixels");
  await answer(join(dir, "kolory ż.obj"));
  await press("Save OBJ");
  const last = region("Last export");
  await last.getByText("Keep these files together").waitFor();
  const others = readdirSync(dir).filter((f) => /\.(mtl|jpg)$/.test(f));
  expect(others).toHaveLength(2);
  for (const other of others) expect(await last.innerText()).toContain(other);

  await page.getByLabel("Format").selectOption("GLB, everything in one file");
  await page.getByText("always in metres").waitFor();
  await answer(join(dir, "kolory.glb"));
  await press("Save GLB");
  await last.getByText("kolory.glb").waitFor();
  expect(readFileSync(join(dir, "kolory.glb")).toString("latin1", 0, 4)).toBe("glTF");
  await page.getByLabel("Format").selectOption("STL, for 3D printing");
  await press("Close");
  await region("Fit").waitFor();
});

test("exports a miniature that stands upright, and compares it with the original", async () => {
  await region("Merged model").getByRole("button", { name: "Export" }).click();
  await page.getByLabel("Format").selectOption("STL, for 3D printing"); // it remembers the last one
  await page.getByLabel("Height of the person").selectOption("Other height");
  await page.getByLabel("Height in centimetres").fill("0,2");
  expect(await page.getByRole("button", { name: "Save STL" }).isDisabled()).toBe(true);
  await page.getByLabel("Height in centimetres").fill("12,5");
  await region("Size").getByText("1 : 14.4").waitFor();
  await page.getByText("Includes 1 correction and 1 change by hand.").waitFor();
  await page.getByLabel("Triangles").selectOption("100,000");
  await page.getByLabel("Emphasise facial features").fill("0.5");

  // At this size, no wall can be a metre thick, and most are thicker than a tenth of a millimetre.
  await page.getByLabel("Show parts that would be too thin").check();
  await page.getByLabel("Thinnest wall").fill("1000");
  await page.getByText("100.0% of the surface").waitFor();
  await page.getByLabel("Thinnest wall").fill("0,1");
  await page.getByText(/ 0\.\d% of the surface/).waitFor();

  const file = join(dir, "mini ż.stl");
  await answer(file);
  await press("Save STL");
  await region("Last export").getByText("12.5 cm").waitFor();
  expect(await region("Last export").innerText()).toContain("mini ż.stl");

  const data = readFileSync(file);
  const triangles = data.readUInt32LE(80);
  expect(data.length).toBe(84 + 50 * triangles);
  let [low, high] = [Infinity, -Infinity];
  for (let i = 0; i < triangles; i++)
    for (let k = 0; k < 3; k++) {
      const z = data.readFloatLE(84 + 50 * i + 12 + 12 * k + 8);
      [low, high] = [Math.min(low, z), Math.max(high, z)];
    }
  expect(low).toBeCloseTo(0, 3);
  expect(high).toBeCloseTo(125, 1);

  await app.evaluate(({ shell }) => {
    shell.showItemInFolder = (path) => void ((globalThis as Record<string, unknown>).shown = path);
  });
  await press("Show file");
  await expect.poll(() => app.evaluate(() => (globalThis as Record<string, unknown>).shown)).toBe(file);

  await press("Compare with last export");
  await page.getByRole("slider", { name: "Compare Full model with Last export" }).waitFor();
  await drawn();
  await press("Close");
  await region("Fit").waitFor();
});

test("says when the merged model is out of date", async () => {
  await region("Face scan").getByRole("button", { name: "Show" }).click();
  await press("Turn left");
  await press("Apply changes");
  await region("Merged model").getByText("have changed since").waitFor();
});

test("reopens the project as it was left", async () => {
  await answer(join(dir, "Test ż.scanproj"));
  await press("Open project");
  await page.getByText("not a valid STL").waitFor({ state: "detached" });
  await region("Fit").getByText("with your pins").waitFor(); // the merged model comes first
  await region("Body scan").getByRole("button", { name: "Show" }).click();
  await region("Size").getByText("180.0 cm").waitFor();
  expect(await page.getByLabel("Angle").inputValue()).toBe("front");
  await page.getByText("Matched", { exact: true }).waitFor();
});

test("the page is isolated from Node and only sees the bridge", async () => {
  const seen = await page.evaluate(() => [
    typeof (globalThis as Record<string, unknown>).require,
    typeof (globalThis as Record<string, unknown>).process,
    Object.keys(window.scan).sort().join(),
  ]);
  expect(seen).toEqual(["undefined", "undefined", "chooseExport,chooseNewProject,choosePhotos,chooseProject,chooseStl,engine,setLanguage,showFile"]);
});

test("clean console", () => expect(problems).toEqual([]));

test("the engine exits when the app is killed", async () => {
  const pid = await app.evaluate(() => process.pid); // on Windows app.process() is a shell around the app
  const list = (command: string, args: string[]) => {
    try {
      return execFileSync(command, args, { encoding: "utf8" }).split(/\s+/).filter(Boolean);
    } catch {
      return [];
    }
  };
  const query = `(Get-CimInstance Win32_Process -Filter "ParentProcessId=${pid}" | Where-Object CommandLine -match "scan_engine").ProcessId`;
  const engines = () =>
    process.platform === "win32"
      ? list("powershell", ["-NoProfile", "-Command", query])
      : list("pgrep", ["-f", "scan_engine serve"]);
  const mine = engines().filter(
    (e) => process.platform === "win32" || list("ps", ["-o", "ppid=", "-p", e])[0] === String(pid),
  );
  expect(mine).toHaveLength(1);
  process.kill(pid, "SIGKILL");
  await expect.poll(() => engines().includes(mine[0]!), { timeout: 30_000 }).toBe(false);
  for (const file of locked) if (existsSync(file)) expectNoKey(file, () => expect.fail(`${file} is still locked`));
});
