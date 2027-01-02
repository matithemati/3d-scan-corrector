# 3D Scan Corrector: architecture and milestone plan

## Context

You want a macOS and Windows desktop app that takes a body STL, a face STL and reference photos of a person, then cleans, merges and refines the scans to match the photos. Local code does all geometry work. Claude, on the user's own API key, inspects renders and plans corrections.

The project folder holds only a private sample, so this is a from-scratch build. Nothing gets scaffolded until you approve this plan.

**Your decisions**
- Keep the scan's expression. Photos correct proportions only.
- Outputs are both life-size and miniature.
- Internal use only, so GPL libraries are allowed.
- Apple Silicon and Windows x64 only, no Intel Macs.

## What the sample showed

I parsed both STLs in full.

| | Body | Face |
|---|---|---|
| Triangles / welded vertices | 6,049,088 / 3,024,536 | 2,573,610 / 1,296,118 |
| Encoding, units | binary, mm | binary, mm |
| Topology | closed, 1 component, no non-manifold edges | 18 components, 71 open boundary loops |
| Median edge length | 1.03 mm | 0.67 mm |

Six findings change the design compared with your brief:

1. **Both scans are upside down** (head towards −Y). A Y-up/Z-up check isn't enough, so orientation detection must cover all 6 directions plus facing.
2. **The floor is fused to the feet.** A disc of about 1.2 × 0.9 m with a domed underside holds about 1.4M triangles, 23% of the body file. The mesh passes a watertight check and is still wrong. Floor detection, removal and sole capping become a required step. Without the floor, height is about 1.62 m.
3. **The two scans already share scale and rough orientation.** The head is tilted by about 8° between them. Nose-to-crown is 154.7 mm on one and 155.2 mm on the other, with an offset of roughly 12 cm. Scale is locked to 1.0 when the estimate is within 3% (landmarks alone gave 0.990), so ICP can't introduce drift.
4. **The face scan is only about 1.3× denser than the body around the nose.** It is visibly sharper at the eyes, brows and teeth, but has holes in the hair and includes part of a chair.
5. **The photos are the accuracy limit.** The head is about 235 px tall in the front photo, or roughly 1 mm per pixel, which is coarser than the scan. WhatsApp also stripped the lens data. These photos can correct proportions but can't add fine facial detail.
6. **The pose differs, the expression matches.** In the scan one hand is on the hip; in the photos both arms hang down. Whole-body silhouette overlap would push the mesh the wrong way, so scoring is per region with arms and hair masked. Both scans show the same open smile as the photos (an early reading that the mouth was closed was wrong), so the mouth and cheeks can be compared directly. Smile masking is only needed for projects where the expressions differ.

**The best quality gain is better input:** 3–5 sharp head close-ups with a neutral face (front, both 3/4, both profiles), sent as original files. The app will warn when photos are too small.

## Architecture

```
Electron main ── starts/stops sidecar, file dialogs, passes port + session token
   │ preload (typed, context-isolated)
React + Three.js renderer ── HTTP + SSE on 127.0.0.1, random port, bearer token
   │
Python sidecar (FastAPI)
   ├─ api/       Pydantic schemas → OpenAPI → generated TypeScript types
   ├─ jobs/      one worker process per heavy job: progress, cancel, crash isolation
   ├─ geometry/  io, weld, diagnose, orient, floor, align, merge, repair, deform, export
   ├─ vision/    photo loading, masks, landmarks, camera fit, renders, metrics
   ├─ ai/        Claude client, schemas, prompts, cost, refinement loop
   └─ project/   project folder, checkpoints, history
```

- **Electron rather than Tauri:** the same Chromium/WebGL on both systems, which matters for multi-million-triangle views. Tauri would use a different web engine on each and needs Rust, which isn't installed here.
- **Meshes travel as binary buffers, not JSON.** The viewport shows a proxy of about 500k triangles. The engine keeps full resolution.
- **Deformations are solved on a proxy of about 100k vertices** and transferred smoothly to the full mesh, so fine detail survives and memory stays bounded.
- **Engine renders use CPU ray casting** (Embree), so they need no GPU or window and behave the same in tests and on both systems.

## Stack (versions checked today on PyPI and npm)

| Area | Choice |
|---|---|
| Desktop | Electron 45, electron-vite 6, electron-builder 26, TypeScript |
| UI | React 19, Three.js 0.188, React Three Fiber 9, drei, three-mesh-bvh, Zustand |
| Python | 3.13 from python-build-standalone, locked with `uv` |
| Mesh core | NumPy, SciPy, trimesh, libigl, embreex (ray casting) |
| Repair | PyMeshLab (GPL, also Poisson), PyMeshFix (AGPL), manifold3d for the final manifold check |
| Deform / UV | robust-laplacian, cholespy, fast-simplification, xatlas |
| Photos | Pillow, pillow-heif (HEIC), OpenCV, MediaPipe 1.5 (landmarks, person masks) |
| Service | FastAPI, uvicorn, Pydantic 2, keyring |
| Claude | `anthropic` 2.x, which sends API version `2026-10-21` by default |

Every compiled package above ships ready-made builds for both target systems. M0 proves they install together. **The GPL/AGPL parts mean the app can't later be distributed closed-source** unless they are replaced; they stay behind one `repair` interface to keep that possible.

**To install on this Mac:** `uv` (which fetches Python 3.13) and npm packages. Node 22 is already present. No Xcode, Rust or Blender needed.

## Processing pipeline

1. **Import and diagnose:** parse, weld (default tolerance 0.01 mm), then report everything in your brief plus orientation, floor and detail comparison. The user confirms height and scale.
2. **Normalise:** millimetres, Y-up, facing +Z, feet at 0. Remove floor, cap soles flat, drop islands.
3. **Align:** render each head, detect landmarks, cast them back to 3D, solve the transform, refine with trimmed ICP. Manual 4–6 pin mode is the fallback.
4. **Merge:** use the face scan only inside a facial mask, with the seam along the hairline and under the jaw. Bend the overlap band until both sides meet, then stitch. If that fails its checks, try again with a seam further in, up to 12 mm. Detail outside the band is untouched.
5. **Repair:** holes, self-intersections, winding, then a hard manifold/watertight gate.
6. **Refine with Claude:** see below.
7. **Optional texture:** UV unwrap, project photos, blend seams, even out lighting. Areas no photo covers (such as the back) are filled and flagged.
8. **Export:** STL (binary/ASCII, mm default), OBJ+MTL or GLB. Life-size keeps full resolution. Miniature presets take a target height and add decimation, a thin-feature warning and optional facial-detail emphasis.

## Refinement loop

**Division of labour: Claude decides what looks wrong and in which direction. Local code decides how much.** Anthropic's docs describe Claude's image coordinates as approximate, so its millimetre values are treated as hints.

For each pass:
1. Fit a perspective camera per photo from facial landmarks, leaving out the mouth and cheeks when expressions differ. Strict profiles, where landmark detection can fail, use the outline and ear instead.
2. Send labelled images per view: photo crop, matching clay render, silhouette overlay, normal map. At most 20 images per request.
3. Claude returns a score per region and a list of operations from a fixed set: `move_landmark`, `scale_region`, `offset_region`, `fit_contour`, `smooth`, `sharpen`, `reblend_seam`. Each names a region, direction, size, falloff, confidence and the view that shows it.
4. Clamp each operation (starting limits: 4 mm per face step, 8 mm total; 15 mm on the body), then search for the strength that best improves the measured fit.
5. Accept an operation only if regional silhouette and landmark error don't get worse, the mesh stays watertight, and no new self-intersections appear.
6. Claude compares before and after **without being told which is which**, to counter bias towards "improved". If it prefers "before", the pass rolls back.

Every operation is stored with its parameters and a checkpoint, so it can be toggled, rescaled or reverted. The loop stops at the pass limit (1–5, default 3) or when gains flatten.

### Claude API specifics
- Default `claude-sonnet-5-6`, optional `claude-opus-5-6`. No sampling parameters. Effort is set explicitly, starting at `medium`.
- JSON comes from **structured outputs**, because both models reject forced tool calls. Refusals, cut-off replies and `schema_enforcement_failed` are handled before any result is used.
- Each request is self-contained with a short text history, which keeps cost predictable.
- Refusal fallback to another Claude model is on by default, with a setting to turn it off.
- **Cost:** a local estimate appears before each run, with a worst-case ceiling and actual usage afterwards. My rough estimate is $0.10–0.20 per pass on Sonnet and about double on Opus, to be measured in M5.
- **Key:** stored through `keyring` in macOS Keychain or Windows Credential Manager, never returned to the UI and redacted from logs.
- **Privacy:** photos are cropped to the person first, and a notice says what gets sent. Opus 5.6 requires 30-day data retention on Anthropic's side, Sonnet 5.6 doesn't; the model picker says so.

## Project layout

```
apps/desktop/{main,preload,renderer}   packages/api-types (generated)
engine/src/scan_engine/{api,jobs,geometry,vision,ai,project}
engine/tests/{unit,integration,fixtures}
scripts/   docs/   .github/workflows/
```

The private sample stays out of git, because it is personal scan data.

## Milestones

Each one ends with something you can run and check.

| | Delivers | Done when |
|---|---|---|
| **M0 Foundations** | Repo, locked dependencies, sidecar handshake, synthetic test meshes. Quick trials of the riskiest parts: landmarks on clay renders, rendering speed, packaged Python | App opens and talks to the engine; trials pass or the plan is revised with you |
| **M1 Import and diagnose** | STL/photo import, diagnostics, orientation, scale, floor removal, basic viewer | Sample loads upright, floor gone, height about 1.62 m |
| **M2 Align and merge** | Landmarks, pins, ICP, stitching, repair | Sample becomes one watertight mesh; you judge the seam |
| **M3 Viewer and export** | All view modes, before/after slider, STL export, scale presets | Exported sample opens in your slicer |
| **M4 Photo matching** | Masks, camera fit, overlay, region metrics | Overlay lines up with your photos |
| **M5 Claude loop** | Key storage, cost display, refinement, history and rollback | Mocked loop passes; one real run with your key and approval |
| **M6 Manual tools** | Brushes, pins, strength sliders, per-fix toggles | You can override any AI change |
| **M7 Texture** | UVs, photo projection, OBJ/GLB export | Textured sample exports |
| **M8 Packaging** | `.dmg`, `.exe`, docs | Both installers start cleanly on a machine without Python |

**M3 is already useful without AI:** cleaned, merged, printable scans. It's a good point to pause and review quality.

## Verification

- **Synthetic meshes:** a generated head and body with known landmarks, exported as binary and ASCII triangle soup. Variants cover every defect in your brief plus the ones found in the sample: upside down, fused floor with dome, near-identical scale.
- **Known-answer tests:** apply a known distortion or transform, then check that the pipeline recovers it within a set tolerance.
- **Claude tests:** a fake HTTP server exercises the real SDK path: good plans, bad plans that must roll back, refusals, truncated replies, schema failures and rate limits. No key or spend needed.
- **End to end:** `scan-engine run` processes synthetic STLs headlessly from import to export. The real sample is a separate local test.
- **App:** type checks, unit tests, then a Playwright launch checking for a clean start and a working viewport.

## Risks and limits

- **Likeness is bounded by the photos.** With the current three, expect corrected proportions and a clean merge, not new facial detail.
- **Hair and the ponytail** scan poorly. They will be cleaned, not reconstructed.
- **Windows can't be tested on this Mac.** M8 needs a GitHub repository with a Windows runner, or a Windows PC you can use.
- **Installers will be unsigned**, so both systems warn on first launch. Removing the warnings needs an Apple Developer account and a Windows certificate.
- **Memory:** 6M-triangle scans are heavy. I'm targeting 16 GB machines and will measure peak use in M1 and M2.

## Milestone 0 results

| Trial | Result |
|---|---|
| Rendering | About 90 ms per 1000 px view of the 6M-triangle body, on the CPU |
| Landmarks on clay renders | Found on both scans at 0° and ±35°, and on 3 of 4 views at ±70° |
| Head alignment from landmarks alone | Median 1.3 mm, 90th percentile 2.8 mm |
| Landmarks on the photos | Front and right side work after cropping to the head; the left profile fails |
| Bundled Python | Runs with Homebrew, uv and the project blocked; 671 MB runtime, 1.0 GB app |
| Windows | Dependencies resolve from prebuilt packages. Not run on Windows yet |

**Change from the approved stack:** Open3D was dropped. Its Mac build needs a Homebrew library, so the app would have failed on any Mac without it. Embree gives pixel-identical renders. ICP will use SciPy, and Poisson will use PyMeshLab.

## Milestone 1 results

Measured on the real sample, on this Mac.

| | Body | Face |
|---|---|---|
| Orientation | Found from the face: head towards −Y, facing −Z | Same |
| Height after cleaning | 1,618.7 mm | 593.6 mm (scan only) |
| Triangles, before and after | 6,049,088 → 4,692,650 | 2,573,610 → 2,538,072 |
| Surface after cleaning | Closed, one piece | 56 open borders, 2 pieces |
| Import until visible | 25 s | 10 s |
| Slow checks afterwards | 25 s, 11 crossing triangles | 9 s, 13 crossing triangles |

Peak memory for a body import is 5.6 GB, so jobs run one at a time.

What was learned:
- **The floor isn't flat.** It bulges and tilts by up to about 1 cm. The cut follows a curved surface fitted to
  the floor, and the soles are flattened afterwards.
- **The cut sits 3 to 10 mm above the floor**, because scans round the corner between shoe and ground. The part
  above is stretched down over 8 cm of ankle, so the height stays right.
- **Photo angles need two signals.** Landmarks fail on the left profile, so the position of the face relative
  to the hair decides there. All three sample photos are tagged correctly.
- **Crossing triangles are only reported.** Milestone 2 repairs them.

## Milestone 2 results

Measured on the real sample, on this Mac.

| | Result |
|---|---|
| Fit of the two faces | Median 0.19 mm, 90% within 0.77 mm, scale unchanged |
| Step at the seam before blending | 0.18 mm |
| Merged model | 4,720,254 triangles, one closed surface, 2 holes filled, 11 crossing triangles fixed |
| Time | 35 s from pressing the button to seeing the result |
| Peak memory | 5.6 GB for one merge |

What was learned:
- **The seam follows a standard face outline**, not the detected one. Outline landmarks sit on the silhouette,
  where depth is unreliable. The path then moves to avoid holes and places where the scans disagree.
- **Only the face is taken from the face scan.** Hair, collar and neck moved between the two scans.
- **Poisson was not needed.** A failed merge is retried with a tighter seam, which keeps the original surface.
- **The face scan's irises are rougher than the body's.** The merge keeps them as scanned.
- **Pins must not decide the size.** Pins placed 3 mm off once shrank the face by 4%. The surfaces now decide,
  and the face scan is resized only when 90% of it then lies within 1.5 mm of the body. Pins up to 5 mm off end
  within 0.25 mm of the automatic result.

## Milestone 3 results

Measured on the real sample, on this Mac. All files are read back as one closed surface before they are saved.

| Export | Time | File | Surface moved by simplifying |
|---|---|---|---|
| Life size, all 4.7 million triangles | 12 s | 236 MB | Not at all |
| The same as text (ASCII) | 21 s | 995 MB | Not at all |
| 15 cm, 1 million triangles, face emphasised | 13 s | 50 MB | 0.003 mm |
| 5 cm, 100,000 triangles | 54 s | 5 MB | 0.012 mm |

Merging now takes about 44 s instead of 35, because it also saves a "before" view and the wall thickness.

What was learned:
- **A fair comparison needs equally sharp copies.** The screen copy of a body scan is evenly simplified, the
  merged one keeps the head sharp. The merge saves its own "before" copy, so the slider shows real differences.
- **The fast simplifier damages a few edges.** They are mended, and if that fails, a slower one that keeps the
  surface closed takes over (the 5 cm case).
- **A repair must not lose parts.** A closed surface can still miss a hand. Repairs that drop more than 0.1% of
  the surface are refused, and a simplified model is compared with the original.
- **Emphasis works between 0.8 and 4 mm** at life size. Finer relief is scanner noise. It never moves a point
  by more than 1.5 mm.
- **Slivers of floor remain along the soles.** The thin-parts view shows them. They matter only for miniatures.

## Milestone 4 results

Measured on the real sample, on this Mac: three full-body photos, sent through WhatsApp, without lens data.

| | Result |
|---|---|
| Time | 6–10 s per photo |
| Face outline, photo against model | Typically 0.6–0.9 mm apart |
| Landmarks away from the mouth (two of three photos) | Typically 1.4–1.6 mm apart |
| Renders of the real scan from five known cameras | Direction within 1.8°, face within 2.9 mm, no false findings |
| Feet in the whole-body view | Within 5 mm of the photo |

What was learned:
- **The scan already agrees with these photos to about what they can show.** Two findings remain: a nose 2.1 mm
  narrower in the front photo, and an edge 2.3 mm further in beside the eye. Both are close to the limit.
- **Landmarks must be compared like with like.** The detector is off by several millimetres on clay, so it looks
  at a render from the same camera, and only the change between the two counts. Changing the light alone moves
  some results by 6 mm, so measurements are repeated under four lights and with other lenses. A difference
  counts only beyond twice that spread.
- **The outline is more precise than landmarks.** Forehead, cheeks and jaw use only the outline.
- **An outline alone can be matched from absurd directions.** Mild expectations for tilt, turn and size prevent
  it. The outline of the hair is a weak hint: without it, a profile fitted almost equally well from several angles.
- **The lens can't be told from these photos.** A phone's main camera is assumed, and it can be chosen by hand.
- **The body needs its own camera.** People stand differently from one day to the next. Clothes and arms are
  centimetres off, so the body is placed loosely, by its outline and the soles of the feet.
- **Mouth and cheeks are measured but marked.** They follow the expression, which stays as scanned.

## Milestone 5 results

Tested with a stand-in for Claude that the real SDK talks to over HTTP, then with one real run on the sample
(Sonnet 5.6, three photos, four passes):

| Real run | Result |
|---|---|
| Cost, as counted by the app | $0.17, about $0.04 per pass. The estimate of $0.12 per pass is too high |
| Suggestions | Three kept: nose 1.5 mm narrower, eye outline moved by 2.9 and 1.8 mm. One contradicted by the photos |
| Before/after comparison | "Same" both times, so the changes are hardly visible |
| Largest movement | 1.9 mm |

The two eye corrections are doubtful: Claude was unsure, and only one photo shows them. Outline corrections that rest
on one photo and low confidence should be treated more carefully.

| Real sample, scripted answers | Result |
|---|---|
| Time per pass, without waiting for Claude | About 20 s |
| Four sensible suggestions | Three kept, one dropped because it fitted the photos less well |
| Three wrong suggestions | None kept: one contradicted by the photos, one fitted worse, one undone after the comparison |
| Largest movement, share of the model that moved | 1.9 mm, 1.1% |
| Surface afterwards | Closed, consistent |
| Estimate per pass, three photos | Sonnet 5.6 $0.12 (at most $0.64), Opus 5.6 $0.24 (at most $1.45) |

What differs from the plan:
- **Corrections are applied to the full model directly.** That is fast enough, so no 100k proxy is needed.
- **Only the face is corrected.** Clothes and posture make the photos unreliable for the body.
- **A correction is a region and a change**, such as "nose, narrower", instead of the planned operation names.
  Smoothing the seam stands in for `reblend_seam`.

What was learned:
- **A correction is judged only by the regions it moves.** The landmark detector reacts to the whole face: a wider
  jaw also shifted the measured eyes, and good corrections were thrown out because of it.
- **Differences within the measuring error count as none.** Otherwise noise alone rejects corrections.
- **Some corrections can't be measured in small photos.** They need Claude's before/after comparison and are marked.

How the key is kept:
- It is stored in macOS Keychain or Windows Credential Manager, chosen by hand, because the library's own choice
  can be redirected to a text file. The interface only learns whether a key is saved.
- A job gets it through a private pipe. Tests check that it is in no log, project file, event or page.
- With `SCAN_ENGINE_TEST_API` set, the app talks only to a stand-in on this computer and never opens the real store.

Corrections belong to one merged model. Merging again removes them, and the app says so first.

## Milestone 6 results

The model is now always built in the same order: merged model, Claude's corrections that are on, then the changes made
by hand. Each part can be changed later without losing the others.

- **Corrections:** a slider sets the strength from 0.1 to 4 mm, and the measured value can be restored. Corrections the
  app left out can be switched on, except those that can't be carried out. A whole pass and everything after it can
  be switched off at once.
- **By hand:** Pin drags a spot, Raise and Lower paint, Smooth removes bumps. Strokes show at once, with undo and redo,
  and become part of the model with "Apply to model". After that, each can be switched off or removed.

| Real sample | Result |
|---|---|
| Painting on 500,000 triangles | About 8 ms per frame |
| Applying five strokes to the full model | 9 s |
| Surface afterwards | Closed, one part |

What was learned:
- **A stroke has to follow the line between its points.** Measuring from the points alone left visible bands.
- **The preview and the engine are separate code**, in `retouch.ts` and `deform.py`. Both are tested against the same
  numbers in `packages/api-types/strokes.json`. The preview works on the reduced model, so small differences remain.
- **Limits:** changes by hand and corrections together move the surface by at most 15 mm, and a change that would make
  the surface run through itself is refused.

A project saved by this version can't be opened by an older build of the app.

## Milestone 7 results

An optional step puts the colours of the matched photos onto the model. The shape doesn't change, and everything
happens on this computer. The interface is now in Polish by default, with English in the settings.

- **Colouring:** every point takes its colour from the photos that see it best. Light and tint are evened out between
  photos, edges are blended, and the background is kept out. What no photo shows is filled in from its surroundings,
  and can be marked in violet.
- **Export:** STL as before, OBJ with its material and image, or GLB in one file. The surface is laid out flat with
  xatlas and the head gets a larger share of the image. The user chooses 2048, 4096 or 8192 pixels.

| Real sample | Result |
|---|---|
| Colouring | 12 s |
| Surface that no photo shows | 37%, mostly the back |
| GLB, 300,000 triangles, 4096 pixels | About 1 min, 13 MB |
| OBJ, 200,000 triangles, 2048 pixels | 90 s, 15 MB; simplifying this far takes a second, more careful pass |

What was learned:
- **Light has to be compared where two photos show the same spot.** Comparing whole photos gave the jacket a brown tint.
- **Fine detail and light have to be kept apart**, or evening out the light brings the old tint back.
- **Coloured models are limited to 500,000 triangles.** Laying out more takes too long, and the detail is in the image.

Known limits on the sample, because the person stands differently in the photos than in the scan:
- a pink stripe of the collar on the neck, and light and dark patches at the right shoulder and arm,
- shoe colours on the trouser legs (solved by building the shoes anew, see below),
- a smooth, slightly brownish fill on the back of the hair and jacket. A photo from behind would replace it.

## Hair and shoes

Added after milestone 7. An optional step gives the hair strands and builds the shoes anew from the matched photos.
Everything happens on this computer, unless a part is asked from Meshy (see "Hands and Meshy" below).

The model is now built in this order: merged scans, **hair, shoes and hands**, Claude's corrections, changes by hand.
Corrections that were made before are applied again to the new shape, and "Return to the scan" undoes the step.

- **Hair** (`vision/hair.py`): the photos say where the hair is and which way it runs. Lines are drawn along that
  direction and raised or lowered by up to a few millimetres, following the light and dark strands in the photos. The
  triangles there are made smaller first. Horns that the scanner grew from loose hair are removed where the photos
  show only the room behind them.
- **Shoes** (`geometry/shoe.py`, `vision/shoes.py`): the size and place come from the scan, and all photos of both
  feet are unrolled onto one shoe. It gives the outline of the sole, seams and panels as relief, and the colours. The
  old shoe is cut away in front of the trouser hem, and the new one is joined with the model.
- **Safety:** the result has to be closed and free of surfaces that cross. Otherwise nothing is changed.

| Real sample | Result |
|---|---|
| Hair and shoes together | About 1 min 50 s, up to 8 GB of memory |
| Hair only, shoes only | 95 s, 58 s |
| Hair that a photo shows | 57% |
| Edges of the shoes against the photos | 0.8 to 1.3 mm (median, six views) |
| Relief on the shoes | -0.9 to 2.2 mm |

What was learned:
- **Both feet have to be placed together.** Alone, one shoe was turned by 66° in a side view.
- **Growing a shape with sharp edges makes it cross itself**, so the space cut out for the shoe is smoothed first.
- **Cutting out and refilling thin slivers makes them worse.** They are evened out in place instead.

Limits:
- The photos show about 1 mm per pixel. The strands follow the real direction, but not every strand is real.
- No photo shows the back, so strands there go on from the sides, and hidden parts of a shoe come from the other shoe
  or an ordinary one. Both shoes get the same shape.
- Both shoes have to stand apart in the scan. Sandals, high heels and boots over trousers haven't been tried.

## Hands and Meshy

Added in 0.9.0. The same step also makes hands anew, and each part (hair, shoes, hands) has its own source: as
scanned, made on this computer, or from [Meshy](https://docs.meshy.ai), a paid service.

- **Finding a hand** (`vision/hands.py`): clay pictures of the arms from many sides go through MediaPipe's hand model.
  Where enough views agree, their rays give 21 joints in space. A hand in a pocket isn't found and stays as scanned.
- **Making it** (`geometry/hand.py`): fingers are tubes around the joints, with creases and nails, and flow into the
  palm. Only the fingers are replaced, from their first joint on; the scanned back of the hand stays.
- **Colours:** arms hang differently in photos than in the scan, so hands there would land on the clothes. Their pixels
  are left out and the new hands get the median colour of the skin, redder at the joints and lighter on the nails. The
  lower arm takes the colour from further up where the photos contradict it, such as a sleeve that was rolled up.
- **Meshy** (`ai/meshy.py`, `vision/borrow.py`): a cut-out on white is sent, and the shape that comes back is posed or
  placed like the part in the scan. Hands are bent bone by bone, shoes give their relief and hair its strands. If the
  shape doesn't fit, the one made here is used and a note says so. The face isn't offered: a generated face would only
  resemble the person, while the scan has their real one.
- **Money and privacy:** every run needs `may_send`, which the app sets from a checkbox that is cleared each time. A
  request that creates a task is never repeated, because it could be charged twice. Results are kept in the project's
  `meshy` folder, started tasks are picked up again, and tasks are deleted at Meshy after the download.
- **The key** is kept like Anthropic's. With `SCAN_ENGINE_TEST_MESHY` set, only a stand-in on this computer is used.

On the real sample, hair, shoes and one hand take 2 min 40 s together. The left hand was found, the right one wasn't.
**Meshy has only been tried with the stand-in**, so how good its shapes are is not known yet.

### Photos of nothing but hands or shoes

Added in 0.10.0.

Each photo has a subject (`of`: person, hands or shoes). Close-ups are never matched to the model, because they were
taken without the person standing as in the scan. They are added in the step for hair, shoes and hands.

- **Shoes** (`vision/close_ups.py`): the shoe is told from the ground by its hue, trouser legs are cut off, and the
  camera is found by fitting the outline of the scanned shoe. Then the photo is unrolled onto the shoe like the others
  and counts twice as much. A shoe that doesn't fit within 5 mm is left out with a note.
- **Hands:** MediaPipe finds the joints. Made here, a hand takes the thickness of its fingers and the colour of its
  nails from the photos. Meshy gets the photos themselves, and one hand is mirrored for the other.
- **Limits:** a shoe has to differ in colour from the ground. This was tried on drawn pictures and on feet cut from
  photos of a whole person, but not yet on real close-ups.

## Pencil

Added in 0.10.0.

A place marked by hand is corrected on its own (`MarkPanel.tsx`, `marks.ts`, `ai/marked.py`). A mark is a list of
strokes on the surface. A closed line fills its inside. In the engine it becomes a mask that fades out at its edge, and
every vertex outside keeps its exact position.

- **With Claude:** it gets close-ups of the place from the best matching photos and from the model, with the mark drawn
  in, and what the user wrote. It picks a change and a strength. The usual rules hold: nothing may cross itself, and a
  blind comparison of before and after has to favour the change.
- **The user's mark weighs more than a weak measurement:** the photos have to contradict a change by twice their
  uncertainty to rule it out, elsewhere once is enough. Measured on Windows, one and the same nose came out differently.
- **Even out** is free and local: the surface inside is drawn anew from what is around it.
- Both are stored as passes of corrections, so they can be made weaker, switched off or taken back.

On the real sample (2.4 million vertices) evening out takes 8 to 9 s and moves nothing outside the mark.

## Milestone 8 results

- **macOS:** `scripts/build_dmg.py` packs the app into a 521 MB disk image. The app copied out of it passes the
  self-test and all app tests, with Homebrew and the project's own Python blocked for the self-test.
- **Windows:** `.github/workflows/installer.yml` builds the installer on GitHub, installs it, and runs the self-test
  and the app tests against the installed app. Nothing is published unless they pass.
- Neither installer is signed, so both systems warn before the first start.

What was learned:
- **electron-builder's own disk image step doesn't work here.** It fills a mounted image and then can't unmount it.
  `hdiutil create -srcfolder` packs the folder in one go.
- **On Windows a child process must not get a stdin that somebody is reading.** It waits for that reader before it
  starts. The engine reads its own stdin for as long as the app runs, so at first no processing step ever began.
  Now it keeps that pipe to itself (`_keep_stdin` in `cli.py`).
- **PyMeshLab's Windows package needs one more package than its Mac package**, which the lock doesn't show. Only what
  the lock lists gets installed. Microsoft's C++ libraries are copied from the Windows that builds the installer.
- **Good corrections were rejected by chance.** Other processors round a little differently, so a test of a wider jaw
  failed now and then on Windows. Two causes were found. A single wrong point could decide what an outline says; now a
  difference has to hold over a good part of a centimetre (`_clearest` in `vision/match.py`, since 0.8.1). And the jaw
  also moves the measurement of the chin, just around the limit for "made it worse": with the camera turned by a
  fraction of a degree, almost half of the good corrections were given up. Now a region next to the correction may
  get a little worse if the rest gains at least five times as much (`_spoiled` in `ai/refine.py`, since 0.8.2).
- GitHub's Windows machines take about four times as long as an M-series Mac, so the tests have more time there.
