# Development

Needs Node 22 and [uv](https://docs.astral.sh/uv/). uv fetches Python 3.13 itself.

## First setup

```bash
uv run --no-project scripts/fetch_models.py
```
```bash
uv sync --project engine
```
```bash
npm install
```

## Everyday commands

| Command | What it does |
|---|---|
| `npm run dev` | Starts the app with live reload |
| `npm run types` | Regenerates TypeScript types after changing `api/schemas.py` |
| `npm run typecheck`, `npm test` | Desktop checks |
| `npm run test:app` | Builds and launches the real app, then drives it |
| `uv run pytest`, `uv run mypy`, `uv run ruff check .` | Engine checks, from `engine/` |
| `uv run scan-engine selftest` | Exercises every native library once, from `engine/` |

The engine log is in the app's log folder (`~/Library/Logs/3D Scan Corrector/engine.log` on macOS).

## Packaging

Build on the system you are packaging for. The app carries its own Python, so users install nothing.

```bash
uv run --no-project scripts/build_runtime.py
```
```bash
cd apps/desktop && npx electron-vite build && npx electron-builder
```

On a Mac, pack the result into a disk image afterwards:

```bash
uv run --no-project scripts/build_dmg.py
```

The Windows installer is built by GitHub (`.github/workflows/installer.yml`). Pushing a tag such as `v0.8.0` builds
it, installs it on a clean Windows, runs the self-test and the app tests against it, and adds it to the release.
GitHub gives private repositories a limited number of free minutes, and Windows minutes count double.

To check a packaged app, point the launch tests at it with `SCAN_APP=<path to executable>`. A normal launch
can pass by accident when a library is found elsewhere on your machine, so also run the bundled Python's
`selftest` on a clean machine, or with Homebrew blocked by `sandbox-exec`.

## Project folders

A project is a folder ending in `.scanproj`, described at the top of `engine/src/scan_engine/project/store.py`.
Jobs write new mesh files first and replace the JSON file that names them last, so cancelling is always safe.
Only one job runs at a time, because one 6-million-triangle scan needs about 6 GB of memory.

## Texts and languages

The code is written in English, and `apps/desktop/src/i18n` holds the Polish texts. Polish is the default.

- **In the app:** `t("English text")`, and `tn` for counts. A text without a Polish entry in `pl.ts` fails the type check.
- **From the engine:** it always speaks English. `fromEngine` translates its messages with `engine.pl.json`. A test in
  `engine/tests/unit/test_texts.py` fails when a message is missing there.
- **From Claude:** the app asks for explanations in the chosen language. Older ones stay as they were written.

## Rules worth knowing

- Scan data and photos are personal. Git ignores STL files, photos and `.scanproj` folders; keep it that way.
- Import PyMeshLab and PyMeshFix only from `geometry/repair` (and the self-test). They are GPL/AGPL.
- The engine only listens on 127.0.0.1 and needs a token that changes on every start.
