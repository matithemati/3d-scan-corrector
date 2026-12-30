# 3D Scan Corrector

Desktop app (Electron + React) with a local Python engine. It cleans, merges and refines 3D body scans to match
photos. macOS (Apple Silicon) and Windows x64.

**Asked to install or run it on Windows? Follow [docs/windows.md](docs/windows.md) step by step.**

- `apps/desktop`: the app. `engine`: Python 3.13 engine, managed with uv. `packages/api-types`: generated types.
- How it works: [docs/architecture.md](docs/architecture.md). Commands and packaging: [docs/development.md](docs/development.md).
- User manual in Polish: `docs/Instrukcja-obslugi.pdf`, made from `docs/instrukcja/instrukcja.html` by
  `npx electron scripts/build_manual.mjs`.

## Rules

- The user speaks Polish. Answer in Polish. Code and comments are in English.
- Scans, photos and `.scanproj` folders are personal. Never commit, upload or quote them.
- Never ask for the Anthropic or Meshy API key and never type it anywhere. The user enters it in the app's settings.
  Tests must use the stand-in (`SCAN_ENGINE_TEST_API`, `SCAN_ENGINE_TEST_MESHY`), never the real API or the real key store.
- Refining with Claude and parts from Meshy cost the user money and send pictures of a person. Don't start either
  without a clear yes.
- Every text in the app needs Polish in `apps/desktop/src/i18n/pl.ts`, and every engine message in `engine.pl.json`.
- After changing `engine/src/scan_engine/api/schemas.py`, run `npm run types`.
- Before saying that something works, run: `uv run ruff check .`, `uv run mypy` and `uv run pytest -q` in `engine`, then
  `npm run typecheck`, `npm test` and `npm run test:app` in the main folder.
