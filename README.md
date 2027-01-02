# 3D Scan Corrector

Desktop app for macOS (Apple Silicon) and Windows that cleans, merges and refines a body scan and a face scan
to match reference photos.

The app imports scans and photos into a project, reports damage, turns scans
upright, removes the floor, joins the face scan to the body and repairs the result into one closed surface. It
shows the surface in several ways, compares before and after, and exports an STL, life-size or as a miniature.
It finds where each photo was taken from, lays the model over it and measures what the photo shows differently.
With your own Anthropic API key, Claude points out which parts of the face look different, and the app measures
and applies the corrections. Each one can be switched off, made weaker or stronger, and combined with your own
changes: pins that move a spot, and brushes that raise, lower or smooth the surface. A pencil marks a place to be
corrected on its own, and everything else stays as it is. Two more steps are optional:
giving the hair strands and building the shoes and hands anew, also from separate photos of them, and putting the
colours of the photos onto the model, which can then be exported as OBJ or GLB.

The app is in Polish. English can be chosen in the settings.

## Get it

- **Windows x64:** the `.exe` on the Releases page. GitHub builds and tests it for every version.
- **Mac with Apple Silicon:** the `.dmg`. It is built on a Mac (see [docs/development.md](docs/development.md)) and
  added to the release by hand.
- **On a Windows PC with Claude Code:** [docs/windows.md](docs/windows.md) has the text to paste.
- **User manual (Polish):** [docs/Instrukcja-obslugi.pdf](docs/Instrukcja-obslugi.pdf)

The repository is private and for internal use. The app contains GPL and AGPL libraries (PyMeshLab, PyMeshFix), so
it can't be passed on as closed-source software.

## For developers

- [Architecture and milestones](docs/architecture.md)
- [Development and packaging](docs/development.md)
