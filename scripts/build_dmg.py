"""Pack the built macOS app into a disk image.

electron-builder's own tool fills a mounted image and then often can't unmount it, because macOS is still
scanning the thousands of files of the Python runtime. hdiutil packs a folder in one go.

uv run --no-project scripts/build_dmg.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

DESKTOP = Path(__file__).resolve().parents[1] / "apps" / "desktop"
NAME = "3D Scan Corrector"


def main() -> None:
    app = DESKTOP / "release" / "mac-arm64" / f"{NAME}.app"
    if not app.exists():
        sys.exit("Build the app first: npx electron-vite build && npx electron-builder --mac")
    version = json.loads((DESKTOP / "package.json").read_text())["version"]
    out = DESKTOP / "release" / f"3D-Scan-Corrector-{version}-mac-arm64.dmg"
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ditto", app, Path(tmp) / app.name], check=True)
        (Path(tmp) / "Applications").symlink_to("/Applications")
        create = ["hdiutil", "create", "-volname", NAME, "-srcfolder", tmp, "-format", "ULFO", "-ov", out]
        subprocess.run(create, check=True, stdout=subprocess.DEVNULL)
    print(f"{out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
