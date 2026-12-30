"""Build the self-contained Python runtime that ships inside the app.

Takes the same relocatable Python that uv manages, installs the locked dependencies and the engine into
it, and writes the result to apps/desktop/resources/runtime. Users need no Python of their own.

Run on the platform you are packaging for:  uv run --no-project scripts/build_runtime.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from fetch_models import MODELS

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
OUT = ROOT / "apps" / "desktop" / "resources" / "runtime"
PYTHON = "3.13"
CPP_RUNTIME = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "concrt140.dll",
    "vcomp140.dll",
)


def run(*args: str | Path, **kw) -> str:
    return subprocess.run([str(a) for a in args], check=True, text=True, stdout=subprocess.PIPE, **kw).stdout


def main() -> None:
    if missing := [m.name for m in MODELS if not m.is_valid()]:
        sys.exit(f"Missing or unexpected model files: {', '.join(missing)}. Run scripts/fetch_models.py.")

    run("uv", "python", "install", PYTHON)
    found = Path(run("uv", "python", "find", "--managed-python", "--no-project", PYTHON).strip()).resolve()
    source = found.parent if os.name == "nt" else found.parents[1]

    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(source, OUT, symlinks=True)
    python = OUT / ("python.exe" if os.name == "nt" else "bin/python3")
    for marker in OUT.rglob("EXTERNALLY-MANAGED"):
        marker.unlink()  # this copy is ours to change

    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "requirements.txt"
        run("uv", "export", "--project", ENGINE, "--frozen", "--no-dev", "--no-emit-project", "-o", req)
        run("uv", "build", "--project", ENGINE, "--wheel", "-o", tmp, ENGINE)
        wheel = next(Path(tmp).glob("scan_engine-*.whl"))
        # The list is complete, so nothing else may come in. Without --no-deps, PyMeshLab's Windows wheel asks for
        # a package with Microsoft's C++ runtime that the lock doesn't know. That runtime is copied below.
        pip = ("uv", "pip", "install", "--python", python, "--link-mode", "copy", "--no-deps")
        run(*pip, "--require-hashes", "-r", req)
        run(*pip, wheel)

    if os.name == "nt":
        # Some libraries need Microsoft's C++ runtime, which a fresh Windows doesn't have. Next to python.exe
        # they find it.
        system = Path(os.environ["SystemRoot"]) / "System32"
        for name in CPP_RUNTIME:
            if (system / name).exists() and not (OUT / name).exists():
                shutil.copy2(system / name, OUT / name)

    lib = OUT / ("Lib" if os.name == "nt" else "lib")
    packages = next(p for p in OUT.rglob("site-packages") if p.is_dir())
    unused = [OUT / "include", OUT / "share", OUT / "tcl", packages / "pip"]
    for package in ("numpy", "scipy", "matplotlib", "sklearn", "mpl_toolkits"):
        unused += [d for d in (packages / package).rglob("tests") if d.is_dir()]
    for folder in unused:
        shutil.rmtree(folder, ignore_errors=True)
    for cache in list(OUT.rglob("__pycache__")):
        shutil.rmtree(cache, ignore_errors=True)
    # Precompile so the installed app starts fast and never writes into its own signed folder.
    # "unchecked-hash" keeps the result valid after installers change file dates. Some packages ship
    # templates that aren't valid Python, so a non-zero exit here is expected.
    compile_all = ("-m", "compileall", "-f", "-qq", "-j", "0", "--invalidation-mode", "unchecked-hash")
    subprocess.run([python, "-I", "-B", *compile_all, lib], stdout=subprocess.DEVNULL)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and not f.is_symlink())
    print(f"Runtime ready: {OUT} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
