"""The app shows the engine's messages in the user's language, so each one needs a translation."""

import ast
import json
import re
from pathlib import Path

ENGINE = Path(__file__).parents[2] / "src" / "scan_engine"
TABLE = Path(__file__).parents[3] / "apps" / "desktop" / "src" / "i18n" / "engine.pl.json"
# Read by Claude, by developers or by other programs, but not by the user.
OTHERS = {
    "ai/prompts.py",
    "cli.py",
    "selftest.py",
    "geometry/deform.py",
    "geometry/orient.py",
    "api/schemas.py",
}
NOT_SHOWN = [
    r"^- |^\\b| \w+ by$|^'|^View \{|^Image \{|^Measured in|^Tried before|^Which (parts|version)",
    r"^version (\{|[AB]$)|^too large$",
    r"^(three-quarter view|profile of|from (the front|behind)|too small to matter|the measurements say)",
    r"^(made the measurements|undone, no|can't be done|not checked, so|would have changed|the user )",
    r"^(outline of the scan|surface directions|There is no such view|This place is not (on the face|marked))",
    r"^(The outline of this region can't be seen in this view|A spot needs a place)",
    r"^(The user wrote about|How should the shape of the marked)",
    r"^(data retention|credit balance|Anthropic API key|3D Scan|Scan Engine|Bearer \{|\{\} \{\} \()",
    r"^(: keep-alive|data: |solid scan|endsolid|  vertex|facet normal| endloop|Nothing is left)",
    r"^(Authorization|Left|Meshy API key|Retry-After)$|^Meshy (task ended|didn't delete|answered|pointed to)",
    r"^Download from Meshy failed",
    r"^(newmtl|# 3D|mtllib|usemtl|Painter|Shot|Camera needs|Ng$)",
]


def texts() -> dict[str, str]:
    """Every string that could be meant for a person, and where it stands. Values in it become {}."""
    found = {}
    for path in sorted(ENGINE.rglob("*.py")):
        place = path.relative_to(ENGINE).as_posix()
        if place in OTHERS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                skip.add(id(node.value))  # a description of the code
            if isinstance(node, ast.JoinedStr):
                skip |= {id(part) for part in ast.walk(node) if part is not node}
        for node in ast.walk(tree):
            if id(node) in skip:
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                text = node.value
            elif isinstance(node, ast.JoinedStr):
                text = "".join(str(v.value) if isinstance(v, ast.Constant) else "{}" for v in node.values)
            else:
                continue
            if re.search(r"[A-Za-z]{3}.* |^[A-Z][a-z]+$", text, re.DOTALL):
                found[text] = f"{place}:{node.lineno}"
    return found


def test_every_message_is_translated():
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    known = {re.sub(r"\{\w+\}", "{}", key) for key in table}
    missing = {
        text: place
        for text, place in texts().items()
        if text not in known and not any(re.search(p, text) for p in NOT_SHOWN)
    }
    assert missing == {}
    for key, value in table.items():
        assert sorted(re.findall(r"\{\w+\}", key)) == sorted(re.findall(r"\{\w+\}", value)), key
