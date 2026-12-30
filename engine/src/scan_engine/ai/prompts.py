"""What Claude is asked, and the form of its answers."""

from __future__ import annotations

import base64
import io
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from ..api.schemas import Language
from ..geometry.deform import Change, Reach, Region, Side
from .claude import picture_tokens

MOST_FIXES = 8
PLAN_TOKENS, COMPARE_TOKENS = 16_000, 8_000  # thinking included
Confidence = Literal["low", "medium", "high"]
ScoredRegion = Literal["forehead", "brows", "eyes", "nose", "jaw", "chin", "overall"]


class Answer(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Score(Answer):
    region: ScoredRegion
    score: int  # 0 to 10
    note: str


class Spot(Answer):
    x_percent: float
    y_percent: float


class Proposal(Answer):
    region: Region
    change: Change
    side: Side
    reach: Reach
    mm: float
    confidence: Confidence
    view: int
    spot: Spot | None
    reason: str


class Plan(Answer):
    scores: list[Score]
    fixes: list[Proposal]


class Verdict(Answer):
    reason: str
    closer: Literal["A", "B", "same"]


LANGUAGES: dict[Language, str] = {"pl": "Polish", "en": "English"}
_PLAN = f"""You help to correct a 3D scan of a person's head, so that its shape matches photos of the same \
person. You compare the photos with renders of the scan from the same viewpoint and say which parts of the \
scan have the wrong shape, and in which direction they are wrong. A program decides the final amounts by \
measuring, checks every change and undoes those that don't help.

For each view you get four pictures of exactly the same framing:
1. the photo, with the background greyed out,
2. the scan as a clay render from the same viewpoint,
3. the photo with the outline of the scan drawn over it in red,
4. the scan's surface directions as colours, which show bumps and dents.

The photos were taken on another day than the scan. Don't propose changes because of:
- expression: a smile, open or closed mouth, cheeks, half-closed eyes. The scan's expression is kept;
- hair, hairline, ears, clothing, jewellery, make-up, skin colour or lighting;
- detail that the photo is too small or blurred to show.

You also get the program's own measurements with their uncertainty. A difference smaller than twice its \
uncertainty is not evidence of anything. Often the scan is already as good as the photos can show. Then \
return no fixes: an unneeded fix makes the result worse.

Left and right in your answer mean the person's own left and right. Millimetres are at life size; a head is \
about 230 mm tall and a nose about 35 mm wide.

Each fix names:
- region: "nose_bridge", "nose_tip" and "nostrils" are parts of "nose". "seam" is the line around the face \
where two scans were joined and can only be smoothed. "spot" is a small place that you point at; set "spot" \
to its position in the pictures of the view, in percent from the left and from the top;
- change: "raise", "lower", "forward", "back", "to_persons_left", "to_persons_right" move the region; \
"apart" and "together" move the left and right part of brows, eyes, nostrils or jaw; "widen", \
"narrow", "lengthen", "shorten" resize it; "fuller" and "flatter" add or take away volume; \
"match_outline" moves the outline in that view onto the photo's; "smooth" and "sharpen" change \
the surface, not the shape;
- side: "left" or "right" for one half of brows, eyes, nostrils or jaw, otherwise "both";
- reach: how far around the region the change fades out;
- mm: how much, 0.5 to 4;
- view: the number of the view that shows it best;
- spot: null unless the region is "spot";
- reason: one short sentence in plain LANGUAGE for the user, saying what you see.

Give at most {MOST_FIXES} fixes, the most certain first. Also score how well each region of the scan matches \
the photos, from 0 (another person) to 10 (no visible difference), with a note of a few words in LANGUAGE."""

_COMPARE = """You compare two versions, A and B, of a 3D scan of a person's head with photos of the same \
person. For each view you get the photo and a clay render of each version from the same viewpoint. Say which \
version has the shape that is closer to the person in the photos.

Look at the shape of the forehead, brows, eyes, nose, jaw and chin, and at damage such as dents, bumps or \
an unnatural transition. Ignore expression, hair, colours and lighting. The differences are often small. If \
neither version is clearly closer, answer "same". Give the reason first, in one short \
LANGUAGE sentence, and always call them exactly "version A" and "version B" in it, untranslated."""


def plan_task(language: Language) -> str:
    return _PLAN.replace("LANGUAGE", LANGUAGES[language])


def compare_task(language: Language) -> str:
    return _COMPARE.replace("LANGUAGE", LANGUAGES[language])


def say(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def picture(rgb: NDArray[np.uint8]) -> dict[str, Any]:
    """`tokens` is for our own sums and is taken out before sending."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "PNG")
    data = base64.b64encode(out.getvalue()).decode()
    h, w = rgb.shape[:2]
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": data},
        "tokens": picture_tokens(w, h),
    }
