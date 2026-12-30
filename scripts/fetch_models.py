"""Download the MediaPipe model files and check them against pinned checksums.

uv run --no-project scripts/fetch_models.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "engine" / "models"
BASE = "https://storage.googleapis.com/mediapipe-models"


@dataclass(frozen=True)
class Model:
    name: str
    url: str
    sha256: str

    @property
    def path(self) -> Path:
        return FOLDER / self.name

    def is_valid(self) -> bool:
        return self.path.exists() and hashlib.sha256(self.path.read_bytes()).hexdigest() == self.sha256


MODELS = [
    Model(
        "face_landmarker.task",
        f"{BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    Model(
        "hand_landmarker.task",
        f"{BASE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    Model(
        "selfie_multiclass_256x256.tflite",
        f"{BASE}/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
        "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
    ),
]


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        if model.is_valid():
            print(f"{model.name}: already here")
            continue
        data = urllib.request.urlopen(model.url, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != model.sha256:
            sys.exit(f"{model.name}: checksum does not match, not saved")
        model.path.write_bytes(data)
        print(f"{model.name}: downloaded")


if __name__ == "__main__":
    main()
