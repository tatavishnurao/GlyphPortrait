"""Small ONNX models from the OpenCV model zoo, fetched on first use.

All run through cv2.dnn, so none of them adds a Python dependency. Files are
cached in ``$GLYPHPORTRAIT_MODEL_DIR`` (default ``~/.cache/glyphportrait/models``)
and verified by SHA-256 before use.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

try:  # cv2.dnn warns about backend targets on every model load
    import cv2

    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except (ImportError, AttributeError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    license: str


MODELS: dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        "face_detection_yunet_2023mar.onnx",
        f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "MIT",
    ),
    "sface": ModelSpec(
        "face_recognition_sface_2021dec.onnx",
        f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "Apache-2.0",
    ),
    "crnn_en": ModelSpec(
        "text_recognition_CRNN_EN_2021sep.onnx",
        f"{_ZOO}/text_recognition_crnn/text_recognition_CRNN_EN_2021sep.onnx",
        "a84b1f6e11a65c2d733cb0cc1f014aae3f99051e3f11447dc282faa678eee544",
        "Apache-2.0",
    ),
    "pphumanseg": ModelSpec(
        "human_segmentation_pphumanseg_2023mar.onnx",
        f"{_ZOO}/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx",
        "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24",
        "Apache-2.0",
    ),
}

# Models small enough to ship inside the package so rendering works offline.
_BUNDLED_DIR = Path(__file__).resolve().parent / "assets" / "models"


class ModelUnavailable(RuntimeError):
    pass


def model_dir() -> Path:
    return Path(os.environ.get("GLYPHPORTRAIT_MODEL_DIR", Path.home() / ".cache" / "glyphportrait" / "models"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(name: str, download: bool = True) -> Path:
    """Return a verified local path for ``name``, downloading it if allowed."""
    spec = MODELS[name]
    for candidate in (_BUNDLED_DIR / spec.filename, model_dir() / spec.filename):
        if candidate.exists() and _sha256(candidate) == spec.sha256:
            return candidate
    if not download or os.environ.get("GLYPHPORTRAIT_OFFLINE") == "1":
        raise ModelUnavailable(f"model {name!r} is not cached and downloads are disabled")
    target = model_dir() / spec.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(spec.url, partial)
    except OSError as exc:
        raise ModelUnavailable(f"could not download model {name!r}: {exc}") from exc
    if _sha256(partial) != spec.sha256:
        partial.unlink(missing_ok=True)
        raise ModelUnavailable(f"model {name!r} failed its checksum")
    partial.replace(target)
    return target
