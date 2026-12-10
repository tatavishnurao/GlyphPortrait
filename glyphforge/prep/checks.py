"""Hard-fail checks on the photo before any mask or text work (T4).

Each case stops the render with its own message. Degrading instead would produce a portrait of the wrong thing
(the background, half a head, two people merged into one silhouette) that still looks finished.
"""

from __future__ import annotations

import cv2
import numpy as np

from glyphforge.prep.faces import Face

MIN_LUMA_RANGE = 16.0  # grey levels between the 1st and 99th percentile
SECOND_FACE_AREA = 0.25  # a second face this large relative to the first is a second person
MIN_FACE_INSIDE = 0.90  # share of the face box inside the frame
MIN_FACE_WIDTH = 0.06  # face width relative to the photo's short side


class PrepError(ValueError):
    """The photo cannot make a portrait; the message says why and what to change."""


def check_photo(rgb: np.ndarray, faces: list[Face]) -> None:
    h, w = rgb.shape[:2]
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(luma, [1, 99])
    if hi - lo < MIN_LUMA_RANGE:
        raise PrepError(
            f"flat photo: brightness varies by only {hi - lo:.0f} grey levels, so there is no tone to draw."
        )
    if not faces:
        raise PrepError("no face found: use a photo where one person's face is clearly visible.")
    x, y, fw, fh = faces[0].box
    if len(faces) > 1:
        second = faces[1].box[2] * faces[1].box[3] / max(fw * fh, 1e-6)
        if second >= SECOND_FACE_AREA:
            raise PrepError(f"two people: found {len(faces)} faces. Crop the photo to one person.")
    inside = (max(0.0, min(w, x + fw)) - max(0.0, x)) * (max(0.0, min(h, y + fh)) - max(0.0, y))
    if inside / max(fw * fh, 1e-6) < MIN_FACE_INSIDE:
        raise PrepError("head cut off: the face runs past the frame edge. Use a photo with the whole head in frame.")
    if fw < MIN_FACE_WIDTH * min(w, h):
        raise PrepError(
            f"subject too small: the face is {fw / min(w, h):.0%} of the photo's short side "
            f"(at least {MIN_FACE_WIDTH:.0%}). Crop closer to the person."
        )
