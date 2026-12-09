import math

import cv2
import numpy as np

from glyphforge.prep.faces import Face
from glyphforge.field.landmarks import detail_map, face_guides


def _face():
    raw = np.zeros(15, np.float32)
    return Face(
        box=(100.0, 100.0, 200.0, 240.0),
        right_eye=(150.0, 180.0),
        left_eye=(250.0, 180.0),
        nose=(200.0, 230.0),
        mouth_right=(160.0, 285.0),
        mouth_left=(240.0, 285.0),
        score=0.9,
        raw=raw,
    )


def test_eye_guides_are_closed_rings_centred_on_each_eye():
    face = _face()
    luma = np.full((420, 400), 128, np.uint8)
    cv2.circle(luma, (200, 230), 150, 200, -1)
    guides = face_guides(face, luma)
    assert len(guides.eye_rings) == 2
    for ring, eye in zip(guides.eye_rings, (face.right_eye, face.left_eye)):
        cx, cy = ring.mean(axis=0)
        assert math.hypot(cx - eye[0], cy - eye[1]) < 1.0
        angles = np.sort(np.degrees(np.arctan2(ring[:, 1] - eye[1], ring[:, 0] - eye[0])))
        largest_gap = max(np.diff(angles).max(), 360 - (angles[-1] - angles[0]))
        assert largest_gap < 15, "ring must go all the way round the eye"


def test_detail_is_finest_at_the_eyes():
    face = _face()
    guides = face_guides(face, np.full((420, 400), 128, np.uint8))
    detail = detail_map((420, 400), 1.0, [guides])
    eye = detail[180, 150]
    cheek = detail[250, 130]
    outside = detail[20, 20]
    assert eye >= 0.95
    assert eye > cheek > outside
    assert outside < 0.05
