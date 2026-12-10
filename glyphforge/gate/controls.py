"""Control images that a usable similarity metric must rank below any real portrait."""

from __future__ import annotations

import numpy as np

SHUFFLE_BLOCKS = 16  # blocks along the long side


def shuffled_copy(image: np.ndarray, seed: int = 0) -> np.ndarray:
    """The same pixels with square blocks permuted: same histogram, no layout."""
    block = max(1, max(image.shape) // SHUFFLE_BLOCKS)
    rows, cols = image.shape[0] // block, image.shape[1] // block
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    order = np.random.default_rng(seed).permutation(len(cells))
    out = image.copy()
    for (r, c), source in zip(cells, order):
        sr, sc = cells[source]
        out[r * block : (r + 1) * block, c * block : (c + 1) * block] = image[
            sr * block : (sr + 1) * block, sc * block : (sc + 1) * block
        ]
    return out


def noise_image(shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=shape).astype(np.float64)
