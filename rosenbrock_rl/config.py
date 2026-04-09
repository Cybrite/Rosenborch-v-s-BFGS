from __future__ import annotations

import numpy as np


GLOBAL_SEED = 7
BOUNDS = np.array([[-2.0, 2.0], [-1.0, 3.0]], dtype=float)
TARGET = np.array([1.0, 1.0], dtype=float)
GRID_SIZE = np.array([81, 81], dtype=int)
ACTION_STEPS = np.array(
    [
        [0.0, 0.0],
        [0.05, 0.0],
        [-0.05, 0.0],
        [0.0, 0.05],
        [0.0, -0.05],
        [0.05, 0.05],
        [0.05, -0.05],
        [-0.05, 0.05],
        [-0.05, -0.05],
    ],
    dtype=float,
)
