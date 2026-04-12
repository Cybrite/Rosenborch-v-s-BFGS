from __future__ import annotations

import numpy as np


GLOBAL_SEED = 7
BOUNDS = np.array([[-2.0, 2.0], [-1.0, 3.0]], dtype=float)
TARGET = np.array([1.0, 1.0], dtype=float)
GRID_SIZE = np.array([81, 81], dtype=int)
TRAIN_EPISODES = 7000
TRAIN_HORIZON = 70
EVAL_MAX_STEPS = 70
TRAIN_GOAL_VALUE = 1e-3
EVAL_GOAL_DISTANCE = 8e-2
SUCCESS_VALUE_THRESHOLD = 1e-2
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
