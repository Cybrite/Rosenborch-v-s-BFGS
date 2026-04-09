from __future__ import annotations

import numpy as np

from .config import BOUNDS, GRID_SIZE


def grid_axes() -> tuple[np.ndarray, np.ndarray]:
    x_axis = np.linspace(BOUNDS[0, 0], BOUNDS[0, 1], GRID_SIZE[0])
    y_axis = np.linspace(BOUNDS[1, 0], BOUNDS[1, 1], GRID_SIZE[1])
    return x_axis, y_axis


def state_to_index(state: np.ndarray) -> tuple[int, int]:
    x_axis, y_axis = grid_axes()
    x_index = int(np.clip(np.round((state[0] - x_axis[0]) / (x_axis[1] - x_axis[0])), 0, GRID_SIZE[0] - 1))
    y_index = int(np.clip(np.round((state[1] - y_axis[0]) / (y_axis[1] - y_axis[0])), 0, GRID_SIZE[1] - 1))
    return x_index, y_index


def index_to_state(index: tuple[int, int]) -> np.ndarray:
    x_axis, y_axis = grid_axes()
    return np.array([x_axis[index[0]], y_axis[index[1]]], dtype=float)


def clip_state(state: np.ndarray) -> np.ndarray:
    return np.clip(state, BOUNDS[:, 0], BOUNDS[:, 1])
