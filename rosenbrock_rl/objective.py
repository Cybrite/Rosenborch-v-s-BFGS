from __future__ import annotations

import numpy as np


def rosenbrock(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)


def rosenbrock_grad(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    grad_x = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
    grad_y = 200.0 * (x[1] - x[0] ** 2)
    return np.array([grad_x, grad_y], dtype=float)
