from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .config import BOUNDS
from .objective import rosenbrock, rosenbrock_grad


@dataclass
class OptimizationResult:
    path: np.ndarray
    result: object


def optimize_with_lbfgsb(start: np.ndarray) -> OptimizationResult:
    path = [np.asarray(start, dtype=float).copy()]

    def callback(xk: np.ndarray) -> None:
        path.append(np.asarray(xk, dtype=float).copy())

    result = minimize(
        rosenbrock,
        np.asarray(start, dtype=float),
        method="L-BFGS-B",
        jac=rosenbrock_grad,
        bounds=BOUNDS,
        callback=callback,
        options={"maxiter": 200, "ftol": 1e-12},
    )
    path.append(np.asarray(result.x, dtype=float).copy())
    return OptimizationResult(path=np.vstack(path), result=result)
