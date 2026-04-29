from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .config import BOUNDS
from .objective import rosenbrock, rosenbrock_grad


@dataclass
class OptimizationResult:
    path: np.ndarray
    result: object


def rosenbrock_hessian(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.array(
        [
            [2.0 - 400.0 * x[1] + 1200.0 * x[0] ** 2, -400.0 * x[0]],
            [-400.0 * x[0], 200.0],
        ],
        dtype=float,
    )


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


def optimize_with_differential_evolution(start: np.ndarray, seed: int | None = None, maxiter: int = 80) -> OptimizationResult:
    start = np.asarray(start, dtype=float)
    rng = np.random.default_rng(seed)
    population_size = 10
    population = rng.uniform(low=BOUNDS[:, 0], high=BOUNDS[:, 1], size=(population_size, start.size))
    population[0] = start
    path = [start.copy()]

    def callback(xk: np.ndarray, convergence: float | None = None) -> bool:
        path.append(np.asarray(xk, dtype=float).copy())
        return False

    result = differential_evolution(
        rosenbrock,
        bounds=[tuple(bound) for bound in BOUNDS],
        seed=seed,
        init=population,
        maxiter=maxiter,
        popsize=population_size,
        tol=0.01,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
        updating="deferred",
        callback=callback,
    )
    path.append(np.asarray(result.x, dtype=float).copy())
    return OptimizationResult(path=np.vstack(path), result=result)


def optimize_with_newton(start: np.ndarray, maxiter: int = 50, grad_tol: float = 1e-8, step_tol: float = 1e-10) -> OptimizationResult:
    x = np.asarray(start, dtype=float).copy()
    path = [x.copy()]
    success = False

    for _ in range(maxiter):
        grad = rosenbrock_grad(x)
        if float(np.linalg.norm(grad)) < grad_tol:
            success = True
            break

        hessian = rosenbrock_hessian(x)
        try:
            direction = -np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            direction = -grad

        if not np.all(np.isfinite(direction)) or float(np.dot(direction, grad)) >= 0.0:
            direction = -grad

        base_value = rosenbrock(x)
        step = 1.0
        candidate = x
        while step > 1e-8:
            trial = x + step * direction
            trial_value = rosenbrock(trial)
            if trial_value < base_value:
                candidate = trial
                break
            step *= 0.5

        if np.allclose(candidate, x):
            break

        path.append(candidate.copy())
        if float(np.linalg.norm(candidate - x)) < step_tol:
            x = candidate
            success = True
            break
        x = candidate

    if float(np.linalg.norm(rosenbrock_grad(x))) < grad_tol:
        success = True

    path.append(x.copy())
    return OptimizationResult(path=np.vstack(path), result={"method": "Newton", "success": success, "x": x})


def _bracket_line_search(phi, initial_step: float = 1e-2, max_step: float = 5.0) -> tuple[float, float]:
    a = 0.0
    fa = float(phi(a))
    b = float(initial_step)
    fb = float(phi(b))

    while fb >= fa and b > 1e-8:
        b *= 0.5
        fb = float(phi(b))

    if fb >= fa:
        return 0.0, max(b, initial_step)

    c = min(b * 2.0, max_step)
    fc = float(phi(c))
    while fc < fb and c < max_step:
        a, fa = b, fb
        b, fb = c, fc
        c = min(c * 2.0, max_step)
        fc = float(phi(c))

    return a, c


def fibonacci_search(phi, a: float, b: float, tolerance: float = 1e-4) -> float:
    if b <= a:
        return float(a)

    fib = [1, 1]
    target = max((b - a) / max(tolerance, 1e-8), 1.0)
    while fib[-1] < target:
        fib.append(fib[-1] + fib[-2])

    n = len(fib) - 1
    if n < 2:
        return float((a + b) / 2.0)

    x1 = a + (fib[n - 2] / fib[n]) * (b - a)
    x2 = a + (fib[n - 1] / fib[n]) * (b - a)
    f1 = float(phi(x1))
    f2 = float(phi(x2))

    for k in range(1, n - 1):
        if f1 > f2:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + (fib[n - k - 1] / fib[n - k]) * (b - a)
            f2 = float(phi(x2))
        else:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + (fib[n - k - 2] / fib[n - k]) * (b - a)
            f1 = float(phi(x1))

    return float((a + b) / 2.0)


def interval_halving_search(phi, a: float, b: float, tolerance: float = 1e-4) -> float:
    if b <= a:
        return float(a)

    while (b - a) > tolerance:
        mid = 0.5 * (a + b)
        left = 0.5 * (a + mid)
        right = 0.5 * (mid + b)
        f_left = float(phi(left))
        f_mid = float(phi(mid))
        f_right = float(phi(right))

        if f_left < f_mid:
            b = mid
        elif f_right < f_mid:
            a = mid
        else:
            a = left
            b = right

    return float(0.5 * (a + b))


def _gradient_descent_with_line_search(start: np.ndarray, search: str, maxiter: int = 60, grad_tol: float = 1e-6) -> OptimizationResult:
    x = np.asarray(start, dtype=float).copy()
    path = [x.copy()]
    success = False

    for _ in range(maxiter):
        grad = rosenbrock_grad(x)
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < grad_tol:
            success = True
            break

        direction = -grad
        phi = lambda alpha: rosenbrock(x + alpha * direction)
        a, b = _bracket_line_search(phi)
        if search == "fibonacci":
            alpha = fibonacci_search(phi, a, b)
        else:
            alpha = interval_halving_search(phi, a, b)

        next_x = x + alpha * direction
        path.append(next_x.copy())
        if float(np.linalg.norm(next_x - x)) < 1e-10:
            x = next_x
            break
        x = next_x

    if float(np.linalg.norm(rosenbrock_grad(x))) < grad_tol:
        success = True

    path.append(x.copy())
    return OptimizationResult(path=np.vstack(path), result={"method": search, "success": success, "x": x})


def optimize_with_fibonacci_gd(start: np.ndarray) -> OptimizationResult:
    return _gradient_descent_with_line_search(start, search="fibonacci")


def optimize_with_interval_halving_gd(start: np.ndarray) -> OptimizationResult:
    return _gradient_descent_with_line_search(start, search="interval_halving")