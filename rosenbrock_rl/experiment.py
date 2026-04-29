from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BOUNDS, GLOBAL_SEED, SUCCESS_VALUE_THRESHOLD, TARGET
from .classical_optimizers import (
    optimize_with_fibonacci_gd,
    optimize_with_interval_halving_gd,
    optimize_with_differential_evolution,
    optimize_with_lbfgsb,
    optimize_with_newton,
)
from .objective import rosenbrock
from .q_learning import QLearningAgent, run_policy, train_q_learning


@dataclass
class MethodMetrics:
    final_value: float
    distance: float
    steps: int
    path: np.ndarray


@dataclass
class ComparisonRow:
    start: np.ndarray
    rl: MethodMetrics
    lbfgsb: MethodMetrics
    differential_evolution: MethodMetrics
    newton: MethodMetrics
    fibonacci: MethodMetrics
    interval_halving: MethodMetrics


def make_test_starts(seed: int = GLOBAL_SEED, count: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed + 101)
    return rng.uniform(low=BOUNDS[:, 0], high=BOUNDS[:, 1], size=(count, 2))


def _metrics_from_path(path: np.ndarray) -> MethodMetrics:
    end = np.asarray(path[-1], dtype=float)
    return MethodMetrics(
        final_value=rosenbrock(end),
        distance=float(np.linalg.norm(end - TARGET)),
        steps=len(path) - 1,
        path=np.asarray(path, dtype=float),
    )


def evaluate_methods(agent: QLearningAgent, starts: np.ndarray) -> list[ComparisonRow]:
    rows: list[ComparisonRow] = []
    for index, start in enumerate(starts):
        rl_path = run_policy(agent, start)
        lbfgsb = optimize_with_lbfgsb(start)
        differential_evolution = optimize_with_differential_evolution(start, seed=GLOBAL_SEED + 500 + index)
        newton = optimize_with_newton(start)
        fibonacci = optimize_with_fibonacci_gd(start)
        interval_halving = optimize_with_interval_halving_gd(start)
        rows.append(
            ComparisonRow(
                start=np.asarray(start, dtype=float),
                rl=_metrics_from_path(rl_path),
                lbfgsb=_metrics_from_path(lbfgsb.path),
                differential_evolution=_metrics_from_path(differential_evolution.path),
                newton=_metrics_from_path(newton.path),
                fibonacci=_metrics_from_path(fibonacci.path),
                interval_halving=_metrics_from_path(interval_halving.path),
            )
        )
    return rows


def summarize(rows: list[ComparisonRow]) -> dict[str, dict[str, float]]:
    method_names = {
        "rl": "RL",
        "lbfgsb": "L-BFGS-B",
        "differential_evolution": "Differential Evolution",
        "newton": "Newton",
        "fibonacci": "Fibonacci GD",
        "interval_halving": "Interval Halving GD",
    }
    summary: dict[str, dict[str, float]] = {}

    for attr, label in method_names.items():
        metrics = [getattr(row, attr) for row in rows]
        final_values = [metric.final_value for metric in metrics]
        summary[label] = {
            "final_value_mean": float(np.mean(final_values)),
            "distance_mean": float(np.mean([metric.distance for metric in metrics])),
            "steps_mean": float(np.mean([metric.steps for metric in metrics])),
            "success_rate": float(np.mean([value < SUCCESS_VALUE_THRESHOLD for value in final_values])),
        }

    return summary


def print_report(rows: list[ComparisonRow], train_time: float, eval_time: float) -> None:
    summary = summarize(rows)
    print("=== Rosenbrock comparison ===")
    print(f"Training time: {train_time:.2f} s")
    print(f"Evaluation time: {eval_time:.2f} s")
    for label, stats in summary.items():
        print(f"{label} average final value: {stats['final_value_mean']:.6e}")
        print(f"{label} average distance to optimum: {stats['distance_mean']:.6e}")
        print(f"{label} average steps: {stats['steps_mean']:.2f}")
        print(f"{label} success rate (f(x) < {SUCCESS_VALUE_THRESHOLD:.0e}): {stats['success_rate'] * 100:.1f}%")
        print()
    print()
    print("Per-start details:")
    for index, row in enumerate(rows, start=1):
        print(
            f"  {index}. start={row.start}, "
            f"rl_f={row.rl.final_value:.3e}, rl_dist={row.rl.distance:.3e}, rl_steps={row.rl.steps}, "
            f"lbfgsb_f={row.lbfgsb.final_value:.3e}, lbfgsb_dist={row.lbfgsb.distance:.3e}, lbfgsb_steps={row.lbfgsb.steps}, "
            f"de_f={row.differential_evolution.final_value:.3e}, de_dist={row.differential_evolution.distance:.3e}, de_steps={row.differential_evolution.steps}, "
            f"newton_f={row.newton.final_value:.3e}, newton_dist={row.newton.distance:.3e}, newton_steps={row.newton.steps}, "
            f"fib_f={row.fibonacci.final_value:.3e}, fib_dist={row.fibonacci.distance:.3e}, fib_steps={row.fibonacci.steps}, "
            f"ih_f={row.interval_halving.final_value:.3e}, ih_dist={row.interval_halving.distance:.3e}, ih_steps={row.interval_halving.steps}"
        )


def run_experiment() -> tuple[QLearningAgent, dict[str, list[float]], list[ComparisonRow], float, float]:
    import time

    train_start = time.perf_counter()
    agent, history = train_q_learning()
    train_time = time.perf_counter() - train_start

    test_starts = make_test_starts()
    eval_start = time.perf_counter()
    rows = evaluate_methods(agent, test_starts)
    eval_time = time.perf_counter() - eval_start

    return agent, {"episode_return": history.episode_return, "moving_average": history.moving_average, "final_value": history.final_value}, rows, train_time, eval_time
