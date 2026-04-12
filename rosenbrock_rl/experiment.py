from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BOUNDS, GLOBAL_SEED, SUCCESS_VALUE_THRESHOLD, TARGET
from .lbfgsb import optimize_with_lbfgsb
from .objective import rosenbrock
from .q_learning import QLearningAgent, run_policy, train_q_learning


@dataclass
class ComparisonRow:
    start: np.ndarray
    rl_final_value: float
    rl_distance: float
    rl_steps: int
    opt_final_value: float
    opt_distance: float
    opt_steps: int


def make_test_starts(seed: int = GLOBAL_SEED, count: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed + 101)
    return rng.uniform(low=BOUNDS[:, 0], high=BOUNDS[:, 1], size=(count, 2))


def evaluate_methods(agent: QLearningAgent, starts: np.ndarray) -> list[ComparisonRow]:
    rows: list[ComparisonRow] = []
    for start in starts:
        rl_path = run_policy(agent, start)
        opt = optimize_with_lbfgsb(start)
        rl_end = rl_path[-1]
        opt_end = opt.path[-1]
        rows.append(
            ComparisonRow(
                start=np.asarray(start, dtype=float),
                rl_final_value=rosenbrock(rl_end),
                rl_distance=float(np.linalg.norm(rl_end - TARGET)),
                rl_steps=len(rl_path) - 1,
                opt_final_value=rosenbrock(opt_end),
                opt_distance=float(np.linalg.norm(opt_end - TARGET)),
                opt_steps=len(opt.path) - 1,
            )
        )
    return rows


def summarize(rows: list[ComparisonRow]) -> dict[str, float]:
    rl_final_values = [row.rl_final_value for row in rows]
    opt_final_values = [row.opt_final_value for row in rows]
    return {
        "rl_final_value_mean": float(np.mean(rl_final_values)),
        "rl_distance_mean": float(np.mean([row.rl_distance for row in rows])),
        "rl_steps_mean": float(np.mean([row.rl_steps for row in rows])),
        "rl_success_rate": float(np.mean([value < SUCCESS_VALUE_THRESHOLD for value in rl_final_values])),
        "opt_final_value_mean": float(np.mean(opt_final_values)),
        "opt_distance_mean": float(np.mean([row.opt_distance for row in rows])),
        "opt_steps_mean": float(np.mean([row.opt_steps for row in rows])),
        "opt_success_rate": float(np.mean([value < SUCCESS_VALUE_THRESHOLD for value in opt_final_values])),
    }


def print_report(rows: list[ComparisonRow], train_time: float, eval_time: float) -> None:
    summary = summarize(rows)
    print("=== Rosenbrock comparison ===")
    print(f"Training time: {train_time:.2f} s")
    print(f"Evaluation time: {eval_time:.2f} s")
    print(f"RL average final value: {summary['rl_final_value_mean']:.6e}")
    print(f"RL average distance to optimum: {summary['rl_distance_mean']:.6e}")
    print(f"RL average steps: {summary['rl_steps_mean']:.2f}")
    print(f"RL success rate (f(x) < {SUCCESS_VALUE_THRESHOLD:.0e}): {summary['rl_success_rate'] * 100:.1f}%")
    print(f"L-BFGS-B average final value: {summary['opt_final_value_mean']:.6e}")
    print(f"L-BFGS-B average distance to optimum: {summary['opt_distance_mean']:.6e}")
    print(f"L-BFGS-B average steps: {summary['opt_steps_mean']:.2f}")
    print(f"L-BFGS-B success rate (f(x) < {SUCCESS_VALUE_THRESHOLD:.0e}): {summary['opt_success_rate'] * 100:.1f}%")
    print()
    print("Per-start details:")
    for index, row in enumerate(rows, start=1):
        print(
            f"  {index}. start={row.start}, "
            f"rl_f={row.rl_final_value:.3e}, rl_dist={row.rl_distance:.3e}, rl_steps={row.rl_steps}, "
            f"opt_f={row.opt_final_value:.3e}, opt_dist={row.opt_distance:.3e}, opt_steps={row.opt_steps}"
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
