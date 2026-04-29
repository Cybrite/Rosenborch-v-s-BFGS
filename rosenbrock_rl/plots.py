from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .config import BOUNDS, TARGET
from .experiment import ComparisonRow, summarize
from .objective import rosenbrock
from .q_learning import QLearningAgent, run_policy


def save_plots(agent: QLearningAgent, history: dict[str, list[float]], rows: list[ComparisonRow], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)

    grid_x = np.linspace(BOUNDS[0, 0], BOUNDS[0, 1], 300)
    grid_y = np.linspace(BOUNDS[1, 0], BOUNDS[1, 1], 300)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = (1.0 - xx) ** 2 + 100.0 * (yy - xx**2) ** 2

    sample_start = rows[0].start
    rl_path = run_policy(agent, sample_start)
    lbfgsb_path = rows[0].lbfgsb.path
    differential_evolution_path = rows[0].differential_evolution.path
    newton_path = rows[0].newton.path
    fibonacci_path = rows[0].fibonacci.path
    interval_halving_path = rows[0].interval_halving.path

    fig, ax = plt.subplots(figsize=(9, 7))
    levels = np.logspace(-2, 3, 25)
    contour = ax.contour(xx, yy, zz, levels=levels, norm=LogNorm(), cmap="viridis")
    ax.clabel(contour, inline=True, fontsize=8, fmt="%.1f")
    ax.plot(rl_path[:, 0], rl_path[:, 1], marker="o", markersize=3, linewidth=2, label="RL policy", color="#d94801")
    ax.plot(lbfgsb_path[:, 0], lbfgsb_path[:, 1], marker="s", markersize=3, linewidth=2, label="L-BFGS-B", color="#08519c")
    ax.plot(differential_evolution_path[:, 0], differential_evolution_path[:, 1], marker="P", markersize=3, linewidth=2, label="Differential Evolution", color="#e6550d")
    ax.plot(newton_path[:, 0], newton_path[:, 1], marker="^", markersize=3, linewidth=2, label="Newton", color="#2ca25f")
    ax.plot(fibonacci_path[:, 0], fibonacci_path[:, 1], marker="D", markersize=3, linewidth=2, label="Fibonacci GD", color="#756bb1")
    ax.plot(interval_halving_path[:, 0], interval_halving_path[:, 1], marker="x", markersize=4, linewidth=2, label="Interval Halving GD", color="#636363")
    ax.scatter([TARGET[0]], [TARGET[1]], color="black", s=60, label="Optimum")
    ax.set_title("Rosenbrock trajectory comparison")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "trajectories.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history["episode_return"], alpha=0.35, linewidth=1, label="Episode return")
    ax.plot(history["moving_average"], linewidth=2, label="Moving average")
    ax.set_title("RL training progress")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curve.png", dpi=180)
    plt.close(fig)

    method_labels = ["RL", "L-BFGS-B", "Differential Evolution", "Newton", "Fibonacci GD", "Interval Halving GD"]
    method_colors = ["#d94801", "#08519c", "#e6550d", "#2ca25f", "#756bb1", "#636363"]
    method_values = [
        [row.rl.final_value for row in rows],
        [row.lbfgsb.final_value for row in rows],
        [row.differential_evolution.final_value for row in rows],
        [row.newton.final_value for row in rows],
        [row.fibonacci.final_value for row in rows],
        [row.interval_halving.final_value for row in rows],
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5))
    labels = [f"Start {i + 1}" for i in range(len(rows))]
    index = np.arange(len(rows))
    width = 0.12
    offsets = np.linspace(-2, 2, len(method_labels)) * width
    for offset, values, label, color in zip(offsets, method_values, method_labels, method_colors, strict=True):
        ax.bar(index + offset, values, width=width, label=label, color=color)
    ax.set_yscale("log")
    ax.set_title("Final objective value on held-out starts")
    ax.set_xlabel("Test case")
    ax.set_ylabel("f(x)")
    ax.set_xticks(index)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "final_values.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels = list(summary.keys())
    final_means = [summary[label]["final_value_mean"] for label in labels]
    step_means = [summary[label]["steps_mean"] for label in labels]
    bar_colors = ["#d94801", "#08519c", "#e6550d", "#2ca25f", "#756bb1", "#636363"]

    axes[0].bar(np.arange(len(labels)), final_means, color=bar_colors)
    axes[0].set_yscale("log")
    axes[0].set_title("Mean final objective")
    axes[0].set_ylabel("f(x) (log scale)")
    axes[0].set_xticks(np.arange(len(labels)))
    axes[0].set_xticklabels(labels, rotation=25, ha="right")

    axes[1].bar(np.arange(len(labels)), step_means, color=bar_colors)
    axes[1].set_title("Mean steps to finish")
    axes[1].set_ylabel("Steps")
    axes[1].set_xticks(np.arange(len(labels)))
    axes[1].set_xticklabels(labels, rotation=25, ha="right")

    fig.suptitle("Rosenbrock: RL vs Classical Optimization", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "professor_summary.png", dpi=200)
    plt.close(fig)
