from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from .config import BOUNDS, TARGET
from .experiment import ComparisonRow
from .objective import rosenbrock
from .q_learning import QLearningAgent, run_policy


def save_plots(agent: QLearningAgent, history: dict[str, list[float]], rows: list[ComparisonRow], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    grid_x = np.linspace(BOUNDS[0, 0], BOUNDS[0, 1], 300)
    grid_y = np.linspace(BOUNDS[1, 0], BOUNDS[1, 1], 300)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = (1.0 - xx) ** 2 + 100.0 * (yy - xx**2) ** 2

    sample_start = rows[0].start
    rl_path = run_policy(agent, sample_start)
    from .lbfgsb import optimize_with_lbfgsb

    opt_path = optimize_with_lbfgsb(sample_start).path

    fig, ax = plt.subplots(figsize=(9, 7))
    levels = np.logspace(-2, 3, 25)
    contour = ax.contour(xx, yy, zz, levels=levels, norm=LogNorm(), cmap="viridis")
    ax.clabel(contour, inline=True, fontsize=8, fmt="%.1f")
    ax.plot(rl_path[:, 0], rl_path[:, 1], marker="o", markersize=3, linewidth=2, label="RL policy", color="#d94801")
    ax.plot(opt_path[:, 0], opt_path[:, 1], marker="s", markersize=3, linewidth=2, label="L-BFGS-B", color="#08519c")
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

    rl_values = [row.rl_final_value for row in rows]
    opt_values = [row.opt_final_value for row in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"Start {i + 1}" for i in range(len(rows))]
    index = np.arange(len(rows))
    width = 0.38
    ax.bar(index - width / 2, rl_values, width=width, label="RL final f(x)", color="#d94801")
    ax.bar(index + width / 2, opt_values, width=width, label="L-BFGS-B final f(x)", color="#08519c")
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

    # Presentation-friendly summary with objective value and step-count comparison.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [f"S{i + 1}" for i in range(len(rows))]
    index = np.arange(len(rows))
    width = 0.38

    rl_values = np.array([row.rl_final_value for row in rows], dtype=float)
    opt_values = np.array([row.opt_final_value for row in rows], dtype=float)
    axes[0].bar(index - width / 2, rl_values, width=width, label="RL", color="#d94801")
    axes[0].bar(index + width / 2, opt_values, width=width, label="L-BFGS-B", color="#08519c")
    axes[0].set_yscale("log")
    axes[0].set_title("Final objective by start")
    axes[0].set_xlabel("Start")
    axes[0].set_ylabel("f(x) (log scale)")
    axes[0].set_xticks(index)
    axes[0].set_xticklabels(labels)
    axes[0].legend()

    rl_steps = np.array([row.rl_steps for row in rows], dtype=float)
    opt_steps = np.array([row.opt_steps for row in rows], dtype=float)
    axes[1].plot(index, rl_steps, marker="o", linewidth=2, label="RL", color="#d94801")
    axes[1].plot(index, opt_steps, marker="s", linewidth=2, label="L-BFGS-B", color="#08519c")
    axes[1].set_title("Steps to finish by start")
    axes[1].set_xlabel("Start")
    axes[1].set_ylabel("Steps")
    axes[1].set_xticks(index)
    axes[1].set_xticklabels(labels)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle("Rosenbrock: RL vs Classical Optimization", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dir / "professor_summary.png", dpi=200)
    plt.close(fig)
