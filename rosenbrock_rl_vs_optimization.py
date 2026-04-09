from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.optimize import minimize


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


def rosenbrock(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)


def rosenbrock_grad(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    grad_x = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
    grad_y = 200.0 * (x[1] - x[0] ** 2)
    return np.array([grad_x, grad_y], dtype=float)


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


@dataclass
class OptimizationResult:
    path: np.ndarray
    result: object


@dataclass
class ComparisonRow:
    start: np.ndarray
    rl_final_value: float
    rl_distance: float
    rl_steps: int
    opt_final_value: float
    opt_distance: float
    opt_steps: int


class QLearningAgent:
    def __init__(self, seed: int = GLOBAL_SEED):
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((GRID_SIZE[0], GRID_SIZE[1], len(ACTION_STEPS)), dtype=float)
        self.alpha = 0.25
        self.gamma = 0.96
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.999

    def choose_action(self, index: tuple[int, int], explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTION_STEPS)))
        values = self.q_table[index[0], index[1]]
        return int(np.argmax(values))

    def update(self, state_index: tuple[int, int], action: int, reward: float, next_index: tuple[int, int]) -> None:
        current = self.q_table[state_index[0], state_index[1], action]
        best_next = float(np.max(self.q_table[next_index[0], next_index[1]]))
        target = reward + self.gamma * best_next
        self.q_table[state_index[0], state_index[1], action] = current + self.alpha * (target - current)

    def decay_exploration(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


def train_q_learning(
    episodes: int = 9000,
    horizon: int = 60,
    reward_penalty: float = 0.001,
    seed: int = GLOBAL_SEED,
) -> tuple[QLearningAgent, dict[str, list[float]]]:
    agent = QLearningAgent(seed=seed)
    history = {"episode_return": [], "moving_average": [], "final_value": []}
    rng = np.random.default_rng(seed)

    for episode in range(episodes):
        state = rng.uniform(low=BOUNDS[:, 0], high=BOUNDS[:, 1])
        state = index_to_state(state_to_index(state))
        episode_return = 0.0
        for _ in range(horizon):
            state_index = state_to_index(state)
            action = agent.choose_action(state_index, explore=True)
            next_state = clip_state(state + ACTION_STEPS[action])
            next_index = state_to_index(next_state)

            current_value = rosenbrock(state)
            next_value = rosenbrock(next_state)
            reward = current_value - next_value - reward_penalty * float(np.dot(ACTION_STEPS[action], ACTION_STEPS[action]))

            agent.update(state_index, action, reward, next_index)
            episode_return += reward
            state = next_state

            if next_value < 1e-10:
                break

        agent.decay_exploration()
        history["episode_return"].append(episode_return)
        history["moving_average"].append(0.98 * history["moving_average"][-1] + 0.02 * episode_return if history["moving_average"] else episode_return)
        history["final_value"].append(rosenbrock(state))

    return agent, history


def run_policy(agent: QLearningAgent, start: np.ndarray, steps: int = 60) -> np.ndarray:
    state = index_to_state(state_to_index(np.asarray(start, dtype=float)))
    path = [state.copy()]
    for _ in range(steps):
        state_index = state_to_index(state)
        action = int(np.argmax(agent.q_table[state_index[0], state_index[1]]))
        next_state = clip_state(state + ACTION_STEPS[action])
        path.append(next_state.copy())
        state = next_state
        if rosenbrock(state) < 1e-10:
            break
    return np.vstack(path)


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
    return {
        "rl_final_value_mean": float(np.mean([row.rl_final_value for row in rows])),
        "rl_distance_mean": float(np.mean([row.rl_distance for row in rows])),
        "rl_steps_mean": float(np.mean([row.rl_steps for row in rows])),
        "opt_final_value_mean": float(np.mean([row.opt_final_value for row in rows])),
        "opt_distance_mean": float(np.mean([row.opt_distance for row in rows])),
        "opt_steps_mean": float(np.mean([row.opt_steps for row in rows])),
    }


def make_test_starts(seed: int = GLOBAL_SEED, count: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed + 101)
    return rng.uniform(low=BOUNDS[:, 0], high=BOUNDS[:, 1], size=(count, 2))


def save_plots(agent: QLearningAgent, history: dict[str, list[float]], rows: list[ComparisonRow], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    grid_x = np.linspace(BOUNDS[0, 0], BOUNDS[0, 1], 300)
    grid_y = np.linspace(BOUNDS[1, 0], BOUNDS[1, 1], 300)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = (1.0 - xx) ** 2 + 100.0 * (yy - xx**2) ** 2

    sample_start = rows[0].start
    rl_path = run_policy(agent, sample_start)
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


def print_report(rows: list[ComparisonRow], train_time: float, eval_time: float) -> None:
    summary = summarize(rows)
    print("=== Rosenbrock comparison ===")
    print(f"Training time: {train_time:.2f} s")
    print(f"Evaluation time: {eval_time:.2f} s")
    print(f"RL average final value: {summary['rl_final_value_mean']:.6e}")
    print(f"RL average distance to optimum: {summary['rl_distance_mean']:.6e}")
    print(f"RL average steps: {summary['rl_steps_mean']:.2f}")
    print(f"L-BFGS-B average final value: {summary['opt_final_value_mean']:.6e}")
    print(f"L-BFGS-B average distance to optimum: {summary['opt_distance_mean']:.6e}")
    print(f"L-BFGS-B average steps: {summary['opt_steps_mean']:.2f}")
    print()
    print("Per-start details:")
    for index, row in enumerate(rows, start=1):
        print(
            f"  {index}. start={row.start}, "
            f"rl_f={row.rl_final_value:.3e}, rl_dist={row.rl_distance:.3e}, rl_steps={row.rl_steps}, "
            f"opt_f={row.opt_final_value:.3e}, opt_dist={row.opt_distance:.3e}, opt_steps={row.opt_steps}"
        )


def main() -> None:
    np.random.seed(GLOBAL_SEED)
    output_dir = Path("results")

    train_start = time.perf_counter()
    agent, history = train_q_learning()
    train_time = time.perf_counter() - train_start

    test_starts = make_test_starts()
    eval_start = time.perf_counter()
    rows = evaluate_methods(agent, test_starts)
    eval_time = time.perf_counter() - eval_start

    save_plots(agent, history, rows, output_dir)
    print_report(rows, train_time, eval_time)
    print(f"\nSaved plots to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
