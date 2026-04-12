from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    ACTION_STEPS,
    BOUNDS,
    EVAL_GOAL_DISTANCE,
    EVAL_MAX_STEPS,
    GLOBAL_SEED,
    GRID_SIZE,
    TARGET,
    TRAIN_EPISODES,
    TRAIN_GOAL_VALUE,
    TRAIN_HORIZON,
)
from .grid import clip_state, index_to_state, state_to_index
from .objective import rosenbrock


@dataclass
class QLearningHistory:
    episode_return: list[float]
    moving_average: list[float]
    final_value: list[float]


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
    episodes: int = TRAIN_EPISODES,
    horizon: int = TRAIN_HORIZON,
    reward_penalty: float = 0.001,
    seed: int = GLOBAL_SEED,
) -> tuple[QLearningAgent, QLearningHistory]:
    agent = QLearningAgent(seed=seed)
    history = QLearningHistory(episode_return=[], moving_average=[], final_value=[])
    rng = np.random.default_rng(seed)

    for _ in range(episodes):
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

            if next_value < TRAIN_GOAL_VALUE:
                break

        agent.decay_exploration()
        history.episode_return.append(episode_return)
        history.moving_average.append(0.98 * history.moving_average[-1] + 0.02 * episode_return if history.moving_average else episode_return)
        history.final_value.append(rosenbrock(state))

    return agent, history


def run_policy(agent: QLearningAgent, start: np.ndarray, steps: int = EVAL_MAX_STEPS) -> np.ndarray:
    state = index_to_state(state_to_index(np.asarray(start, dtype=float)))
    path = [state.copy()]
    for _ in range(steps):
        state_index = state_to_index(state)
        action = int(np.argmax(agent.q_table[state_index[0], state_index[1]]))
        next_state = clip_state(state + ACTION_STEPS[action])
        path.append(next_state.copy())
        state = next_state
        if np.linalg.norm(state - TARGET) < EVAL_GOAL_DISTANCE:
            break
    return np.vstack(path)
