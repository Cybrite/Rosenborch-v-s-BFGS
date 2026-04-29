# Rosenbrock RL vs Optimization

This project compares several ways to minimize the 2D Rosenbrock function:

- A reinforcement-learning policy trained with REINFORCE
- A standard gradient-based optimizer using L-BFGS-B
- A global search method using differential evolution
- Newton-style optimization with second-order information
- Gradient descent with Fibonacci line search
- Gradient descent with interval-halving line search

## Project Structure

- `rosenbrock_rl/`: reusable package with the objective, grid helpers, Q-learning agent, classical optimization baselines, experiment logic, and plotting code.
- `rosenbrock_rl_vs_optimization.py`: thin entry script for running the full experiment.
- `run_experiment.py`: alternate runner that uses the reusable package.
- `optimization_methods_comparison.md`: written summary of when to use RL versus classical optimization methods.

## What the script does

The script:

1. Trains a stochastic policy to move across the Rosenbrock landscape.
2. Evaluates the trained policy on a set of held-out starting points.
3. Solves the same starts with L-BFGS-B, differential evolution, Newton, Fibonacci-based gradient descent, and interval-halving-based gradient descent.
4. Prints a comparison table and saves plots in `results/`.

## Files

- `rosenbrock_rl/objective.py`: Rosenbrock function and gradient.
- `rosenbrock_rl/grid.py`: state/grid conversion helpers.
- `rosenbrock_rl/q_learning.py`: RL agent and training logic.
- `rosenbrock_rl/classical_optimizers.py`: L-BFGS-B, differential evolution, Newton, Fibonacci, and interval-halving baselines.
- `rosenbrock_rl/lbfgsb.py`: compatibility wrapper for the L-BFGS-B baseline.
- `rosenbrock_rl/experiment.py`: evaluation and reporting.
- `rosenbrock_rl/plots.py`: saved figures.
- `rosenbrock_rl_vs_optimization.py`: main entry point.

## Requirements

Install the Python packages used by the script:

```bash
python -m pip install numpy matplotlib scipy
```

## Run

```bash
python rosenbrock_rl_vs_optimization.py
```

## Output

The script writes these plots to `results/`:

- `trajectories.png`
- `training_curve.png`
- `final_values.png`
- `professor_summary.png`

## Notes

- The RL approach is a policy-search method, so it usually needs many episodes and is less exact than classical optimizers.
- L-BFGS-B and Newton-style methods are the strongest baselines here because Rosenbrock is smooth and differentiable.
- Differential evolution is included as a derivative-free global search baseline, which is useful when gradients are unavailable or the landscape is more irregular.
- Fibonacci search and interval halving are included as educational 1D line-search baselines, not as the preferred method for a full 2D optimization problem.
