# Rosenbrock RL vs Optimization

This project compares two ways to minimize the 2D Rosenbrock function:

- A reinforcement-learning policy trained with REINFORCE
- A standard gradient-based optimizer using L-BFGS-B

## What the script does

The script:

1. Trains a stochastic policy to move across the Rosenbrock landscape.
2. Evaluates the trained policy on a set of held-out starting points.
3. Solves the same starts with L-BFGS-B.
4. Prints a comparison table and saves plots in `results/`.

## Files

- `rosenbrock_rl_vs_optimization.py`: full experiment, training, evaluation, and plotting.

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

## Notes

- The RL approach is a policy-search method, so it usually needs many episodes and is less exact than L-BFGS-B.
- L-BFGS-B is the stronger baseline for this function because Rosenbrock is smooth and differentiable.
