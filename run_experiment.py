from __future__ import annotations

from pathlib import Path

from rosenbrock_rl.experiment import print_report, run_experiment
from rosenbrock_rl.plots import save_plots


def main() -> None:
    agent, history, rows, train_time, eval_time = run_experiment()
    save_plots(agent, history, rows, Path("results"))
    print_report(rows, train_time, eval_time)
    print("\nSaved plots to: results")


if __name__ == "__main__":
    main()
