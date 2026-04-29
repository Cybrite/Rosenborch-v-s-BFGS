# Optimization Techniques vs Reinforcement Learning

This project already compares L-BFGS-B with reinforcement learning on the Rosenbrock function. This note broadens that comparison to include other common optimization techniques and clarifies when reinforcement learning is the right tool.

## Short Answer

Use **classical optimization** when you want to minimize a known function as directly and efficiently as possible.

Use **reinforcement learning** when the problem is really about **making a sequence of decisions over time**.

That is the main difference.

## Quick Comparison

| Method                 | Best for                        | Needs gradients? | Needs Hessian? | Main strength                       | Main limitation                                       |
| ---------------------- | ------------------------------- | ---------------- | -------------- | ----------------------------------- | ----------------------------------------------------- |
| Newton-Raphson         | Smooth local optimization       | Yes              | Yes            | Very fast near the solution         | Can be unstable or expensive                          |
| L-BFGS-B               | Smooth constrained optimization | Yes              | No             | Strong practical performance        | Still a local method                                  |
| Differential evolution | Derivative-free global search   | No               | No             | Handles rough or unknown landscapes | Usually slower than gradient methods                  |
| Fibonacci search       | 1D unimodal minimization        | No               | No             | Efficient in one dimension          | Not for multi-dimensional problems                    |
| Interval halving       | 1D unimodal minimization        | No               | No             | Simple and reliable                 | Slower and only for 1D                                |
| Reinforcement learning | Sequential decision-making      | Not necessarily  | No             | Learns a policy from experience     | Usually slower and less exact for static optimization |

## Newton-Raphson

Newton-Raphson uses first and second derivatives to build a local quadratic model of the objective.

### Use it when

- the function is smooth and differentiable,
- you can compute or approximate the Hessian,
- you are already reasonably close to the minimum.

### Do not use it when

- the Hessian is expensive, noisy, or singular,
- the function is non-smooth,
- you need a method that is robust from poor starting points.

For problems like Rosenbrock, Newton methods can converge very quickly near the optimum, but they are not always the easiest or safest choice from a bad initial point.

## Fibonacci Search

Fibonacci search is a 1D bracketing method for finding the minimum of a unimodal function on an interval.

### Use it when

- the problem has one variable,
- the function is unimodal on the interval,
- you only want function evaluations.

### Do not use it when

- the problem has multiple dimensions,
- gradients are available and you want a faster method.

This is a classic 1D optimization technique, not a replacement for RL in sequential decision problems.

## Interval Halving

Interval halving repeatedly reduces a search interval by testing interior points and discarding the side that cannot contain the minimum.

### Use it when

- the problem is 1D,
- you want a simple derivative-free method,
- you care more about clarity than speed.

### Do not use it when

- the problem is multi-dimensional,
- you need an efficient method for expensive function evaluations.

Like Fibonacci search, this is mainly for one-dimensional minimization.

## L-BFGS-B

L-BFGS-B is a practical quasi-Newton method for smooth optimization with optional bounds.

### Use it when

- the objective is smooth,
- gradients are available,
- you want a strong default optimizer for continuous problems,
- you may need bound constraints.

### Do not use it when

- the objective is noisy or non-differentiable,
- the real task is not just minimization but control over time.

For the Rosenbrock function, L-BFGS-B is usually a much better baseline than RL because the function is smooth and deterministic.

## Reinforcement Learning

Reinforcement learning is not just another optimizer. It learns a **policy**: a rule for choosing actions based on the current state.

### What RL is good for

- learning how to act in an environment,
- problems with delayed rewards,
- systems where current actions affect future states,
- situations with uncertainty, partial observability, or changing dynamics,
- tasks where you want a reusable decision policy, not just one minimum.

### When to use RL

Use RL when at least one of these is true:

1. The problem is sequential, not static.
2. The environment responds to your actions.
3. The reward arrives later, after a chain of decisions.
4. You cannot write down a clean differentiable objective.
5. You want a policy that generalizes across many states.

### When not to use RL

Do not use RL when:

1. You only need the minimum of a known smooth function.
2. Gradients are available and reliable.
3. Fast numerical convergence matters more than flexibility.
4. The task is a one-shot optimization problem.

## What, When, and Where RL Fits

### What RL is

RL is a learning framework for decision-making. It is closer to control than to classical numerical optimization.

### When RL is useful

RL is useful when the best action now depends on what will happen later.

### Where RL is useful

- robotics and control,
- games and planning,
- scheduling,
- resource allocation,
- inventory management,
- trading and other sequential decision systems,
- any environment where actions change future outcomes.

## Practical Guidance for This Project

For the Rosenbrock function:

- **L-BFGS-B** is the strongest practical baseline.
- **Differential evolution** is useful as a derivative-free global-search baseline, but it is usually slower than gradient-based methods.
- **Newton-Raphson** is attractive if second-order information is available and stable.
- **Fibonacci search** and **interval halving** only make sense if you reduce the problem to a 1D line search.
- **Reinforcement learning** is useful as a research comparison or teaching example, but it is not the natural choice for a smooth deterministic minimization problem.

## Bottom Line

If the problem is **minimization of a fixed function**, use classical optimization.

If the problem is **choosing actions over time under uncertainty**, use reinforcement learning.
