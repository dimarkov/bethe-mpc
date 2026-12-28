"""Finite-horizon point-based value iteration with alpha-vectors.

An alpha-vector is the expected cost, as a function of the hidden state, of one conditional plan. The minimum
over a set of them is a concave upper bound on the optimal cost-to-go, exact wherever the right plan is in the
set. Plans are built backwards at belief points gathered by simulation.
"""

import jax
import jax.numpy as jnp
from jax import Array

from bethe_mpc.messages import arrival_cost
from bethe_mpc.planners import Leaf, tree_values
from bethe_mpc.pomdp import POMDP
from bethe_mpc.priors import Soft
from bethe_mpc.simulate import Policy, epsilon_greedy, rollouts, sampler


def collect_beliefs(pomdp: POMDP, policy: Policy, key: Array, horizon: int, n: int, start: int | None = None) -> Array:
    """Beliefs visited by n episodes, as [horizon + 1, n, S] indexed by the number of actions left."""
    episodes = rollouts(pomdp, policy, key, horizon, n, start)
    return jnp.swapaxes(episodes.beliefs, 0, 1)[::-1]


def alpha_leaf(alphas: Array) -> Leaf:
    """Cost-to-go at a tree leaf from alpha-vectors [horizon + 1, M, S]. Concave in the belief."""
    return lambda belief, k: jnp.min(alphas[k] @ belief)


@jax.jit
def _backup(pomdp: POMDP, arrive: Array, alphas_next: Array, beliefs: Array, soft: Soft | None) -> Array:
    """One alpha-vector per belief point: the best one-step plan that continues with plans from `alphas_next`.

    Under the soft backup the first action is randomised and the vector also carries the price of that
    randomisation, so it is the cost of a randomised plan and still linear in the belief.
    """
    # continuation[a, o, m, s]: cost from s of taking a, seeing o, then following plan m
    continuation = jnp.einsum("ast,ot,mt->aoms", pomdp.trans, pomdp.lik, alphas_next)
    immediate = pomdp.action_cost.T + pomdp.trans @ arrive

    def at(belief):
        best_plan = jnp.argmin(continuation @ belief, axis=-1)
        chosen = jnp.take_along_axis(continuation, best_plan[..., None, None], axis=2)[:, :, 0]
        candidates = immediate + chosen.sum(1)
        if soft is None:
            return candidates[jnp.argmin(candidates @ belief)]
        logits = belief @ soft.log_prior - soft.beta * (candidates @ belief)
        policy = jax.nn.softmax(logits)
        divergence = (jax.nn.log_softmax(logits) - soft.log_prior) / soft.beta  # [S, A]
        return policy @ candidates + divergence @ policy

    return jax.lax.map(at, beliefs, batch_size=64)


def point_based_values(pomdp: POMDP, beliefs: Array, horizon: int, soft: Soft | None = None) -> Array:
    """Alpha-vectors [horizon + 1, n, S] backed up at `beliefs` [horizon + 1, n, S], by actions left."""
    alphas = [jnp.zeros_like(beliefs[0])]
    for k in range(1, horizon + 1):
        alphas.append(_backup(pomdp, arrival_cost(pomdp, k), alphas[-1], beliefs[k], soft))
    return jnp.stack(alphas)


def solve(pomdp: POMDP, key: Array, horizon: int, n_points: int = 256, rounds: int = 2, epsilon: float = 0.3,
          start: int | None = None, soft: Soft | None = None) -> Array:
    """Point-based value iteration with belief points from simulation.

    The first round gathers points under uniformly random actions. Each later round adds points visited by an
    epsilon-greedy agent that follows the current solution, then solves again on all points.
    """
    n_actions = pomdp.trans.shape[0]
    keys = jax.random.split(key, rounds)
    uniform = sampler(lambda belief, k: jnp.full(n_actions, 1.0 / n_actions))
    beliefs = collect_beliefs(pomdp, uniform, keys[0], horizon, n_points, start)
    alphas = point_based_values(pomdp, beliefs, horizon, soft)
    for r in range(1, rounds):
        leaf = alpha_leaf(alphas)
        guided = epsilon_greedy(lambda belief, k: tree_values(pomdp, belief, k, 1, leaf, soft=soft), epsilon)
        more = collect_beliefs(pomdp, guided, keys[r], horizon, n_points, start)
        beliefs = jnp.concatenate([beliefs, more], axis=1)
        alphas = point_based_values(pomdp, beliefs, horizon, soft)
    return alphas
