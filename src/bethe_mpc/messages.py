"""Backward messages on the state chain, in two semirings.

`backward_values` propagates expected cost with a min over actions (dynamic programming on the hidden state).
`desirability` is the sum-product message of planning as inference: it propagates exponentiated cost and sums
the actions out under a uniform prior. Both are indexed by the number of actions still to take.
"""

import jax.numpy as jnp
from jax import Array

from bethe_mpc.pomdp import POMDP
from bethe_mpc.priors import Soft, state_values


def arrival_cost(pomdp: POMDP, k: int) -> Array:
    """State cost charged on arrival after a move made with k actions left."""
    return pomdp.state_cost + pomdp.terminal_cost if k == 1 else pomdp.state_cost


def backward_values(pomdp: POMDP, horizon: int, soft: Soft | None = None) -> Array:
    """Q[k, s, a]: expected cost-to-go from state s taking a, then acting optimally, with k actions left.

    With `soft`, "optimally" means the soft-min under the action prior instead of the min.
    """
    v = jnp.zeros_like(pomdp.prior)
    qs = [jnp.zeros_like(pomdp.action_cost)]
    for k in range(1, horizon + 1):
        q = pomdp.action_cost + jnp.einsum("ast,t->sa", pomdp.trans, arrival_cost(pomdp, k) + v)
        qs.append(q)
        v = state_values(q, soft)
    return jnp.stack(qs)


def desirability(pomdp: POMDP, horizon: int) -> Array:
    """z[k, s]: expected exponentiated cost-to-go from s over k uniformly random actions."""
    z = jnp.ones_like(pomdp.prior)
    zs = [z]
    for k in range(1, horizon + 1):
        z = _action_weights(pomdp, k, z).mean(-1)
        zs.append(z)
    return jnp.stack(zs)


def _action_weights(pomdp: POMDP, k: int, z_next: Array) -> Array:
    """[S, A] weight of taking a in s with k actions left, given the message for k - 1."""
    arrive = jnp.exp(-arrival_cost(pomdp, k)) * z_next
    return jnp.exp(-pomdp.action_cost) * jnp.einsum("ast,t->sa", pomdp.trans, arrive)


def expected_cost(pomdp: POMDP, belief: Array, actions: Array) -> Array:
    """Expected cost of a fixed action sequence started from `belief`."""
    k = actions.shape[0]
    forward, total = belief, 0.0
    for i in range(k):
        a = actions[i]
        total = total + forward @ pomdp.action_cost[:, a]
        forward = forward @ pomdp.trans[a]
        total = total + forward @ arrival_cost(pomdp, k - i)
    return total


def log_partition(pomdp: POMDP, belief: Array, actions: Array) -> Array:
    """ln E[exp(-cost)] of a fixed action sequence started from `belief`."""
    k = actions.shape[0]
    forward = belief
    for i in range(k):
        a = actions[i]
        forward = (forward * jnp.exp(-pomdp.action_cost[:, a])) @ pomdp.trans[a]
        forward = forward * jnp.exp(-arrival_cost(pomdp, k - i))
    return jnp.log(forward.sum())


def action_marginal(pomdp: POMDP, belief: Array, k: int, z: Array) -> Array:
    """First-action marginal of the posterior over action sequences of length k, from one backward message."""
    weights = belief @ _action_weights(pomdp, k, z[k - 1])
    return weights / weights.sum()
