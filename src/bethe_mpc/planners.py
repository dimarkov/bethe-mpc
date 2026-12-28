"""Action values at a belief: open-loop baselines, the state-level approximation, and the closed-loop tree.

Every planner returns one value per action, lower is better, for a belief with k actions still to take.
"""

import itertools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from bethe_mpc.messages import arrival_cost, expected_cost, log_partition
from bethe_mpc.pomdp import POMDP, branch
from bethe_mpc.priors import Soft, node_value

Leaf = Callable[[Array, int], Array]


def qmdp_values(q_state: Array, belief: Array, k: int) -> Array:
    """State-level values averaged over the belief: plans as if the state were known after one step."""
    return belief @ q_state[k]


def qmdp_leaf(q_state: Array, soft: Soft | None = None) -> Leaf:
    """Cost-to-go at a tree leaf from the state-level backward message. Concave in the belief."""
    return lambda belief, k: node_value(qmdp_values(q_state, belief, k), belief, soft)


def tree_values(pomdp: POMDP, belief: Array, k: int, depth: int, leaf: Leaf, max_obs: int | None = None,
                soft: Soft | None = None) -> Array:
    """Closed-loop values from a belief tree that branches on actions and observations for `depth` levels.

    Below the last level the cost-to-go is `leaf(belief, actions_left)`. With depth >= k the leaves are never
    reached and the result is the belief-space Bellman recursion. `max_obs` keeps only the most probable
    observations at each node and renormalises their probabilities. `soft` replaces the min at inner nodes by
    the soft-min under an action prior; the leaf must then be built with the same rule.
    """
    pred, p_obs, post = branch(pomdp, belief)
    q = belief @ pomdp.action_cost + pred @ arrival_cost(pomdp, k)
    if k == 1:
        return q
    if max_obs is not None:
        p_obs, kept = jax.lax.top_k(p_obs, max_obs)
        mass = p_obs.sum(-1, keepdims=True)
        p_obs = p_obs / jnp.where(mass > 0, mass, 1.0)  # an impossible belief has no observations at all
        post = jnp.take_along_axis(post, kept[..., None], axis=1)
    if depth == 1:
        def child(b):
            return leaf(b, k - 1)
    else:
        def child(b):
            return node_value(tree_values(pomdp, b, k - 1, depth - 1, leaf, max_obs, soft), b, soft)
    return q + jnp.sum(p_obs * jax.vmap(jax.vmap(child))(post), axis=-1)


def _sequences(n_actions: int, k: int) -> Array:
    """All action sequences of length k, ordered so that reshaping to [n_actions, -1] groups by first action."""
    return jnp.asarray(np.array(list(itertools.product(range(n_actions), repeat=k))))


def open_loop_values(pomdp: POMDP, belief: Array, k: int) -> Array:
    """Expected cost of the best fixed action sequence that starts with each action."""
    n_actions = pomdp.trans.shape[0]
    costs = jax.vmap(lambda seq: expected_cost(pomdp, belief, seq))(_sequences(n_actions, k))
    return costs.reshape(n_actions, -1).min(-1)


def sum_product_values(pomdp: POMDP, belief: Array, k: int) -> Array:
    """Free energy -ln Z of the most probable fixed action sequence that starts with each action."""
    n_actions = pomdp.trans.shape[0]
    log_z = jax.vmap(lambda seq: log_partition(pomdp, belief, seq))(_sequences(n_actions, k))
    return -log_z.reshape(n_actions, -1).max(-1)
