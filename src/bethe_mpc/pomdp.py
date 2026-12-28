"""A finite POMDP as dense arrays, and the belief filter."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array


class POMDP(NamedTuple):
    trans: Array  # [A, S, S]  trans[a, s, s2] = P(s2 | s, a)
    lik: Array  # [O, S]  lik[o, s] = P(o | s)
    action_cost: Array  # [S, A]
    state_cost: Array  # [S]  charged on arrival at every step
    terminal_cost: Array  # [S]  charged in addition on arrival at the last step
    prior: Array  # [S]  belief before the first observation


def posterior(pomdp: POMDP, predicted: Array, obs) -> Array:
    """Bayes update of a predicted state distribution with one observation."""
    joint = pomdp.lik[obs] * predicted
    return joint / joint.sum()


def branch(pomdp: POMDP, belief: Array) -> tuple[Array, Array, Array]:
    """All children of a belief: predicted states [A, S], observation probabilities [A, O], posteriors [A, O, S].

    Posteriors of impossible observations are all-zero, so anything linear in the belief vanishes on them.
    """
    pred = jnp.einsum("s,ast->at", belief, pomdp.trans)
    joint = pomdp.lik[None, :, :] * pred[:, None, :]
    p_obs = joint.sum(-1)
    post = joint / jnp.where(p_obs > 0, p_obs, 1.0)[..., None]
    return pred, p_obs, post
