"""Action priors and the soft backup of KL control.

The objective is expected cost plus 1/beta times the relative entropy of the policy from a prior over actions.
Its backup is a prior-weighted soft-min in place of a min. A prior may depend on the state; that is exact when
it depends only on parts of the state the agent knows, such as its own previous action.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp

from bethe_mpc.pomdp import POMDP

LOG_FLOOR = -1e3  # ln of a forbidden action's prior: finite, so that an all-zero belief never meets an infinity


class Soft(NamedTuple):
    beta: float  # exchange rate: one nat of divergence from the prior costs 1 / beta
    log_prior: Array  # [S, A]  ln p(a | s)


def _log(probabilities) -> Array:
    return jnp.maximum(jnp.log(jnp.asarray(probabilities)), LOG_FLOOR)


def node_value(q: Array, belief: Array, soft: Soft | None = None) -> Array:
    """Cost-to-go of a belief from its action values: the min, or the prior-weighted soft-min."""
    if soft is None:
        return jnp.min(q)
    return -logsumexp(belief @ soft.log_prior - soft.beta * q) / soft.beta


def node_policy(q: Array, belief: Array, soft: Soft) -> Array:
    """Action probabilities at a belief under the soft backup: prior times exp(-beta * value)."""
    return jax.nn.softmax(belief @ soft.log_prior - soft.beta * q)


def state_values(q: Array, soft: Soft | None = None) -> Array:
    """The same backup for every hidden state at once: [S, A] -> [S]."""
    if soft is None:
        return q.min(-1)
    return -logsumexp(soft.log_prior - soft.beta * q, axis=-1) / soft.beta


def static_prior(pomdp: POMDP, probabilities: Array) -> Array:
    """Log prior [S, A] for a prior over actions that is the same in every state."""
    return jnp.broadcast_to(_log(probabilities), pomdp.action_cost.shape)


def with_action_memory(pomdp: POMDP, initial: Array, transition: Array) -> tuple[POMDP, Array]:
    """The same task with the previous action added to the state, and the log prior ln p(a | previous action).

    `initial[a]` is the prior of the first action and `transition[previous, a]` that of each later one. State
    `memory * S + s` pairs hidden state s with the remembered action; memory A means no action yet. The agent
    knows what it did, so the memory needs no observation and adds no uncertainty to the belief.
    """
    trans0 = np.asarray(pomdp.trans)
    n_actions, n_states = trans0.shape[0], trans0.shape[1]
    n_memory = n_actions + 1
    trans = np.zeros((n_actions, n_memory * n_states, n_memory * n_states))
    for action in range(n_actions):
        for memory in range(n_memory):
            rows = slice(memory * n_states, (memory + 1) * n_states)
            trans[action, rows, action * n_states:(action + 1) * n_states] = trans0[action]
    prior = np.zeros(n_memory * n_states)
    prior[n_actions * n_states:] = np.asarray(pomdp.prior)
    wide = POMDP(
        trans=jnp.asarray(trans),
        lik=jnp.tile(pomdp.lik, (1, n_memory)),
        action_cost=jnp.tile(pomdp.action_cost, (n_memory, 1)),
        state_cost=jnp.tile(pomdp.state_cost, n_memory),
        terminal_cost=jnp.tile(pomdp.terminal_cost, n_memory),
        prior=jnp.asarray(prior),
    )
    by_memory = jnp.concatenate([jnp.asarray(transition), jnp.asarray(initial)[None]])
    return wide, jnp.repeat(_log(by_memory), n_states, axis=0)


def prior_as_cost(pomdp: POMDP, log_prior: Array, beta: float) -> POMDP:
    """The task for an agent that must act deterministically: the prior becomes an action cost of -ln p / beta."""
    return pomdp._replace(action_cost=pomdp.action_cost - log_prior / beta)
