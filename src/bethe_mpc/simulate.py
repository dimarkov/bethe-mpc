"""Receding-horizon episodes: act, observe, filter, replan."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from bethe_mpc.messages import arrival_cost
from bethe_mpc.pomdp import POMDP, posterior
from bethe_mpc.priors import Soft, node_policy

Values = Callable[[Array, int], Array]  # (belief, actions left) -> one value per action
Policy = Callable[[Array, Array, int], Array]  # (key, belief, actions left) -> action


class Episode(NamedTuple):
    states: Array  # [K + 1]
    actions: Array  # [K]
    observations: Array  # [K + 1]
    beliefs: Array  # [K + 1, S]
    cost: Array  # []


def _draw(key: Array, probabilities: Array) -> Array:
    return jax.random.categorical(key, jnp.log(probabilities))


def _argmin_random_ties(key: Array, values: Array) -> Array:
    best = values <= values.min() + 1e-9
    return jax.random.categorical(key, jnp.where(best, 0.0, -jnp.inf))


def greedy(values: Values) -> Policy:
    """Take a lowest-value action, choosing uniformly among ties."""
    return lambda key, belief, k: _argmin_random_ties(key, values(belief, k))


def sampler(probabilities: Values) -> Policy:
    """Draw the action from the probabilities the planner returns."""
    return lambda key, belief, k: _draw(key, probabilities(belief, k))


def soft_policy(values: Values, soft: Soft) -> Policy:
    """Draw from the soft-optimal action distribution implied by the planner's action values."""
    return sampler(lambda belief, k: node_policy(values(belief, k), belief, soft))


def epsilon_greedy(values: Values, epsilon: float) -> Policy:
    """Greedy, except that a fraction `epsilon` of the choices is uniform over all actions."""

    def policy(key, belief, k):
        k_explore, k_uniform, k_best = jax.random.split(key, 3)
        q = values(belief, k)
        uniform = jax.random.randint(k_uniform, (), 0, q.shape[0])
        return jnp.where(jax.random.uniform(k_explore) < epsilon, uniform, _argmin_random_ties(k_best, q))

    return policy


def rollout(pomdp: POMDP, policy: Policy, key: Array, horizon: int, start: int | None = None) -> Episode:
    """One episode of `horizon` actions; traceable, so it can be vmapped or mapped under jit."""
    keys = jax.random.split(key, 2 + 3 * horizon)
    state = _draw(keys[0], pomdp.prior) if start is None else jnp.asarray(start)
    obs = _draw(keys[1], pomdp.lik[:, state])
    belief = posterior(pomdp, pomdp.prior, obs)
    states, actions, observations, beliefs, cost = [state], [], [obs], [belief], 0.0
    for t in range(horizon):
        k = horizon - t
        k_act, k_move, k_obs = keys[2 + 3 * t], keys[3 + 3 * t], keys[4 + 3 * t]
        action = policy(k_act, belief, k)
        cost = cost + pomdp.action_cost[state, action]
        state = _draw(k_move, pomdp.trans[action, state])
        cost = cost + arrival_cost(pomdp, k)[state]
        obs = _draw(k_obs, pomdp.lik[:, state])
        belief = posterior(pomdp, belief @ pomdp.trans[action], obs)
        states.append(state)
        actions.append(action)
        observations.append(obs)
        beliefs.append(belief)
    return Episode(jnp.stack(states), jnp.stack(actions), jnp.stack(observations), jnp.stack(beliefs), cost)


def rollouts(pomdp: POMDP, policy: Policy, key: Array, horizon: int, n: int, start: int | None = None,
             batch_size: int | None = None) -> Episode:
    """Run n independent episodes of `horizon` actions. Each field of the result gains a leading axis of size n.

    The true initial state is `start` if given, otherwise it is drawn from the prior. The agent always begins
    from the prior and one observation of the initial state. `batch_size` bounds memory by running that many
    episodes at a time.
    """
    keys = jax.random.split(key, n)

    def one(k):
        return rollout(pomdp, policy, k, horizon, start)

    if batch_size is None:
        return jax.jit(jax.vmap(one))(keys)
    return jax.jit(lambda ks: jax.lax.map(one, ks, batch_size=batch_size))(keys)
