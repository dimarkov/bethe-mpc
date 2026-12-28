import itertools

import jax.numpy as jnp
import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import CENTRE, GO_CUE, GO_LEFT, STAY, grid_cell, tmaze_state
from bethe_mpc.messages import action_marginal, backward_values, desirability, log_partition
from bethe_mpc.pomdp import posterior


def test_backward_values_charge_the_terminal_cost_on_the_last_arrival_only():
    q = backward_values(envs.tmaze(reward=1.5, move_cost=0.1), horizon=2)
    centre_left_rewarded = tmaze_state(CENTRE, 0)
    # one action left: stay 0; left 0.1 - 1.5; right 0.1 + 1.5; cue 0.1
    np.testing.assert_allclose(q[1, centre_left_rewarded], [0.0, -1.4, 1.6, 0.1], atol=1e-12)
    # two left: stay then left; left and sit; right and sit; cue then left
    np.testing.assert_allclose(q[2, centre_left_rewarded], [-1.4, -1.4, 1.6, -1.3], atol=1e-12)


def test_backward_values_charge_the_state_cost_on_every_arrival():
    step = np.log(9.0)
    v = backward_values(envs.grid(rho=0.9), horizon=4).min(-1)
    np.testing.assert_allclose(v[4, grid_cell(1, 0)], 3 * step)  # reaches the goal with the fourth move
    np.testing.assert_allclose(v[4, grid_cell(1, 1)], 2 * step)  # reaches it with the third and waits at the wall
    np.testing.assert_allclose(v[4, grid_cell(0, 0)], 4 * step)  # five moves away: never arrives


def test_log_partition_scores_an_action_sequence_by_its_exponentiated_cost():
    m = envs.tmaze(reward=1.5, move_cost=0.1)
    gamble = np.log(np.cosh(1.5))  # ln E[exp(-V)] for a blind choice of arm
    np.testing.assert_allclose(log_partition(m, m.prior, jnp.array([STAY, STAY])), 0.0, atol=1e-12)
    np.testing.assert_allclose(log_partition(m, m.prior, jnp.array([GO_LEFT, GO_LEFT])), gamble - 0.1)
    np.testing.assert_allclose(log_partition(m, m.prior, jnp.array([GO_CUE, GO_LEFT])), gamble - 0.2)


def test_action_marginal_on_the_tmaze_matches_the_hand_computed_policy_posterior():
    m = envs.tmaze(reward=1.5, move_cost=0.1)
    z = desirability(m, horizon=2)
    np.testing.assert_allclose(action_marginal(m, m.prior, 2, z), [0.21357, 0.29510, 0.29510, 0.19623], atol=1e-5)


def test_action_marginal_equals_the_sum_over_enumerated_sequences():
    m = envs.grid(rho=0.9)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    horizon = 3
    weights = np.zeros(4)
    for seq in itertools.product(range(4), repeat=horizon):
        weights[seq[0]] += float(np.exp(log_partition(m, belief, jnp.array(seq))))
    z = desirability(m, horizon)
    np.testing.assert_allclose(action_marginal(m, belief, horizon, z), weights / weights.sum(), atol=1e-12)
