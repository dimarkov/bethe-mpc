import numpy as np
import pytest

from bethe_mpc import envs
from bethe_mpc.envs import (CENTRE, DOWN, EAST, FIRST_CUE_CELL, GO_CUE, GO_LEFT, GO_RIGHT, LEFT_ARM, RIGHT_ARM, STAY,
                            UP, WEST, grid_cell, grid_goal, grid_start, tmaze_state)


@pytest.mark.parametrize("make", [envs.tmaze, lambda: envs.tmaze(cue_distance=3), envs.grid, lambda: envs.grid(n=6)])
def test_transitions_and_likelihoods_are_distributions(make):
    m = make()
    np.testing.assert_allclose(np.asarray(m.trans).sum(-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(m.lik).sum(0), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(m.prior).sum(), 1.0, atol=1e-12)


# --- T-maze -----------------------------------------------------------------

def test_tmaze_arms_are_absorbing():
    m = envs.tmaze()
    for ctx in (0, 1):
        s = tmaze_state(LEFT_ARM, ctx)
        for a in (STAY, GO_LEFT, GO_RIGHT, GO_CUE):
            assert m.trans[a, s, s] == 1.0


def test_tmaze_actions_move_from_the_centre_and_keep_the_context():
    m = envs.tmaze()
    for ctx in (0, 1):
        c = tmaze_state(CENTRE, ctx)
        assert m.trans[STAY, c, c] == 1.0
        assert m.trans[GO_LEFT, c, tmaze_state(LEFT_ARM, ctx)] == 1.0
        assert m.trans[GO_RIGHT, c, tmaze_state(RIGHT_ARM, ctx)] == 1.0
        assert m.trans[GO_CUE, c, tmaze_state(FIRST_CUE_CELL, ctx)] == 1.0


def test_tmaze_only_changing_location_costs():
    m = envs.tmaze(move_cost=0.1)
    centre, arm = tmaze_state(CENTRE, 0), tmaze_state(LEFT_ARM, 0)
    np.testing.assert_allclose(m.action_cost[centre], [0.0, 0.1, 0.1, 0.1])
    np.testing.assert_allclose(m.action_cost[arm], [0.0, 0.0, 0.0, 0.0])


def test_tmaze_terminal_cost_rewards_the_arm_named_by_the_context():
    m = envs.tmaze(reward=1.5)
    assert m.terminal_cost[tmaze_state(LEFT_ARM, 0)] == -1.5
    assert m.terminal_cost[tmaze_state(LEFT_ARM, 1)] == 1.5
    assert m.terminal_cost[tmaze_state(RIGHT_ARM, 1)] == -1.5
    assert m.terminal_cost[tmaze_state(RIGHT_ARM, 0)] == 1.5
    assert m.terminal_cost[tmaze_state(CENTRE, 0)] == 0.0
    np.testing.assert_allclose(m.state_cost, 0.0)


def test_tmaze_centre_hides_the_context_and_cue_and_arms_reveal_it():
    m = envs.tmaze()
    lik = np.asarray(m.lik)

    def same_observations(loc):
        return np.array_equal(lik[:, tmaze_state(loc, 0)], lik[:, tmaze_state(loc, 1)])

    assert same_observations(CENTRE)
    assert not same_observations(FIRST_CUE_CELL)
    assert not same_observations(LEFT_ARM)
    assert set(np.unique(lik)) == {0.0, 1.0}


def test_tmaze_distant_cue_reveals_the_context_only_in_its_last_cell():
    m = envs.tmaze(cue_distance=3)
    lik = np.asarray(m.lik)
    hidden = [np.array_equal(lik[:, tmaze_state(FIRST_CUE_CELL + i, 0)], lik[:, tmaze_state(FIRST_CUE_CELL + i, 1)])
              for i in range(3)]
    assert hidden == [True, True, False]
    first, second = tmaze_state(FIRST_CUE_CELL, 0), tmaze_state(FIRST_CUE_CELL + 1, 0)
    assert m.trans[GO_CUE, first, second] == 1.0


def test_tmaze_starts_in_the_centre_with_even_odds_on_the_context():
    m = envs.tmaze()
    assert m.prior[tmaze_state(CENTRE, 0)] == 0.5
    assert m.prior[tmaze_state(CENTRE, 1)] == 0.5


# --- grid world of Schwöbel, Kiebel & Marković (2018), Figures 4 and 5a ------

def test_grid_two_steps_east_and_two_north_lead_from_start_to_goal():
    m = envs.grid()
    s = grid_start()
    for a in (EAST, EAST, UP, UP):
        s = int(np.argmax(m.trans[a, s]))
    assert s == grid_goal()
    assert grid_start() == grid_cell(1, 0)
    assert grid_goal() == grid_cell(3, 2)


def test_grid_walls_keep_the_agent_in_place():
    m = envs.grid()
    assert m.trans[WEST, grid_cell(0, 2), grid_cell(0, 2)] == 1.0
    assert m.trans[DOWN, grid_cell(2, 0), grid_cell(2, 0)] == 1.0
    assert m.trans[UP, grid_cell(2, 3), grid_cell(2, 3)] == 1.0
    assert m.trans[EAST, grid_cell(3, 1), grid_cell(3, 1)] == 1.0


def test_grid_observation_accuracy_improves_from_west_to_east():
    m = envs.grid()
    accuracy = [float(m.lik[grid_cell(x, 0), grid_cell(x, 0)]) for x in range(4)]
    np.testing.assert_allclose(accuracy, [1 / 2, 1 / 2, 2 / 3, 1.0])


def test_grid_confusion_is_uniform_over_neighbours_and_never_reports_the_goal():
    m = envs.grid()
    beside_goal = grid_cell(2, 2)
    column = np.asarray(m.lik[:, beside_goal])
    for neighbour in (grid_cell(1, 2), grid_cell(2, 1), grid_cell(2, 3)):
        np.testing.assert_allclose(column[neighbour], 1 / 9)
    assert column[grid_goal()] == 0.0
    corner = np.asarray(m.lik[:, grid_cell(0, 0)])
    np.testing.assert_allclose(corner[[grid_cell(1, 0), grid_cell(0, 1)]], 1 / 4)


def test_grid_prior_covers_the_four_south_west_cells():
    m = envs.grid()
    support = sorted(np.flatnonzero(np.asarray(m.prior)).tolist())
    assert support == sorted([grid_cell(0, 0), grid_cell(1, 0), grid_cell(0, 1), grid_cell(1, 1)])
    np.testing.assert_allclose(np.asarray(m.prior)[support], 0.25)


def test_grid_every_cell_but_the_goal_costs_the_log_odds_of_the_preference():
    m = envs.grid(rho=0.9)
    assert m.state_cost[grid_goal()] == 0.0
    np.testing.assert_allclose(np.delete(np.asarray(m.state_cost), grid_goal()), np.log(9.0))
    np.testing.assert_allclose(m.terminal_cost, 0.0)
    np.testing.assert_allclose(m.action_cost, 0.0)


def test_larger_grid_keeps_the_goal_one_row_below_the_north_east_corner():
    assert grid_goal(6) == grid_cell(5, 4, 6)
    m = envs.grid(n=6)
    accuracy = [float(m.lik[grid_cell(x, 0, 6), grid_cell(x, 0, 6)]) for x in range(6)]
    np.testing.assert_allclose(accuracy, [1 / 2, 1 / 2, 1 / 2, 2 / 3, 2 / 3, 1.0])


# --- T-maze with an unreliable cue that can be read repeatedly ---------------

def test_tmaze_unreliable_cue_names_the_context_with_its_validity():
    m = envs.tmaze(cue_validity=0.8)
    lik = np.asarray(m.lik)
    left_rewarded, right_rewarded = tmaze_state(FIRST_CUE_CELL, 0), tmaze_state(FIRST_CUE_CELL, 1)
    says_left = int(np.argmax(lik[:, left_rewarded]))
    says_right = int(np.argmax(lik[:, right_rewarded]))
    assert says_left != says_right
    np.testing.assert_allclose(lik[[says_left, says_right], left_rewarded], [0.8, 0.2])
    np.testing.assert_allclose(lik[[says_left, says_right], right_rewarded], [0.2, 0.8])


def test_tmaze_another_reading_costs_the_sample_cost_and_only_at_the_cue():
    m = envs.tmaze(move_cost=0.1, sample_cost=0.05)
    at_cue, centre = tmaze_state(FIRST_CUE_CELL, 0), tmaze_state(CENTRE, 0)
    np.testing.assert_allclose(m.action_cost[at_cue], [0.05, 0.1, 0.1, 0.05])  # stay, left, right, cue
    np.testing.assert_allclose(m.action_cost[centre, STAY], 0.0)


@pytest.mark.parametrize("p", [0.60, 0.75, 0.90])
def test_tmaze_closed_loop_mpc_is_invariant_to_swapping_cue_and_reward_stochasticity(p):
    import jax.numpy as jnp
    from bethe_mpc.messages import backward_values
    from bethe_mpc.planners import qmdp_leaf, tree_values
    from bethe_mpc.priors import Soft, node_policy, static_prior

    r, c = 1.5, 0.1
    det_cue_stoch_rew = envs.tmaze(reward=r, move_cost=c, cue_validity=1.0, reward_validity=p)
    stoch_cue_det_rew = envs.tmaze(reward=r, move_cost=c, cue_validity=p, reward_validity=1.0)

    q1 = np.asarray(tree_values(det_cue_stoch_rew, det_cue_stoch_rew.prior, 2, 2,
                                qmdp_leaf(backward_values(det_cue_stoch_rew, 2))))
    q2 = np.asarray(tree_values(stoch_cue_det_rew, stoch_cue_det_rew.prior, 2, 2,
                                qmdp_leaf(backward_values(stoch_cue_det_rew, 2))))
    np.testing.assert_allclose(q1, [0.0, c, c, 2 * c - (2 * p - 1) * r], atol=1e-12)
    np.testing.assert_allclose(q1, q2, atol=1e-12)

    for beta in (0.5, 2.0, 10.0):
        s1 = Soft(beta=beta, log_prior=static_prior(det_cue_stoch_rew, jnp.full(4, 0.25)))
        s2 = Soft(beta=beta, log_prior=static_prior(stoch_cue_det_rew, jnp.full(4, 0.25)))
        qs1 = tree_values(det_cue_stoch_rew, det_cue_stoch_rew.prior, 2, 2,
                          qmdp_leaf(backward_values(det_cue_stoch_rew, 2, s1), s1), soft=s1)
        qs2 = tree_values(stoch_cue_det_rew, stoch_cue_det_rew.prior, 2, 2,
                          qmdp_leaf(backward_values(stoch_cue_det_rew, 2, s2), s2), soft=s2)
        np.testing.assert_allclose(np.asarray(qs1), np.asarray(qs2), atol=1e-12)
        np.testing.assert_allclose(np.asarray(node_policy(qs1, det_cue_stoch_rew.prior, s1)),
                                   np.asarray(node_policy(qs2, stoch_cue_det_rew.prior, s2)), atol=1e-12)
