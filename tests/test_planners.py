import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import GO_CUE, STAY, grid_cell
from bethe_mpc.messages import backward_values
from bethe_mpc.planners import open_loop_values, qmdp_leaf, qmdp_values, sum_product_values, tree_values
from bethe_mpc.pomdp import posterior
from reference import reference_q

# T-maze with reward 1.5 and move cost 0.1; action order: stay, left, right, cue.


def test_full_depth_tree_values_the_cue_at_two_moves_minus_the_reward():
    m = envs.tmaze()
    q = tree_values(m, m.prior, k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2)))
    np.testing.assert_allclose(q, [0.0, 0.1, 0.1, -1.3], atol=1e-12)


def test_qmdp_plans_as_if_the_context_were_about_to_be_known_and_so_waits():
    m = envs.tmaze()
    q = qmdp_values(backward_values(m, 2), m.prior, k=2)
    np.testing.assert_allclose(q, [-1.4, 0.1, 0.1, -1.3], atol=1e-12)
    assert int(np.argmin(q)) == STAY


def test_open_loop_expected_cost_gives_the_cue_no_value():
    m = envs.tmaze()
    np.testing.assert_allclose(open_loop_values(m, m.prior, k=2), [0.0, 0.1, 0.1, 0.1], atol=1e-12)


def test_sum_product_scores_prefer_gambling_on_an_arm_over_reading_the_cue():
    m = envs.tmaze()
    gamble = np.log(np.cosh(1.5))
    np.testing.assert_allclose(sum_product_values(m, m.prior, k=2),
                               [0.1 - gamble, 0.1 - gamble, 0.1 - gamble, 0.2 - gamble], atol=1e-12)


def test_one_level_of_lookahead_is_exact_when_one_action_remains_below_it():
    m = envs.tmaze()
    q = tree_values(m, m.prior, k=2, depth=1, leaf=qmdp_leaf(backward_values(m, 2)))
    np.testing.assert_allclose(q, [0.0, 0.1, 0.1, -1.3], atol=1e-12)


def test_lookahead_shallower_than_the_cue_distance_waits_and_deeper_lookahead_goes():
    m = envs.tmaze(cue_distance=2)
    leaf = qmdp_leaf(backward_values(m, 3))
    shallow = tree_values(m, m.prior, k=3, depth=1, leaf=leaf)
    deep = tree_values(m, m.prior, k=3, depth=2, leaf=leaf)
    np.testing.assert_allclose(shallow, [-1.4, 0.1, 0.1, -1.3], atol=1e-12)
    np.testing.assert_allclose(deep, [0.0, 0.1, 0.1, -1.2], atol=1e-12)
    assert int(np.argmin(shallow)) == STAY
    assert int(np.argmin(deep)) == GO_CUE


def test_full_depth_tree_matches_plain_recursion_on_the_noisy_grid():
    m = envs.grid(rho=0.9)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    q = tree_values(m, belief, k=3, depth=3, leaf=qmdp_leaf(backward_values(m, 3)))
    np.testing.assert_allclose(q, reference_q(m, np.asarray(belief), 3), atol=1e-10)


def test_keeping_every_possible_observation_changes_nothing():
    m = envs.grid(rho=0.9)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    leaf = qmdp_leaf(backward_values(m, 3))
    full = tree_values(m, belief, k=3, depth=2, leaf=leaf)
    np.testing.assert_allclose(tree_values(m, belief, k=3, depth=2, leaf=leaf, max_obs=16), full, atol=1e-12)


def test_pruned_observations_hand_their_probability_to_the_kept_ones():
    m = envs.tmaze()
    q = tree_values(m, m.prior, k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2)), max_obs=1)
    # the two cue readings are mirror images, so keeping one of them with probability 1 leaves the value intact
    np.testing.assert_allclose(q[GO_CUE], -1.3, atol=1e-12)


# Unreliable cue: validity 0.8, another reading costs 0.05, reward 1.5, move cost 0.1.

def _at_cue(m, p_left_rewarded):
    b = np.zeros(m.prior.shape[0])
    b[envs.tmaze_state(envs.FIRST_CUE_CELL, 0)] = p_left_rewarded
    b[envs.tmaze_state(envs.FIRST_CUE_CELL, 1)] = 1.0 - p_left_rewarded
    return b


def test_after_conflicting_readings_the_closed_loop_agent_reads_the_cue_again():
    m = envs.tmaze(cue_validity=0.8, sample_cost=0.05)
    q = tree_values(m, _at_cue(m, 0.5), k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2)))
    # read (0.05), then the arm the reading favours: 0.1 - 1.5 * (0.8 - 0.2)
    np.testing.assert_allclose(q, [-0.75, 0.1, 0.1, -0.75], atol=1e-12)


def test_once_one_reading_leads_the_closed_loop_agent_commits_to_that_arm():
    m = envs.tmaze(cue_validity=0.8, sample_cost=0.05)
    q = tree_values(m, _at_cue(m, 0.8), k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2)))
    np.testing.assert_allclose(q[envs.GO_LEFT], -0.8, atol=1e-12)  # 0.1 - 1.5 * (0.8 - 0.2)
    np.testing.assert_allclose(q[STAY], -0.766, atol=1e-12)  # a second reading cannot change the choice
    assert int(np.argmin(q)) == envs.GO_LEFT
