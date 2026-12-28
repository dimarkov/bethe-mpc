import jax
import jax.numpy as jnp
import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import CENTRE, FIRST_CUE_CELL, GO_CUE, STAY, grid_cell, tmaze_state
from bethe_mpc.messages import backward_values
from bethe_mpc.pbvi import alpha_leaf, solve
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.pomdp import branch, posterior
from bethe_mpc.priors import Soft, node_policy, node_value, prior_as_cost, static_prior, with_action_memory
from bethe_mpc.simulate import rollouts, soft_policy
from reference import reference_q, reference_value

KEY = jax.random.key(3)
UNIFORM = jnp.full(4, 0.25)


def uniform_soft(m, beta=1.0):
    return Soft(beta, static_prior(m, UNIFORM))


def sticky(stay=0.85):
    return jnp.full((4, 4), (1.0 - stay) / 3).at[jnp.arange(4), jnp.arange(4)].set(stay)


# --- the backup itself ------------------------------------------------------

def test_soft_value_is_expected_cost_plus_the_price_of_leaving_the_prior():
    soft = Soft(2.0, jnp.log(jnp.array([[0.5, 0.5]])))
    value = node_value(jnp.array([0.0, 1.0]), jnp.array([1.0]), soft)
    np.testing.assert_allclose(value, -0.5 * np.log(0.5 + 0.5 * np.exp(-2.0)), atol=1e-12)  # 0.28311
    policy = np.asarray(node_policy(jnp.array([0.0, 1.0]), jnp.array([1.0]), soft))
    np.testing.assert_allclose(policy, [1 / (1 + np.exp(-2.0)), np.exp(-2.0) / (1 + np.exp(-2.0))], atol=1e-12)
    kl = np.sum(policy * np.log(policy / 0.5))
    np.testing.assert_allclose(value, policy @ np.array([0.0, 1.0]) + kl / 2.0, atol=1e-12)


def test_without_a_prior_the_value_of_a_node_is_its_best_action():
    assert node_value(jnp.array([0.3, -1.2, 0.5]), jnp.array([1.0])) == -1.2


def test_a_prior_that_favours_an_action_pulls_the_policy_toward_it():
    soft = Soft(1.0, jnp.log(jnp.array([[0.9, 0.1]])))
    policy = node_policy(jnp.array([0.0, 0.0]), jnp.array([1.0]), soft)
    np.testing.assert_allclose(policy, [0.9, 0.1], atol=1e-12)


# --- soft planning on the T-maze (reward 1.5, move cost 0.1, uniform prior, beta = 1) -------------------------

J_CENTRE = -np.log((1 + 3 * np.exp(-0.1)) / 4)  # one action left, context unknown: stay 0, three moves 0.1
J_CUE = -np.log((2 + np.exp(1.4) + np.exp(-1.6)) / 4)  # at the cue, context known: stay 0, cue 0, arms -1.4 and 1.6


def test_soft_backward_message_averages_exponentiated_costs_under_the_prior():
    m = envs.tmaze()
    q = backward_values(m, 2, uniform_soft(m))
    # with one action left from the centre, context known: stay 0, right arm -1.4 or 1.6, cue 0.1
    one_left = -np.log((1 + np.exp(1.4) + np.exp(-1.6) + np.exp(-0.1)) / 4)
    np.testing.assert_allclose(q[2, tmaze_state(CENTRE, 0), STAY], one_left, atol=1e-12)


def test_soft_tree_values_the_cue_by_the_soft_cost_of_what_follows_it():
    m = envs.tmaze()
    soft = uniform_soft(m)
    q = tree_values(m, m.prior, k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2, soft), soft), soft=soft)
    np.testing.assert_allclose(q, [J_CENTRE, 0.1, 0.1, 0.1 + J_CUE], atol=1e-12)


def test_soft_values_approach_the_hard_ones_as_the_prior_stops_mattering():
    m = envs.tmaze()
    soft = uniform_soft(m, beta=1000.0)
    q = tree_values(m, m.prior, k=2, depth=2, leaf=qmdp_leaf(backward_values(m, 2, soft), soft), soft=soft)
    np.testing.assert_allclose(q, [0.0, 0.1, 0.1, -1.3], atol=0.005)


def test_soft_full_depth_tree_matches_plain_recursion_on_the_noisy_grid():
    m = envs.grid(rho=0.9)
    soft = uniform_soft(m, beta=0.7)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    q = tree_values(m, belief, k=3, depth=3, leaf=qmdp_leaf(backward_values(m, 3, soft), soft), soft=soft)
    expected = reference_q(m, np.asarray(belief), 3, beta=0.7, log_prior=np.asarray(soft.log_prior))
    np.testing.assert_allclose(q, expected, atol=1e-10)


def test_soft_agent_reads_the_cue_as_often_as_its_policy_says():
    m = envs.tmaze()
    soft = uniform_soft(m)
    leaf = qmdp_leaf(backward_values(m, 2, soft), soft)
    values = lambda b, k: tree_values(m, b, k, 2, leaf, soft=soft)  # noqa: E731
    weights = np.exp(-np.array([J_CENTRE, 0.1, 0.1, 0.1 + J_CUE]))
    expected = weights[GO_CUE] / weights.sum()  # about 0.34
    actions = np.asarray(rollouts(m, soft_policy(values, soft), KEY, horizon=2, n=4000).actions[:, 0])
    assert abs((actions == GO_CUE).mean() - expected) < 0.03


# --- point-based values under the soft backup ----------------------------------------------------------------

def test_soft_point_based_values_recover_the_exact_soft_tmaze_values():
    m = envs.tmaze()
    soft = uniform_soft(m)
    alphas = solve(m, KEY, horizon=2, n_points=64, soft=soft)
    q = tree_values(m, m.prior, k=2, depth=1, leaf=alpha_leaf(alphas), soft=soft)
    np.testing.assert_allclose(q, [J_CENTRE, 0.1, 0.1, 0.1 + J_CUE], atol=1e-10)


def test_soft_leaves_bracket_the_soft_optimum():
    m = envs.grid(rho=0.9)
    soft = uniform_soft(m, beta=0.7)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    b, log_prior = np.asarray(belief), np.asarray(soft.log_prior)
    exact = reference_value(reference_q(m, b, 3, 0.7, log_prior), b, 0.7, log_prior)
    lower = float(qmdp_leaf(backward_values(m, 3, soft), soft)(belief, 3))
    upper = float(alpha_leaf(solve(m, KEY, horizon=3, n_points=128, soft=soft))(belief, 3))
    assert lower <= exact + 1e-9
    assert exact <= upper + 1e-9
    assert upper - exact < 0.5


# --- a prior over action transitions --------------------------------------------------------------------------

def test_action_memory_starts_empty_and_then_holds_the_action_just_taken():
    m = envs.tmaze()
    n_states = m.prior.shape[0]
    wide, _ = with_action_memory(m, UNIFORM, sticky())
    assert wide.prior.shape[0] == 5 * n_states
    np.testing.assert_allclose(np.asarray(wide.prior)[4 * n_states:], m.prior)  # the block for "no action yet"
    pred, _, _ = branch(wide, wide.prior)
    for action in range(4):
        block = np.asarray(pred[action])[action * n_states:(action + 1) * n_states]
        np.testing.assert_allclose(block, np.asarray(m.prior) @ np.asarray(m.trans[action]), atol=1e-12)
        np.testing.assert_allclose(np.asarray(pred[action]).sum(), 1.0)


def test_action_memory_leaves_observations_and_costs_as_they_were():
    m = envs.tmaze(sample_cost=0.05)
    n_states = m.prior.shape[0]
    wide, _ = with_action_memory(m, UNIFORM, sticky())
    for memory in range(5):
        block = slice(memory * n_states, (memory + 1) * n_states)
        np.testing.assert_array_equal(np.asarray(wide.lik)[:, block], np.asarray(m.lik))
        np.testing.assert_array_equal(np.asarray(wide.action_cost)[block], np.asarray(m.action_cost))
        np.testing.assert_array_equal(np.asarray(wide.terminal_cost)[block], np.asarray(m.terminal_cost))


def test_action_memory_prior_reads_the_transition_row_of_the_remembered_action():
    m = envs.tmaze()
    n_states = m.prior.shape[0]
    initial = jnp.array([0.7, 0.1, 0.1, 0.1])
    _, log_prior = with_action_memory(m, initial, sticky(0.85))
    after_cue = np.exp(np.asarray(log_prior)[GO_CUE * n_states + tmaze_state(FIRST_CUE_CELL, 1)])
    np.testing.assert_allclose(after_cue, [0.05, 0.05, 0.05, 0.85])
    at_start = np.exp(np.asarray(log_prior)[4 * n_states + tmaze_state(CENTRE, 0)])
    np.testing.assert_allclose(at_start, [0.7, 0.1, 0.1, 0.1])


def test_a_memory_with_a_uniform_prior_changes_no_value():
    m = envs.tmaze()
    plain = uniform_soft(m)
    expected = tree_values(m, m.prior, 2, 2, qmdp_leaf(backward_values(m, 2, plain), plain), soft=plain)
    wide, log_prior = with_action_memory(m, UNIFORM, jnp.full((4, 4), 0.25))
    soft = Soft(1.0, log_prior)
    q = tree_values(wide, wide.prior, 2, 2, qmdp_leaf(backward_values(wide, 2, soft), soft), soft=soft)
    np.testing.assert_allclose(q, expected, atol=1e-12)


def _hard_values_with_habit(beta):
    wide, log_prior = with_action_memory(envs.tmaze(), UNIFORM, sticky(0.85))
    priced = prior_as_cost(wide, log_prior, beta)
    return np.asarray(tree_values(priced, priced.prior, 2, 2, qmdp_leaf(backward_values(priced, 2))))


def test_a_strong_habit_of_repeating_actions_overrides_the_detour():
    first, repeat = np.log(4.0), -np.log(0.85)
    # stay twice; an arm and sit; the cue and sit there: reading the cue would need a switch at 3 nats
    np.testing.assert_allclose(_hard_values_with_habit(1.0),
                               [first + repeat, 0.1 + first + repeat, 0.1 + first + repeat, 0.1 + first + repeat],
                               atol=1e-12)


def test_a_weak_habit_leaves_the_detour_in_place():
    first, switch = np.log(4.0) / 10, -np.log(0.05) / 10
    q = _hard_values_with_habit(10.0)
    np.testing.assert_allclose(q[GO_CUE], 0.1 + first + 0.1 - 1.5 + switch, atol=1e-12)
    assert int(np.argmin(q)) == GO_CUE
