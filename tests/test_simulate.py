import jax
import jax.numpy as jnp
import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import GO_CUE, GO_LEFT, LEFT_ARM, grid_goal, grid_start, tmaze_state
from bethe_mpc.messages import backward_values
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.simulate import epsilon_greedy, greedy, rollouts, sampler

KEY = jax.random.key(0)


def uniform(n_actions=4):
    return sampler(lambda belief, k: jnp.full(n_actions, 1.0 / n_actions))


def test_closed_loop_agent_reads_the_cue_and_collects_the_reward_every_time():
    m = envs.tmaze()
    leaf = qmdp_leaf(backward_values(m, 2))
    ep = rollouts(m, greedy(lambda b, k: tree_values(m, b, k, depth=2, leaf=leaf)), KEY, horizon=2, n=64)
    assert (np.asarray(ep.actions[:, 0]) == GO_CUE).all()
    np.testing.assert_allclose(ep.cost, -1.3, atol=1e-12)
    assert len(set(np.asarray(ep.states[:, 0]).tolist())) == 2  # both contexts were drawn


def test_episode_cost_is_move_costs_plus_the_terminal_cost_of_where_it_ends():
    m = envs.tmaze()
    always_left = sampler(lambda b, k: jnp.array([0.0, 1.0, 0.0, 0.0]))
    ep = rollouts(m, always_left, KEY, horizon=2, n=64)
    assert (np.asarray(ep.actions) == GO_LEFT).all()
    final = np.asarray(ep.states[:, -1])
    assert set(final.tolist()) == {tmaze_state(LEFT_ARM, 0), tmaze_state(LEFT_ARM, 1)}
    np.testing.assert_allclose(ep.cost, 0.1 + np.asarray(m.terminal_cost)[final], atol=1e-12)


def test_grid_episode_pays_the_state_cost_for_every_arrival_outside_the_goal():
    m = envs.grid(rho=0.9)
    ep = rollouts(m, uniform(), KEY, horizon=4, n=64)
    outside = (np.asarray(ep.states[:, 1:]) != grid_goal()).sum(-1)
    np.testing.assert_allclose(ep.cost, outside * np.log(9.0), atol=1e-12)


def test_the_filter_never_rules_out_the_true_state():
    m = envs.grid()
    ep = rollouts(m, uniform(), KEY, horizon=4, n=64)
    beliefs, states = np.asarray(ep.beliefs), np.asarray(ep.states)
    truth = np.take_along_axis(beliefs, states[..., None], axis=-1)[..., 0]
    assert (truth > 0).all()
    np.testing.assert_allclose(beliefs.sum(-1), 1.0, atol=1e-12)


def test_start_fixes_the_initial_state_and_otherwise_it_is_drawn_from_the_prior():
    m = envs.grid()
    fixed = rollouts(m, uniform(), KEY, horizon=1, n=64, start=grid_start())
    assert (np.asarray(fixed.states[:, 0]) == grid_start()).all()
    drawn = rollouts(m, uniform(), KEY, horizon=1, n=64)
    assert set(np.asarray(drawn.states[:, 0]).tolist()) == set(np.flatnonzero(np.asarray(m.prior)).tolist())


def test_greedy_breaks_ties_at_random_and_never_picks_a_worse_action():
    m = envs.tmaze()
    two_way_tie = greedy(lambda b, k: jnp.array([0.0, 1.0, 0.0, 2.0]))
    ep = rollouts(m, two_way_tie, KEY, horizon=1, n=64)
    assert set(np.asarray(ep.actions[:, 0]).tolist()) == {0, 2}


def test_epsilon_greedy_explores_only_part_of_the_time():
    m = envs.tmaze()
    values = lambda b, k: jnp.array([0.0, 1.0, 1.0, 1.0])  # noqa: E731
    always_best = rollouts(m, epsilon_greedy(values, 0.0), KEY, horizon=1, n=256)
    assert (np.asarray(always_best.actions) == 0).all()
    mixed = np.asarray(rollouts(m, epsilon_greedy(values, 0.5), KEY, horizon=1, n=256).actions[:, 0])
    # half the choices are uniform over four actions, so the best action is taken 5/8 of the time
    assert 0.5 < (mixed == 0).mean() < 0.75
    assert set(mixed.tolist()) == {0, 1, 2, 3}


def test_running_episodes_in_batches_gives_the_same_episodes():
    m = envs.grid()
    whole = rollouts(m, uniform(), KEY, horizon=4, n=50)
    batched = rollouts(m, uniform(), KEY, horizon=4, n=50, batch_size=16)
    np.testing.assert_array_equal(batched.states, whole.states)
    np.testing.assert_array_equal(batched.actions, whole.actions)
    np.testing.assert_allclose(batched.cost, whole.cost)
