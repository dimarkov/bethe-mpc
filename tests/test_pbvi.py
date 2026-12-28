import jax
import jax.numpy as jnp
import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import GO_CUE, STAY, grid_cell
from bethe_mpc.messages import backward_values
from bethe_mpc.pbvi import alpha_leaf, collect_beliefs, solve
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.pomdp import posterior
from bethe_mpc.simulate import sampler
from reference import reference_q

KEY = jax.random.key(1)


def test_collected_beliefs_are_indexed_by_actions_left():
    m = envs.tmaze()
    to_the_cue = sampler(lambda b, k: jnp.array([0.0, 0.0, 0.0, 1.0]))
    beliefs = np.asarray(collect_beliefs(m, to_the_cue, KEY, horizon=2, n=8))
    assert beliefs.shape == (3, 8, m.prior.shape[0])
    np.testing.assert_allclose(beliefs[2].max(-1), 0.5)  # two actions left: nothing seen yet
    np.testing.assert_allclose(beliefs[1].max(-1), 1.0)  # one action left: the cue has been read


def test_point_based_values_recover_the_exact_tmaze_values():
    m = envs.tmaze()
    alphas = solve(m, KEY, horizon=2, n_points=64)
    q = tree_values(m, m.prior, k=2, depth=1, leaf=alpha_leaf(alphas))
    np.testing.assert_allclose(q, [0.0, 0.1, 0.1, -1.3], atol=1e-12)


def test_point_based_leaves_find_a_cue_three_steps_away_where_optimistic_leaves_wait():
    m = envs.tmaze(cue_distance=3)
    optimistic = tree_values(m, m.prior, k=4, depth=1, leaf=qmdp_leaf(backward_values(m, 4)))
    assert int(np.argmin(optimistic)) == STAY
    alphas = solve(m, KEY, horizon=4, n_points=512)
    informed = tree_values(m, m.prior, k=4, depth=1, leaf=alpha_leaf(alphas))
    assert int(np.argmin(informed)) == GO_CUE
    np.testing.assert_allclose(informed[GO_CUE], 0.4 - 1.5, atol=1e-12)  # four moves, then the reward


def test_alpha_vectors_bound_the_optimal_cost_from_above_and_qmdp_from_below():
    m = envs.grid(rho=0.9)
    belief = posterior(m, m.prior, grid_cell(1, 0))
    exact = reference_q(m, np.asarray(belief), 3).min()
    lower = float(qmdp_leaf(backward_values(m, 3))(belief, 3))
    upper = float(alpha_leaf(solve(m, KEY, horizon=3, n_points=128))(belief, 3))
    assert lower <= exact + 1e-9
    assert exact <= upper + 1e-9
    assert upper - exact < 0.5  # and the point-based bound is tight enough to be useful
