import numpy as np

from bethe_mpc import envs
from bethe_mpc.envs import CENTRE, FIRST_CUE_CELL, GO_CUE, GO_LEFT, LEFT_ARM, tmaze_state
from bethe_mpc.pomdp import branch, posterior


def test_posterior_at_the_cue_settles_the_context():
    m = envs.tmaze()
    at_cue = np.zeros(m.prior.shape[0])
    at_cue[[tmaze_state(FIRST_CUE_CELL, 0), tmaze_state(FIRST_CUE_CELL, 1)]] = 0.5
    obs_for_context_1 = int(np.argmax(m.lik[:, tmaze_state(FIRST_CUE_CELL, 1)]))
    b = np.asarray(posterior(m, at_cue, obs_for_context_1))
    assert b[tmaze_state(FIRST_CUE_CELL, 1)] == 1.0
    assert b.sum() == 1.0


def test_posterior_weighs_noisy_observations_by_bayes_rule():
    m = envs.grid()
    here, west, north = envs.grid_cell(1, 0), envs.grid_cell(0, 0), envs.grid_cell(1, 1)
    b = np.asarray(posterior(m, m.prior, here))
    # likelihood of reporting (1,0): 1/2 from (1,0), 1/4 from (0,0), 1/8 from (1,1), 0 from (0,1)
    np.testing.assert_allclose(b[[here, west, north]], [4 / 7, 2 / 7, 1 / 7])


def test_branch_predicts_each_action_and_weighs_each_observation():
    m = envs.tmaze()
    pred, p_obs, post = branch(m, m.prior)
    assert pred.shape == (4, m.prior.shape[0])
    np.testing.assert_allclose(np.asarray(p_obs).sum(-1), 1.0)
    # going to the cue: two equally likely observations, each leaving a certain belief
    seen = np.flatnonzero(np.asarray(p_obs[GO_CUE]))
    np.testing.assert_allclose(np.asarray(p_obs[GO_CUE])[seen], [0.5, 0.5])
    np.testing.assert_allclose(np.asarray(post[GO_CUE])[seen].max(-1), 1.0)
    # going left: the predicted state is the left arm, context still open
    np.testing.assert_allclose(np.asarray(pred[GO_LEFT])[[tmaze_state(LEFT_ARM, 0), tmaze_state(LEFT_ARM, 1)]], 0.5)


def test_branch_gives_finite_zero_beliefs_for_impossible_observations():
    m = envs.tmaze()
    _, p_obs, post = branch(m, m.prior)
    impossible = np.asarray(p_obs) == 0.0
    assert impossible.any()
    assert np.isfinite(np.asarray(post)).all()
    np.testing.assert_allclose(np.asarray(post)[impossible], 0.0)
