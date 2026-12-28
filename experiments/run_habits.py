"""T-maze with a prior over actions: how strong must a habit be before it overrides the epistemic detour?"""

import jax
import jax.numpy as jnp
import numpy as np

import common
from bethe_mpc import envs
from bethe_mpc.envs import GO_CUE, LEFT_ARM, RIGHT_ARM
from bethe_mpc.messages import backward_values
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.priors import Soft, node_policy, prior_as_cost, static_prior, with_action_memory
from bethe_mpc.simulate import greedy, rollouts, soft_policy

common.setup()
key = jax.random.key(23)
HORIZON, EPISODES, STAY_PROBABILITY = 2, 4000, 0.7
REWARD, MOVE_COST = 1.5, 0.1
BETAS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

base = envs.tmaze(reward=REWARD, move_cost=MOVE_COST)
n_states, n_actions = base.prior.shape[0], 4
uniform = jnp.full(n_actions, 1.0 / n_actions)
sticky = jnp.full((n_actions, n_actions), (1.0 - STAY_PROBABILITY) / (n_actions - 1))
sticky = sticky.at[jnp.arange(n_actions), jnp.arange(n_actions)].set(STAY_PROBABILITY)
wide, transition_log_prior = with_action_memory(base, uniform, sticky)


def soft_values(m, soft):
    leaf = qmdp_leaf(backward_values(m, HORIZON, soft), soft)
    return lambda b, k: tree_values(m, b, k, k, leaf, soft=soft)


def summarise(ep, exact_cue_probability=None):
    states = np.asarray(ep.states) % n_states  # drop the remembered action
    loc, ctx = states[:, -1] // 2, states[:, -1] % 2
    rewarded = ((loc == LEFT_ARM) & (ctx == 0)) | ((loc == RIGHT_ARM) & (ctx == 1))
    return {
        "cue_first": common.rate(np.asarray(ep.actions[:, 0]) == GO_CUE),
        "success": common.rate(rewarded),
        "mean_return": float(-np.asarray(ep.cost).mean()),
        "cue_probability": exact_cue_probability,
    }


results = {"horizon": HORIZON, "episodes": EPISODES, "stay_probability": STAY_PROBABILITY, "betas": BETAS,
           "reward": REWARD, "move_cost": MOVE_COST,
           "variants": {"soft_uniform": [], "soft_sticky": [], "hard_sticky": []}}
for i, beta in enumerate(BETAS):
    # (a) soft backup, the same uniform prior at every step
    soft = Soft(beta, static_prior(base, uniform))
    values = soft_values(base, soft)
    ep = rollouts(base, soft_policy(values, soft), jax.random.fold_in(key, 3 * i), HORIZON, EPISODES)
    cue = float(node_policy(values(base.prior, HORIZON), base.prior, soft)[GO_CUE])
    results["variants"]["soft_uniform"].append(summarise(ep, cue))

    # (b) soft backup, a prior that favours repeating the previous action
    soft = Soft(beta, transition_log_prior)
    values = soft_values(wide, soft)
    ep = rollouts(wide, soft_policy(values, soft), jax.random.fold_in(key, 3 * i + 1), HORIZON, EPISODES)
    cue = float(node_policy(values(wide.prior, HORIZON), wide.prior, soft)[GO_CUE])
    results["variants"]["soft_sticky"].append(summarise(ep, cue))

    # (c) the same prior for an agent that acts deterministically: the prior is a switching cost
    priced = prior_as_cost(wide, transition_log_prior, beta)
    leaf = qmdp_leaf(backward_values(priced, HORIZON))
    ep = rollouts(wide, greedy(lambda b, k: tree_values(priced, b, k, k, leaf)), jax.random.fold_in(key, 3 * i + 2),
                  HORIZON, EPISODES)
    results["variants"]["hard_sticky"].append(summarise(ep))

    row = {name: rows[-1] for name, rows in results["variants"].items()}
    print(f"beta {beta:<5}" + "".join(
        f"  {name}: cue {r['cue_first']['mean']:.3f} return {r['mean_return']:+.3f}" for name, r in row.items()),
        flush=True)

common.save("habits", results)
