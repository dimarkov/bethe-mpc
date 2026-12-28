"""T-maze: emergence of the epistemic detour under closed-loop control, and when it stops paying."""

import jax
import numpy as np

import common
from bethe_mpc import envs
from bethe_mpc.envs import FIRST_CUE_CELL, GO_CUE, LEFT_ARM, RIGHT_ARM
from bethe_mpc.messages import backward_values
from bethe_mpc.pbvi import solve
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.simulate import greedy, rollout, rollouts

common.setup()
key = jax.random.key(7)
results = {}


def in_rewarded_arm(states):
    loc, ctx = states // 2, states % 2
    return ((loc == LEFT_ARM) & (ctx == 0)) | ((loc == RIGHT_ARM) & (ctx == 1))


# --- A. reliable cue, horizon 2: who reads the cue? ---------------------------------------------------------
HORIZON, EPISODES = 2, 4000
pomdp = envs.tmaze(reward=1.5, move_cost=0.1)
alphas = solve(pomdp, jax.random.fold_in(key, 99), HORIZON, n_points=64)
agents = {
    "bethe_averaged": common.bethe_averaged(pomdp, HORIZON),
    "bethe_maximum": common.bethe_maximum(pomdp),
    "open_loop": common.open_loop(pomdp),
    "qmdp": common.qmdp(pomdp, HORIZON),
    "point_based": common.lookahead(pomdp, HORIZON, depth=1, alphas=alphas),
    "closed_loop_exact": common.lookahead(pomdp, HORIZON),
}
results["agents"] = {}
for i, (name, values) in enumerate(agents.items()):
    ep = rollouts(pomdp, common.policy_of(name, values), jax.random.fold_in(key, i), HORIZON, EPISODES)
    states, actions = np.asarray(ep.states), np.asarray(ep.actions)
    r = {
        "cue_first": common.rate(actions[:, 0] == GO_CUE),
        "success": common.rate(in_rewarded_arm(states[:, -1])),
        "mean_return": float(-np.asarray(ep.cost).mean()),
        "first_action": np.bincount(actions[:, 0], minlength=4).tolist(),
        "first_decision_values": np.asarray(values(pomdp.prior, HORIZON)).tolist(),
    }
    results["agents"][name] = r
    print(f"A {name:18s} cue first {r['cue_first']['mean']:.3f}  success {r['success']['mean']:.3f}  "
          f"return {r['mean_return']:+.3f}  values {np.round(r['first_decision_values'], 3).tolist()}")


# --- B. phase boundary: reward against move cost --------------------------------------------------------------
@jax.jit
def detour_advantage(m):
    q = tree_values(m, m.prior, 2, 2, qmdp_leaf(backward_values(m, 2)))
    return jax.numpy.min(jax.numpy.delete(q, GO_CUE, assume_unique_indices=True)) - q[GO_CUE]


rewards, move_costs = np.linspace(0.0, 1.0, 41), np.linspace(0.0, 0.5, 41)
advantage = np.array([[float(detour_advantage(envs.tmaze(reward=r, move_cost=c))) for c in move_costs] for r in rewards])
results["phase"] = {"rewards": rewards.tolist(), "move_costs": move_costs.tolist(), "advantage": advantage.tolist()}
agrees = np.mean((advantage > 1e-9) == (rewards[:, None] > 2 * move_costs[None, :] + 1e-9))
print(f"B detour chosen exactly where reward > 2 x move cost on {100 * agrees:.1f}% of the {advantage.size} grid cells")


# --- C. unreliable cue: how many readings does the agent buy? -------------------------------------------------
HORIZON_C, EPISODES_C, VALIDITY = 6, 2000, 0.75


@jax.jit
def run_exact(m, k):
    policy = greedy(lambda b, kk: tree_values(m, b, kk, kk, qmdp_leaf(backward_values(m, HORIZON_C)), max_obs=2))
    return jax.lax.map(lambda one: rollout(m, policy, one, HORIZON_C), jax.random.split(k, EPISODES_C), batch_size=250)


sample_costs = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
results["stopping"] = {"horizon": HORIZON_C, "validity": VALIDITY, "move_cost": 0.1, "sample_costs": sample_costs,
                       "by_reward": {}}
for reward in (1.0, 2.0, 4.0):
    rows = []
    for j, s in enumerate(sample_costs):
        m = envs.tmaze(reward=reward, move_cost=0.1, cue_validity=VALIDITY, sample_cost=s)
        ep = run_exact(m, jax.random.fold_in(key, 1000 + j))
        states = np.asarray(ep.states)
        readings = (states[:, 1:] // 2 == FIRST_CUE_CELL).sum(-1)
        rows.append({
            "sample_cost": s,
            "mean_readings": float(readings.mean()),
            "readings_histogram": np.bincount(readings, minlength=HORIZON_C + 1).tolist(),
            "success": common.rate(in_rewarded_arm(states[:, -1])),
            "mean_return": float(-np.asarray(ep.cost).mean()),
        })
        print(f"C reward {reward:.0f} sample cost {s:<5} readings {rows[-1]['mean_readings']:.2f} "
              f"hist {rows[-1]['readings_histogram']} success {rows[-1]['success']['mean']:.3f} "
              f"return {rows[-1]['mean_return']:+.3f}")
    results["stopping"]["by_reward"][str(reward)] = rows

common.save("tmaze", results)
