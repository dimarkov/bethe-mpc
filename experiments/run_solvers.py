"""Solver comparison on T-mazes with an unreliable cue at increasing distance."""

import time

import jax
import jax.numpy as jnp
import numpy as np

import common
from bethe_mpc import envs
from bethe_mpc.envs import FIRST_CUE_CELL
from bethe_mpc.messages import arrival_cost, backward_values
from bethe_mpc.pbvi import alpha_leaf, solve
from bethe_mpc.planners import qmdp_leaf, tree_values
from bethe_mpc.pomdp import branch
from bethe_mpc.simulate import rollouts

common.setup()
key = jax.random.key(11)
REWARD, MOVE, VALIDITY, SAMPLE, EPISODES = 2.0, 0.1, 0.75, 0.05, 2000
results = {"reward": REWARD, "move_cost": MOVE, "validity": VALIDITY, "sample_cost": SAMPLE, "episodes": EPISODES,
           "by_distance": {}}


def exact_tree_planner(m, horizon):
    """Compiled full-depth belief-tree planner, mapping root branches sequentially to bound memory."""
    leaf = qmdp_leaf(backward_values(m, horizon))

    def values(belief, k):
        pred, p_obs, post = branch(m, belief)
        q0 = belief @ m.action_cost + pred @ arrival_cost(m, k)
        p2, idx = jax.lax.top_k(p_obs, 2)
        b2 = jnp.take_along_axis(post, idx[..., None], axis=1)

        def obs_branch(bo):
            p_o, b_o = bo
            return jnp.where(p_o > 0, p_o * jnp.min(tree_values(m, b_o, k - 1, k - 1, leaf, max_obs=2)), 0.0)

        flat_v = jax.lax.map(obs_branch, (p2.reshape(-1), b2.reshape(-1, belief.shape[0])))
        return q0 + flat_v.reshape(p2.shape).sum(-1)

    return values


for distance in (1, 2, 3, 4, 5):
    horizon = distance + 4
    m = envs.tmaze(reward=REWARD, move_cost=MOVE, cue_distance=distance, cue_validity=VALIDITY, sample_cost=SAMPLE)
    cue_cell = FIRST_CUE_CELL + distance - 1
    row = {"horizon": horizon, "states": int(m.prior.shape[0]), "observations": int(m.lik.shape[0]), "solvers": {}}

    full_planner = exact_tree_planner(m, horizon)
    t0 = time.perf_counter()
    optimum = float(jnp.min(jax.jit(lambda b: full_planner(b, horizon))(m.prior)))
    seconds = time.perf_counter() - t0
    exact_ms = common.decision_time_ms(full_planner, m.prior, horizon, repeats=15 if distance < 5 else 7)
    row["exact_value"] = optimum
    row["exact_seconds_including_compile"] = seconds
    row["exact_decision_ms"] = exact_ms

    row["point_based_by_rounds"] = {}
    for rounds in (2, 4):  # rounds of belief collection; the last one is used for the episodes below
        t0 = time.perf_counter()
        alphas = solve(m, jax.random.fold_in(key, distance), horizon, n_points=512, rounds=rounds)
        alphas.block_until_ready()
        row["point_based_by_rounds"][str(rounds)] = {
            "offline_seconds": time.perf_counter() - t0,
            "upper_bound": float(alpha_leaf(alphas)(m.prior, horizon)),
            "vectors_per_stage": int(alphas.shape[1]),
        }
    row["point_based_offline_seconds"] = row["point_based_by_rounds"]["4"]["offline_seconds"]
    row["point_based_upper_bound"] = row["point_based_by_rounds"]["4"]["upper_bound"]
    row["qmdp_lower_bound"] = float(qmdp_leaf(backward_values(m, horizon))(m.prior, horizon))

    solvers = {"qmdp": common.qmdp(m, horizon)}
    for depth in (1, 2, 3, 4):
        solvers[f"lookahead_{depth}"] = common.lookahead(m, horizon, depth=depth, max_obs=2)
    solvers["point_based"] = common.lookahead(m, horizon, depth=1, alphas=alphas)

    for i, (name, values) in enumerate(solvers.items()):
        ep = rollouts(m, common.policy_of(name, values), jax.random.fold_in(key, 100 * distance + i), horizon,
                      EPISODES, batch_size=250)
        states, cost = np.asarray(ep.states), np.asarray(ep.cost)
        at_cue = states[:, 1:] // 2 == cue_cell
        row["solvers"][name] = {
            "mean_cost": float(cost.mean()),
            "cost_se": float(cost.std(ddof=1) / np.sqrt(cost.size)),
            "reached_cue": common.rate(at_cue.any(-1)),
            "mean_readings": float(at_cue.sum(-1).mean()),
            "decision_ms": common.decision_time_ms(values, m.prior, horizon),
        }
        r = row["solvers"][name]
        print(f"distance {distance} horizon {horizon} {name:12s} cost {r['mean_cost']:+.3f} ±{r['cost_se']:.3f} "
              f"(optimum {optimum:+.3f})  cue {r['reached_cue']['mean']:.2f}  readings {r['mean_readings']:.2f}  "
              f"{r['decision_ms']:.3f} ms", flush=True)
    print(f"distance {distance}: exact {optimum:+.4f} in {seconds:.1f}s; bounds [{row['qmdp_lower_bound']:+.3f}, "
          f"{row['point_based_upper_bound']:+.3f}]; point-based offline {row['point_based_offline_seconds']:.1f}s",
          flush=True)
    results["by_distance"][str(distance)] = row
    common.save("solvers", results)
