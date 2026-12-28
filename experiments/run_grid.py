"""Grid world of Schwöbel et al. (2018): does a closed-loop agent seek the informative columns?"""

import jax
import numpy as np

import common
from bethe_mpc import envs
from bethe_mpc.envs import EAST, UP, grid_goal, grid_start
from bethe_mpc.pbvi import solve
from bethe_mpc.planners import open_loop_values, qmdp_leaf, qmdp_values, tree_values
from bethe_mpc.messages import backward_values
from bethe_mpc.pomdp import posterior
from bethe_mpc.simulate import rollouts

common.setup()
N, HORIZON, EPISODES = 4, 4, 4000
pomdp = envs.grid(n=N)
goal, start = grid_goal(N), grid_start(N)
key = jax.random.key(2018)
accuracy = np.diag(np.asarray(pomdp.lik))

alphas = solve(pomdp, jax.random.fold_in(key, 99), HORIZON, n_points=256, rounds=2)
agents = {
    "bethe_averaged": common.bethe_averaged(pomdp, HORIZON),
    "bethe_maximum": common.bethe_maximum(pomdp),
    "open_loop": common.open_loop(pomdp),
    "qmdp": common.qmdp(pomdp, HORIZON),
    "lookahead_1": common.lookahead(pomdp, HORIZON, depth=1),
    "lookahead_2": common.lookahead(pomdp, HORIZON, depth=2),
    "point_based": common.lookahead(pomdp, HORIZON, depth=1, alphas=alphas),
    "closed_loop_exact": common.lookahead(pomdp, HORIZON),
}

results = {"n": N, "horizon": HORIZON, "episodes": EPISODES, "settings": {}}
for setting, true_start in (("fixed_start", start), ("start_from_prior", None)):
    results["settings"][setting] = {}
    for i, (name, values) in enumerate(agents.items()):
        exact = name == "closed_loop_exact"  # the full tree holds 64^3 beliefs per decision
        ep = rollouts(pomdp, common.policy_of(name, values), jax.random.fold_in(key, i), HORIZON,
                      EPISODES // 4 if exact else EPISODES, start=true_start, batch_size=8 if exact else 500)
        states, actions = np.asarray(ep.states), np.asarray(ep.actions)
        success = states[:, -1] == goal
        edges = np.zeros((2, N * N, N * N), dtype=int)
        for won in (0, 1):
            sel = states[success == bool(won)]
            np.add.at(edges[won], (sel[:, :-1].ravel(), sel[:, 1:].ravel()), 1)
        results["settings"][setting][name] = {
            "success": common.rate(success),
            "first_action": np.bincount(actions[:, 0], minlength=4).tolist(),
            "east_first": common.rate(actions[:, 0] == EAST),
            "east_twice_first": common.rate((actions[:, 0] == EAST) & (actions[:, 1] == EAST)),
            "north_first": common.rate(actions[:, 0] == UP),
            "belief_entropy": common.entropy(ep.beliefs).mean(0).tolist(),
            "path_accuracy": float(accuracy[states[:, 1:]].mean()),
            "mean_cost": float(np.asarray(ep.cost).mean()),
            "edges_failed": edges[0].tolist(),
            "edges_succeeded": edges[1].tolist(),
        }
        r = results["settings"][setting][name]
        print(f"{setting:17s} {name:18s} success {r['success']['mean']:.3f} ±{r['success']['se']:.3f}  "
              f"east first {r['east_first']['mean']:.3f}  north first {r['north_first']['mean']:.3f}  "
              f"path accuracy {r['path_accuracy']:.3f}  entropy {np.round(r['belief_entropy'], 2).tolist()}")

# Value of information at the first decision, averaged over the first observation.
q_state = backward_values(pomdp, HORIZON)
leaf = qmdp_leaf(q_state)
prior_obs = np.asarray(pomdp.lik @ pomdp.prior)
closed = jax.jit(lambda b: tree_values(pomdp, b, HORIZON, HORIZON, leaf))
opened = jax.jit(lambda b: open_loop_values(pomdp, b, HORIZON))
voi = []
for o in np.flatnonzero(prior_obs):
    b = posterior(pomdp, pomdp.prior, int(o))
    q_closed, q_open = np.asarray(closed(b)), np.asarray(opened(b))
    q_informed = np.asarray(qmdp_values(q_state, b, HORIZON))  # as if the state were known after one step
    voi.append({"observation": int(o), "probability": float(prior_obs[o]), "closed_loop": q_closed.tolist(),
                "open_loop": q_open.tolist(), "full_information": q_informed.tolist()})
results["first_decision"] = voi
step = float(np.asarray(pomdp.state_cost).max())
gap = sum(v["probability"] * (min(v["open_loop"]) - min(v["closed_loop"])) for v in voi)
results["value_of_feedback_nats"] = gap
results["value_of_feedback_goal_arrivals"] = gap / step
print(f"value of feedback at the first decision: {gap:.3f} nats = {gap / step:.3f} expected goal arrivals")
common.save("grid", results)
