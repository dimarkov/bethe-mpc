"""Shared pieces of the experiment scripts: the agents under comparison, timing, and result files."""

import json
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bethe_mpc.messages import action_marginal, backward_values, desirability
from bethe_mpc.pbvi import alpha_leaf
from bethe_mpc.planners import open_loop_values, qmdp_leaf, qmdp_values, sum_product_values, tree_values
from bethe_mpc.simulate import greedy, sampler

RESULTS = Path(__file__).resolve().parent.parent / "results"


def bethe_averaged(pomdp, horizon):
    """Open-loop agent of the 2018 paper with averaged selection: sample from the action marginal."""
    z = desirability(pomdp, horizon)
    return lambda belief, k: action_marginal(pomdp, belief, k, z)


def bethe_maximum(pomdp):
    """Open-loop agent of the 2018 paper with maximum selection: first action of the most probable sequence."""
    return lambda belief, k: sum_product_values(pomdp, belief, k)


def open_loop(pomdp):
    """Best fixed action sequence by expected cost, replanned every step."""
    return lambda belief, k: open_loop_values(pomdp, belief, k)


def qmdp(pomdp, horizon):
    q_state = backward_values(pomdp, horizon)
    return lambda belief, k: qmdp_values(q_state, belief, k)


def lookahead(pomdp, horizon, depth=None, max_obs=None, alphas=None):
    """Closed-loop tree of the given depth (full depth if None) over state-level or alpha-vector leaves."""
    leaf = qmdp_leaf(backward_values(pomdp, horizon)) if alphas is None else alpha_leaf(alphas)
    return lambda belief, k: tree_values(pomdp, belief, k, k if depth is None else min(depth, k), leaf, max_obs)


def policy_of(name, values):
    return sampler(values) if name.endswith("averaged") else greedy(values)


def decision_time_ms(values, belief, k, repeats=30):
    """Median wall time of one compiled planning call, in milliseconds."""
    plan = jax.jit(lambda b: values(b, k))
    plan(belief).block_until_ready()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        plan(belief).block_until_ready()
        samples.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(samples)


def entropy(beliefs):
    b = np.asarray(beliefs)
    return -np.sum(np.where(b > 0, b * np.log(np.where(b > 0, b, 1.0)), 0.0), axis=-1)


def rate(flags):
    """Mean and standard error of a 0/1 outcome."""
    flags = np.asarray(flags, dtype=float)
    return {"mean": float(flags.mean()), "se": float(flags.std(ddof=1) / np.sqrt(flags.size))}


def save(name, payload):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"wrote {path}")


def setup():
    jax.config.update("jax_enable_x64", True)
    return jnp
