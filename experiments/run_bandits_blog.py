"""Reproducible open-ended Bayesian multi-armed bandit benchmarks for Part 1 of the blog series.

Aligns directly with Marković, Stojić, Schwöbel & Kiebel (Neural Networks, 2021; github.com/dimarkov/aibandits)
across three K=10 (+ distractor) open-ended regimes (N=480 paired seeds across 16 CPU workers):
  1. Stationary 10-arm Bernoulli bandit (0.60 vs nine 0.50 arms, eps = 0.10) up to T = 10^6 trials
     evaluated at 37 logarithmic checkpoints from 10^2 to 10^6 (replicating Fig. 3 of Marković et al., 2021).
  2. Stationary 10-arm bandit + 11th zero-reward "Noisy-TV" arm flashing one of M = 100 i.i.d. display symbols
     tracked by a flat uniform Dir(1,...,1) prior over T = 500 trials.
  3. Dynamic switching 10-arm bandit (0.70 vs nine 0.50 arms, eps = 0.20, switch hazard rho = 0.02, T = 10,000)
     where ALL controllers share the exact variational SMiLe belief-update rule from Marković et al. (2021).

Controllers (all strictly open-ended, zero access to total trial horizon T):
  - efe_shannon:       Exact 1-step Shannon EFE (G-AI, Marković et al., 2021) with stationary lambda = 0.20
                       (corresponding to lambda_2021 = 0.10 in Eq. 24 of the 2021 paper).
  - efe_shannon_tuned: Exact 1-step Shannon EFE re-tuned 5x higher for switching (lambda = 1.00, i.e. lambda_2021 = 0.50).
  - bayes_ucb:         Bayesian UCB (quantile 1 - 1 / (t + 1)).
  - opt_thompson:      Optimistic Thompson Sampling (max(mu_a, tilde_theta_a)).
  - degroot_mpc:       Closed-loop DeGroot G_CL using pure belief-count horizon
                       tau_eff(b_t) = 1 + sum_j (alpha_{t,j} + beta_{t,j} - 2) (zero free parameters, no h or t in rule).

Writes deterministic summary statistics to results/bandits_blog.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

# Pin each worker process to 1 XLA/OMP thread before importing JAX so 16 multiprocessing workers run contention-free
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax
jax.config.update("jax_enable_x64", True)
from jax import lax, random
import jax.numpy as jnp
from jax.scipy.special import betainc, betaln, digamma
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _nr_init(a: jnp.ndarray, b: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    """Numerical Recipes (Press et al., Sec. 6.4) initial guess for I^{-1}_p(a, b) when a > 1, b > 1."""
    pp = jnp.where(p < 0.5, p, 1.0 - p)
    t = jnp.sqrt(-2.0 * jnp.log(jnp.maximum(pp, 1e-300)))
    x = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t
    x = jnp.where(p < 0.5, -x, x)
    al = (x * x - 3.0) / 6.0
    h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0))
    w = (x * jnp.sqrt(jnp.maximum(al + h, 0.0)) / h) - (
        1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)
    ) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h))
    return a / (a + b * jnp.exp(2.0 * w))


def _nr_small(a: jnp.ndarray, b: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
    lna = jnp.log(a / (a + b))
    lnb = jnp.log(b / (a + b))
    t = jnp.exp(a * lna) / a
    u = jnp.exp(b * lnb) / b
    w = t + u
    return jnp.where(p < t / w, jnp.power(a * w * p, 1.0 / a), 1.0 - jnp.power(b * w * (1.0 - p), 1.0 / b))


def betaincinv(a: jnp.ndarray, b: jnp.ndarray, p: float | jnp.ndarray) -> jnp.ndarray:
    """Inverse regularized incomplete beta I^{-1}_p(a, b) to < 1e-6 via closed-form boundaries + Halley step."""
    p_c = jnp.clip(p, 1e-15, 1.0 - 1e-15)
    a1 = a - 1.0
    b1 = b - 1.0
    x0 = jnp.where(
        (a == 1.0) & (b == 1.0),
        p_c,
        jnp.where(
            a == 1.0,
            1.0 - jnp.power(1.0 - p_c, 1.0 / b),
            jnp.where(
                b == 1.0,
                jnp.power(p_c, 1.0 / a),
                jnp.where((a > 1.0) & (b > 1.0), _nr_init(a, b, p_c), _nr_small(a, b, p_c)),
            ),
        ),
    )
    x = jnp.clip(x0, 1e-15, 1.0 - 1e-15)
    afac = -betaln(a, b)
    err = betainc(a, b, x) - p_c
    pdf = jnp.exp(a1 * jnp.log(x) + b1 * jnp.log(1.0 - x) + afac)
    u = err / jnp.maximum(pdf, 1e-300)
    tmp = u * (a1 / x - b1 / (1.0 - x))
    step = u / (1.0 - 0.5 * jnp.minimum(tmp, 1.0))
    xn = x - step
    xn = jnp.where(xn <= 0.0, 0.5 * x, jnp.where(xn >= 1.0, 0.5 * (x + 1.0), xn))
    # Exact when a == 1 or b == 1
    return jnp.where((a == 1.0) | (b == 1.0), x0, xn)


def beta_param_ig(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Exact 1-step Shannon parameter information gain I(theta_a; r_t | a) for Beta(a, b)."""
    s = a + b
    mu = a / s
    hp = -jnp.where(mu > 0, mu * jnp.log(jnp.maximum(mu, 1e-300)), 0.0) - jnp.where(
        1.0 - mu > 0, (1.0 - mu) * jnp.log(jnp.maximum(1.0 - mu, 1e-300)), 0.0
    )
    eh = digamma(s + 1.0) - mu * digamma(a + 1.0) - (1.0 - mu) * digamma(b + 1.0)
    return jnp.maximum(0.0, hp - eh)


def dirichlet_param_ig(counts: jnp.ndarray) -> jnp.ndarray:
    """Exact 1-step Shannon parameter information gain I(phi; c_t | a) for i.i.d. Dirichlet(counts)."""
    s = counts.sum(axis=-1)
    p = counts / s[:, None]
    hp = -jnp.sum(p * jnp.log(jnp.maximum(p, 1e-300)), axis=-1)
    eh = digamma(s + 1.0) - jnp.sum(p * digamma(counts + 1.0), axis=-1)
    return jnp.maximum(0.0, hp - eh)


def degroot_g_cl_neg(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Negative closed-loop bandit score -G_CL(a) (up to arm-independent constant 1):
       mu_hat_{t,a} + tau_eff(b_t) * h_V(b_t; a) / (n_{t,a} + 1),
    with pure belief-count horizon tau_eff(b_t) = 1 + sum_j (alpha_{t,j} + beta_{t,j} - 2).
    """
    s = a + b
    mu = a / s
    k_arms = a.shape[1]
    idx = jnp.arange(k_arms)
    mask = idx[None, :, None] != idx[None, None, :]
    best_other = jnp.max(jnp.where(mask, mu[:, None, :], -1.0), axis=-1)
    m = jnp.clip(best_other, 1e-15, 1.0 - 1e-15)
    # Single betainc evaluation per arm using DLMF 8.17.20: I_m(a+1, b) = I_m(a, b) - m^a (1-m)^b / (a B(a,b))
    im_ab = betainc(a, b, m)
    im_a1b = im_ab - jnp.exp(a * jnp.log(m) + b * jnp.log(1.0 - m) - jnp.log(a) - betaln(a, b))
    emax = m * im_ab + mu * (1.0 - im_a1b)
    hv = jnp.maximum(0.0, emax - jnp.maximum(m, mu))
    tau_eff = 1.0 + jnp.sum(s - 2.0, axis=-1, keepdims=True)
    return mu + tau_eff * hv / (s + 1.0)


def log_checkpoints_1e6() -> np.ndarray:
    """37 logarithmic checkpoints from 10^2 to 10^6 (identical to generate_log_checkpoints(36, 100) in aibandits)."""
    pts = [0]
    step = 100
    for i in range(37):
        pts.append(pts[-1] + step)
        if i > 0 and i % 9 == 0:
            step *= 10
    return np.array(pts, dtype=np.int64)  # [0, 100, 200, ..., 900, 1000, 2000, ..., 1000000]


def _choose_action(ctrl: str, t_f: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray, key: jnp.ndarray, rho: float) -> jnp.ndarray:
    n_batch, k_arms = a.shape
    mu = a / (a + b)
    tie = random.uniform(key, (n_batch, k_arms)) * 1e-12
    if ctrl == "efe_shannon":
        if rho > 0.0:
            # Exact switching EFE (Eq. 26 of Marković et al., 2021) with stationary lambda = 0.20 (lam_2021 = 0.10)
            mu_tilde = (1.0 - rho) * mu + 0.5 * rho
            hp = -mu_tilde * jnp.log(jnp.maximum(mu_tilde, 1e-300)) - (1.0 - mu_tilde) * jnp.log(
                jnp.maximum(1.0 - mu_tilde, 1e-300)
            )
            eh = digamma(a + b + 1.0) - mu * digamma(a + 1.0) - (1.0 - mu) * digamma(b + 1.0)
            score = 0.20 * (1.0 - rho) * mu + (hp - (1.0 - rho) * eh)
        else:
            score = 0.20 * mu + beta_param_ig(a, b)
        return jnp.argmax(score + tie, axis=-1)
    if ctrl == "efe_shannon_tuned":
        # Switching-tuned lambda = 1.00 (lam_2021 = 0.50 in Fig. 4-5 of Marković et al., 2021)
        mu_tilde = (1.0 - rho) * mu + 0.5 * rho
        hp = -mu_tilde * jnp.log(jnp.maximum(mu_tilde, 1e-300)) - (1.0 - mu_tilde) * jnp.log(
            jnp.maximum(1.0 - mu_tilde, 1e-300)
        )
        eh = digamma(a + b + 1.0) - mu * digamma(a + 1.0) - (1.0 - mu) * digamma(b + 1.0)
        score = 1.00 * (1.0 - rho) * mu + (hp - (1.0 - rho) * eh)
        return jnp.argmax(score + tie, axis=-1)
    if ctrl == "bayes_ucb":
        ba = (1.0 - rho) * a + rho
        bb = (1.0 - rho) * b + rho
        q = betaincinv(ba, bb, 1.0 - 1.0 / (t_f + 2.0))
        return jnp.argmax(q + tie, axis=-1)
    if ctrl == "opt_thompson":
        k1, k2, k3 = random.split(key, 3)
        if rho > 0.0:
            mu_tilde = (1.0 - rho) * mu + 0.5 * rho
            stay = random.bernoulli(k1, p=1.0 - rho, shape=(n_batch, k_arms))
            s1 = random.beta(k2, a, b)
            s2 = random.beta(k3, jnp.ones_like(a), jnp.ones_like(b))
            samp = jnp.where(stay, s1, s2)
            return jnp.argmax(jnp.maximum(mu_tilde, samp), axis=-1)
        return jnp.argmax(jnp.maximum(mu, random.beta(k1, a, b)), axis=-1)
    if ctrl == "degroot_mpc":
        return jnp.argmax(degroot_g_cl_neg(a, b) + tie, axis=-1)
    raise ValueError(f"Unknown controller {ctrl}")


def _worker_stationary(args: tuple[str, int, int, int]) -> tuple[str, int, np.ndarray]:
    ctrl, chunk_idx, n_chunk, k_arms = args
    eps = 0.10
    checks = jnp.asarray(log_checkpoints_1e6())
    n_intervals = len(checks) - 1
    env_seed = 10_000 + chunk_idx
    act_seed = 20_000 + chunk_idx * 10 + ["efe_shannon", "bayes_ucb", "opt_thompson", "degroot_mpc"].index(ctrl)

    @jax.jit
    def run_chunk():
        k_init, k_env0 = random.split(random.PRNGKey(env_seed))
        best_arms = random.randint(k_init, (n_chunk,), 0, k_arms)
        k_act0 = random.PRNGKey(act_seed)

        def step_fn(t, carry):
            k_env, k_act, a, b, reg = carry
            k_env, ke = random.split(k_env)
            k_act, ka = random.split(k_act)
            t_f = jnp.asarray(t, dtype=jnp.float64)
            c = _choose_action(ctrl, t_f, a, b, ka, 0.0)
            is_best = c == best_arms
            th = jnp.where(is_best, 0.5 + eps, 0.5)
            reg = reg + jnp.where(is_best, 0.0, eps)
            o = (random.uniform(ke, (n_chunk,)) < th).astype(jnp.float64)
            oh = jax.nn.one_hot(c, k_arms, dtype=jnp.float64)
            a = a + oh * o[:, None]
            b = b + oh * (1.0 - o[:, None])
            return k_env, k_act, a, b, reg

        def interval_fn(carry, idx):
            nxt = lax.fori_loop(checks[idx], checks[idx + 1], step_fn, carry)
            return nxt, nxt[-1]

        init = (k_env0, k_act0, jnp.ones((n_chunk, k_arms)), jnp.ones((n_chunk, k_arms)), jnp.zeros(n_chunk))
        _, curve = lax.scan(interval_fn, init, jnp.arange(n_intervals))
        return curve  # (37, n_chunk)

    return ctrl, chunk_idx, np.asarray(run_chunk())


def _worker_noisy_tv(args: tuple[str, int, int, int, int]) -> tuple[str, int, np.ndarray, np.ndarray]:
    ctrl, chunk_idx, n_chunk, k_base, m_symbols = args
    k_arms = k_base + 1
    tv_arm = k_base
    eps = 0.10
    horizon = 500
    save_every = 10
    n_intervals = horizon // save_every
    env_seed = 30_000 + chunk_idx
    act_seed = 40_000 + chunk_idx * 10 + ["efe_shannon", "bayes_ucb", "opt_thompson", "degroot_mpc"].index(ctrl)

    @jax.jit
    def run_chunk():
        k_init, k_env0 = random.split(random.PRNGKey(env_seed))
        best_arms = random.randint(k_init, (n_chunk,), 0, k_base)
        k_act0 = random.PRNGKey(act_seed)

        def step_fn(t, carry):
            k_env, k_act, a, b, tv_c, reg, tv_pulls = carry
            k_env, ke1, ke2 = random.split(k_env, 3)
            k_act, ka = random.split(k_act)
            t_f = jnp.asarray(t, dtype=jnp.float64)
            if ctrl == "efe_shannon":
                mu = a / (a + b)
                ig = beta_param_ig(a, b)
                ig = ig.at[:, tv_arm].add(dirichlet_param_ig(tv_c))
                tie = random.uniform(ka, (n_chunk, k_arms)) * 1e-12
                c = jnp.argmax(0.20 * mu + ig + tie, axis=-1)
            else:
                c = _choose_action(ctrl, t_f, a, b, ka, 0.0)
            on_tv = c == tv_arm
            is_best = c == best_arms
            th = jnp.where(on_tv, 0.0, jnp.where(is_best, 0.5 + eps, 0.5))
            reg = reg + (0.5 + eps - th)
            tv_pulls = tv_pulls + on_tv.astype(jnp.float64)
            o = (random.uniform(ke1, (n_chunk,)) < th).astype(jnp.float64)
            sym = random.randint(ke2, (n_chunk,), 0, m_symbols)
            oh = jax.nn.one_hot(c, k_arms, dtype=jnp.float64)
            a = a + oh * o[:, None]
            b = b + oh * (1.0 - o[:, None])
            sym_oh = jax.nn.one_hot(sym, m_symbols, dtype=jnp.float64)
            tv_c = tv_c + sym_oh * on_tv[:, None].astype(jnp.float64)
            return k_env, k_act, a, b, tv_c, reg, tv_pulls

        def interval_fn(carry, idx):
            start = idx * save_every
            nxt = lax.fori_loop(start, start + save_every, step_fn, carry)
            return nxt, nxt[-2]

        init = (
            k_env0,
            k_act0,
            jnp.ones((n_chunk, k_arms)),
            jnp.ones((n_chunk, k_arms)),
            jnp.ones((n_chunk, m_symbols)),
            jnp.zeros(n_chunk),
            jnp.zeros(n_chunk),
        )
        fin, curve = lax.scan(interval_fn, init, jnp.arange(n_intervals))
        return curve, fin[-1] / horizon

    curve, tv_share = run_chunk()
    return ctrl, chunk_idx, np.asarray(curve), np.asarray(tv_share)


def _worker_switching(args: tuple[str, int, int, int]) -> tuple[str, int, np.ndarray]:
    ctrl, chunk_idx, n_chunk, k_arms = args
    eps = 0.20
    rho = 0.02
    horizon = 10_000
    save_every = 100
    n_intervals = horizon // save_every
    env_seed = 50_000 + chunk_idx
    ctrls_all = ["efe_shannon", "efe_shannon_tuned", "bayes_ucb", "opt_thompson", "degroot_mpc"]
    act_seed = 60_000 + chunk_idx * 10 + ctrls_all.index(ctrl)

    @jax.jit
    def run_chunk():
        k_init, k_env0 = random.split(random.PRNGKey(env_seed))
        best_init = random.randint(k_init, (n_chunk,), 0, k_arms)
        k_act0 = random.PRNGKey(act_seed)

        def step_fn(t, carry):
            k_env, k_act, best_arms, a, b, reg = carry
            k_env, ke_sw, ke_jump, ke_obs = random.split(k_env, 4)
            k_act, ka = random.split(k_act)
            # Switch active best arm with probability rho for t > 0
            sw = (t > 0) & random.bernoulli(ke_sw, p=rho, shape=(n_chunk,))
            jump = random.randint(ke_jump, (n_chunk,), 1, k_arms)
            best_arms = jnp.where(sw, (best_arms + jump) % k_arms, best_arms)

            t_f = jnp.asarray(t, dtype=jnp.float64)
            c = _choose_action(ctrl, t_f, a, b, ka, rho)
            is_best = c == best_arms
            th = jnp.where(is_best, 0.5 + eps, 0.5)
            reg = reg + jnp.where(is_best, 0.0, eps)
            o = (random.uniform(ke_obs, (n_chunk,)) < th).astype(jnp.float64)

            # Shared variational SMiLe belief update (Eq. 18-20 of Marković et al., 2021)
            mu = a / (a + b)
            mu_c = mu[jnp.arange(n_chunk), c]
            lkl = o * mu_c + (1.0 - o) * (1.0 - mu_c)
            omega = (0.5 * rho) / (0.5 * rho + lkl * (1.0 - rho))
            a = (1.0 - omega[:, None]) * a + omega[:, None]
            b = (1.0 - omega[:, None]) * b + omega[:, None]
            oh = jax.nn.one_hot(c, k_arms, dtype=jnp.float64)
            a = a + oh * o[:, None]
            b = b + oh * (1.0 - o[:, None])
            return k_env, k_act, best_arms, a, b, reg

        def interval_fn(carry, idx):
            start = idx * save_every
            nxt = lax.fori_loop(start, start + save_every, step_fn, carry)
            return nxt, nxt[-1]

        init = (k_env0, k_act0, best_init, jnp.ones((n_chunk, k_arms)), jnp.ones((n_chunk, k_arms)), jnp.zeros(n_chunk))
        _, curve = lax.scan(interval_fn, init, jnp.arange(n_intervals))
        return curve  # (100, n_chunk)

    return ctrl, chunk_idx, np.asarray(run_chunk())


def _run_parallel_subprocesses(mode: str, tasks: list[tuple], max_procs: int = 16) -> list[dict]:
    """Run independent JAX worker chunks across OS subprocesses (avoids /dev/shm semaphore locks)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    queue = list(tasks)
    running: list[tuple[tuple, subprocess.Popen]] = []
    outputs: list[dict] = []
    script = str(Path(__file__).resolve())

    while queue or running:
        while queue and len(running) < max_procs:
            task = queue.pop(0)
            payload = json.dumps({"mode": mode, "args": list(task)})
            p = subprocess.Popen(
                [sys.executable, script, "--worker", payload],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
            )
            running.append((task, p))
        time.sleep(0.15)
        still_running = []
        for task, p in running:
            ret = p.poll()
            if ret is None:
                still_running.append((task, p))
            else:
                out, err = p.communicate()
                if ret != 0:
                    raise RuntimeError(f"Worker {mode} {task} failed ({ret}):\n{err}")
                outputs.append(json.loads(out))
        running = still_running
    return outputs


def simulate_bandits(n_workers: int = 16, n_chunk: int = 25, k_arms: int = 10) -> dict:
    n_seeds = n_workers * n_chunk
    t_start = time.time()

    results: dict = {
        "n_seeds": n_seeds,
        "k_arms": k_arms,
        "regimes": {},
    }

    # --- 1. Stationary K=10 up to T = 10^6 ---
    stat_ctrls = ["efe_shannon", "bayes_ucb", "opt_thompson", "degroot_mpc"]
    stat_trials = log_checkpoints_1e6()[1:].tolist()
    stat_out = {}
    for c in stat_ctrls:
        t0 = time.time()
        tasks = [(c, i, n_chunk, k_arms) for i in range(n_workers)]
        outs = sorted(_run_parallel_subprocesses("stationary", tasks, n_workers), key=lambda d: d["idx"])
        mat = np.concatenate([np.asarray(d["arr"], dtype=float) for d in outs], axis=1)
        mean = mat.mean(axis=1)
        ci95 = 1.96 * mat.std(axis=1, ddof=1) / np.sqrt(n_seeds)
        stuck_pct = float((mat[-1] > 10_000.0).mean() * 100.0)
        stat_out[c] = {
            "mean": np.round(mean, 3).tolist(),
            "ci95": np.round(ci95, 3).tolist(),
            "final_mean": float(mean[-1]),
            "final_ci95": float(ci95[-1]),
            "r_1e3_mean": float(mean[9]),
            "r_1e4_mean": float(mean[18]),
            "r_1e5_mean": float(mean[27]),
            "stuck_pct": round(stuck_pct, 2),
        }
        print(
            f"[stationary {time.time()-t0:5.1f}s] {c:14s}: R@10^3={mean[9]:6.1f}  R@10^4={mean[18]:6.1f}  "
            f"R@10^5={mean[27]:6.1f}  R@10^6={mean[-1]:7.1f} ± {ci95[-1]:5.1f}  (stuck {stuck_pct:.1f}%)",
            flush=True,
        )
    results["regimes"]["stationary"] = {
        "trials": stat_trials,
        "eps": 0.10,
        "metric": "cumulative_regret",
        "controllers": stat_out,
    }

    # --- 2. Stationary K=10 + Noisy-TV Arm (M=100 symbols, T=500) ---
    tv_ctrls = ["efe_shannon", "bayes_ucb", "opt_thompson", "degroot_mpc"]
    m_symbols = 100
    tv_trials = list(range(10, 501, 10))
    t0 = time.time()
    tv_tasks = [(c, i, n_chunk, k_arms, m_symbols) for c in tv_ctrls for i in range(n_workers)]
    tv_outs = _run_parallel_subprocesses("noisy_tv", tv_tasks, n_workers)
    tv_out = {}
    for c in tv_ctrls:
        sub = sorted([d for d in tv_outs if d["ctrl"] == c], key=lambda d: d["idx"])
        mat = np.concatenate([np.asarray(d["arr"], dtype=float) for d in sub], axis=1)
        shares = np.concatenate([np.asarray(d["sh"], dtype=float) for d in sub], axis=0)
        mean = mat.mean(axis=1)
        ci95 = 1.96 * mat.std(axis=1, ddof=1) / np.sqrt(n_seeds)
        tv_pct = float(shares.mean() * 100.0)
        tv_out[c] = {
            "mean": np.round(mean, 3).tolist(),
            "ci95": np.round(ci95, 3).tolist(),
            "final_mean": float(mean[-1]),
            "final_ci95": float(ci95[-1]),
            "tv_pull_pct": round(tv_pct, 2),
        }
        print(
            f"[noisy_tv   {time.time()-t0:5.1f}s] {c:14s}: R@500={mean[-1]:6.2f} ± {ci95[-1]:4.2f}  "
            f"(TV pull {tv_pct:.2f}%)",
            flush=True,
        )
    results["regimes"]["noisy_tv"] = {
        "trials": tv_trials,
        "eps": 0.10,
        "n_tv_symbols": m_symbols,
        "metric": "cumulative_regret",
        "controllers": tv_out,
    }

    # --- 3. Dynamic Switching K=10 (rho=0.02, eps=0.20, T=10,000, shared SMiLe) ---
    sw_ctrls = ["efe_shannon", "efe_shannon_tuned", "bayes_ucb", "opt_thompson", "degroot_mpc"]
    sw_trials = np.arange(100, 10_001, 100)
    t0 = time.time()
    sw_tasks = [(c, i, n_chunk, k_arms) for c in sw_ctrls for i in range(n_workers)]
    sw_outs = _run_parallel_subprocesses("switching", sw_tasks, n_workers)
    sw_out = {}
    for c in sw_ctrls:
        sub = sorted([d for d in sw_outs if d["ctrl"] == c], key=lambda d: d["idx"])
        cum_mat = np.concatenate([np.asarray(d["arr"], dtype=float) for d in sub], axis=1)
        rate_mat = cum_mat / sw_trials[:, None]
        mean_rate = rate_mat.mean(axis=1)
        ci95_rate = 1.96 * rate_mat.std(axis=1, ddof=1) / np.sqrt(n_seeds)
        cum_mean = float(cum_mat[-1].mean())
        cum_ci95 = float(1.96 * cum_mat[-1].std(ddof=1) / np.sqrt(n_seeds))
        sw_out[c] = {
            "mean": np.round(mean_rate, 5).tolist(),
            "ci95": np.round(ci95_rate, 5).tolist(),
            "final_mean": float(mean_rate[-1]),
            "final_ci95": float(ci95_rate[-1]),
            "final_cum_mean": round(cum_mean, 2),
            "final_cum_ci95": round(cum_ci95, 2),
        }
        print(
            f"[switching  {time.time()-t0:5.1f}s] {c:17s}: rate@10k={mean_rate[-1]:.4f} ± {ci95_rate[-1]:.4f}  "
            f"(cum {cum_mean:.1f} ± {cum_ci95:.1f})",
            flush=True,
        )
    results["regimes"]["switching"] = {
        "trials": sw_trials.tolist(),
        "eps": 0.20,
        "rho": 0.02,
        "metric": "regret_rate",
        "controllers": sw_out,
    }

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "bandits_blog.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(f"wrote {out_path} in {time.time() - t_start:.1f}s", flush=True)
    return results


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        req = json.loads(sys.argv[2])
        w_mode, w_args = req["mode"], tuple(req["args"])
        if w_mode == "stationary":
            c, idx, arr = _worker_stationary(w_args)
            print(json.dumps({"ctrl": c, "idx": idx, "arr": arr.tolist()}))
        elif w_mode == "noisy_tv":
            c, idx, arr, sh = _worker_noisy_tv(w_args)
            print(json.dumps({"ctrl": c, "idx": idx, "arr": arr.tolist(), "sh": sh.tolist()}))
        elif w_mode == "switching":
            c, idx, arr = _worker_switching(w_args)
            print(json.dumps({"ctrl": c, "idx": idx, "arr": arr.tolist()}))
    else:
        simulate_bandits()
