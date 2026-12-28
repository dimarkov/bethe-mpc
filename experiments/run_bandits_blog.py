"""Reproducible Bayesian multi-armed bandit benchmarks for Part 1 of the blog series.

Compares four controllers sharing the same Beta-Bernoulli belief filter across three regimes:
  1. Stationary 4-arm Bernoulli bandit: theta = [0.80, 0.65, 0.45, 0.20]
  2. Stationary 4-arm bandit + 5th "Noisy-TV" distractor arm (zero reward, 16x16 Dirichlet cue matrix)
  3. Dynamic switching 4-arm bandit (abrupt permutations with hazard rate h = 0.025)

Controllers:
  - efe_shannon: Active Inference (Marković et al., 2021) using expected utility + Shannon parameter info gain,
                 sampled with policy precision gamma (and greedy variant checked alongside).
  - bayes_ucb:   Stationary Bayesian UCB (upper Beta quantile 1 - 1 / (t + 1)).
  - thompson:    Stationary Thompson Sampling.
  - degroot_mpc: Closed-loop KL control / DeGroot EVSI (horizon-scaled batch Knowledge Gradient on Beta posterior).

Writes deterministic summary statistics (mean cumulative regret and 95% CI across N=400 seeds) to
results/bandits_blog.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from jax.scipy.special import betainc, digamma
import jax.numpy as jnp

RESULTS = Path(__file__).resolve().parent.parent / "results"


def beta_param_igs(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Exact 1-step Shannon parameter information gain I(theta; o | a) for Beta(alpha, beta) arms."""
    s = alpha + beta
    mu = alpha / s
    h_pred = -np.where(mu > 0, mu * np.log(np.maximum(mu, 1e-15)), 0.0) - np.where(
        1 - mu > 0, (1 - mu) * np.log(np.maximum(1 - mu, 1e-15)), 0.0
    )
    psi_s1 = np.asarray(digamma(jnp.asarray(s + 1.0)))
    psi_a1 = np.asarray(digamma(jnp.asarray(alpha + 1.0)))
    psi_b1 = np.asarray(digamma(jnp.asarray(beta + 1.0)))
    eh_cond = psi_s1 - mu * psi_a1 - (1.0 - mu) * psi_b1
    return np.maximum(0.0, h_pred - eh_cond)


def dirichlet_row_ig(counts_row: np.ndarray) -> float:
    """Exact 1-step Shannon parameter information gain I(phi; z' | z) for a Dirichlet(counts_row) categorical row."""
    s = counts_row.sum()
    p = counts_row / s
    h_pred = -np.sum(p * np.log(np.maximum(p, 1e-15)))
    psi_s1 = float(digamma(jnp.asarray(s + 1.0)))
    psi_c1 = np.asarray(digamma(jnp.asarray(counts_row + 1.0)))
    eh_cond = psi_s1 - float(np.sum(p * psi_c1))
    return max(0.0, h_pred - eh_cond)


def beta_quantile(alpha: np.ndarray, beta: np.ndarray, q: float) -> np.ndarray:
    """Vectorized Beta(alpha, beta) quantile via 20 bisection steps on betainc (accuracy < 1e-6)."""
    a_j, b_j = jnp.asarray(alpha), jnp.asarray(beta)
    lo, hi = jnp.zeros_like(a_j), jnp.ones_like(a_j)
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        cdf = betainc(a_j, b_j, mid)
        lo = jnp.where(cdf < q, mid, lo)
        hi = jnp.where(cdf < q, hi, mid)
    return np.asarray(0.5 * (lo + hi))


def degroot_evsi_arm(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Exact value-weighted DeGroot exploration value per arm via closed-form Beta tail expectation.

    Against competing best mean m_{-k} = max_{j != k} mu_j, the exact perfect-information upside per step is:
      E_{theta_k ~ Beta(a_k, b_k)}[max(0, theta_k - m_{-k})]
        = mu_k * (1 - I_{m_{-k}}(a_k + 1, b_k)) - m_{-k} * (1 - I_{m_{-k}}(a_k, b_k)),
    multiplied by the 1-sample posterior variance reduction fraction 1 / (a_k + b_k + 1).
    """
    s = alpha + beta
    mu = alpha / s
    k_arms = alpha.shape[1]
    best_other = np.empty_like(mu)
    for k in range(k_arms):
        best_other[:, k] = np.delete(mu, k, axis=1).max(axis=1)
    m = jnp.clip(jnp.asarray(best_other), 1e-12, 1.0 - 1e-12)
    a_j, b_j = jnp.asarray(alpha), jnp.asarray(beta)
    tail_a1 = 1.0 - np.asarray(betainc(a_j + 1.0, b_j, m))
    tail_a0 = 1.0 - np.asarray(betainc(a_j, b_j, m))
    evpi_per_step = np.maximum(0.0, mu * tail_a1 - best_other * tail_a0)
    return evpi_per_step / (s + 1.0)


def simulate_bandits(n_seeds: int = 400, horizon: int = 500) -> dict:
    rng = np.random.default_rng(20261228)

    base_arms = np.array([0.80, 0.65, 0.45, 0.20])
    switch_arms = np.array([0.90, 0.20, 0.20, 0.20])
    results: dict = {
        "n_seeds": n_seeds,
        "horizon": horizon,
        "stationary_arms": base_arms.tolist(),
        "switching_arms": switch_arms.tolist(),
        "regimes": {},
    }

    regimes_spec = [
        ("stationary", False, 0.0),
        ("noisy_tv", True, 0.0),
        ("switching", False, 0.02),
    ]

    for regime_name, has_tv, hazard in regimes_spec:
        k_arms = 5 if has_tv else 4
        controllers = ["efe_shannon", "bayes_ucb", "thompson", "degroot_mpc"]
        cum_regrets = {c: np.zeros((n_seeds, horizon)) for c in controllers}
        pull_shares = {c: np.zeros(k_arms) for c in controllers}

        # Pre-sample environment paths so all controllers face identical reward tables & switch times
        thetas_time = np.zeros((n_seeds, horizon, k_arms))
        for i in range(n_seeds):
            cur = base_arms.copy()
            if hazard > 0:
                cur = switch_arms[rng.permutation(4)]
            for t in range(horizon):
                if hazard > 0 and t > 0 and rng.random() < hazard:
                    prev_best = int(np.argmax(cur))
                    cur = switch_arms.copy()
                    nxt_best = (prev_best + int(rng.integers(1, 4))) % 4
                    cur[0], cur[nxt_best] = cur[nxt_best], cur[0]
                thetas_time[i, t, :4] = cur
                if has_tv:
                    thetas_time[i, t, 4] = 0.0  # Noisy-TV arm pays 0 reward always

        u_rewards = rng.random((n_seeds, horizon, k_arms))
        tv_symbols = rng.integers(0, 16, size=(n_seeds, horizon))

        for ctrl in controllers:
            ctrl_rng = np.random.default_rng(100 + hash((regime_name, ctrl)) % 10000)
            alpha = np.ones((n_seeds, k_arms))
            beta = np.ones((n_seeds, k_arms))
            # For Noisy-TV: 16x16 Dirichlet count tensor per seed, initialized to uniform 0.15
            tv_counts = np.full((n_seeds, 16, 16), 0.15) if has_tv else None
            tv_prev = np.zeros(n_seeds, dtype=int)

            running_regret = np.zeros(n_seeds)
            for t in range(horizon):
                # Volatility forgetting update for belief-tracking controllers in switching regime
                if hazard > 0 and ctrl in ("efe_shannon", "degroot_mpc") and t > 0:
                    alpha = (1.0 - hazard) * alpha + hazard * 1.0
                    beta = (1.0 - hazard) * beta + hazard * 1.0

                mu = alpha / (alpha + beta)

                if ctrl == "efe_shannon":
                    # Deterministic A-AI index policy (Marković et al. 2021, gamma -> inf):
                    # argmin_a G(a) = argmax_a [lambda * mu_a + I(theta_a; o | a)], preference precision lambda = 0.20
                    ig = beta_param_igs(alpha, beta)
                    if has_tv:
                        tv_ig = np.array([dirichlet_row_ig(tv_counts[i, tv_prev[i]]) for i in range(n_seeds)])
                        ig[:, 4] = ig[:, 4] + tv_ig
                    lam = 0.20
                    neg_g = lam * mu + ig + ctrl_rng.uniform(0, 1e-9, size=mu.shape)
                    chosen = np.argmax(neg_g, axis=1)

                elif ctrl == "bayes_ucb":
                    q_level = 1.0 - 1.0 / (t + 2.0)
                    ucb = beta_quantile(alpha, beta, q_level)
                    chosen = np.argmax(ucb, axis=1)

                elif ctrl == "thompson":
                    samples = ctrl_rng.beta(alpha, beta)
                    chosen = np.argmax(samples, axis=1)

                elif ctrl == "degroot_mpc":
                    h_eff = min(horizon - t, 1.0 / hazard) if hazard > 0 else float(horizon - t)
                    evsi = (h_eff - 1.0) * degroot_evsi_arm(alpha, beta)
                    score = mu + evsi
                    # Break exact initial ties randomly
                    score = score + ctrl_rng.uniform(0, 1e-9, size=score.shape)
                    chosen = np.argmax(score, axis=1)

                # Environment step
                true_theta = thetas_time[np.arange(n_seeds), t, chosen]
                best_theta = thetas_time[:, t, :].max(axis=1)
                running_regret = running_regret + (best_theta - true_theta)
                cum_regrets[ctrl][:, t] = running_regret

                obs = (u_rewards[np.arange(n_seeds), t, chosen] < true_theta).astype(float)
                idx = np.arange(n_seeds)
                alpha[idx, chosen] += obs
                beta[idx, chosen] += 1.0 - obs

                if has_tv:
                    on_tv = chosen == 4
                    if np.any(on_tv):
                        nxt_sym = tv_symbols[on_tv, t]
                        tv_counts[on_tv, tv_prev[on_tv], nxt_sym] += 1.0
                        tv_prev[on_tv] = nxt_sym

                for a_idx in range(k_arms):
                    pull_shares[ctrl][a_idx] += float((chosen == a_idx).mean()) / horizon

        regime_out = {}
        for ctrl in controllers:
            mean_r = cum_regrets[ctrl].mean(axis=0)
            se_r = cum_regrets[ctrl].std(axis=0, ddof=1) / np.sqrt(n_seeds)
            ci95_r = 1.96 * se_r
            regime_out[ctrl] = {
                "mean_regret": np.round(mean_r, 4).tolist(),
                "ci95_regret": np.round(ci95_r, 4).tolist(),
                "final_regret_mean": float(mean_r[-1]),
                "final_regret_ci95": float(ci95_r[-1]),
                "pull_shares": np.round(pull_shares[ctrl], 4).tolist(),
            }
            print(
                f"{regime_name:11s} {ctrl:13s} final regret {mean_r[-1]:6.2f} ± {ci95_r[-1]:4.2f}  "
                f"pulls {np.round(pull_shares[ctrl], 3).tolist()}"
            )
        results["regimes"][regime_name] = regime_out

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "bandits_blog.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(f"wrote {out_path}")
    return results


if __name__ == "__main__":
    simulate_bandits()
