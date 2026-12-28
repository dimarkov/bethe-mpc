# bethe-mpc

Closed-loop Bethe agents: active inference as belief-space KL control, in JAX.

Companion repository to the blog series [***From Bethe Active Inference to Model Predictive Control***](https://di.markov.icu/blog/active-inference-as-mpc-overview/).

The package implements an agent that keeps the forward Bayesian belief filter of the Bethe formulation of active
inference ([Schwöbel, Kiebel & Marković, 2018](https://doi.org/10.1162/neco_a_01108)) and plans in closed loop via
belief-space KL control, as formalized in Rafael Kaufmann's [*Active Inference is Optimal Control* (2026)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7504418).
A forward `(sum, ×)` message filters hidden-state beliefs from observations; offline `(min, +)` or `(soft-min, +)`
backward messages (state-level QMDP lower bounds and point-based PBVI `α`-vector upper bounds) summarize downstream
continuation costs; an online observation-branching belief tree of chosen depth joins them; and the controller replans
after every observation. Zero ad-hoc epistemic bonus appears in the objective.

## Layout

| Path | Contents |
|---|---|
| `src/bethe_mpc/pomdp.py` | Finite POMDP arrays, Bayes belief update, and all-action/observation belief branching |
| `src/bethe_mpc/envs.py` | T-maze (cue corridor distance, cue validity, sampling price) and the 2018 `4×4` noisy grid world |
| `src/bethe_mpc/priors.py` | Action priors, finite-`β` soft-min KL backups, and Markovian action-memory state augmentation `(s_t, a_{t-1})` |
| `src/bethe_mpc/messages.py` | Backward messages in both semirings (`backward_values` vs. sum-product `desirability`) and sequence scores |
| `src/bethe_mpc/planners.py` | Open-loop sequence baselines, QMDP state-value leaves, and depth-`d` closed-loop belief-tree evaluation |
| `src/bethe_mpc/pbvi.py` | Finite-horizon point-based value iteration (`α`-vector conditional plans, hard and soft backups) |
| `src/bethe_mpc/simulate.py` | JIT-compiled receding-horizon episode rollouts batched over random seeds |
| `experiments/run_tmaze.py` | T-maze open-loop vs. closed-loop comparison, `1,681`-task `(r, c)` phase map, and sequential cue sampling |
| `experiments/run_grid.py` | `4×4` noisy grid world of Schwöbel et al. (2018), comparing 2018 Bethe against exact closed-loop MPC |
| `experiments/run_habits.py` | Markovian sticky action-transition habits vs. closed-loop epistemic foraging across precision `β` |
| `experiments/run_solvers.py` | Scaling & latency benchmark across cue corridor distances `1..5` (full tree, QMDP lookahead, PBVI leaves) |
| `experiments/run_bandits_blog.py` | Bayesian multi-armed bandit benchmark (Shannon EFE vs. DeGroot EVSI / Knowledge Gradient, Noisy-TV, switching) |
| `experiments/make_blog_figures.py` | Reproducible vector SVG figure generator for the 4-part blog series |
| `report/` | Template and builder for the standalone HTML benchmark report |
| `tests/` | Unit and property tests across belief filtering, semiring backups, habit augmentation, PBVI bounds, and rollouts |

## Running

```bash
uv sync
uv run pytest
uv run python experiments/run_tmaze.py
uv run python experiments/run_grid.py
uv run python experiments/run_habits.py
uv run python experiments/run_solvers.py
uv run python experiments/run_bandits_blog.py
uv run python experiments/make_blog_figures.py
uv run python report/build.py        # writes report/index.html
```

## License

[MIT](LICENSE)
