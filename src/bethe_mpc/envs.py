"""Environments: the T-maze with a cue at a chosen distance, and the grid world of Schwöbel et al. (2018)."""

import jax.numpy as jnp
import numpy as np

from bethe_mpc.pomdp import POMDP

STAY, GO_LEFT, GO_RIGHT, GO_CUE = 0, 1, 2, 3
CENTRE, LEFT_ARM, RIGHT_ARM, FIRST_CUE_CELL = 0, 1, 2, 3
UP, DOWN, WEST, EAST = 0, 1, 2, 3


def _pomdp(trans, lik, action_cost, state_cost, terminal_cost, prior) -> POMDP:
    return POMDP(*(jnp.asarray(x) for x in (trans, lik, action_cost, state_cost, terminal_cost, prior)))


def tmaze_state(loc: int, ctx: int) -> int:
    return 2 * loc + ctx


def tmaze(reward: float = 1.5, move_cost: float = 0.1, cue_distance: int = 1, cue_validity: float = 1.0,
          sample_cost: float = 0.0, reward_validity: float = 1.0) -> POMDP:
    """T-maze with a hidden context (0: left arm rewarded, 1: right arm rewarded).

    The cue sits at the end of a corridor of `cue_distance` cells. Every step spent there yields a reading that
    names the context with probability `cue_validity`; remaining there for another reading costs `sample_cost`.
    Arms are absorbing and deliver cheese with probability `reward_validity` in the better arm (and
    `1 - reward_validity` in the other arm), otherwise shock. Changing location costs `move_cost`; the reward is
    an expected terminal state cost.
    """
    last_cue_cell = FIRST_CUE_CELL + cue_distance - 1
    n_loc = last_cue_cell + 1
    n_states = 2 * n_loc

    def step(loc: int, action: int) -> int:
        if loc in (LEFT_ARM, RIGHT_ARM) or action == STAY:
            return loc
        if action == GO_LEFT:
            return LEFT_ARM
        if action == GO_RIGHT:
            return RIGHT_ARM
        if loc == CENTRE:
            return FIRST_CUE_CELL
        return min(loc + 1, last_cue_cell)

    def signals(loc: int, ctx: int) -> list[tuple[tuple, float]]:
        if loc in (LEFT_ARM, RIGHT_ARM):
            p_cheese = reward_validity if ((loc == LEFT_ARM) == (ctx == 0)) else (1.0 - reward_validity)
            if p_cheese in (0.0, 1.0):
                return [((loc, "cheese" if p_cheese == 1.0 else "shock"), 1.0)]
            return [((loc, "cheese"), p_cheese), ((loc, "shock"), 1.0 - p_cheese)]
        if loc == last_cue_cell:
            return [((loc, ctx), cue_validity), ((loc, 1 - ctx), 1.0 - cue_validity)]
        return [((loc,), 1.0)]

    trans = np.zeros((4, n_states, n_states))
    action_cost = np.zeros((n_states, 4))
    terminal_cost = np.zeros(n_states)
    index: dict[tuple, int] = {}
    emissions = []
    for loc in range(n_loc):
        for ctx in (0, 1):
            s = tmaze_state(loc, ctx)
            for action in range(4):
                nxt = step(loc, action)
                trans[action, s, tmaze_state(nxt, ctx)] = 1.0
                if nxt != loc:
                    action_cost[s, action] = move_cost
                elif loc == last_cue_cell:
                    action_cost[s, action] = sample_cost
            for label, probability in signals(loc, ctx):
                emissions.append((index.setdefault(label, len(index)), s, probability))
            if loc in (LEFT_ARM, RIGHT_ARM):
                rewarded = (loc == LEFT_ARM) == (ctx == 0)
                scale = 2.0 * reward_validity - 1.0
                terminal_cost[s] = -scale * reward if rewarded else scale * reward

    lik = np.zeros((len(index), n_states))
    for o, s, probability in emissions:
        lik[o, s] = probability
    prior = np.zeros(n_states)
    prior[[tmaze_state(CENTRE, 0), tmaze_state(CENTRE, 1)]] = 0.5
    return _pomdp(trans, lik, action_cost, np.zeros(n_states), terminal_cost, prior)


def grid_cell(x: int, y: int, n: int = 4) -> int:
    """State index of column x (0 = west) and row y (0 = south)."""
    return y * n + x


def grid_start(n: int = 4) -> int:
    return grid_cell(1, 0, n)


def grid_goal(n: int = 4) -> int:
    return grid_cell(n - 1, n - 2, n)


def grid(n: int = 4, rho: float = 0.999) -> POMDP:
    """Grid world with the observation-uncertainty gradient of Schwöbel et al. (2018), Figures 4 and 5a.

    Moves are deterministic and walls hold the agent in place. A cell reports itself with a probability that
    grows from 1/2 in the west to 1 in the east column, and otherwise reports a neighbouring cell other than
    the goal. Every arrival outside the goal costs the log odds of the preference `rho` for the goal outcome.
    """
    n_states = n * n
    goal = grid_goal(n)
    moves = {UP: (0, 1), DOWN: (0, -1), WEST: (-1, 0), EAST: (1, 0)}

    def accuracy(x: int) -> float:
        if x == n - 1:
            return 1.0
        return 0.5 if x < n / 2 else 2 / 3

    trans = np.zeros((4, n_states, n_states))
    lik = np.zeros((n_states, n_states))
    for x in range(n):
        for y in range(n):
            s = grid_cell(x, y, n)
            neighbours = []
            for action, (dx, dy) in moves.items():
                nx, ny = x + dx, y + dy
                inside = 0 <= nx < n and 0 <= ny < n
                trans[action, s, grid_cell(nx, ny, n) if inside else s] = 1.0
                if inside and grid_cell(nx, ny, n) != goal:
                    neighbours.append(grid_cell(nx, ny, n))
            lik[s, s] = accuracy(x)
            lik[neighbours, s] = (1.0 - accuracy(x)) / len(neighbours)

    state_cost = np.full(n_states, np.log(rho / (1.0 - rho)))
    state_cost[goal] = 0.0
    prior = np.zeros(n_states)
    prior[[grid_cell(0, 0, n), grid_cell(1, 0, n), grid_cell(0, 1, n), grid_cell(1, 1, n)]] = 0.25
    return _pomdp(trans, lik, np.zeros((n_states, 4)), state_cost, np.zeros(n_states), prior)
