"""Plain numpy recursion over the belief tree, used as an independent oracle in tests."""

import numpy as np


def reference_value(q, belief, beta=None, log_prior=None):
    """Cost-to-go of a belief from its action values: hard min, or prior-weighted soft-min."""
    if beta is None:
        return q.min()
    return -np.log(np.exp(belief @ log_prior - beta * q).sum()) / beta


def reference_q(m, belief, k, beta=None, log_prior=None):
    trans, lik = np.asarray(m.trans), np.asarray(m.lik)
    arrive = np.asarray(m.state_cost) + (np.asarray(m.terminal_cost) if k == 1 else 0.0)
    q = np.zeros(trans.shape[0])
    for a in range(trans.shape[0]):
        pred = belief @ trans[a]
        value = belief @ np.asarray(m.action_cost)[:, a] + pred @ arrive
        if k > 1:
            for o in range(lik.shape[0]):
                p = lik[o] @ pred
                if p > 0:
                    child = lik[o] * pred / p
                    value += p * reference_value(reference_q(m, child, k - 1, beta, log_prior), child, beta, log_prior)
        q[a] = value
    return q
