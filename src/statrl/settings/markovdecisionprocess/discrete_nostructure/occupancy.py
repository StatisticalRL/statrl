"""Utilities for policy-induced transition kernels and Cesaro occupancies."""
from __future__ import annotations

from collections.abc import Iterable
import numpy as np


def policy_transition_matrix(env, policy) -> np.ndarray:
    """Return the row-stochastic transition matrix induced by ``policy``.

    Parameters
    ----------
    env:
        A STATRL discrete MDP exposing ``nS``, ``nA`` and ``P`` with
        ``P[s][a] == [(probability, next_state, done), ...]``.
    policy:
        Either a stochastic array of shape ``(nS, nA)`` or a deterministic
        vector of action indices of shape ``(nS,)``. An agent exposing a
        ``policy`` attribute may be passed directly.

    Notes
    -----
    Repeated entries with the same destination are accumulated. The ``done``
    flag is intentionally not used: this matrix represents the raw transition
    kernel stored in ``env.P``. If an experiment uses a different post-terminal
    convention (e.g. resetting to ``env.isd``), encode that convention in the
    supplied environment kernel before calling this function.
    """
    if hasattr(policy, "policy"):
        policy = policy.policy
    policy = np.asarray(policy, dtype=float)
    nS, nA = int(env.nS), int(env.nA)

    if policy.shape == (nS,):
        if not np.all(np.isfinite(policy)):
            raise ValueError("Deterministic policy contains non-finite actions.")
        actions = policy.astype(int)
        if not np.allclose(policy, actions):
            raise ValueError("A deterministic policy vector must contain integer action indices.")
        if np.any(actions < 0) or np.any(actions >= nA):
            raise ValueError("Deterministic policy contains an action outside [0, nA).")
        probabilities = np.zeros((nS, nA), dtype=float)
        probabilities[np.arange(nS), actions] = 1.0
    elif policy.shape == (nS, nA):
        probabilities = policy.copy()
    else:
        raise ValueError(
            f"policy must have shape {(nS, nA)} or {(nS,)}, got {policy.shape}."
        )

    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < -1e-12):
        raise ValueError("Policy probabilities must be finite and non-negative.")
    probabilities = np.maximum(probabilities, 0.0)
    row_sums = probabilities.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("Each policy row must sum to one.")

    P_pi = np.zeros((nS, nS), dtype=float)
    for s in range(nS):
        for a in range(nA):
            weight = probabilities[s, a]
            if weight == 0.0:
                continue
            for transition in env.P[s][a]:
                p, next_state = float(transition[0]), int(transition[1])
                if p < -1e-12 or not np.isfinite(p):
                    raise ValueError(f"Invalid transition probability at state {s}, action {a}.")
                if not 0 <= next_state < nS:
                    raise ValueError(f"Invalid next state {next_state} at state {s}, action {a}.")
                P_pi[s, next_state] += weight * p

    if not np.allclose(P_pi.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("Rows of the policy-induced transition matrix must sum to one.")
    return P_pi


def cesaro_averages(
    transition_matrix: np.ndarray,
    horizons: Iterable[int] | None = None,
) -> dict[int, np.ndarray]:
    r"""Compute ``(1/h) * sum_{t=1}^h P^t`` for requested horizons.

    The returned dictionary is keyed by horizon. For powers-of-two horizons,
    the doubling identity is used, reducing the number of matrix products from
    ``O(max(h))`` to ``O(log(max(h)))``:

    ``S_(2h) = S_h + P^h @ S_h``, where ``S_h = sum_{t=1}^h P^t``.

    For other horizon sets, the powers are accumulated sequentially.
    """
    P = np.asarray(transition_matrix, dtype=float)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("transition_matrix must be square.")
    if not np.all(np.isfinite(P)) or np.any(P < -1e-12):
        raise ValueError("transition_matrix must be finite and non-negative.")
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("transition_matrix must be row-stochastic.")

    if horizons is None:
        horizons = [2**k for k in range(11)]
    raw_horizons = list(horizons)
    if any(not np.isfinite(h) or int(h) != h for h in raw_horizons):
        raise ValueError("horizons must be integers.")
    hs = sorted(set(int(h) for h in raw_horizons))
    if not hs or hs[0] < 1:
        raise ValueError("horizons must contain positive integers.")

    n = P.shape[0]
    results: dict[int, np.ndarray] = {}
    if all((h & (h - 1)) == 0 for h in hs):
        power = P.copy()       # P^1
        cumulative = P.copy()  # S_1
        current_h = 1
        for h in hs:
            while current_h < h:
                cumulative = cumulative + power @ cumulative
                power = power @ power
                current_h *= 2
            results[h] = cumulative / h
    else:
        power = P.copy()
        cumulative = np.zeros((n, n), dtype=float)
        requested = set(hs)
        for t in range(1, hs[-1] + 1):
            cumulative += power
            if t in requested:
                results[t] = cumulative / t
            power = power @ P
    return results


def occupancy_distributions(
    initial_distribution: np.ndarray,
    cesaro_matrices: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    r"""Return ``mu @ C_h`` for each Cesaro matrix ``C_h``."""
    mu = np.asarray(initial_distribution, dtype=float)
    if mu.ndim != 1 or not np.all(np.isfinite(mu)) or np.any(mu < -1e-12):
        raise ValueError("initial_distribution must be a finite non-negative vector.")
    if not np.isclose(mu.sum(), 1.0):
        raise ValueError("initial_distribution must sum to one.")
    result = {}
    for h, C in cesaro_matrices.items():
        if C.shape != (mu.size, mu.size):
            raise ValueError("Initial distribution and Cesaro matrix dimensions do not match.")
        result[h] = mu @ C
    return result
