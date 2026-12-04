# Entropic optimal transport between single-cell time-course snapshots.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def sinkhorn(X, Y, eps=0.05, a=None, b=None, n_iter=500, tol=1e-9):
    """Coupling between cells X (time t) and Y (time t+1) minimising squared distance + eps*entropy.
    Cost is scaled by its median so eps means the same thing for any data. Log-domain for stability."""
    C = cdist(X, Y, "sqeuclidean")
    C = C / np.median(C)
    la = np.log(np.full(len(X), 1 / len(X)) if a is None else a)
    lb = np.log(np.full(len(Y), 1 / len(Y)) if b is None else b)
    f, g = np.zeros(len(X)), np.zeros(len(Y))
    for _ in range(n_iter):
        f_new = eps * (la - logsumexp((g[None, :] - C) / eps, axis=1))
        g = eps * (lb - logsumexp((f_new[:, None] - C) / eps, axis=0))
        if np.abs(f_new - f).max() < tol:
            f = f_new
            break
        f = f_new
    return np.exp((f[:, None] + g[None, :] - C) / eps)


def interpolate(X, Y, coupling, s=0.5, n=None, seed=0):
    """Predict an unobserved snapshot a fraction s of the way from X to Y: sample matched pairs from the
    coupling and move along the straight line between them (McCann displacement interpolation)."""
    rng = np.random.default_rng(seed)
    n = n or len(X)
    p = coupling.ravel() / coupling.sum()
    idx = rng.choice(p.size, n, p=p)
    i, j = np.unravel_index(idx, coupling.shape)
    return (1 - s) * X[i] + s * Y[j]


def fate_probabilities(couplings, final_fate):
    """Chain couplings t0->t1->...->tN: each cell's probability of ending in each fate at the last time."""
    probs = final_fate.astype(float)
    for P in reversed(couplings):
        T = P / P.sum(axis=1, keepdims=True)  # row-normalised: where does each cell's mass go?
        probs = T @ probs
    return probs


def energy_distance(A, B, n=600, seed=0):
    """Energy distance between two point clouds (0 = same distribution)."""
    rng = np.random.default_rng(seed)
    A = A[rng.choice(len(A), min(n, len(A)), replace=False)]
    B = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    return 2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean()
