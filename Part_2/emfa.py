"""Factor analysis with missing data, fitted by EM (notes, Section 8.4).

Model: x_i = mu + W z_i + e_i, with z_i ~ N(0, I) and e_i ~ N(0, diag(psi)).
Only the observed entries of each x_i are used, so students with missing answers still count.
"""
import numpy as np


def _estep(X, O, mu, W, psi):
    # posterior mean and second moment of z_i given the observed part of x_i, plus each row's log-likelihood
    K = W.shape[1]
    R = np.where(O, X - mu, 0.0)
    P = O / psi
    M = np.eye(K) + np.einsum("ij,jk,jl->ikl", P, W, W, optimize=True)
    b = (R * P) @ W
    Ez = np.linalg.solve(M, b[..., None])[..., 0]
    Ezz = np.linalg.inv(M) + Ez[:, :, None] * Ez[:, None, :]

    # log-likelihood via the Woodbury identity, so we never invert a q x q matrix
    L = np.linalg.cholesky(M)
    logdet_M = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
    quad = (R ** 2 * P).sum(1) - (b * Ez).sum(1)
    ll = -0.5 * (O.sum(1) * np.log(2 * np.pi) + (O * np.log(psi)).sum(1) + logdet_M + quad)
    return Ez, Ezz, ll


def fit(X, K, init=None, max_iter=2000, tol=1e-6, min_psi=1e-3):
    """Fit the model to X (n x q, NaN = missing). init: dict with mu, W, psi to start from."""
    O = ~np.isnan(X)
    X0 = np.where(O, X, 0.0)
    q = X.shape[1]

    if init is None:
        # start from the top eigenvectors of the pairwise-complete correlation matrix
        mu = np.nanmean(X, 0)
        Xc = np.where(O, X - mu, 0.0)
        C = (Xc.T @ Xc) / np.maximum(O.T.astype(float) @ O, 1)
        sd = np.sqrt(np.diag(C))
        ev, evec = np.linalg.eigh(C / np.outer(sd, sd))
        ev, evec = ev[::-1][:K], evec[:, ::-1][:, :K]
        W = evec * np.sqrt(np.maximum(ev - 1, 0.05)) * sd[:, None]
        psi = np.maximum(sd ** 2 - (W ** 2).sum(1), 0.1 * sd ** 2)
    else:
        mu, W, psi = (init[k].copy() for k in ("mu", "W", "psi"))

    Of = O.astype(float)
    ll_old, hist = -np.inf, []
    for it in range(max_iter):
        Ez, Ezz, ll_rows = _estep(X0, O, mu, W, psi)
        ll = ll_rows.sum()
        hist.append(ll)
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll

        # M-step: regress each item on (1, z), using only the students who answered it
        S_zz = np.einsum("ij,ikl->jkl", Of, Ezz, optimize=True)
        S_z = Of.T @ Ez
        S_1 = Of.sum(0)
        S_xz = (X0 * Of).T @ Ez
        S_x = (X0 * Of).sum(0)
        S_xx = (X0 ** 2 * Of).sum(0)
        for j in range(q):
            A = np.empty((K + 1, K + 1))
            A[0, 0] = S_1[j]
            A[0, 1:] = A[1:, 0] = S_z[j]
            A[1:, 1:] = S_zz[j]
            rhs = np.concatenate([[S_x[j]], S_xz[j]])
            beta = np.linalg.solve(A, rhs)
            mu[j], W[j] = beta[0], beta[1:]
            psi[j] = max((S_xx[j] - beta @ rhs) / S_1[j], min_psi)

    return {"mu": mu, "W": W, "psi": psi, "ll": ll, "iter": it, "hist": np.array(hist)}


def scores(X, params):
    """Factor scores: posterior means E(z_i | observed x_i)."""
    O = ~np.isnan(X)
    return _estep(np.where(O, X, 0.0), O, params["mu"], params["W"], params["psi"])[0]
