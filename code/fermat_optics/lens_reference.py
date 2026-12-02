from itertools import product
import numpy as np
from scipy.optimize import root

from .lens_geometry import ParabolicLens
from .weights import RegionInterfaceOpticalWeight


def _lens_unit(v):
    v = np.asarray(v, float)
    return v/max(float(np.linalg.norm(v)), 1e-30)


def lens_stationarity(z, A, B, lens, n_out, n_in):
    p, q = z
    P, Q = np.array(lens.point_at(p, "lower")), np.array(lens.point_at(q, "upper"))
    tp = _lens_unit([1, 2*lens.sign*lens.curvature*p])
    tq = _lens_unit([1, -2*lens.sign*lens.curvature*q])
    return np.array([n_out*np.dot(_lens_unit(P-A), tp)-n_in*np.dot(_lens_unit(Q-P), tp),
                     n_in*np.dot(_lens_unit(Q-P), tq)-n_out*np.dot(_lens_unit(B-Q), tq)])


def lens_stationary_hessian(path, lens, n_out, n_in):
    A, P, Q, B = np.asarray(path)
    up, um, uq = _lens_unit(P-A), _lens_unit(Q-P), _lens_unit(B-Q)
    lp, lm, lq = np.linalg.norm(P-A), np.linalg.norm(Q-P), np.linalg.norm(B-Q)
    dp = np.array([1, 2*lens.sign*lens.curvature*P[0]])
    dq = np.array([1, -2*lens.sign*lens.curvature*Q[0]])
    ddp = np.array([0, 2*lens.sign*lens.curvature])
    ddq = -ddp
    def bend(u, v, length): return (np.dot(v, v)-np.dot(u, v)**2)/length
    hpp = n_out*(bend(up, dp, lp)+np.dot(up, ddp))+n_in*(bend(um, dp, lm)-np.dot(um, ddp))
    hqq = n_in*(bend(um, dq, lm)+np.dot(um, ddq))+n_out*(bend(uq, dq, lq)-np.dot(uq, ddq))
    hpq = -n_in*(np.dot(dp, dq)-np.dot(um, dp)*np.dot(um, dq))/lm
    return np.array([[hpp, hpq], [hpq, hqq]])


def lens_stationary_references(A, B, lens, n_out=1.0, n_in=1.5, seeds=13):
    A, B = np.asarray(A, float), np.asarray(B, float)
    if seeds < 3: raise ValueError("Use at least three reference seeds per coordinate.")
    guesses = np.linspace(-0.995*lens.semi_aperture, 0.995*lens.semi_aperture, seeds)
    weight = RegionInterfaceOpticalWeight(n_out, n_in, lens)
    found = []
    eps = 1e-9*max(1, lens.half_thickness, lens.semi_aperture)
    for guess in product(guesses, repeat=2):
        result = root(lens_stationarity, guess, args=(A, B, lens, n_out, n_in))
        if not result.success or not np.all(np.isfinite(result.x)): continue
        z = result.x
        if np.any(np.abs(z) >= lens.semi_aperture-10*eps): continue
        residual = float(np.linalg.norm(lens_stationarity(z, A, B, lens, n_out, n_in)))
        if residual > 1e-8: continue
        P, Q = lens.point_at(z[0], "lower"), lens.point_at(z[1], "upper")
        path = (tuple(A), P, Q, tuple(B))
        if any(np.linalg.norm(np.subtract(v, u)) <= eps for u, v in zip(path, path[1:])): continue
        if not all(lens.chord_is_admissible(u, v, side, eps) for u, v, side in
                   [(A, P, 1), (P, Q, -1), (Q, B, 1)]): continue
        if any(np.linalg.norm(z-np.array(old["contacts_x"])) < 1e-6*max(1, lens.semi_aperture) for old in found): continue
        eig = np.linalg.eigvalsh(lens_stationary_hessian(path, lens, n_out, n_in))
        tol = 1e-9*max(1, float(np.max(np.abs(eig))))
        if np.all(eig > tol): kind = "local_minimum"
        elif np.all(eig < -tol): kind = "local_maximum"
        elif eig[0] < -tol and eig[1] > tol: kind = "saddle"
        else: kind = "degenerate"
        found.append(dict(contacts_x=z.tolist(), path=path,
                          opl=sum(weight(u, v) for u, v in zip(path, path[1:])),
                          residual=residual, stationary_type=kind, hessian_eigenvalues=eig.tolist()))
    return tuple(sorted(found, key=lambda v: v["opl"]))
