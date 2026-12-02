from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, root


def prism_fermat_values(parameters, source, target, prism, pair, n_out, n_in):
    first, second = (prism.faces[i] for i in pair)
    dp, dq = np.array(first.vector), np.array(second.vector)
    p = np.array(first.first)+parameters[0]*dp
    q = np.array(second.first)+parameters[1]*dq
    vectors = (p-np.asarray(source), q-p, np.asarray(target)-q)
    lengths = np.array([np.linalg.norm(v) for v in vectors])
    units = [v/max(float(d), 1e-14) for v, d in zip(vectors, lengths)]
    u, v, w = units
    value = float(np.dot(lengths, (n_out, n_in, n_out)))
    gradient = np.array([np.dot(n_out*u-n_in*v, dp),
                         np.dot(n_in*v-n_out*w, dq)])
    def bend(direction, tangent, length):
        return (np.dot(tangent, tangent)-np.dot(direction, tangent)**2)/max(float(length), 1e-14)
    cross = -n_in*(np.dot(dp, dq)-np.dot(v, dp)*np.dot(v, dq))/max(float(lengths[1]), 1e-14)
    hessian = np.array([[n_out*bend(u, dp, lengths[0])+n_in*bend(v, dp, lengths[1]), cross],
                        [cross, n_in*bend(v, dq, lengths[1])+n_out*bend(w, dq, lengths[2])]])
    return value, gradient, hessian


def prism_stationary_references(source, target, prism, n_out, n_in, pairs):
    references, checks = [], []
    epsilon = 1e-10
    for pair in pairs:
        def values(z):
            return prism_fermat_values(z, source, target, prism, pair, n_out, n_in)
        candidates = [minimize(lambda z: values(z)[:2], guess, jac=True,
                      method='L-BFGS-B', bounds=[(epsilon, 1-epsilon)]*2,
                      options={'ftol': 1e-15, 'gtol': 1e-11, 'maxiter': 600, 'maxls': 60})
                      for guess in ((.2, .2), (.5, .5), (.8, .8))]
        best = min(candidates, key=lambda r: float(r.fun))
        z = np.array(best.x)
        if np.min(np.minimum(z, 1-z)) > 1e-7:
            refined = root(lambda x: values(x)[1], z, jac=lambda x: values(x)[2], tol=1e-11)
            if (np.all(np.isfinite(refined.x)) and np.all(refined.x > 0)
                    and np.all(refined.x < 1)
                    and np.linalg.norm(values(refined.x)[1]) < np.linalg.norm(values(z)[1])):
                z = refined.x
        opl, gradient, hessian = values(z)
        residual = float(np.linalg.norm(gradient))
        p, q = (prism.faces[i].point_at(float(t)) for i, t in zip(pair, z))
        path = (tuple(source), p, q, tuple(target))
        interior = float(np.min(np.minimum(z, 1-z))) > 1e-7
        geometry_ok = all(prism.chord_is_admissible(a, b, side, 1e-9)
                          for a, b, side in zip(path, path[1:], (1, -1, 1)))
        scale = max(n_out, n_in)*max(f.length for f in prism.faces)
        stationary = interior and geometry_ok and residual <= 1e-9*max(1, scale)
        status = ('stationary_minimum' if stationary else 'boundary_minimum'
                  if not interior else 'stationary_search_unresolved')
        checks.append(dict(faces=tuple(pair), status=status, parameters=z.tolist(),
                           constrained_opl=opl, stationarity_residual=residual,
                           optimizer_success=bool(best.success)))
        if stationary:
            references.append(dict(faces=tuple(pair), parameters=z.tolist(), path=path,
                opl=opl, stationarity_residual=residual, stationary_type='local_minimum',
                hessian_eigenvalues=np.linalg.eigvalsh(hessian).tolist()))
    return tuple(sorted(references, key=lambda ray: ray['opl'])), tuple(checks)
