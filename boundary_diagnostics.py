from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np
from scipy.optimize import brentq, differential_evolution, root

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
from fermat_optics.api import make_config, run_case, case_record
from fermat_optics.geometry import Circle, continuous_circle_refraction_points
from fermat_optics.sphere_reference import sphere_transmission_rays


def circle_values(angle, a, b, radius=2.0, n_out=1.0, n_in=1.5):

    p = radius * np.array([np.cos(angle), np.sin(angle)])
    tangent = radius * np.array([-np.sin(angle), np.cos(angle)])
    cost = first = second = 0.0
    for endpoint, index in ((a, n_out), (b, n_in)):
        d = p - endpoint
        length = np.linalg.norm(d)
        dot = np.dot(d, tangent)
        cost += index * length
        first += index * dot / length
        second += index * ((np.dot(tangent, tangent) - np.dot(d, p)) / length
                           - dot**2 / length**3)
    return float(cost), float(first), float(second)


def one_contact():
    a, b = np.array([-4.0, 0.0]), np.array([1.5, 1.15])
    circle = Circle((0.0, 0.0), 2.0)
    alpha, halfwidth = math.pi, math.acos(0.5)
    grid = np.linspace(alpha - halfwidth, alpha + halfwidth, 2049)
    derivative = lambda angle: circle_values(angle, a, b)[1]
    roots = []
    for left, right in zip(grid[:-1], grid[1:]):
        if derivative(left) * derivative(right) < 0:
            angle = brentq(derivative, left, right, xtol=1e-14)
            value, first, second = circle_values(angle, a, b)
            roots.append(dict(angle=angle, relative_angle_deg=math.degrees(angle-alpha),
                              contact=list(circle.point_at(angle)), optical_path=value,
                              derivative=first, second_derivative=second,
                              type="local minimum" if second > 0 else "local maximum"))
    independent = continuous_circle_refraction_points(tuple(a), tuple(b), circle, 1.0, 1.5)
    assert len(roots) == len(independent) == 2
    for item in roots:
        assert min(math.dist(item["contact"], p) for p in independent) < 1e-8
        assert abs(item["derivative"]) < 1e-10
    boundary_angle = alpha - halfwidth
    value, derivative, second = circle_values(boundary_angle, a, b)
    assert value < min(item["optical_path"] for item in roots)
    return dict(kind="continuous diagnostic; no graph solve", source=a.tolist(), target=b.tolist(),
                center=[0., 0.], radius=2., index_outside=1., index_inside=1.5,
                search_samples=2049, visible_angle_bounds=[float(grid[0]), float(grid[-1])],
                stationary=sorted(roots, key=lambda item: item["optical_path"]),
                tangent=dict(contact=list(circle.point_at(boundary_angle)), angle=boundary_angle,
                             optical_path=value, derivative=derivative),
                independent_check="unsquared polynomial-reference routine")


def two_values(z, a, b, radius=2.0, n_out=1.0, n_in=1.5):
    alpha, beta = [math.atan2(p[1], p[0]) for p in (a, b)]
    ph, ps = z + np.array([alpha, beta])
    p = radius * np.array([np.cos(ph), np.sin(ph)])
    q = radius * np.array([np.cos(ps), np.sin(ps)])
    first, middle, last = p-a, q-p, b-q
    l1, li, l3 = [np.linalg.norm(d) for d in (first, middle, last)]
    tp, tq = radius*np.array([-np.sin(ph), np.cos(ph)]), radius*np.array([-np.sin(ps), np.cos(ps)])
    gradient = np.array([np.dot(n_out*first/l1-n_in*middle/li, tp),
                         np.dot(n_in*middle/li-n_out*last/l3, tq)])
    return float(n_out*(l1+l3)+n_in*li), gradient, p, q


def two_contact():
    cfg = make_config("sphere", source=(-3., 1.), target=(3., 0.), h=.5, q=20)
    run = run_case("sphere", cfg)
    a, b = np.array(cfg.source), np.array(cfg.target)
    origins = np.array([math.atan2(p[1], p[0]) for p in (a, b)])
    limits = np.array([math.acos(cfg.radius/np.linalg.norm(p)) for p in (a, b)])
    cost = lambda z: two_values(z, a, b)[0]
    gradient = lambda z: two_values(z, a, b)[1]
    stationary = []
    for ray in run.references:
        angles = np.array([ray.entry_angle, ray.exit_angle])
        z = (angles-origins+math.pi) % (2*math.pi)-math.pi
        hessians = []
        for eps in (1e-5, 5e-6):
            hessian = np.column_stack([(gradient(z+eps*e)-gradient(z-eps*e))/(2*eps)
                                       for e in np.eye(2)])
            hessians.append(np.linalg.eigvalsh((hessian+hessian.T)/2))
        assert np.allclose(*hessians, rtol=1e-6, atol=1e-7)
        assert np.max(np.abs(gradient(z))) < 1e-8
        stationary.append(dict(asdict(ray), relative_angles=z.tolist(),
                               hessian_eigenvalues=hessians[0].tolist(),
                               type="local minimum" if min(hessians[0]) > 0 else "saddle"))

    found = []
    for x in np.linspace(-limits[0]+1e-4, limits[0]-1e-4, 15):
        for y in np.linspace(-limits[1]+1e-4, limits[1]-1e-4, 15):
            candidate = root(gradient, [x, y])
            z = (candidate.x+math.pi) % (2*math.pi)-math.pi
            if np.any(np.abs(z) >= limits) or np.max(np.abs(gradient(z))) > 1e-8:
                continue
            if all(np.linalg.norm(z-r) > 1e-6 for r in found):
                found.append(z)
    assert len(found) == len(stationary) == 2
    for item in stationary:
        assert min(np.linalg.norm(np.array(item["relative_angles"])-z) for z in found) < 1e-6

    z_corner = np.array([-limits[0], limits[1]])
    lc, gc, p, q = two_values(z_corner, a, b)
    optimized = differential_evolution(cost, [(-v, v) for v in limits], seed=5, tol=1e-12)
    assert optimized.success and abs(optimized.fun-lc) < 1e-8
    assert lc < run.metrics["numerical_optical_path"] < min(r["optical_path"] for r in stationary)
    assert np.linalg.norm(gc) > .1
    pg, qg = [np.array(run.metrics[side]["contact"]) for side in ("entry", "exit")]
    zg = (np.array([math.atan2(p[1], p[0]) for p in (pg, qg)])-origins+math.pi) % (2*math.pi)-math.pi
    return dict(kind="graph solve and independent continuous diagnostics", config=asdict(cfg),
                graph=case_record("sphere", run), stationary=stationary,
                graph_straight_cost=cost(zg), graph_contact_gradient=gradient(zg).tolist(),
                tangent_pair=dict(relative_angles=z_corner.tolist(), entry=p.tolist(), exit=q.tolist(),
                                  optical_path=lc, gradient=gc.tolist()),
                numerical_boundary_search=dict(method="differential_evolution", seed=5,
                                               tolerance=1e-12, optical_path=float(optimized.fun)),
                root_cross_check=dict(starts=225, retained_roots=[z.tolist() for z in found]),
                caveat="finite searches are not a proof of complete ray enumeration or a global bound")


def main():
    result = dict(one_contact=one_contact(), two_contact=two_contact(),
                  solver_version="0.13.2", additional_graph_configurations=1,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target = ROOT / "data/boundary_diagnostics.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("One-contact tangent:", result["one_contact"]["tangent"]["optical_path"])
    print("One-contact stationary:", [r["optical_path"] for r in result["one_contact"]["stationary"]])
    print("Two-contact graph:", result["two_contact"]["graph"]["metrics"]["numerical_optical_path"])
    print("Two-contact stationary:", [r["optical_path"] for r in result["two_contact"]["stationary"]])
    print("Verified diagnostics saved to", target.name)


if __name__ == "__main__":
    main()
