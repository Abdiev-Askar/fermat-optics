from __future__ import annotations
import math
from .circle_reference import _poly_product, _polynomial_roots_between


def parabola_fermat_values(x, source, target, interface, source_index, target_index):
    p = interface.point_at(x)
    slope = interface.slope_at(x)
    value = first = second = 0.
    for endpoint, index in ((source, source_index), (target, target_index)):
        dx, dy = p[0]-endpoint[0], p[1]-endpoint[1]
        length = math.hypot(dx, dy)
        if length == 0: raise ValueError('An endpoint must not lie on the interface.')
        projection = (dx+dy*slope)/length
        value += index*length
        first += index*projection
        second += index*((1+slope*slope-projection*projection)/length
                         + 2*interface.coefficient*dy/length)
    return value, first, second


def parabola_direct_path_is_admissible(source, target, interface, contact, tolerance=1e-9):
    sa = 1 if interface.signed_distance(source) > 0 else -1
    sb = 1 if interface.signed_distance(target) > 0 else -1
    return (interface.chord_is_admissible(source, contact, sa, tolerance)
            and interface.chord_is_admissible(contact, target, sb, tolerance))


def stationary_parabola_references(source, target, interface, source_index, target_index, domain):
    def add(p, q):
        return [(p[i] if i < len(p) else 0.)+(q[i] if i < len(q) else 0.) for i in range(max(len(p), len(q)))]
    center, span = (domain.xmin+domain.xmax)/2, domain.width/2
    a, x0, y0 = interface.coefficient, *interface.vertex
    ypoly = [y0+a*(center-x0)**2, 2*a*(center-x0)*span, a*span*span]
    dydu = [ypoly[1], 2*ypoly[2]]
    def polynomials(endpoint):
        xx, yy = [center-endpoint[0], span], [ypoly[0]-endpoint[1], *ypoly[1:]]
        d2 = add(_poly_product(xx, xx), _poly_product(yy, yy))
        g = add([span*v for v in xx], _poly_product(yy, dydu))
        return d2, g
    da, ga = polynomials(source)
    db, gb = polynomials(target)
    nscale = max(source_index, target_index)
    left = [(source_index/nscale)**2*v for v in _poly_product(_poly_product(ga, ga), db)]
    right = [-(target_index/nscale)**2*v for v in _poly_product(_poly_product(gb, gb), da)]
    roots = _polynomial_roots_between(add(left, right), -1., 1., 110)
    roots += _polynomial_roots_between(ga, -1., 1., 110)
    roots += _polynomial_roots_between(gb, -1., 1., 110)
    found = []
    for u in roots:
        x = center+span*u
        for _ in range(15):
            _, first, second = parabola_fermat_values(x, source, target, interface, source_index, target_index)
            if abs(second) < 1e-14: break
            step = first/second
            if abs(step) > span or not domain.xmin <= x-step <= domain.xmax: break
            x -= step
            if abs(step) < 1e-13*max(1, span): break
        contact = interface.point_at(x)
        if not domain.contains(contact, 1e-9): continue
        value, first, second = parabola_fermat_values(x, source, target, interface, source_index, target_index)
        residual = abs(first)/(nscale*math.hypot(1., interface.slope_at(x)))
        if residual > 1e-9: continue
        if not parabola_direct_path_is_admissible(source, target, interface, contact): continue
        if any(math.dist(contact, r['contact']) < 1e-7*max(1, span) for r in found): continue
        tolerance = 1e-9*nscale/max(1, span)
        kind = 'local_minimum' if second > tolerance else 'local_maximum' if second < -tolerance else 'degenerate'
        found.append(dict(contact=contact, path=(source, contact, target), opl=value,
                          signed_derivative=first, snell_residual_normalized=residual,
                          second_derivative=second, stationary_type=kind))
    return tuple(sorted(found, key=lambda r: (r['opl'], r['contact'])))
