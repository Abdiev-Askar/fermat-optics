from dataclasses import dataclass
import math

from .graph import Point
from .geometry import Circle, euclidean_distance


@dataclass(frozen=True, slots=True)
class SphereRay:
    entry: Point
    exit: Point
    optical_path: float
    entry_angle: float
    exit_angle: float
    stationarity_residual: float


def _sphere_dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _sphere_cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _sphere_unit(a):
    length = math.hypot(*a)
    return a[0] / length, a[1] / length


def sphere_stationarity(source, target, entry, exit_point, circle, n_out, n_in):
    a = _sphere_unit((entry[0] - source[0], entry[1] - source[1]))
    g = _sphere_unit((exit_point[0] - entry[0], exit_point[1] - entry[1]))
    b = _sphere_unit((target[0] - exit_point[0], target[1] - exit_point[1]))
    np, nq = circle.normal(entry), circle.normal(exit_point)
    tp, tq = (-np[1], np[0]), (-nq[1], nq[0])
    scale = max(n_out, n_in)
    return ((n_out * _sphere_dot(a, tp) - n_in * _sphere_dot(g, tp)) / scale,
            (n_in * _sphere_dot(g, tq) - n_out * _sphere_dot(b, tq)) / scale)


def _sphere_transmit(direction, normal, ratio, normal_sign):
    projection = _sphere_dot(direction, normal)
    tangential = (ratio * (direction[0] - projection * normal[0]),
                  ratio * (direction[1] - projection * normal[1]))
    square = _sphere_dot(tangential, tangential)
    if square > 1.0 + 2e-13:
        return None
    normal_part = normal_sign * math.sqrt(max(0.0, 1.0 - square))
    return (tangential[0] + normal_part * normal[0],
            tangential[1] + normal_part * normal[1])


def _shoot_sphere(angle, source, target, circle, n_out, n_in):
    p = circle.point_at(angle)
    incoming = _sphere_unit((p[0] - source[0], p[1] - source[1]))
    normal = circle.normal(p)
    if _sphere_dot(incoming, normal) > 2e-12:
        return None
    inside = _sphere_transmit(incoming, normal, n_out / n_in, -1.0)
    if inside is None:
        return None
    chord = -2.0 * circle.radius * _sphere_dot(normal, inside)
    if chord <= 1e-9 * circle.radius:
        return None
    q = (p[0] + chord * inside[0], p[1] + chord * inside[1])
    outgoing = _sphere_transmit(inside, circle.normal(q), n_in / n_out, 1.0)
    if outgoing is None:
        return None
    to_target = (target[0] - q[0], target[1] - q[1])
    miss = _sphere_cross(outgoing, to_target) / circle.radius
    forward = _sphere_dot(outgoing, to_target)
    return miss, forward, p, q


def sphere_transmission_rays(
    source: Point, target: Point, circle: Circle, n_out: float, n_in: float,
    *, samples: int = 4097,
) -> tuple[SphereRay, ...]:
    if samples < 65 or int(samples) != samples:
        raise ValueError("Reference samples must be an integer >= 65.")
    if any(not math.isfinite(n) or n <= 0 for n in (n_out, n_in)):
        raise ValueError("Refractive indices must be finite and positive.")
    if circle.signed_distance(source) <= 0 or circle.signed_distance(target) <= 0:
        raise ValueError("Both endpoints must be strictly outside the circle.")
    center = circle.center
    alpha = math.atan2(source[1] - center[1], source[0] - center[0])
    beta = math.acos(circle.radius / euclidean_distance(source, center))
    lower, upper = alpha - beta, alpha + beta
    angles = [lower + (upper - lower) * k / (samples - 1) for k in range(samples)]
    shoot = lambda x: _shoot_sphere(x, source, target, circle, n_out, n_in)
    values = [shoot(x) for x in angles]
    candidates = [x for x, y in zip(angles, values) if y is not None and abs(y[0]) < 1e-11]
    for i in range(samples - 1):
        first, last = values[i], values[i + 1]
        if first is None or last is None or first[0] * last[0] >= 0:
            continue
        left, right, fl = angles[i], angles[i + 1], first[0]
        valid = True
        for _ in range(65):
            middle = (left + right) / 2
            value = shoot(middle)
            if value is None:
                valid = False
                break
            if abs(value[0]) < 2e-14 or right - left < 2e-14:
                left = right = middle
                break
            if fl * value[0] <= 0:
                right = middle
            else:
                left, fl = middle, value[0]
        if valid:
            candidates.append((left + right) / 2)
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    for i in range(1, samples - 1):
        triple = values[i - 1:i + 2]
        if any(v is None for v in triple):
            continue
        if abs(triple[1][0]) >= min(abs(triple[0][0]), abs(triple[2][0])):
            continue
        left, right = angles[i - 1], angles[i + 1]
        def objective(x):
            value = shoot(x)
            return abs(value[0]) if value is not None else math.inf
        x1, x2 = right - golden * (right - left), left + golden * (right - left)
        f1, f2 = objective(x1), objective(x2)
        for _ in range(70):
            if f1 <= f2:
                right, x2, f2 = x2, x1, f1
                x1 = right - golden * (right - left)
                f1 = objective(x1)
            else:
                left, x1, f1 = x1, x2, f2
                x2 = left + golden * (right - left)
                f2 = objective(x2)
        candidates.append((left + right) / 2)
    rays = []
    for angle in sorted(candidates):
        value = shoot(angle)
        if value is None or abs(value[0]) > 1e-9 or value[1] <= 1e-10 * circle.radius:
            continue
        _, _, p, q = value
        if not circle.outside_chord_is_admissible(source, p) or not circle.outside_chord_is_admissible(target, q):
            continue
        residual = max(map(abs, sphere_stationarity(source, target, p, q, circle, n_out, n_in)))
        if residual > 1e-9:
            continue
        if any(euclidean_distance(p, ray.entry) < 1e-7 * circle.radius
               and euclidean_distance(q, ray.exit) < 1e-7 * circle.radius for ray in rays):
            continue
        opl = n_out * (euclidean_distance(source, p) + euclidean_distance(q, target)) + n_in * euclidean_distance(p, q)
        rays.append(SphereRay(p, q, opl, circle.angle_of(p), circle.angle_of(q), residual))
    return tuple(sorted(rays, key=lambda ray: (ray.optical_path, ray.entry_angle)))
