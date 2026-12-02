import math


def _poly_value(coefficients, value):
    result = 0.0
    for coefficient in reversed(coefficients):
        result = result * value + coefficient
    return result


def _poly_product(first, second):
    result = [0.0] * (len(first) + len(second) - 1)
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            result[i + j] += a * b
    return result


def _distinct_values(values, tolerance=2e-12):
    result = []
    for value in sorted(values):
        if not result or abs(value - result[-1]) > tolerance:
            result.append(value)
    return result


def _polynomial_roots_between(coefficients, lower, upper, iterations):
    scale = max(map(abs, coefficients), default=0.0)
    if scale == 0.0:
        return []
    coefficients = [value / scale for value in coefficients]
    while len(coefficients) > 1 and abs(coefficients[-1]) < 2e-15:
        coefficients.pop()
    degree = len(coefficients) - 1
    if degree == 0:
        return []
    if degree == 1:
        root = -coefficients[0] / coefficients[1]
        return [min(upper, max(lower, root))] if lower - 1e-14 <= root <= upper + 1e-14 else []

    critical = _polynomial_roots_between(
        [i * coefficients[i] for i in range(1, len(coefficients))],
        lower, upper, iterations,
    )
    knots = _distinct_values([lower, *critical, upper])
    values = [_poly_value(coefficients, value) for value in knots]
    roots = [x for x, y in zip(knots, values) if abs(y) <= 2e-14]
    for left, right, fl, fr in zip(knots, knots[1:], values, values[1:]):
        if fl * fr >= 0.0:
            continue
        for _ in range(iterations):
            middle = (left + right) / 2.0
            fm = _poly_value(coefficients, middle)
            if fm == 0.0 or right - left <= 2e-15:
                left = right = middle
                break
            if fl * fm <= 0.0:
                right = middle
            else:
                left, fl = middle, fm
        roots.append((left + right) / 2.0)
    return _distinct_values(roots)


def stationary_circle_contacts(
    source, target, center, radius, source_index, target_index, *,
    iterations=100, residual_tolerance=1e-10,
):
    if any(not math.isfinite(v) for p in (source, target, center) for v in p):
        raise ValueError("Circle and endpoint coordinates must be finite.")
    if any(not math.isfinite(v) or v <= 0.0 for v in
           (radius, source_index, target_index, residual_tolerance)):
        raise ValueError("Radius, indices and residual tolerance must be positive.")
    if iterations < 1:
        raise ValueError("At least one root-refinement iteration is required.")
    rs = math.hypot(source[0] - center[0], source[1] - center[1])
    rt = math.hypot(target[0] - center[0], target[1] - center[1])
    if (rs - radius) * (rt - radius) >= 0.0:
        raise ValueError("Endpoints must lie strictly on opposite circle sides.")
    if rs > radius:
        outside, inside, no, ni = source, target, source_index, target_index
    else:
        outside, inside, no, ni = target, source, target_index, source_index
    alpha = math.atan2(outside[1] - center[1], outside[0] - center[0])
    ca, sa = math.cos(alpha), math.sin(alpha)
    a = math.hypot(outside[0] - center[0], outside[1] - center[1]) / radius
    dx, dy = (inside[0] - center[0]) / radius, (inside[1] - center[1]) / radius
    bx, by = dx * ca + dy * sa, -dx * sa + dy * ca
    scale = max(no, ni)
    no, ni = no / scale, ni / scale
    da = [(a - 1.0)**2, 0.0, (a + 1.0)**2]
    db = [(1.0 - bx)**2 + by**2, -4.0 * by, (1.0 + bx)**2 + by**2]
    tb = [-by, 2.0 * bx, by]
    left = _poly_product([0.0, 0.0, 4.0 * no**2 * a**2], db)
    right = [ni**2 * v for v in _poly_product(_poly_product(tb, tb), da)]
    polynomial = [(left[i] if i < len(left) else 0.0) - right[i]
                  for i in range(len(right))]
    limit = math.tan(math.acos(1.0 / a) / 2.0)
    roots = _polynomial_roots_between(polynomial, -limit, limit, iterations)
    roots += [0.0, -limit, limit]
    contacts = []
    for u in _distinct_values(roots):
        theta = 2.0 * math.atan(u)
        cosine, sine = math.cos(theta), math.sin(theta)
        outside_length = math.hypot(cosine - a, sine)
        inside_length = math.hypot(cosine - bx, sine - by)
        residual = (no * a * sine / outside_length
                    + ni * (bx * sine - by * cosine) / inside_length)
        if abs(residual) > residual_tolerance or a * cosine < 1.0 - 1e-12:
            continue
        angle = alpha + theta
        point = (center[0] + radius * math.cos(angle),
                 center[1] + radius * math.sin(angle))
        if all(math.hypot(point[0] - p[0], point[1] - p[1]) > 2e-11 * radius
               for p in contacts):
            contacts.append(point)
    def optical_path(point):
        return (source_index * math.hypot(point[0] - source[0], point[1] - source[1])
                + target_index * math.hypot(point[0] - target[0], point[1] - target[1]))
    return tuple(sorted(contacts, key=lambda p: (optical_path(p), p)))
