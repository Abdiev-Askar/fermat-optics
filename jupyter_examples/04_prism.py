CASE = 'prism'
h = 1.0
q = 7

parameters = {'source': (-4.0, 6.0),
 'target': (2.0, -2.0),
 'vertices': ((-2.0, -0.4641016151377544), (0.0, 3.0), (2.0, -0.4641016151377544)),
 'index_outside': 1.0,
 'index_inside': 1.5,
 'margin': 1.0}

SAVE_RESULTS = False
OUTPUT_FOLDER = "results_prism"


_BUNDLE_NAME = "_fermat_jupyter_v0132_prism"
_SOURCES = {
    '': '''from .geometry import Circle, HorizontalLine, Rectangle
from .lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from .solver import DijkstraResult, dijkstra
from .weights import (
    CircleInterfaceOpticalWeight,
    HorizontalInterfaceOpticalWeight,
    RegionInterfaceOpticalWeight,
)

__all__ = [
    "Circle",
    "CircleInterfaceOpticalWeight",
    "DijkstraResult",
    "HorizontalLine",
    "HorizontalInterfaceOpticalWeight",
    "MoserLatticeSpec",
    "MoserMesh",
    "Rectangle",
    "RegionInterfaceOpticalWeight",
    "build_moser_mesh",
    "dijkstra",
]
''',
    'analysis': '''from __future__ import annotations

import math
from typing import Iterable, Sequence

from .graph import Point


def _subtract(first: Point, second: Point) -> Point:
    return (first[0] - second[0], first[1] - second[1])


def _dot(first: Point, second: Point) -> float:
    return first[0] * second[0] + first[1] * second[1]


def _norm(vector: Point) -> float:
    return math.hypot(vector[0], vector[1])


def acute_angle_to_normal(direction: Point, normal: Point) -> float:

    denominator = _norm(direction) * _norm(normal)
    if denominator == 0.0:
        raise ValueError("Angle is undefined for a zero vector.")
    cosine = abs(_dot(direction, normal)) / denominator
    cosine = min(1.0, max(0.0, cosine))
    return math.acos(cosine)


def reflection_angle_residual(
    before: Point,
    contact: Point,
    after: Point,
    normal: Point,
) -> tuple[float, float, float]:

    incoming = _subtract(contact, before)
    outgoing = _subtract(after, contact)
    incidence = acute_angle_to_normal(incoming, normal)
    reflection = acute_angle_to_normal(outgoing, normal)
    return incidence, reflection, abs(incidence - reflection)


def snell_law_residual(
    before: Point,
    contact: Point,
    after: Point,
    normal: Point,
    index_before: float,
    index_after: float,
) -> tuple[float, float, float, float]:

    for value in (index_before, index_after):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Refractive indices must be finite and positive.")
    incoming = _subtract(contact, before)
    outgoing = _subtract(after, contact)
    incidence = acute_angle_to_normal(incoming, normal)
    refraction = acute_angle_to_normal(outgoing, normal)
    normal_length = _norm(normal)
    tangent = (-normal[1] / normal_length, normal[0] / normal_length)
    incoming_tangent = _dot(incoming, tangent) / _norm(incoming)
    outgoing_tangent = _dot(outgoing, tangent) / _norm(outgoing)
    signed = (
        index_before * incoming_tangent
        - index_after * outgoing_tangent
    )
    return incidence, refraction, signed, abs(signed)


def point_to_segment_distance(point: Point, first: Point, second: Point) -> float:
    segment = _subtract(second, first)
    denominator = _dot(segment, segment)
    if denominator == 0.0:
        return _norm(_subtract(point, first))
    relative = _subtract(point, first)
    parameter = min(1.0, max(0.0, _dot(relative, segment) / denominator))
    projection = (
        first[0] + parameter * segment[0],
        first[1] + parameter * segment[1],
    )
    return _norm(_subtract(point, projection))


def point_to_polyline_distance(point: Point, polyline: Sequence[Point]) -> float:
    if len(polyline) < 2:
        raise ValueError("A polyline must contain at least two points.")
    return min(
        point_to_segment_distance(point, first, second)
        for first, second in zip(polyline, polyline[1:])
    )


def sample_polyline(
    polyline: Sequence[Point],
    samples_per_segment: int = 50,
) -> tuple[Point, ...]:
    if len(polyline) < 2:
        raise ValueError("A polyline must contain at least two points.")
    if samples_per_segment < 1:
        raise ValueError("samples_per_segment must be positive.")

    samples: list[Point] = []
    for segment_index, (first, second) in enumerate(zip(polyline, polyline[1:])):
        start = 0 if segment_index == 0 else 1
        for index in range(start, samples_per_segment + 1):
            parameter = index / samples_per_segment
            samples.append(
                (
                    first[0] + parameter * (second[0] - first[0]),
                    first[1] + parameter * (second[1] - first[1]),
                )
            )
    return tuple(samples)


def approximate_polyline_hausdorff_distance(
    first: Sequence[Point],
    second: Sequence[Point],
    samples_per_segment: int = 50,
) -> float:

    first_samples = sample_polyline(first, samples_per_segment)
    second_samples = sample_polyline(second, samples_per_segment)
    first_to_second = max(
        point_to_polyline_distance(point, second) for point in first_samples
    )
    second_to_first = max(
        point_to_polyline_distance(point, first) for point in second_samples
    )
    return max(first_to_second, second_to_first)


def count_nodes_on_surface(path: Iterable[int], surface_nodes: set[int]) -> int:
    return sum(node_id in surface_nodes for node_id in path)
''',
    'api': '''from dataclasses import asdict, fields, is_dataclass, replace
from importlib import import_module
from pathlib import Path
import json


CASES = {
    "mirror": ("plane_mirror", "PlaneMirrorConfig", "run_plane_mirror", {}),
    "flat": ("flat_refraction", "FlatRefractionConfig", "run_flat_refraction", {}),
    "tilted": ("tilted_refraction", "TiltedRefractionConfig", "run_tilted_refraction", {}),
    "prism": ("prism_transmission", "PrismTransmissionConfig", "run_prism_transmission", {}),
    "circle": ("curved_refraction", "CurvedRefractionConfig", "run_curved_refraction", {}),
    "sphere": ("sphere_transmission", "SphereTransmissionConfig", "run_sphere_transmission",
               {"source": (-3.0, 1.0), "target": (3.0, -2.0)}),
    "parabola": ("parabolic_refraction", "ParabolicRefractionConfig", "run_parabolic_refraction", {}),
    "lens_convex": ("lens_transmission", "LensConfig", "run_lens", {"kind": "biconvex"}),
    "lens_concave": ("lens_transmission", "LensConfig", "run_lens", {"kind": "biconcave"}),
}


def available_cases():
    return tuple(CASES)


def _case_definition(name):
    if name not in CASES:
        raise ValueError(f"Unknown case {name!r}; choose from {', '.join(CASES)}.")
    module_name, config_name, solver_name, defaults = CASES[name]
    module = import_module(f".problems.{module_name}", __package__)
    return getattr(module, config_name), getattr(module, solver_name), defaults


def make_config(name, *, h=None, q=None, **parameters):
    config_type, _, defaults = _case_definition(name)
    parameters = {**defaults, **parameters}
    h_field = "cell_size"
    for alias, field, value in (("h", h_field, h), ("q", "interior_points_per_side", q)):
        if value is not None:
            if field in parameters:
                raise ValueError(f"Specify either {alias} or {field}, not both.")
            parameters[field] = value
    return config_type(**parameters)


def run_case(name, config=None, *, h=None, q=None, **parameters):
    config_type, solve, _ = _case_definition(name)
    if config is None:
        config = make_config(name, h=h, q=q, **parameters)
    else:
        if not isinstance(config, config_type):
            raise TypeError(f"{name} requires {config_type.__name__}.")
        if h is not None or q is not None or parameters:
            h_field = "cell_size"
            for alias, field, value in (("h", h_field, h), ("q", "interior_points_per_side", q)):
                if value is not None and field in parameters:
                    raise ValueError(f"Specify either {alias} or {field}, not both.")
            values = {field.name: getattr(config, field.name) for field in fields(config)}
            values.update(parameters)
            if h is not None:
                values.pop(h_field)
            if q is not None:
                values.pop("interior_points_per_side")
            config = make_config(name, h=h, q=q, **values)
    return solve(config)


def case_record(name, run):
    if name == "prism":
        from .problems.prism_transmission import prism_transmission_summary
        record = prism_transmission_summary(run)
    elif name in ("lens_convex", "lens_concave"):
        from .problems.lens_transmission import lens_summary
        record = lens_summary(run)
    elif name == "parabola":
        from .problems.parabolic_refraction import parabola_summary
        record = parabola_summary(run)
    elif name == "sphere":
        from .problems.sphere_transmission import sphere_summary
        record = sphere_summary(run)
    else:
        record = {
            "config": asdict(run.config),
            "metrics": asdict(run.metrics) if is_dataclass(run.metrics) else dict(run.metrics),
        }
        if hasattr(run, "reference"):
            ref = run.reference
            record["reference"] = asdict(ref) if is_dataclass(ref) else ref
    record = dict(record)
    record.update(case=name, architecture="shared_moser_dijkstra", path=run.path_points)
    record.setdefault("domain", asdict(run.mesh.spec.domain))
    return record


def plot_case(name, run):
    if name in ("mirror", "flat", "tilted", "circle"):
        from . import plotting
        prefix = {"mirror": "plane_mirror", "flat": "flat_refraction",
                  "tilted": "tilted_refraction", "circle": "curved_refraction"}[name]
        return [getattr(plotting, f"plot_{prefix}_geometry")(run),
                getattr(plotting, f"plot_{prefix}_functional")(run)]
    if name == "prism":
        from .prism_tools import plot_saved_prism
        return [plot_saved_prism(case_record(name, run))]
    if name in ("lens_convex", "lens_concave"):
        from .lens_tools import plot_saved_lens
        return [plot_saved_lens(case_record(name, run))]
    if name == "parabola":
        from .parabola_tools import parabola_record, plot_saved_parabola
        return [plot_saved_parabola(parabola_record(run))]
    if name == "sphere":
        from .sphere_tools import sphere_diagnostic_record, plot_saved_sphere
        return [plot_saved_sphere(sphere_diagnostic_record(run), show=False)]
    raise ValueError(f"Unknown case {name!r}.")


def save_case(name, run, output_directory, figures=()):
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = case_record(name, run)
    (directory / f"{name}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\\n",
        encoding="utf-8",
    )
    for i, figure in enumerate(figures, 1):
        figure.savefig(directory / f"{name}_{i}.png", dpi=180, bbox_inches="tight")
    return record


def run_example(name, config=None, *, h=None, q=None, show=True, plots=True,
                output_directory=None, **parameters):
    run = run_case(name, config, h=h, q=q, **parameters)
    figures = plot_case(name, run) if plots else []
    if output_directory is not None:
        save_case(name, run, output_directory, figures)
    metrics = case_record(name, run)["metrics"]
    print(name, "| OPL:", metrics.get("numerical_optical_path"),
          "| status:", metrics.get("comparison_status", metrics.get("reference_status", "benchmark")))
    if figures:
        import matplotlib.pyplot as plt
        if show:
            plt.show()
        else:
            for figure in figures:
                plt.close(figure)
    return run


def resolution_scan(name, config=None, *, h_values=(), q_values=()):
    config = make_config(name) if config is None else config
    h_field = "cell_size"
    rows = []
    for sweep, values in (("h", h_values), ("q", q_values)):
        for value in values:
            field = h_field if sweep == "h" else "interior_points_per_side"
            current = replace(config, **{field: value})
            run = run_case(name, current)
            rows.append({"case": name, "sweep": sweep, "h": getattr(current, h_field),
                         "h_coordinates": "physical",
                         "q": current.interior_points_per_side,
                         **case_record(name, run)["metrics"]})
    return rows
''',
    'circle_reference': '''import math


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
''',
    'constraints': '''from __future__ import annotations

from dataclasses import dataclass
import math
from typing import AbstractSet, Iterable

from .graph import WeightedGraph, UndirectedGraphBuilder
from .solver import (
    DijkstraResult,
    MultiSourceDijkstraResult,
    dijkstra,
    multi_source_dijkstra,
)


@dataclass(frozen=True, slots=True)
class SurfaceFunctionalSample:
    node_id: int
    value: float


@dataclass(frozen=True, slots=True)
class OneTouchPath:
    path: tuple[int, ...]
    surface_node: int
    optical_path: float
    from_start: DijkstraResult
    from_end: DijkstraResult
    surface_functional: tuple[SurfaceFunctionalSample, ...]


@dataclass(frozen=True, slots=True)
class TwoInterfaceFunctionalSample:
    first_surface_node: int
    second_surface_node: int
    value: float


@dataclass(frozen=True, slots=True)
class OrderedTwoInterfacePath:

    path: tuple[int, ...]
    first_surface_node: int
    second_surface_node: int
    optical_path: float
    segment_paths: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    segment_optical_paths: tuple[float, float, float]
    from_start: DijkstraResult
    through_middle: MultiSourceDijkstraResult
    from_end: DijkstraResult
    second_surface_functional: tuple[TwoInterfaceFunctionalSample, ...]


def duplicate_contact_states(
    graph: WeightedGraph, surface_nodes: Iterable[int],
) -> tuple[WeightedGraph, dict[int, int]]:
    surface = frozenset(surface_nodes)
    builder = UndirectedGraphBuilder()
    for point in graph.points:
        builder.add_node(point)
    exits = {node: builder.add_node(graph.points[node]) for node in sorted(surface)}
    for u, neighbors in enumerate(graph.adjacency):
        for edge in neighbors:
            v = edge.target
            if v <= u:
                continue
            if u in surface and v in surface:
                builder.add_edge(u, exits[v], edge.weight)
                builder.add_edge(v, exits[u], edge.weight)
            else:
                for a in (u, exits[u]) if u in surface else (u,):
                    for b in (v, exits[v]) if v in surface else (v,):
                        builder.add_edge(a, b, edge.weight)
    return builder.freeze(), exits


def surface_distance_functional(
    graph: WeightedGraph,
    start: int,
    end: int,
    surface_nodes: Iterable[int],
    *,
    first_contact_only: bool = True,
) -> tuple[DijkstraResult, DijkstraResult, tuple[SurfaceFunctionalSample, ...]]:

    surface = frozenset(surface_nodes)
    if not surface:
        raise ValueError("Constraint surface contains no graph nodes.")
    if start in surface or end in surface:
        raise ValueError("One-touch endpoints must not lie on the constraint surface.")

    absorbing = surface if first_contact_only else frozenset()
    from_start = dijkstra(graph, start, absorbing_nodes=absorbing)
    from_end = dijkstra(graph, end, absorbing_nodes=absorbing)

    samples = tuple(
        SurfaceFunctionalSample(
            node_id=node_id,
            value=from_start.distances[node_id] + from_end.distances[node_id],
        )
        for node_id in sorted(surface)
        if math.isfinite(from_start.distances[node_id])
        and math.isfinite(from_end.distances[node_id])
    )
    if not samples:
        raise RuntimeError("No constraint-surface node is reachable from both endpoints.")
    return from_start, from_end, samples


def one_touch_surface_path(
    graph: WeightedGraph,
    start: int,
    end: int,
    surface_nodes: Iterable[int],
) -> OneTouchPath:

    surface = frozenset(surface_nodes)
    from_start, from_end, samples = surface_distance_functional(
        graph,
        start,
        end,
        surface,
        first_contact_only=True,
    )
    best = min(samples, key=lambda sample: (sample.value, sample.node_id))

    first_branch = from_start.path_to(best.node_id)
    reverse_second_branch = from_end.path_to(best.node_id)
    second_branch = tuple(reversed(reverse_second_branch))
    path = first_branch + second_branch[1:]

    contacts = [node_id for node_id in path if node_id in surface]
    if contacts != [best.node_id]:
        raise RuntimeError("One-touch surface invariant was violated.")
    recovered_cost = graph.path_cost(path)
    if not math.isclose(recovered_cost, best.value, rel_tol=2e-13, abs_tol=2e-13):
        raise RuntimeError("Recovered path cost disagrees with the distance functional.")

    return OneTouchPath(
        path=path,
        surface_node=best.node_id,
        optical_path=best.value,
        from_start=from_start,
        from_end=from_end,
        surface_functional=samples,
    )


def ordered_two_interface_path(
    graph: WeightedGraph,
    start: int,
    end: int,
    first_surface_nodes: Iterable[int],
    second_surface_nodes: Iterable[int],
    *,
    before_nodes: AbstractSet[int],
    middle_nodes: AbstractSet[int],
    after_nodes: AbstractSet[int],
    before_scale: float = 1.0,
    middle_scale: float = 1.0,
    after_scale: float = 1.0,
) -> OrderedTwoInterfacePath:

    first_surface = frozenset(first_surface_nodes)
    second_surface = frozenset(second_surface_nodes)
    if not first_surface or not second_surface:
        raise ValueError("Both ordered interfaces must contain graph nodes.")
    if first_surface & second_surface:
        raise ValueError("Ordered interfaces must have disjoint node sets.")
    if start in first_surface or start in second_surface:
        raise ValueError("Start node must lie away from both interfaces.")
    if end in first_surface or end in second_surface:
        raise ValueError("End node must lie away from both interfaces.")

    before_allowed = frozenset(before_nodes) | first_surface | {start}
    middle_allowed = (
        frozenset(middle_nodes) | first_surface | second_surface
    )
    after_allowed = frozenset(after_nodes) | second_surface | {end}

    from_start = dijkstra(
        graph,
        start,
        absorbing_nodes=first_surface,
        allowed_nodes=before_allowed,
        edge_scale=before_scale,
    )
    entry_labels = {
        node_id: from_start.distances[node_id]
        for node_id in first_surface
        if math.isfinite(from_start.distances[node_id])
    }
    if not entry_labels:
        raise RuntimeError("No first-interface node is reachable from the start.")

    through_middle = multi_source_dijkstra(
        graph,
        entry_labels,
        absorbing_nodes=second_surface,
        allowed_nodes=middle_allowed,
        edge_scale=middle_scale,
        fixed_sources=True,
    )
    from_end = dijkstra(
        graph,
        end,
        absorbing_nodes=second_surface,
        allowed_nodes=after_allowed,
        edge_scale=after_scale,
    )

    samples = tuple(
        TwoInterfaceFunctionalSample(
            first_surface_node=through_middle.source_for(node_id),
            second_surface_node=node_id,
            value=(
                through_middle.distances[node_id]
                + from_end.distances[node_id]
            ),
        )
        for node_id in sorted(second_surface)
        if math.isfinite(through_middle.distances[node_id])
        and math.isfinite(from_end.distances[node_id])
    )
    if not samples:
        raise RuntimeError("No ordered entry/exit pair is reachable.")
    best = min(
        samples,
        key=lambda sample: (
            sample.value,
            sample.second_surface_node,
            sample.first_surface_node,
        ),
    )

    first_path = from_start.path_to(best.first_surface_node)
    middle_path = through_middle.path_to(best.second_surface_node)
    reverse_last_path = from_end.path_to(best.second_surface_node)
    last_path = tuple(reversed(reverse_last_path))
    path = first_path + middle_path[1:] + last_path[1:]

    first_contacts = [node_id for node_id in path if node_id in first_surface]
    second_contacts = [node_id for node_id in path if node_id in second_surface]
    if first_contacts != [best.first_surface_node]:
        raise RuntimeError("First-interface one-contact invariant was violated.")
    if second_contacts != [best.second_surface_node]:
        raise RuntimeError("Second-interface one-contact invariant was violated.")
    if path.index(best.first_surface_node) >= path.index(best.second_surface_node):
        raise RuntimeError("Ordered-interface contact order was violated.")

    segment_costs = (
        before_scale * graph.path_cost(first_path),
        middle_scale * graph.path_cost(middle_path),
        after_scale * graph.path_cost(last_path),
    )
    recovered_cost = sum(segment_costs)
    if not math.isclose(recovered_cost, best.value, rel_tol=2e-13, abs_tol=2e-13):
        raise RuntimeError("Recovered staged path cost disagrees with its functional.")

    return OrderedTwoInterfacePath(
        path=path,
        first_surface_node=best.first_surface_node,
        second_surface_node=best.second_surface_node,
        optical_path=best.value,
        segment_paths=(first_path, middle_path, last_path),
        segment_optical_paths=segment_costs,
        from_start=from_start,
        through_middle=through_middle,
        from_end=from_end,
        second_surface_functional=samples,
    )
''',
    'geometry': '''from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

from .graph import Point
from .circle_reference import stationary_circle_contacts


def real_quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    scale = max(abs(a), abs(b), abs(c), 1e-30)
    if abs(a) <= 1e-13*scale:
        return (-c/b,) if abs(b) > 1e-13*scale else ()
    discriminant = b*b-4*a*c
    if discriminant < -1e-13*(b*b+abs(4*a*c)+1e-30):
        return ()
    root = math.sqrt(max(0.0, discriminant))
    q = -0.5*(b+math.copysign(root, b))
    if abs(q) < 1e-28:
        return (-b/(2*a),)
    return (q/a, c/q)


@dataclass(frozen=True, slots=True)
class Rectangle:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def __post_init__(self) -> None:
        values = (self.xmin, self.xmax, self.ymin, self.ymax)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Domain bounds must be finite.")
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError("Rectangle must have positive width and height.")

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def contains(self, point: Point, tolerance: float = 1e-12) -> bool:
        x, y = point
        return (
            self.xmin - tolerance <= x <= self.xmax + tolerance
            and self.ymin - tolerance <= y <= self.ymax + tolerance
        )


@dataclass(frozen=True, slots=True)
class Circle:

    center: Point
    radius: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in self.center):
            raise ValueError("Circle center coordinates must be finite.")
        if not math.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("Circle radius must be finite and positive.")

    def signed_distance(self, point: Point) -> float:
        return euclidean_distance(point, self.center) - self.radius

    def normal(self, point: Point) -> Point:

        offset_x = point[0] - self.center[0]
        offset_y = point[1] - self.center[1]
        length = math.hypot(offset_x, offset_y)
        if length == 0.0:
            raise ValueError("The circle normal is undefined at its center.")
        return (offset_x / length, offset_y / length)

    def point_at(self, angle: float) -> Point:
        if not math.isfinite(angle):
            raise ValueError("Circle angle must be finite.")
        return (
            self.center[0] + self.radius * math.cos(angle),
            self.center[1] + self.radius * math.sin(angle),
        )

    def angle_of(self, point: Point) -> float:
        return math.atan2(point[1] - self.center[1], point[0] - self.center[0])

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )

    def segment_intersection_parameters(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> tuple[float, ...]:

        direction_x = second[0] - first[0]
        direction_y = second[1] - first[1]
        a = direction_x * direction_x + direction_y * direction_y
        if a == 0.0:
            raise ValueError("A segment must have positive length.")

        relative_x = first[0] - self.center[0]
        relative_y = first[1] - self.center[1]
        b = 2.0 * (relative_x * direction_x + relative_y * direction_y)
        c = (
            relative_x * relative_x
            + relative_y * relative_y
            - self.radius * self.radius
        )
        discriminant = b * b - 4.0 * a * c
        scale = max(
            self.radius,
            euclidean_distance(first, self.center),
            euclidean_distance(second, self.center),
            1.0,
        )
        discriminant_tolerance = 16.0 * a * scale * max(tolerance, 1e-15)
        if discriminant < -discriminant_tolerance:
            return ()
        if abs(discriminant) <= discriminant_tolerance:
            raw_roots = (-b / (2.0 * a),)
        else:
            square_root = math.sqrt(max(0.0, discriminant))
            raw_roots = (
                (-b - square_root) / (2.0 * a),
                (-b + square_root) / (2.0 * a),
            )

        parameter_tolerance = tolerance / math.sqrt(a)
        roots: list[float] = []
        for root in raw_roots:
            if root < -parameter_tolerance or root > 1.0 + parameter_tolerance:
                continue
            root = min(1.0, max(0.0, root))
            if not any(abs(root - existing) <= parameter_tolerance for existing in roots):
                roots.append(root)
        roots.sort()
        return tuple(roots)

    def segment_intersections(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        return tuple(
            (
                first[0] + parameter * (second[0] - first[0]),
                first[1] + parameter * (second[1] - first[1]),
            )
            for parameter in self.segment_intersection_parameters(
                first,
                second,
                tolerance,
            )
        )

    def rectangle_intersections(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        corners = (
            (rectangle.xmin, rectangle.ymin),
            (rectangle.xmax, rectangle.ymin),
            (rectangle.xmax, rectangle.ymax),
            (rectangle.xmin, rectangle.ymax),
        )
        intersections: list[Point] = []
        for first, second in zip(corners, corners[1:] + corners[:1]):
            for intersection in self.segment_intersections(first, second, tolerance):
                if not any(
                    euclidean_distance(intersection, existing) <= 4.0 * tolerance
                    for existing in intersections
                ):
                    intersections.append(intersection)
        intersections.sort(key=self.angle_of)
        return tuple(intersections)

    def arc_intervals_in_rectangle(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[tuple[float, float], ...]:

        contacts = self.rectangle_intersections(rectangle, tolerance)
        turn = 2.0 * math.pi
        if not contacts:
            cx, cy = self.center
            if (rectangle.contains((cx-self.radius, cy), tolerance)
                and rectangle.contains((cx+self.radius, cy), tolerance)
                and rectangle.contains((cx, cy-self.radius), tolerance)
                and rectangle.contains((cx, cy+self.radius), tolerance)):
                return ((0.0, turn),)
            return ()

        angles = [self.angle_of(point) for point in contacts]
        spans = [end-start for start, end in
                 zip(angles, angles[1:] + [angles[0]+turn])]
        inside = [rectangle.contains(self.point_at(start+span/2), tolerance)
                  for start, span in zip(angles, spans)]
        if all(inside):
            return ((angles[0], angles[0]+turn),)

        arcs = []
        for index in range(len(angles)):
            if not inside[index] or inside[index-1]:
                continue
            span = 0.0
            cursor = index
            while inside[cursor % len(angles)]:
                span += spans[cursor % len(angles)]
                cursor += 1
            arcs.append((angles[index], angles[index]+span))
        return tuple(arcs)

    def arc_points_in_rectangle(
        self,
        rectangle: Rectangle,
        intervals: int,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:

        if intervals < 1:
            raise ValueError("Arc interval count must be positive.")
        samples = list(self.rectangle_intersections(rectangle, tolerance))
        for start, end in self.arc_intervals_in_rectangle(rectangle, tolerance):
            closed = math.isclose(end-start, 2.0*math.pi, rel_tol=0.0, abs_tol=1e-13)
            count = max(4, intervals) if closed else intervals
            for offset in range(count if closed else count+1):
                point = self.point_at(start+offset*(end-start)/count)
                if not any(euclidean_distance(point, other) <= 4.0*tolerance
                           for other in samples):
                    samples.append(point)
        return tuple(samples)

    def outside_chord_is_admissible(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
        *,
        allow_interior_tangency: bool = True,
    ) -> bool:

        direction_x = second[0] - first[0]
        direction_y = second[1] - first[1]
        denominator = direction_x * direction_x + direction_y * direction_y
        if denominator == 0.0:
            return False
        center_offset_x = self.center[0] - first[0]
        center_offset_y = self.center[1] - first[1]
        parameter = (
            center_offset_x * direction_x + center_offset_y * direction_y
        ) / denominator
        parameter = min(1.0, max(0.0, parameter))
        closest = (
            first[0] + parameter * direction_x,
            first[1] + parameter * direction_y,
        )
        clearance = euclidean_distance(closest, self.center) - self.radius
        endpoint_margin = tolerance / math.sqrt(denominator)
        if (not allow_interior_tangency and abs(clearance) <= tolerance
            and endpoint_margin < parameter < 1.0-endpoint_margin):
            return False
        return clearance >= -tolerance


@dataclass(frozen=True, slots=True)
class LineSegment:

    first: Point
    second: Point

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (*self.first, *self.second)):
            raise ValueError("Segment endpoints must be finite.")
        if self.length == 0.0:
            raise ValueError("A line segment must have positive length.")

    @property
    def vector(self) -> Point:
        return (self.second[0] - self.first[0], self.second[1] - self.first[1])

    @property
    def length(self) -> float:
        return euclidean_distance(self.first, self.second)

    @property
    def unit_tangent(self) -> Point:
        vector_x, vector_y = self.vector
        return (vector_x / self.length, vector_y / self.length)

    def point_at(self, parameter: float) -> Point:
        if not math.isfinite(parameter) or not 0.0 <= parameter <= 1.0:
            raise ValueError("Segment parameter must lie in [0, 1].")
        vector_x, vector_y = self.vector
        return (
            self.first[0] + parameter * vector_x,
            self.first[1] + parameter * vector_y,
        )

    def parameter_of(self, point: Point) -> float:
        vector_x, vector_y = self.vector
        denominator = vector_x * vector_x + vector_y * vector_y
        return (
            (point[0] - self.first[0]) * vector_x
            + (point[1] - self.first[1]) * vector_y
        ) / denominator

    def contains(self, point: Point, tolerance: float = 1e-12) -> bool:
        parameter = self.parameter_of(point)
        if parameter < -tolerance / self.length:
            return False
        if parameter > 1.0 + tolerance / self.length:
            return False
        projection = self.point_at(min(1.0, max(0.0, parameter)))
        return euclidean_distance(point, projection) <= tolerance

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
        *,
        include_endpoints: bool = True,
    ) -> tuple[int, ...]:
        nodes: list[int] = []
        parameter_tolerance = tolerance / self.length
        for node_id, point in enumerate(points):
            if not self.contains(point, tolerance):
                continue
            parameter = self.parameter_of(point)
            if not include_endpoints and (
                parameter <= parameter_tolerance
                or parameter >= 1.0 - parameter_tolerance
            ):
                continue
            nodes.append(node_id)
        return tuple(nodes)

    def supporting_line_toward(self, positive_point: Point) -> OrientedLine:

        vector_x, vector_y = self.vector
        line = OrientedLine(self.first, (-vector_y, vector_x))
        distance = line.signed_distance(positive_point)
        if abs(distance) <= 1e-15:
            raise ValueError("Positive-side point must not lie on the segment line.")
        if distance > 0.0:
            return line
        return OrientedLine(self.first, (vector_y, -vector_x))


@dataclass(frozen=True, slots=True)
class Triangle:

    first: Point
    second: Point
    third: Point

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value)
            for point in self.vertices
            for value in point
        ):
            raise ValueError("Triangle vertices must be finite.")
        first_vector = (
            self.second[0] - self.first[0],
            self.second[1] - self.first[1],
        )
        second_vector = (
            self.third[0] - self.first[0],
            self.third[1] - self.first[1],
        )
        doubled_area = (
            first_vector[0] * second_vector[1]
            - first_vector[1] * second_vector[0]
        )
        if abs(doubled_area) <= 1e-15:
            raise ValueError("Triangle vertices must not be collinear.")

    @property
    def vertices(self) -> tuple[Point, Point, Point]:
        return (self.first, self.second, self.third)

    @property
    def centroid(self) -> Point:
        return (
            (self.first[0] + self.second[0] + self.third[0]) / 3.0,
            (self.first[1] + self.second[1] + self.third[1]) / 3.0,
        )

    @property
    def edges(self) -> tuple[LineSegment, LineSegment, LineSegment]:
        return (
            LineSegment(self.first, self.second),
            LineSegment(self.second, self.third),
            LineSegment(self.third, self.first),
        )

    @property
    def inward_lines(self) -> tuple[OrientedLine, OrientedLine, OrientedLine]:
        return tuple(
            edge.supporting_line_toward(self.centroid) for edge in self.edges
        )

    def contains(
        self,
        point: Point,
        tolerance: float = 1e-12,
        *,
        strict: bool = False,
    ) -> bool:
        distances = tuple(line.signed_distance(point) for line in self.inward_lines)
        if strict:
            return all(distance > tolerance for distance in distances)
        return all(distance >= -tolerance for distance in distances)


@dataclass(frozen=True, slots=True)
class HorizontalLine:

    y: float

    def signed_distance(self, point: Point) -> float:
        return point[1] - self.y

    def normal(self, _point: Point | None = None) -> Point:
        return (0.0, 1.0)

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )


@dataclass(frozen=True, slots=True)
class OrientedLine:

    point: Point
    normal_direction: Point

    def __post_init__(self) -> None:
        values = (*self.point, *self.normal_direction)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Line data must be finite.")
        if math.hypot(*self.normal_direction) == 0.0:
            raise ValueError("A line normal cannot be the zero vector.")

    @property
    def unit_normal(self) -> Point:
        length = math.hypot(*self.normal_direction)
        return (
            self.normal_direction[0] / length,
            self.normal_direction[1] / length,
        )

    @property
    def unit_tangent(self) -> Point:
        normal_x, normal_y = self.unit_normal
        return (normal_y, -normal_x)

    def signed_distance(self, point: Point) -> float:
        normal_x, normal_y = self.unit_normal
        return (
            (point[0] - self.point[0]) * normal_x
            + (point[1] - self.point[1]) * normal_y
        )

    def normal(self, _point: Point | None = None) -> Point:
        return self.unit_normal

    def tangential_coordinate(self, point: Point) -> float:
        tangent_x, tangent_y = self.unit_tangent
        return (
            (point[0] - self.point[0]) * tangent_x
            + (point[1] - self.point[1]) * tangent_y
        )

    def to_local(self, point: Point) -> Point:
        return (self.tangential_coordinate(point), self.signed_distance(point))

    def from_local(self, local_point: Point) -> Point:
        tangent_x, tangent_y = self.unit_tangent
        normal_x, normal_y = self.unit_normal
        return (
            self.point[0]
            + local_point[0] * tangent_x
            + local_point[1] * normal_x,
            self.point[1]
            + local_point[0] * tangent_y
            + local_point[1] * normal_y,
        )

    def point_at(self, tangential_coordinate: float) -> Point:
        return self.from_local((tangential_coordinate, 0.0))

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )

    def segment_intersection(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> Point | None:

        first_distance = self.signed_distance(first)
        second_distance = self.signed_distance(second)
        first_on = abs(first_distance) <= tolerance
        second_on = abs(second_distance) <= tolerance
        if first_on and second_on:
            return None
        if first_distance > tolerance and second_distance > tolerance:
            return None
        if first_distance < -tolerance and second_distance < -tolerance:
            return None
        denominator = first_distance - second_distance
        if abs(denominator) <= tolerance:
            return None
        parameter = first_distance / denominator
        if parameter < -tolerance or parameter > 1.0 + tolerance:
            return None
        parameter = min(1.0, max(0.0, parameter))
        return (
            first[0] + parameter * (second[0] - first[0]),
            first[1] + parameter * (second[1] - first[1]),
        )

    def rectangle_intersections(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        corners = (
            (rectangle.xmin, rectangle.ymin),
            (rectangle.xmax, rectangle.ymin),
            (rectangle.xmax, rectangle.ymax),
            (rectangle.xmin, rectangle.ymax),
        )
        intersections: list[Point] = []
        for first, second in zip(corners, corners[1:] + corners[:1]):
            intersection = self.segment_intersection(first, second, tolerance)
            if intersection is None:
                continue
            if not any(
                euclidean_distance(intersection, existing) <= tolerance
                for existing in intersections
            ):
                intersections.append(intersection)
        return tuple(intersections)


def euclidean_distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def reflect_across_horizontal_line(point: Point, y: float) -> Point:
    return (point[0], 2.0 * y - point[1])


def analytic_horizontal_reflection_point(
    source: Point,
    target: Point,
    mirror_y: float,
) -> Point:

    image = reflect_across_horizontal_line(source, mirror_y)
    denominator = target[1] - image[1]
    if abs(denominator) <= 1e-15:
        raise ValueError("The image-to-target line is parallel to the mirror.")
    parameter = (mirror_y - image[1]) / denominator
    return (
        image[0] + parameter * (target[0] - image[0]),
        mirror_y,
    )


def continuous_horizontal_refraction_point(
    source: Point,
    target: Point,
    interface_y: float,
    source_index: float,
    target_index: float,
    *,
    iterations: int = 100,
) -> Point:

    source_offset = source[1] - interface_y
    target_offset = target[1] - interface_y
    if source_offset * target_offset >= 0.0:
        raise ValueError("Refraction endpoints must lie strictly on opposite sides.")
    for value, name in ((source_index, "source_index"), (target_index, "target_index")):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if iterations < 1:
        raise ValueError("Bisection iteration count must be positive.")

    if math.isclose(source[0], target[0], rel_tol=0.0, abs_tol=1e-15):
        return (source[0], interface_y)

    source_height = abs(source_offset)
    target_height = abs(target_offset)

    def derivative(x_coordinate: float) -> float:
        source_dx = x_coordinate - source[0]
        target_dx = x_coordinate - target[0]
        return (
            source_index * source_dx / math.hypot(source_dx, source_height)
            + target_index * target_dx / math.hypot(target_dx, target_height)
        )

    lower = min(source[0], target[0])
    upper = max(source[0], target[0])
    lower_value = derivative(lower)
    upper_value = derivative(upper)
    if lower_value > 0.0 or upper_value < 0.0:
        raise RuntimeError("Continuous refraction minimizer was not bracketed.")

    for _ in range(iterations):
        midpoint = 0.5 * (lower + upper)
        if derivative(midpoint) < 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return (0.5 * (lower + upper), interface_y)


def continuous_line_refraction_point(
    source: Point,
    target: Point,
    interface: OrientedLine,
    source_index: float,
    target_index: float,
    *,
    iterations: int = 100,
) -> Point:

    source_local = interface.to_local(source)
    target_local = interface.to_local(target)
    contact_local = continuous_horizontal_refraction_point(
        source_local,
        target_local,
        0.0,
        source_index,
        target_index,
        iterations=iterations,
    )
    return interface.from_local(contact_local)


class NoStationaryCircleRayError(ValueError):
    pass


def continuous_circle_refraction_points(
    source: Point,
    target: Point,
    interface: Circle,
    source_index: float,
    target_index: float,
    *,
    angular_samples: int = 8192,
    iterations: int = 100,
) -> tuple[Point, ...]:
    if angular_samples < 32:
        raise ValueError("At least 32 angular samples are required.")
    return stationary_circle_contacts(
        source, target, interface.center, interface.radius,
        source_index, target_index, iterations=iterations,
    )


def continuous_circle_refraction_point(
    source: Point, target: Point, interface: Circle,
    source_index: float, target_index: float, *,
    angular_samples: int = 8192, iterations: int = 100,
) -> Point:
    contacts = continuous_circle_refraction_points(
        source, target, interface, source_index, target_index,
        angular_samples=angular_samples, iterations=iterations,
    )
    if not contacts:
        raise NoStationaryCircleRayError(
            "No stationary ray with one refraction was found on the visible arc."
        )
    return contacts[0]


@dataclass(frozen=True, slots=True)
class ContinuousTwoInterfacePath:

    first_parameter: float
    second_parameter: float
    first_contact: Point
    second_contact: Point
    optical_path: float


def continuous_two_interface_path(
    source: Point,
    target: Point,
    first_interface: LineSegment,
    second_interface: LineSegment,
    index_before: float,
    index_middle: float,
    index_after: float,
    *,
    iterations: int = 400,
    bisection_iterations: int = 100,
) -> ContinuousTwoInterfacePath:

    for value, name in (
        (index_before, "index_before"),
        (index_middle, "index_middle"),
        (index_after, "index_after"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if iterations < 1 or bisection_iterations < 1:
        raise ValueError("Continuous optimizer iteration counts must be positive.")

    first_vector = first_interface.vector
    second_vector = second_interface.vector

    def dot(first: Point, second: Point) -> float:
        return first[0] * second[0] + first[1] * second[1]

    def subtract(first: Point, second: Point) -> Point:
        return (first[0] - second[0], first[1] - second[1])

    def normalized_projection(vector: Point, direction: Point) -> float:
        length = math.hypot(*vector)
        if length == 0.0:
            raise ValueError("Continuous benchmark encountered a zero ray segment.")
        return dot(vector, direction) / length

    def first_derivative(first_parameter: float, second_parameter: float) -> float:
        first_contact = first_interface.point_at(first_parameter)
        second_contact = second_interface.point_at(second_parameter)
        return (
            index_before
            * normalized_projection(subtract(first_contact, source), first_vector)
            + index_middle
            * normalized_projection(
                subtract(first_contact, second_contact), first_vector
            )
        )

    def second_derivative(first_parameter: float, second_parameter: float) -> float:
        first_contact = first_interface.point_at(first_parameter)
        second_contact = second_interface.point_at(second_parameter)
        return (
            index_middle
            * normalized_projection(
                subtract(second_contact, first_contact), second_vector
            )
            + index_after
            * normalized_projection(subtract(second_contact, target), second_vector)
        )

    def coordinate_minimum(derivative: Callable[[float], float]) -> float:
        lower = 0.0
        upper = 1.0
        if derivative(lower) >= 0.0:
            return lower
        if derivative(upper) <= 0.0:
            return upper
        for _ in range(bisection_iterations):
            midpoint = 0.5 * (lower + upper)
            if derivative(midpoint) < 0.0:
                lower = midpoint
            else:
                upper = midpoint
        return 0.5 * (lower + upper)

    first_parameter = 0.5
    second_parameter = 0.5
    for _ in range(iterations):
        previous_first = first_parameter
        previous_second = second_parameter
        first_parameter = coordinate_minimum(
            lambda value: first_derivative(value, second_parameter)
        )
        second_parameter = coordinate_minimum(
            lambda value: second_derivative(first_parameter, value)
        )
        if max(
            abs(first_parameter - previous_first),
            abs(second_parameter - previous_second),
        ) <= 2e-15:
            break

    first_contact = first_interface.point_at(first_parameter)
    second_contact = second_interface.point_at(second_parameter)
    optical_path = (
        index_before * euclidean_distance(source, first_contact)
        + index_middle * euclidean_distance(first_contact, second_contact)
        + index_after * euclidean_distance(second_contact, target)
    )
    return ContinuousTwoInterfacePath(
        first_parameter=first_parameter,
        second_parameter=second_parameter,
        first_contact=first_contact,
        second_contact=second_contact,
        optical_path=optical_path,
    )


def rotate_point(point: Point, angle_radians: float, origin: Point = (0.0, 0.0)) -> Point:

    if not math.isfinite(angle_radians):
        raise ValueError("Rotation angle must be finite.")
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    shifted_x = point[0] - origin[0]
    shifted_y = point[1] - origin[1]
    return (
        origin[0] + cosine * shifted_x - sine * shifted_y,
        origin[1] + sine * shifted_x + cosine * shifted_y,
    )
''',
    'graph': '''from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Edge:

    target: int
    weight: float


@dataclass(frozen=True, slots=True)
class WeightedGraph:

    points: tuple[Point, ...]
    adjacency: tuple[tuple[Edge, ...], ...]

    def __post_init__(self) -> None:
        if len(self.points) != len(self.adjacency):
            raise ValueError("Every graph node must have one adjacency list.")

    @property
    def node_count(self) -> int:
        return len(self.points)

    @property
    def edge_count(self) -> int:

        return sum(len(neighbors) for neighbors in self.adjacency) // 2

    def edge_weight(self, u: int, v: int) -> float:
        for edge in self.adjacency[u]:
            if edge.target == v:
                return edge.weight
        raise KeyError(f"Nodes {u} and {v} are not adjacent.")

    def path_cost(self, path: Iterable[int]) -> float:
        node_ids = list(path)
        return sum(
            self.edge_weight(u, v)
            for u, v in zip(node_ids, node_ids[1:])
        )

    def validate(self) -> None:

        lookup = [
            {edge.target: edge.weight for edge in neighbors}
            for neighbors in self.adjacency
        ]
        for u, neighbors in enumerate(self.adjacency):
            targets: set[int] = set()
            for edge in neighbors:
                if edge.target == u:
                    raise ValueError(f"Self-loop at node {u}.")
                if not 0 <= edge.target < self.node_count:
                    raise ValueError(f"Edge from {u} has invalid target {edge.target}.")
                if edge.target in targets:
                    raise ValueError(f"Duplicate edge {u}->{edge.target}.")
                targets.add(edge.target)
                if not math.isfinite(edge.weight) or edge.weight <= 0.0:
                    raise ValueError(
                        f"Edge {u}->{edge.target} has non-positive or invalid weight."
                    )
                reverse = lookup[edge.target].get(u)
                if reverse is None or not math.isclose(
                    reverse, edge.weight, rel_tol=1e-13, abs_tol=1e-15
                ):
                    raise ValueError(f"Asymmetric edge between nodes {u} and {edge.target}.")


class UndirectedGraphBuilder:

    def __init__(self) -> None:
        self.points: list[Point] = []
        self._adjacency: list[dict[int, float]] = []

    def add_node(self, point: Point) -> int:
        node_id = len(self.points)
        self.points.append((float(point[0]), float(point[1])))
        self._adjacency.append({})
        return node_id

    def add_edge(self, u: int, v: int, weight: float) -> None:
        if u == v:
            return
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("Dijkstra requires every optical edge weight to be finite and positive.")

        old_weight = self._adjacency[u].get(v)
        if old_weight is None:
            self._adjacency[u][v] = weight
            self._adjacency[v][u] = weight
        elif not math.isclose(old_weight, weight, rel_tol=2e-13, abs_tol=2e-15):
            raise ValueError(
                "The same geometric edge received inconsistent optical weights."
            )

    def freeze(self) -> WeightedGraph:
        adjacency = tuple(
            tuple(Edge(target=v, weight=neighbors[v]) for v in sorted(neighbors))
            for neighbors in self._adjacency
        )
        return WeightedGraph(points=tuple(self.points), adjacency=adjacency)
''',
    'lattice': '''from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Hashable, Iterable, Protocol

from .geometry import Circle, OrientedLine, Rectangle
from .graph import Point, UndirectedGraphBuilder, WeightedGraph
from .weights import EdgeWeight

NodeKey = Hashable


class ConformingBoundary(Protocol):

    def signed_distance(self, point: Point) -> float: ...

    def points_in_rectangle(
        self, rectangle: Rectangle, intervals: int, tolerance: float,
    ) -> tuple[Point, ...]: ...

    def chord_is_admissible(
        self, first: Point, second: Point, material_side: int, tolerance: float,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class MoserLatticeSpec:

    domain: Rectangle
    cell_size: float
    interior_points_per_side: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.cell_size) or self.cell_size <= 0.0:
            raise ValueError("Cell size h must be finite and positive.")
        if (
            not isinstance(self.interior_points_per_side, int)
            or self.interior_points_per_side < 0
        ):
            raise ValueError("The number of interior side points must be a non-negative integer.")

        for extent, name in (
            (self.domain.width, "width"),
            (self.domain.height, "height"),
        ):
            cell_count = extent / self.cell_size
            if not math.isclose(cell_count, round(cell_count), rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(
                    f"Domain {name} must be an integer multiple of cell size h."
                )

    @property
    def intervals_per_side(self) -> int:
        return self.interior_points_per_side + 1

    @property
    def boundary_point_spacing(self) -> float:
        return self.cell_size / self.intervals_per_side

    @property
    def cells_x(self) -> int:
        return round(self.domain.width / self.cell_size)

    @property
    def cells_y(self) -> int:
        return round(self.domain.height / self.cell_size)


@dataclass(frozen=True, slots=True)
class MoserMesh:
    graph: WeightedGraph
    spec: MoserLatticeSpec
    point_ids: dict[Point, int]
    cell_count: int
    attempted_cell_chords: int
    conforming_cut_cells: int = 0
    rejected_interface_chords: int = 0

    @property
    def duplicate_chords_removed(self) -> int:
        return self.attempted_cell_chords - self.graph.edge_count

    def node_id(self, point: Point, tolerance: float = 1e-11) -> int:
        direct = self.point_ids.get((float(point[0]), float(point[1])))
        if direct is not None:
            return direct
        for candidate, node_id in self.point_ids.items():
            if (
                abs(candidate[0] - point[0]) <= tolerance
                and abs(candidate[1] - point[1]) <= tolerance
            ):
                return node_id
        raise KeyError(f"Point {point} is not a node in this Moser mesh.")


def _cells_containing_coordinate(
    coordinate: float,
    lower: float,
    cell_size: float,
    cell_count: int,
    tolerance: float = 1e-11,
) -> tuple[int, ...]:
    scaled = (coordinate - lower) / cell_size
    nearest_integer = round(scaled)

    if math.isclose(scaled, nearest_integer, rel_tol=0.0, abs_tol=tolerance):
        candidates = (nearest_integer - 1, nearest_integer)
    else:
        candidates = (math.floor(scaled),)
    return tuple(index for index in candidates if 0 <= index < cell_count)


def build_moser_mesh(
    spec: MoserLatticeSpec,
    edge_weight: EdgeWeight,
    extra_points: Iterable[Point] = (),
    *,
    conforming_interface: OrientedLine | Circle | ConformingBoundary | None = None,
) -> MoserMesh:

    builder = UndirectedGraphBuilder()
    key_to_id: dict[NodeKey, int] = {}
    coordinate_to_key: dict[tuple[float, float], NodeKey] = {}
    cell_keys: dict[tuple[int, int], set[NodeKey]] = {}
    intervals = spec.intervals_per_side
    step = spec.boundary_point_spacing

    def coordinate_key(point: Point) -> tuple[float, float]:
        return (round(point[0], 12), round(point[1], 12))

    def lattice_point(key: tuple[int, int]) -> Point:
        gx, gy = key
        return (
            spec.domain.xmin + gx * step,
            spec.domain.ymin + gy * step,
        )

    def register_lattice_key(key: tuple[int, int]) -> int:
        node_id = key_to_id.get(key)
        if node_id is None:
            point = lattice_point(key)
            node_id = builder.add_node(point)
            key_to_id[key] = node_id
            coordinate_to_key[coordinate_key(point)] = key
        return node_id

    def register_coordinate(point: Point, category: str) -> NodeKey:
        rounded = coordinate_key(point)
        existing = coordinate_to_key.get(rounded)
        if existing is not None:
            return existing
        key: NodeKey = (category, rounded[0], rounded[1])
        key_to_id[key] = builder.add_node(point)
        coordinate_to_key[rounded] = key
        return key

    for cell_x in range(spec.cells_x):
        for cell_y in range(spec.cells_y):
            left = cell_x * intervals
            bottom = cell_y * intervals
            keys: set[NodeKey] = set()
            for offset in range(intervals + 1):
                keys.add((left + offset, bottom))
                keys.add((left + offset, bottom + intervals))
                keys.add((left, bottom + offset))
                keys.add((left + intervals, bottom + offset))
            for key in keys:
                register_lattice_key(key)  # type: ignore[arg-type]
            cell_keys[(cell_x, cell_y)] = keys

    rounded_extra_to_key: dict[tuple[float, float], NodeKey] = {}
    for point_index, raw_point in enumerate(extra_points):
        point = (float(raw_point[0]), float(raw_point[1]))
        if not spec.domain.contains(point):
            raise ValueError(f"Extra point {point} lies outside the lattice domain.")

        grid_x = round((point[0] - spec.domain.xmin) / step)
        grid_y = round((point[1] - spec.domain.ymin) / step)
        lattice_key = (grid_x, grid_y)
        lattice_coordinates = lattice_point(lattice_key)
        if (
            abs(lattice_coordinates[0] - point[0]) <= 1e-11
            and abs(lattice_coordinates[1] - point[1]) <= 1e-11
            and lattice_key in key_to_id
        ):
            key: NodeKey = lattice_key
        else:
            rounded = (round(point[0], 14), round(point[1], 14))
            key = rounded_extra_to_key.get(rounded, ("extra", point_index))
            if key not in key_to_id:
                key_to_id[key] = builder.add_node(point)
                rounded_extra_to_key[rounded] = key
                coordinate_to_key[coordinate_key(point)] = key

        containing_x = _cells_containing_coordinate(
            point[0], spec.domain.xmin, spec.cell_size, spec.cells_x
        )
        containing_y = _cells_containing_coordinate(
            point[1], spec.domain.ymin, spec.cell_size, spec.cells_y
        )
        for cell_x in containing_x:
            for cell_y in containing_y:
                cell_keys[(cell_x, cell_y)].add(key)

    cut_cells: set[tuple[int, int]] = set()
    interface_tolerance = max(1e-12, spec.cell_size * 1e-11)
    if conforming_interface is not None:
        for cell_x in range(spec.cells_x):
            for cell_y in range(spec.cells_y):
                cell = Rectangle(
                    spec.domain.xmin + cell_x * spec.cell_size,
                    spec.domain.xmin + (cell_x + 1) * spec.cell_size,
                    spec.domain.ymin + cell_y * spec.cell_size,
                    spec.domain.ymin + (cell_y + 1) * spec.cell_size,
                )
                if isinstance(conforming_interface, Circle):
                    interface_points = conforming_interface.arc_points_in_rectangle(
                        cell,
                        intervals,
                        tolerance=interface_tolerance,
                    )
                    if not interface_points:
                        continue
                elif not isinstance(conforming_interface, OrientedLine):
                    interface_points = conforming_interface.points_in_rectangle(
                        cell, intervals, interface_tolerance,
                    )
                    if not interface_points:
                        continue
                else:
                    corner_distances = (
                        conforming_interface.signed_distance((cell.xmin, cell.ymin)),
                        conforming_interface.signed_distance((cell.xmax, cell.ymin)),
                        conforming_interface.signed_distance((cell.xmax, cell.ymax)),
                        conforming_interface.signed_distance((cell.xmin, cell.ymax)),
                    )
                    if not (
                        min(corner_distances) < -interface_tolerance
                        and max(corner_distances) > interface_tolerance
                    ):
                        continue
                    intersections = conforming_interface.rectangle_intersections(
                        cell,
                        tolerance=interface_tolerance,
                    )
                    if len(intersections) != 2:
                        raise RuntimeError(
                            "A line cutting a convex main cell must have two boundary intersections."
                        )
                    first, second = intersections
                    interface_points = tuple(
                        (
                            first[0] + offset * (second[0] - first[0]) / intervals,
                            first[1] + offset * (second[1] - first[1]) / intervals,
                        )
                        for offset in range(intervals + 1)
                    )

                cut_cells.add((cell_x, cell_y))
                for point in interface_points:
                    key = register_coordinate(point, "interface")
                    cell_keys[(cell_x, cell_y)].add(key)

    attempted_chords = 0
    rejected_interface_chords = 0

    def connect_complete(node_ids: list[int], material_side: int = 0) -> None:
        nonlocal attempted_chords, rejected_interface_chords
        for first_id, second_id in combinations(node_ids, 2):
            first = builder.points[first_id]
            second = builder.points[second_id]
            if (conforming_interface is not None
                and not isinstance(conforming_interface, (Circle, OrientedLine))
                and not conforming_interface.chord_is_admissible(
                    first, second, material_side, interface_tolerance,
                )):
                rejected_interface_chords += 1
                continue
            if (
                isinstance(conforming_interface, Circle)
                and material_side > 0
                and not conforming_interface.outside_chord_is_admissible(
                    first,
                    second,
                    tolerance=interface_tolerance,
                    allow_interior_tangency=False,
                )
            ):
                rejected_interface_chords += 1
                continue
            attempted_chords += 1
            builder.add_edge(first_id, second_id, edge_weight(first, second))

    for cell_index, keys in cell_keys.items():
        node_ids = sorted(key_to_id[key] for key in keys)
        if conforming_interface is None or cell_index not in cut_cells:
            connect_complete(node_ids)
            continue

        positive_ids = [
            node_id
            for node_id in node_ids
            if conforming_interface.signed_distance(builder.points[node_id])
            >= -interface_tolerance
        ]
        negative_ids = [
            node_id
            for node_id in node_ids
            if conforming_interface.signed_distance(builder.points[node_id])
            <= interface_tolerance
        ]
        connect_complete(positive_ids, material_side=1)
        connect_complete(negative_ids, material_side=-1)

    graph = builder.freeze()
    point_ids = {point: node_id for node_id, point in enumerate(graph.points)}
    return MoserMesh(
        graph=graph,
        spec=spec,
        point_ids=point_ids,
        cell_count=spec.cells_x * spec.cells_y,
        attempted_cell_chords=attempted_chords,
        conforming_cut_cells=len(cut_cells),
        rejected_interface_chords=rejected_interface_chords,
    )
''',
    'prism_geometry': '''from __future__ import annotations

from dataclasses import dataclass, field
import math

from .geometry import Triangle, LineSegment, Rectangle, euclidean_distance
from .graph import Point


@dataclass(frozen=True, slots=True)
class PrismBoundary:
    vertices: tuple[Point, Point, Point]
    faces: tuple[LineSegment, ...] = field(init=False, repr=False)
    normals: tuple[Point, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.vertices) != 3:
            raise ValueError("Supply three non-collinear prism vertices.")
        vertices = tuple(tuple(float(v) for v in p) for p in self.vertices)
        triangle = Triangle(*vertices)
        faces = triangle.edges
        inward = [f.supporting_line_toward(triangle.centroid).normal() for f in faces]
        object.__setattr__(self, 'vertices', vertices)
        object.__setattr__(self, 'faces', faces)
        object.__setattr__(self, 'normals', tuple((-x, -y) for x, y in inward))

    def face_offset(self, point, face):
        start, normal = self.faces[face].first, self.normals[face]
        return sum((point[k]-start[k])*normal[k] for k in (0, 1))

    def signed_distance(self, point):
        return max(self.face_offset(point, i) for i in range(3))

    def tags(self, point, tolerance=1e-10):
        return tuple(i for i, face in enumerate(self.faces)
                     if face.contains(point, tolerance))

    def visible_faces(self, point, tolerance=1e-10):
        return tuple(i for i in range(3) if self.face_offset(point, i) > tolerance)

    def segment_intersection_parameters(self, first, second, tolerance=1e-12):
        dx, dy = second[0]-first[0], second[1]-first[1]
        length = math.hypot(dx, dy)
        if length <= tolerance:
            return ()
        te = tolerance/length
        roots = []
        for i, face in enumerate(self.faces):
            nx, ny = self.normals[i]
            start = self.face_offset(first, i)
            slope = dx*nx+dy*ny
            if abs(slope) > 1e-14*length:
                t = -start/slope
                if -te <= t <= 1+te:
                    t = max(0.0, min(1.0, t))
                    point = (first[0]+t*dx, first[1]+t*dy)
                    if face.contains(point, 4*tolerance):
                        roots.append(t)
            elif abs(start) <= tolerance:
                for point in (face.first, face.second):
                    t = ((point[0]-first[0])*dx+(point[1]-first[1])*dy)/length**2
                    if -te <= t <= 1+te:
                        roots.append(max(0.0, min(1.0, t)))
                for t, point in ((0.0, first), (1.0, second)):
                    if face.contains(point, tolerance):
                        roots.append(t)
        unique = []
        for t in sorted(roots):
            if not unique or t-unique[-1] > max(te, 1e-13):
                unique.append(t)
        return tuple(unique)

    def chord_is_admissible(self, first, second, material_side=0, tolerance=1e-12):
        length = euclidean_distance(first, second)
        if length <= tolerance:
            return False
        te = tolerance/length
        if any(te < t < 1-te for t in self.segment_intersection_parameters(first, second, tolerance)):
            return False
        midpoint = tuple((first[k]+second[k])/2 for k in (0, 1))
        side = self.signed_distance(midpoint)
        if abs(side) <= tolerance:
            return False
        if material_side > 0 and side < -tolerance:
            return False
        if material_side < 0 and side > tolerance:
            return False
        return True

    def points_in_rectangle(self, rectangle, intervals, tolerance=1e-12):
        points = []
        for face in self.faces:
            lo, hi = 0.0, 1.0
            for start, delta, lower, upper in zip(face.first, face.vector,
                    (rectangle.xmin, rectangle.ymin), (rectangle.xmax, rectangle.ymax)):
                if abs(delta) <= tolerance:
                    if not lower-tolerance <= start <= upper+tolerance:
                        lo, hi = 1.0, 0.0
                        break
                else:
                    a, b = sorted(((lower-start)/delta, (upper-start)/delta))
                    lo, hi = max(lo, a), min(hi, b)
            if lo > hi+tolerance/face.length:
                continue
            lo, hi = max(0., min(1., lo)), max(0., min(1., hi))
            if lo > hi:
                lo = hi = (lo+hi)/2
            points.extend(face.point_at(lo+(hi-lo)*k/intervals) for k in range(intervals+1))
        return tuple(dict.fromkeys(points))
''',
    'prism_reference': '''from __future__ import annotations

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
''',
    'prism_tools': '''from dataclasses import replace
from pathlib import Path
import json
import platform

import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from .prism_geometry import PrismBoundary
from .problems.prism_transmission import PrismTransmissionConfig, run_prism_transmission, prism_transmission_summary


PRISM_STATUS_MESSAGES = {
    'same_route_class_comparison': 'Найден стационарный эталон с теми же гранями. Сравнивайте OPL, контакты и остатки Снеллиуса.',
    'boundary_minimum': 'Непрерывный минимум выбранной пары граней ушёл к вершине. Красная линия — минимум графа, не подтверждённый преломлённый луч.',
    'no_distinct_visible_face_pair': 'Нет двух разных строго видимых граней. Обычный путь A–P–Q–B с двумя преломлениями здесь недоступен; вершины и скользящие случаи исключены.',
    'no_graph_path': 'Граф не нашёл путь через допустимые грани. Проверьте h, q и геометрию; это не доказательство отсутствия физического луча.',
    'stationary_reference_not_found': 'Независимый поиск не подтвердил стационарный луч. Отсутствие всех лучей не доказано.',
    'selected_faces_differ_from_reference': 'Минимум графа и лучший найденный стационарный эталон выбрали разные пары граней.',
    'below_stationary_reference': 'Граф дешевле найденного стационарного эталона: проверьте граничный режим и численную проверку.',
    'contact_requires_detour': 'Контакты графа требуют обхода вместо прямых однородных ветвей.',
    'reference_disabled': 'Независимая проверка отключена. Путь графа рассчитан самостоятельно.',
    'computational_boundary_near': 'Путь близок к краю расчётной области: увеличьте margin для проверки.',
}


def prism_record(run, case='current'):
    record = prism_transmission_summary(run)
    record['case'] = case
    record['versions'] = dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    return record


def plot_saved_prism(record_or_path, show_candidates=False):
    record = json.loads(Path(record_or_path).read_text(encoding='utf-8')) if isinstance(record_or_path, (str, Path)) else record_or_path
    c, m, d = record['config'], record['metrics'], record['domain']
    prism = PrismBoundary(tuple(tuple(p) for p in c['vertices']))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor('#e6f1f8')
    ax.add_patch(Polygon(prism.vertices, closed=True, facecolor='#f4e1c8', edgecolor='#52565d', lw=1.6))
    if show_candidates:
        alternatives = [candidate for candidate in record['graph_candidates']
                        if tuple(candidate['faces']) != tuple(m['selected_faces'] or ())]
        for k, candidate in enumerate(alternatives):
            path = np.asarray(candidate['path'])
            ax.plot(path[:, 0], path[:, 1], color='#8c8790', lw=1, alpha=.5,
                    label='Other graph face pairs' if k == 0 else None)
    path = np.asarray(record['path'])
    if len(path):
        ax.plot(path[:, 0], path[:, 1], '.-', color='#c92c41', lw=1.8, ms=3.5, label='Moser–Dijkstra minimum', zorder=3)
    for i, ray in enumerate(record['stationary_rays']):
        points = np.asarray(ray['path'])
        ax.plot(points[:, 0], points[:, 1], '--', color='#187bb3', lw=2.1,
                alpha=1 if i == 0 else .55, label='Independent stationary ray' if i == 0 else None, zorder=4)
    for i, face in enumerate(prism.faces):
        p, normal = face.point_at(.5), prism.normals[i]
        ax.text(p[0]-.3*normal[0], p[1]-.3*normal[1], f'Face {i+1}', ha='center', va='center', fontsize=10,
                bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=2))
    for label, event in zip(('P', 'Q'), m['transitions']):
        p, normal = event['point'], prism.normals[event['face']]
        ax.plot([p[0]-.3*normal[0], p[0]+.3*normal[0]], [p[1]-.3*normal[1], p[1]+.3*normal[1]], ':', color='#555555')
        ax.plot(*p, 'o', color='#c92c41', ms=6, zorder=5)
        ax.annotate(label, p, xytext=(-16, 9) if label == 'P' else (8, -17), textcoords='offset points')
    for label, p in (('A', c['source']), ('B', c['target'])):
        ax.plot(*p, 'ko', ms=6, zorder=6)
        ax.annotate(label, p, xytext=(7, 7), textcoords='offset points', fontweight='bold')
    selection = m['selected_faces']
    faces = f'{selection[0]+1} → {selection[1]+1}' if selection else 'none'
    ax.set(xlim=(d['xmin'], d['xmax']), ylim=(d['ymin'], d['ymax']), xlabel='x', ylabel='y',
        title=f"Prism | h={c['cell_size']:g}, q={c['interior_points_per_side']} | faces: {faces}\\n{m['comparison_status']}")
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.2)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    return fig


def print_prism_report(run):
    m = run.metrics
    readable = lambda faces: tuple(i+1 for i in faces) if faces is not None else None
    print(f'Общий Moser–Dijkstra: h={run.config.cell_size:g}, q={run.config.interior_points_per_side}')
    print('Видимые грани входа / выхода:', readable(m['entry_faces']), '/', readable(m['exit_faces']))
    print('Выбранные грани входа → выхода:', readable(m['selected_faces']))
    print('Статус:', m['comparison_status'])
    print(PRISM_STATUS_MESSAGES[m['comparison_status']])
    print('OPL графа / стационарного эталона:', m['numerical_optical_path'], '/', m['continuous_optical_path'])
    print('Относительная ошибка OPL:', m['relative_optical_path_error'])
    print('Максимальная ошибка контакта:', m['maximum_contact_error'])
    print('Локальный / макроостаток Снеллиуса:', m['local_snell_max'], '/', m['macro_snell_max'])
    print('Контактов:', m['contact_count'], '| стационарных эталонов:', m['stationary_ray_count'])
    if m['near_vertex']:
        print('Контакт близок к вершине: проверьте устойчивость при изменении h и q.')
    for candidate in m['pair_checks']:
        print('Пара граней', readable(candidate['faces']), ':', candidate['status'], '| OPL:', candidate.get('opl'))


def run_prism_demo(config=PrismTransmissionConfig(), output_directory='prism_results', show_candidates=False):
    run = run_prism_transmission(config)
    record = prism_record(run)
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'current.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print_prism_report(run)
    fig = plot_saved_prism(record, show_candidates)
    fig.savefig(folder/'current.png', dpi=160)
    plt.show()
    plt.close(fig)
    return run


def run_prism_examples(output_directory='prism_results'):
    base = PrismTransmissionConfig()
    cases = [('regular', base), ('old_left_right', replace(base, source=(-5., 1.), target=(5., .3))),
        ('lower_left_target', replace(base, source=(3., 5.), target=(-3., -4.))),
        ('vertex_minimum', replace(base, source=(-5., 1.), target=(0., -3.))),
        ('same_side', replace(base, source=(-5., 1.), target=(-5., 2.))),
        ('multiple_face_pairs', replace(base, source=(-3., 6.), target=(3., -2.)))]
    folder = Path(output_directory)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name, config in cases:
        run = run_prism_transmission(config)
        record = prism_record(run, name)
        records.append(record)
        print(name, '|', run.metrics['selected_faces'], '|', run.metrics['comparison_status'], flush=True)
        fig = plot_saved_prism(record, show_candidates=True)
        fig.savefig(folder/f'prism_{name}.png', dpi=150)
        plt.close(fig)
    (folder/'prism_runs.json').write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return records
''',
    'problems': '''''',
    'problems.prism_transmission': '''from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..geometry import Rectangle, euclidean_distance
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..constraints import OrderedTwoInterfacePath, ordered_two_interface_path
from ..weights import RegionInterfaceOpticalWeight
from ..analysis import snell_law_residual, approximate_polyline_hausdorff_distance
from ..prism_geometry import PrismBoundary


@dataclass(frozen=True, slots=True)
class PrismTransmissionConfig:
    source: Point = (-4., 6.)
    target: Point = (2., -2.)
    vertices: tuple[Point, Point, Point] = ((-2., 3.-2.*math.sqrt(3.)),
                                          (0., 3.), (2., 3.-2.*math.sqrt(3.)))
    index_outside: float = 1.
    index_inside: float = 1.5
    cell_size: float = 1.
    interior_points_per_side: int = 7
    margin: float = 1.

    def __post_init__(self):
        if any(not math.isfinite(v) for p in (self.source, self.target) for v in p):
            raise ValueError('A and B coordinates must be finite.')
        if any(not math.isfinite(v) or v <= 0 for v in
               (self.index_outside, self.index_inside, self.cell_size, self.margin)):
            raise ValueError('Refractive indices, h and margin must be positive.')
        boundary = self.interface
        if min(boundary.signed_distance(p) for p in (self.source, self.target)) <= 1e-10:
            raise ValueError('A and B must lie strictly outside the prism, away from its boundary.')
        spec = MoserLatticeSpec(self.domain, self.cell_size, self.interior_points_per_side)
        if spec.cells_x*spec.cells_y*(4*spec.intervals_per_side+4)**2 > 12_000_000:
            raise ValueError('Mesh too large for the interactive example: increase h or reduce q.')

    @property
    def interface(self):
        return PrismBoundary(self.vertices)

    @property
    def domain(self):
        points = (self.source, self.target, *self.vertices)
        x, y = zip(*points)
        h, m = self.cell_size, self.margin
        return Rectangle(h*math.floor((min(x)-m)/h), h*math.ceil((max(x)+m)/h),
                         h*math.floor((min(y)-m)/h), h*math.ceil((max(y)+m)/h))


@dataclass(frozen=True, slots=True)
class PrismTransmissionRun:
    config: PrismTransmissionConfig
    mesh: MoserMesh
    solution: OrderedTwoInterfacePath | None
    selected_faces: tuple[int, int] | None
    pair_solutions: tuple[tuple[tuple[int, int], OrderedTwoInterfacePath], ...]
    references: tuple[dict, ...]
    reference_checks: tuple[dict, ...]
    metrics: dict

    @property
    def path_points(self):
        return tuple(self.mesh.graph.points[i] for i in self.solution.path) if self.solution else ()


def run_prism_transmission(config=PrismTransmissionConfig(), *, with_reference=True):
    boundary = config.interface
    spec = MoserLatticeSpec(config.domain, config.cell_size, config.interior_points_per_side)
    started = perf_counter()
    mesh = build_moser_mesh(spec, RegionInterfaceOpticalWeight(config.index_outside,
        config.index_inside, boundary), extra_points=(config.source, config.target),
        conforming_interface=boundary)
    graph = mesh.graph
    tolerance = max(1e-10, spec.boundary_point_spacing*1e-8)
    tags = [boundary.tags(p, tolerance) for p in graph.points]
    outside = frozenset(i for i, p in enumerate(graph.points)
                        if not tags[i] and boundary.signed_distance(p) > 0)
    inside = frozenset(i for i, p in enumerate(graph.points)
                       if not tags[i] and boundary.signed_distance(p) < 0)
    face_nodes = [tuple(i for i, tag in enumerate(tags) if tag == (f,)) for f in range(3)]
    entries = boundary.visible_faces(config.source)
    exits = boundary.visible_faces(config.target)
    pairs = tuple((i, j) for i in entries for j in exits if i != j)
    build_seconds = perf_counter()-started
    started = perf_counter()
    candidates, pair_checks = [], []
    for pair in pairs:
        first, second = (face_nodes[i] for i in pair)
        if not first or not second:
            pair_checks.append(dict(faces=pair, status='surface_nodes_missing'))
            continue
        try:
            solution = ordered_two_interface_path(graph, mesh.node_id(config.source),
                mesh.node_id(config.target), first, second, before_nodes=outside,
                middle_nodes=inside, after_nodes=outside)
        except RuntimeError as error:
            if str(error) not in ('No first-interface node is reachable from the start.',
                                  'No ordered entry/exit pair is reachable.'):
                raise
            pair_checks.append(dict(faces=pair, status='no_graph_path'))
            continue
        candidates.append((pair, solution))
        pair_checks.append(dict(faces=pair, status='graph_minimum_found', opl=solution.optical_path))
    chosen = min(candidates, key=lambda item: (item[1].optical_path, item[0])) if candidates else None
    pair, solution = chosen if chosen else (None, None)
    solve_seconds = perf_counter()-started
    started = perf_counter()
    references, reference_checks = (), ()
    if with_reference:
        from ..prism_reference import prism_stationary_references
        references, reference_checks = prism_stationary_references(config.source, config.target,
            boundary, config.index_outside, config.index_inside, pairs)
    reference_seconds = perf_counter()-started
    metrics = dict(architecture='shared_moser_dijkstra', constraint_policy='two_first_contacts',
        entry_faces=entries, exit_faces=exits, selected_faces=pair, pair_checks=pair_checks,
        graph_nodes=graph.node_count, graph_edges=graph.edge_count, stationary_ray_count=len(references),
        build_seconds=build_seconds, solve_seconds=solve_seconds, reference_seconds=reference_seconds,
        reference_enabled=with_reference, numerical_optical_path=None, continuous_optical_path=None,
        relative_optical_path_error=None, graph_reference_relative_gap=None,
        maximum_contact_error=None, local_snell_max=None, macro_snell_max=None,
        contact_count=0, transitions=(), near_vertex=False, glass_length=0.,
        comparison_status='no_distinct_visible_face_pair' if not pairs else 'no_graph_path')
    if solution:
        path = tuple(graph.points[i] for i in solution.path)
        contacts = [(k, tags[i]) for k, i in enumerate(solution.path) if tags[i]]
        transitions = []
        for (position, tag), n1, n2 in zip(contacts,
                (config.index_outside, config.index_inside), (config.index_inside, config.index_outside)):
            angle_i, angle_t, signed, residual = snell_law_residual(path[position-1], path[position],
                path[position+1], boundary.normals[tag[0]], n1, n2)
            transitions.append(dict(point=path[position], face=tag[0], path_index=position,
                local_snell_residual_normalized=residual/max(n1, n2), signed_residual=signed,
                incidence_deg=math.degrees(angle_i), refraction_deg=math.degrees(angle_t)))
        p, q = (graph.points[i] for i in (solution.first_surface_node, solution.second_surface_node))
        direct_path = (config.source, p, q, config.target)
        direct_ok = all(boundary.chord_is_admissible(a, b, side, tolerance)
                        for a, b, side in zip(direct_path, direct_path[1:], (1, -1, 1)))
        macro = [snell_law_residual(a, c, b, boundary.normals[f], n1, n2)[3]/max(n1, n2)
            for a, c, b, f, n1, n2 in ((config.source, p, q, pair[0], config.index_outside, config.index_inside),
                (p, q, config.target, pair[1], config.index_inside, config.index_outside))] if direct_ok else []
        best = references[0] if references else None
        same_pair = best is not None and tuple(best['faces']) == pair
        pair_check = next((c for c in reference_checks if tuple(c['faces']) == pair), None)
        gap = (solution.optical_path-best['opl'])/best['opl'] if best else None
        box = config.domain
        box_distance = min(min(x-box.xmin, box.xmax-x, y-box.ymin, box.ymax-y) for x, y in path)
        if not direct_ok: status = 'contact_requires_detour'
        elif not with_reference: status = 'reference_disabled'
        elif pair_check and pair_check['status'] == 'boundary_minimum': status = 'boundary_minimum'
        elif not best: status = 'stationary_reference_not_found'
        elif not same_pair: status = 'selected_faces_differ_from_reference'
        elif gap < -1e-7: status = 'below_stationary_reference'
        elif box_distance < .5*config.cell_size: status = 'computational_boundary_near'
        else: status = 'same_route_class_comparison'
        comparable = status == 'same_route_class_comparison'
        vertex_distance = min(euclidean_distance(c, v) for c in (p, q) for v in boundary.vertices)
        metrics.update(comparison_status=status, numerical_optical_path=solution.optical_path,
            continuous_optical_path=best['opl'] if best else None,
            reference_faces=tuple(best['faces']) if best else None,
            graph_reference_relative_gap=gap, relative_optical_path_error=gap if comparable else None,
            maximum_contact_error=max(euclidean_distance(c, r) for c, r in zip((p, q), best['path'][1:3])) if comparable else None,
            local_snell_max=max(t['local_snell_residual_normalized'] for t in transitions),
            macro_snell_max=max(macro) if macro else None,
            contact_count=len(contacts), transitions=transitions, direct_legs_admissible=direct_ok,
            min_vertex_distance=vertex_distance, near_vertex=vertex_distance < spec.boundary_point_spacing,
            near_vertex_threshold=spec.boundary_point_spacing, min_box_distance=box_distance,
            glass_length=solution.segment_optical_paths[1]/config.index_inside,
            segment_optical_paths=solution.segment_optical_paths,
            approximate_path_hausdorff=approximate_polyline_hausdorff_distance(path, best['path'],
                samples_per_segment=80) if comparable else None)
    return PrismTransmissionRun(config, mesh, solution, pair, tuple(candidates), references, reference_checks, metrics)


def prism_transmission_summary(run):
    return dict(config=asdict(run.config), domain=asdict(run.config.domain), metrics=run.metrics,
        path=run.path_points, stationary_rays=run.references, reference_checks=run.reference_checks,
        graph_candidates=[dict(faces=pair, opl=solution.optical_path,
            path=tuple(run.mesh.graph.points[i] for i in solution.path)) for pair, solution in run.pair_solutions])
''',
    'solver': '''from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import AbstractSet, Mapping

from .graph import WeightedGraph


@dataclass(frozen=True, slots=True)
class DijkstraResult:
    source: int
    distances: tuple[float, ...]
    predecessors: tuple[int | None, ...]
    settled_nodes: int
    edge_relaxations: int

    def path_to(self, target: int) -> tuple[int, ...]:
        if math.isinf(self.distances[target]):
            raise ValueError(f"Node {target} is unreachable from source {self.source}.")

        path: list[int] = []
        current: int | None = target
        while current is not None:
            path.append(current)
            if current == self.source:
                break
            current = self.predecessors[current]
        if path[-1] != self.source:
            raise RuntimeError("Dijkstra predecessor chain does not reach the source.")
        path.reverse()
        return tuple(path)


@dataclass(frozen=True, slots=True)
class MultiSourceDijkstraResult:

    initial_labels: tuple[tuple[int, float], ...]
    distances: tuple[float, ...]
    predecessors: tuple[int | None, ...]
    roots: tuple[int | None, ...]
    settled_nodes: int
    edge_relaxations: int

    @property
    def sources(self) -> tuple[int, ...]:
        return tuple(node_id for node_id, _ in self.initial_labels)

    def source_for(self, target: int) -> int:
        if math.isinf(self.distances[target]):
            raise ValueError(f"Node {target} is unreachable from every source.")
        root = self.roots[target]
        if root is None:
            raise RuntimeError("Reachable node has no multi-source root.")
        return root

    def path_to(self, target: int) -> tuple[int, ...]:

        source = self.source_for(target)
        path: list[int] = []
        current: int | None = target
        while current is not None:
            path.append(current)
            if current == source:
                break
            current = self.predecessors[current]
        if path[-1] != source:
            raise RuntimeError("Multi-source predecessor chain does not reach its root.")
        path.reverse()
        return tuple(path)


def multi_source_dijkstra(
    graph: WeightedGraph,
    initial_distances: Mapping[int, float],
    *,
    absorbing_nodes: AbstractSet[int] = frozenset(),
    allowed_nodes: AbstractSet[int] | None = None,
    edge_scale: float = 1.0,
    fixed_sources: bool = False,
) -> MultiSourceDijkstraResult:

    if not initial_distances:
        raise ValueError("Multi-source Dijkstra requires at least one source.")
    if not math.isfinite(edge_scale) or edge_scale <= 0.0:
        raise ValueError("Dijkstra edge scale must be finite and positive.")

    labels: list[tuple[int, float]] = []
    for source, raw_distance in initial_distances.items():
        if not 0 <= source < graph.node_count:
            raise IndexError(f"Source node {source} is outside the graph.")
        if allowed_nodes is not None and source not in allowed_nodes:
            raise ValueError(f"Source node {source} is outside the allowed region.")
        distance = float(raw_distance)
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("Initial distances must be finite and non-negative.")
        labels.append((source, distance))
    labels.sort()

    distances = [math.inf] * graph.node_count
    predecessors: list[int | None] = [None] * graph.node_count
    roots: list[int | None] = [None] * graph.node_count
    queue: list[tuple[float, int]] = []
    source_set = {source for source, _ in labels}
    for source, distance in labels:
        distances[source] = distance
        roots[source] = source
        heapq.heappush(queue, (distance, source))

    settled = [False] * graph.node_count
    settled_count = 0
    relaxations = 0

    while queue:
        current_distance, u = heapq.heappop(queue)
        if settled[u] or current_distance > distances[u]:
            continue
        settled[u] = True
        settled_count += 1

        if u in absorbing_nodes and u not in source_set:
            continue

        for edge in graph.adjacency[u]:
            if allowed_nodes is not None and edge.target not in allowed_nodes:
                continue
            if fixed_sources and edge.target in source_set:
                continue
            relaxations += 1
            candidate = current_distance + edge_scale * edge.weight
            if candidate < distances[edge.target]:
                distances[edge.target] = candidate
                predecessors[edge.target] = u
                roots[edge.target] = roots[u]
                heapq.heappush(queue, (candidate, edge.target))

    return MultiSourceDijkstraResult(
        initial_labels=tuple(labels),
        distances=tuple(distances),
        predecessors=tuple(predecessors),
        roots=tuple(roots),
        settled_nodes=settled_count,
        edge_relaxations=relaxations,
    )


def dijkstra(
    graph: WeightedGraph,
    source: int,
    *,
    absorbing_nodes: AbstractSet[int] = frozenset(),
    allowed_nodes: AbstractSet[int] | None = None,
    edge_scale: float = 1.0,
) -> DijkstraResult:

    result = multi_source_dijkstra(
        graph,
        {source: 0.0},
        absorbing_nodes=absorbing_nodes,
        allowed_nodes=allowed_nodes,
        edge_scale=edge_scale,
        fixed_sources=False,
    )
    return DijkstraResult(
        source=source,
        distances=result.distances,
        predecessors=result.predecessors,
        settled_nodes=result.settled_nodes,
        edge_relaxations=result.edge_relaxations,
    )
''',
    'weights': '''from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol

from .geometry import Circle, OrientedLine, euclidean_distance
from .graph import Point


class EdgeWeight(Protocol):
    def __call__(self, first: Point, second: Point) -> float: ...


@dataclass(frozen=True, slots=True)
class UniformOpticalWeight:

    refractive_index: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.refractive_index) or self.refractive_index <= 0.0:
            raise ValueError("Refractive index must be finite and positive.")

    def __call__(self, first: Point, second: Point) -> float:
        return self.refractive_index * euclidean_distance(first, second)


@dataclass(frozen=True, slots=True)
class HorizontalInterfaceOpticalWeight:

    index_above: float
    index_below: float
    interface_y: float = 0.0
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_above, "index_above"),
            (self.index_below, "index_below"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.interface_y):
            raise ValueError("Interface coordinate must be finite.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    @property
    def interface_index(self) -> float:
        return 0.5 * (self.index_above + self.index_below)

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        first_offset = first[1] - self.interface_y
        second_offset = second[1] - self.interface_y
        first_on = abs(first_offset) <= self.tolerance
        second_on = abs(second_offset) <= self.tolerance

        if first_on and second_on:
            return self.interface_index * length
        if first_offset >= -self.tolerance and second_offset >= -self.tolerance:
            return self.index_above * length
        if first_offset <= self.tolerance and second_offset <= self.tolerance:
            return self.index_below * length

        parameter = -first_offset / (second_offset - first_offset)
        if not 0.0 < parameter < 1.0:
            raise RuntimeError("A transverse interface crossing was not bracketed.")
        first_length = parameter * length
        second_length = (1.0 - parameter) * length
        first_index = self.index_above if first_offset > 0.0 else self.index_below
        second_index = self.index_above if second_offset > 0.0 else self.index_below
        return first_index * first_length + second_index * second_length


@dataclass(frozen=True, slots=True)
class LineInterfaceOpticalWeight:

    index_positive: float
    index_negative: float
    interface: OrientedLine
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_positive, "index_positive"),
            (self.index_negative, "index_negative"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    @property
    def interface_index(self) -> float:
        return 0.5 * (self.index_positive + self.index_negative)

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        first_offset = self.interface.signed_distance(first)
        second_offset = self.interface.signed_distance(second)
        first_on = abs(first_offset) <= self.tolerance
        second_on = abs(second_offset) <= self.tolerance

        if first_on and second_on:
            return self.interface_index * length
        if first_offset >= -self.tolerance and second_offset >= -self.tolerance:
            return self.index_positive * length
        if first_offset <= self.tolerance and second_offset <= self.tolerance:
            return self.index_negative * length

        parameter = -first_offset / (second_offset - first_offset)
        if not 0.0 < parameter < 1.0:
            raise RuntimeError("A transverse line-interface crossing was not bracketed.")
        first_length = parameter * length
        second_length = (1.0 - parameter) * length
        first_index = (
            self.index_positive if first_offset > 0.0 else self.index_negative
        )
        second_index = (
            self.index_positive if second_offset > 0.0 else self.index_negative
        )
        return first_index * first_length + second_index * second_length


class ClosedRegionBoundary(Protocol):
    def signed_distance(self, point: Point) -> float: ...

    def segment_intersection_parameters(
        self, first: Point, second: Point, tolerance: float,
    ) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class RegionInterfaceOpticalWeight:

    index_outside: float
    index_inside: float
    interface: ClosedRegionBoundary
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_outside, "index_outside"),
            (self.index_inside, "index_inside"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        roots = self.interface.segment_intersection_parameters(
            first,
            second,
            tolerance=self.tolerance,
        )
        parameter_tolerance = self.tolerance / length
        interior_roots = tuple(
            root
            for root in roots
            if parameter_tolerance < root < 1.0 - parameter_tolerance
        )
        boundaries = (0.0, *interior_roots, 1.0)
        optical_length = 0.0
        for lower, upper in zip(boundaries, boundaries[1:]):
            if upper - lower <= parameter_tolerance:
                continue
            midpoint = 0.5 * (lower + upper)
            point = (
                first[0] + midpoint * (second[0] - first[0]),
                first[1] + midpoint * (second[1] - first[1]),
            )
            index = (
                self.index_outside
                if self.interface.signed_distance(point) >= 0.0
                else self.index_inside
            )
            optical_length += index * (upper - lower) * length
        return optical_length


class CircleInterfaceOpticalWeight(RegionInterfaceOpticalWeight):
    pass


@dataclass(frozen=True, slots=True)
class GaussLegendreOpticalWeight:

    refractive_index: Callable[[float, float], float]

    _nodes = (
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    )
    _weights = (
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    )

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        total = 0.0
        for node, quadrature_weight in zip(self._nodes, self._weights):
            parameter = 0.5 * (node + 1.0)
            x = first[0] + parameter * (second[0] - first[0])
            y = first[1] + parameter * (second[1] - first[1])
            index = float(self.refractive_index(x, y))
            if not math.isfinite(index) or index <= 0.0:
                raise ValueError("Refractive-index field must remain finite and positive.")
            total += quadrature_weight * index
        return 0.5 * length * total
''',
}
_PACKAGES = ('', 'problems')

import importlib.abc as _import_abc
import importlib.util as _import_util
import importlib as _importlib
import linecache as _linecache
import sys as _sys

class _EmbeddedFermat(_import_abc.MetaPathFinder, _import_abc.Loader):
    def __init__(self, prefix, sources, packages):
        self.prefix, self.sources, self.packages = prefix, sources, packages

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.prefix:
            key = ''
        elif fullname.startswith(self.prefix + '.'):
            key = fullname[len(self.prefix)+1:]
        else:
            return None
        if key not in self.sources:
            return None
        return _import_util.spec_from_loader(fullname, self, is_package=key in self.packages)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        key = module.__name__[len(self.prefix):].lstrip('.')
        source = self.sources[key]
        filename = '<embedded/' + module.__name__.replace('.', '/') + '.py>'
        module.__file__ = filename
        _linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, 'exec'), module.__dict__)

for _key in list(_sys.modules):
    if _key == _BUNDLE_NAME or _key.startswith(_BUNDLE_NAME + '.'):
        del _sys.modules[_key]
_sys.meta_path[:] = [finder for finder in _sys.meta_path
                    if getattr(finder, 'prefix', None) != _BUNDLE_NAME]
_finder = _EmbeddedFermat(_BUNDLE_NAME, _SOURCES, _PACKAGES)
_sys.meta_path.insert(0, _finder)
_api = _importlib.import_module(_BUNDLE_NAME + '.api')
_geometry = _importlib.import_module(_BUNDLE_NAME + '.geometry')


import math
import matplotlib.pyplot as plt

_arguments = dict(parameters)
if 'domain' in _arguments:
    _arguments['domain'] = _geometry.Rectangle(*_arguments['domain'])
config = _api.make_config(CASE, h=h, q=q, **_arguments)
result = _api.run_case(CASE, config)
record = _api.case_record(CASE, result)
metrics = record['metrics']
path = result.path_points

print(f'{CASE}: h={h:g}, q={q}')
print('Статус:', metrics.get('comparison_status', 'analytic_benchmark'))
for label, keys in [
    ('OPL графа', ('numerical_optical_path',)),
    ('OPL эталона', ('continuous_optical_path','analytic_optical_path')),
    ('Относительная ошибка OPL', ('relative_optical_path_error',)),
    ('Ошибка контакта', ('maximum_contact_error','contact_error')),
    ('Локальный остаток Снеллиуса', ('local_snell_max','local_snell_residual_normalized')),
    ('Макроостаток Снеллиуса', ('macro_snell_max','macro_snell_residual_normalized')),
    ('Локальная ошибка отражения, град.', ('local_angle_residual_deg',)),
    ('Число узлов', ('staged_graph_nodes','graph_nodes')),
    ('Число рёбер', ('staged_graph_edges','graph_edges')),
]:
    for key in keys:
        if key in metrics:
            value = metrics[key]
            text = 'неприменимо / нет эталона' if value is None else f'{value:.10g}'
            print(f'{label}: {text}')
            break
if CASE == 'sphere':
    for side in ('entry','exit'):
        print(side, 'контакт:', metrics[side]['contact'],
              '| локальный остаток:', metrics[side]['local_snell_residual_normalized'])
    print('Стационарных лучей найдено:', metrics['stationary_ray_count'])
    print('Разность OPL графа и эталона:', metrics['graph_reference_opl_difference'])


if CASE == 'sphere':
    figures = plot_sphere_notebook(result, show_graph_candidates=SHOW_GRAPH_CANDIDATES)
else:
    figures = _api.plot_case(CASE, result)
plt.show()


if SAVE_RESULTS:
    _api.save_case(CASE, result, OUTPUT_FOLDER, figures)
    print('Результаты сохранены:', OUTPUT_FOLDER)

