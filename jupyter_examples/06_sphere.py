CASE = 'sphere'
h = 0.5
q = 7

parameters = {'source': (-3.0, 1.0),
 'target': (3.0, -2.0),
 'center': (0.0, 0.0),
 'radius': 2.0,
 'index_outside': 1.0,
 'index_inside': 1.5,
 'margin': 1.0,
 'reference_samples': 4097}

SAVE_RESULTS = False
OUTPUT_FOLDER = "results_sphere"
SHOW_GRAPH_CANDIDATES = False


_BUNDLE_NAME = "_fermat_jupyter_v0132_sphere"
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
    'problems': '''''',
    'problems.sphere_transmission': '''from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..graph import Point, WeightedGraph
from ..geometry import Circle, Rectangle, euclidean_distance
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import CircleInterfaceOpticalWeight
from ..constraints import OrderedTwoInterfacePath, duplicate_contact_states, ordered_two_interface_path
from ..analysis import snell_law_residual, approximate_polyline_hausdorff_distance
from ..sphere_reference import SphereRay, sphere_transmission_rays


@dataclass(frozen=True, slots=True)
class SphereTransmissionConfig:
    source: Point = (-4.0, 1.0)
    target: Point = (4.0, 0.0)
    center: Point = (0.0, 0.0)
    radius: float = 2.0
    index_outside: float = 1.0
    index_inside: float = 1.5
    cell_size: float = 0.5
    interior_points_per_side: int = 7
    margin: float = 1.0
    reference_samples: int = 4097

    def __post_init__(self):
        if any(not math.isfinite(v) for point in (self.source, self.target, self.center) for v in point):
            raise ValueError("Coordinates must be finite.")
        if any(not math.isfinite(v) or v <= 0 for v in
               (self.radius, self.index_outside, self.index_inside, self.cell_size, self.margin)):
            raise ValueError("R, refractive indices, h and margin must be positive.")
        if self.interface.signed_distance(self.source) <= 0 or self.interface.signed_distance(self.target) <= 0:
            raise ValueError("A and B must both lie strictly outside the circle.")
        if self.reference_samples < 65 or int(self.reference_samples) != self.reference_samples:
            raise ValueError("reference_samples must be an integer >= 65.")
        MoserLatticeSpec(self.domain, self.cell_size, self.interior_points_per_side)

    @property
    def interface(self):
        return Circle(self.center, self.radius)

    @property
    def domain(self):
        a, b, c, r, m, h = self.source, self.target, self.center, self.radius, self.margin, self.cell_size
        return Rectangle(h * math.floor((min(a[0], b[0], c[0] - r) - m) / h),
                         h * math.ceil((max(a[0], b[0], c[0] + r) + m) / h),
                         h * math.floor((min(a[1], b[1], c[1] - r) - m) / h),
                         h * math.ceil((max(a[1], b[1], c[1] + r) + m) / h))


@dataclass(frozen=True, slots=True)
class SphereTransmissionRun:
    config: SphereTransmissionConfig
    mesh: MoserMesh
    graph: WeightedGraph
    entry_nodes: tuple[int, ...]
    exit_nodes: tuple[int, ...]
    solution: OrderedTwoInterfacePath
    references: tuple[SphereRay, ...]
    metrics: dict

    @property
    def path_points(self):
        return tuple(self.graph.points[u] for u in self.solution.path)


def run_sphere_transmission(config=SphereTransmissionConfig()):
    circle = config.interface
    start = perf_counter()
    spec = MoserLatticeSpec(config.domain, config.cell_size, config.interior_points_per_side)
    mesh = build_moser_mesh(spec, CircleInterfaceOpticalWeight(
        config.index_outside, config.index_inside, circle),
        extra_points=(config.source, config.target), conforming_interface=circle)
    tolerance = max(1e-10, spec.boundary_point_spacing * 1e-8)
    surface = circle.node_ids(mesh.graph.points, tolerance=tolerance)
    graph, exit_copies = duplicate_contact_states(mesh.graph, surface)
    surface_set = frozenset(surface)
    outside = frozenset(u for u, p in enumerate(mesh.graph.points)
                        if u not in surface_set and circle.signed_distance(p) > 0)
    inside = frozenset(u for u, p in enumerate(mesh.graph.points)
                       if u not in surface_set and circle.signed_distance(p) < 0)
    entries = tuple(u for u in surface if circle.outside_chord_is_admissible(config.source, graph.points[u]))
    exits = tuple(exit_copies[u] for u in surface if circle.outside_chord_is_admissible(config.target, graph.points[u]))
    build_seconds = perf_counter() - start
    start = perf_counter()
    solution = ordered_two_interface_path(
        graph, mesh.node_id(config.source), mesh.node_id(config.target), entries, exits,
        before_nodes=outside, middle_nodes=inside, after_nodes=outside,
    )
    solve_seconds = perf_counter() - start
    start = perf_counter()
    references = sphere_transmission_rays(config.source, config.target, circle,
        config.index_outside, config.index_inside, samples=config.reference_samples)
    reference_seconds = perf_counter() - start
    p, q = graph.points[solution.first_surface_node], graph.points[solution.second_surface_node]
    best = references[0] if references else None
    gap = solution.optical_path - best.optical_path if best else None
    degenerate = euclidean_distance(p, q) <= 1e-8 * config.radius
    if degenerate:
        status = "degenerate_graph_traversal"
    elif not best:
        status = "no_stationary_ray_found"
    elif gap < -1e-9 * max(1, best.optical_path):
        status = "graph_cost_below_stationary_reference"
    else:
        status = "reference_available"
    comparable = status == "reference_available"
    segments = tuple(tuple(graph.points[u] for u in path) for path in solution.segment_paths)
    def contact_metrics(before, contact, after, previous, following, n1, n2):
        macro = snell_law_residual(before, contact, after, circle.normal(contact), n1, n2) if not degenerate else None
        local = snell_law_residual(previous, contact, following, circle.normal(contact), n1, n2)
        return {
            "contact": contact,
            "macro_incidence_deg": math.degrees(macro[0]) if macro else None,
            "macro_refraction_deg": math.degrees(macro[1]) if macro else None,
            "macro_snell_residual_normalized": macro[3] / max(n1, n2) if macro else None,
            "local_incidence_deg": math.degrees(local[0]),
            "local_refraction_deg": math.degrees(local[1]),
            "local_snell_residual_normalized": local[3] / max(n1, n2),
        }
    entry_metrics = contact_metrics(config.source, p, q, segments[0][-2], segments[1][1], config.index_outside, config.index_inside)
    exit_metrics = contact_metrics(p, q, config.target, segments[1][-2], segments[2][1], config.index_inside, config.index_outside)
    path = tuple(graph.points[u] for u in solution.path)
    counts = sum(u in set(entries) for u in solution.path), sum(u in set(exits) for u in solution.path)
    metrics = {
        "comparison_status": status,
        "reference_method": "independent scalar shooting; numerical search, not completeness proof",
        "stationary_ray_count": len(references),
        "reference_samples": config.reference_samples,
        "entry": entry_metrics, "exit": exit_metrics,
        "numerical_optical_path": solution.optical_path,
        "segment_optical_paths": solution.segment_optical_paths,
        "continuous_optical_path": best.optical_path if best else None,
        "continuous_entry": best.entry if best else None,
        "continuous_exit": best.exit if best else None,
        "reference_stationarity_residual": best.stationarity_residual if best else None,
        "graph_reference_opl_difference": gap,
        "relative_optical_path_error": gap / best.optical_path if comparable else None,
        "entry_contact_error": euclidean_distance(p, best.entry) if comparable else None,
        "exit_contact_error": euclidean_distance(q, best.exit) if comparable else None,
        "approximate_path_hausdorff": approximate_polyline_hausdorff_distance(
            path, (config.source, best.entry, best.exit, config.target), samples_per_segment=60) if comparable else None,
        "entry_contact_count": counts[0], "exit_contact_count": counts[1],
        "distinct_contacts": not degenerate,
        "base_graph_nodes": mesh.graph.node_count, "base_graph_edges": mesh.graph.edge_count,
        "staged_graph_nodes": graph.node_count, "staged_graph_edges": graph.edge_count,
        "surface_nodes": len(surface), "entry_candidates": len(entries), "exit_candidates": len(exits),
        "build_seconds": build_seconds, "solve_seconds": solve_seconds, "reference_seconds": reference_seconds,
    }
    return SphereTransmissionRun(config, mesh, graph, entries, exits, solution, references, metrics)


SPHERE_STATUS_MESSAGES = {
    "reference_available": "Стационарный эталон найден. Сравниваем его с путём графа.",
    "no_stationary_ray_found": "Численный поиск не нашёл стационарного луча с двумя преломлениями. Увеличь reference_samples для проверки.",
    "graph_cost_below_stationary_reference": "Путь графа дешевле найденных стационарных лучей. Ошибки луча неприменимы; нужно проверить граничный режим и полноту поиска эталона.",
    "degenerate_graph_traversal": "Контакты графа практически совпали. Это вырожденный обход, а не прохождение сквозь круг.",
}


def plot_sphere_transmission(run, show=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle as CirclePatch
    cfg, m = run.config, run.metrics
    p, q = m['entry']['contact'], m['exit']['contact']
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor('#deebf7')
    ax.add_patch(CirclePatch(cfg.center, cfg.radius, facecolor='#fee6ce', edgecolor='black', alpha=0.8))
    ax.plot(*zip(*run.path_points), '-o', color='#d62728', lw=2, ms=2, label='Moser-Dijkstra graph path')
    for i, ray in enumerate(run.references):
        ax.plot(*zip(cfg.source, ray.entry, ray.exit, cfg.target), '--', color='#377eb8',
                lw=2, alpha=1 if i == 0 else 0.45, zorder=5,
                label='stationary transmitted ray(s)' if i == 0 else None)
    for label, point, offset in [('A', cfg.source, (-12, 10)), ('B', cfg.target, (8, -14)),
                                 ('P_h', p, (-26, 10)), ('Q_h', q, (8, 10))]:
        ax.scatter(*point, s=45, color='black', zorder=6)
        ax.annotate(label, point, xytext=offset, textcoords='offset points')
    for point in (p, q):
        nx, ny = cfg.interface.normal(point)
        s = 0.3 * cfg.radius
        ax.plot([point[0]-s*nx, point[0]+s*nx], [point[1]-s*ny, point[1]+s*ny], ':', color='0.4')
    d = cfg.domain
    ax.set(xlim=(d.xmin,d.xmax), ylim=(d.ymin,d.ymax), xlabel='x', ylabel='y', aspect='equal',
           title=f"Circle traversal | h={cfg.cell_size:g}, q={cfg.interior_points_per_side}\\n{m['comparison_status'].replace('_',' ')}")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    if show: plt.show()
    else: plt.close(fig)
    return fig


def sphere_summary(run):
    return {"config": asdict(run.config), "domain": asdict(run.config.domain),
            "metrics": run.metrics, "stationary_rays": [asdict(ray) for ray in run.references]}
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
    'sphere_reference': '''from dataclasses import dataclass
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


def plot_sphere_notebook(run, *, show_graph_candidates=False):

    import math
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    c = run.config
    center = np.asarray(c.center, dtype=float)
    a, b = np.asarray(c.source), np.asarray(c.target)
    entry = np.asarray(run.metrics['entry']['contact'])
    exit_point = np.asarray(run.metrics['exit']['contact'])
    red, blue = '#c52e43', '#267eb0'
    fig_path, ax = plt.subplots(figsize=(9, 7))
    ax.add_patch(Circle(center, c.radius, facecolor='#f5e5cd', edgecolor='#555'))
    for i, ray in enumerate(run.references, 1):
        path = np.asarray([a, ray.entry, ray.exit, b])
        ax.plot(*path.T, '--', color=blue, alpha=max(.4, 1-.2*(i-1)),
                lw=2, label=f'Stationary ray {i}: L={ray.optical_path:.6f}')
        midpoint = (np.asarray(ray.entry)+np.asarray(ray.exit))/2
        ax.annotate(str(i), midpoint, xytext=(5, 7), textcoords='offset points', color=blue)
    path = np.asarray(run.path_points)
    ax.plot(*path.T, 'o-', color=red, lw=1.9, ms=3, label='Actual Moser-Dijkstra path', zorder=5)
    for label, point in [('A', a), ('B', b), ('$P_h$', entry), ('$Q_h$', exit_point)]:
        ax.scatter(*point, color='black', s=26, zorder=7)
        ax.annotate(label, point, xytext=(6, 8), textcoords='offset points')
    for point in (entry, exit_point):
        normal = (point-center)/c.radius
        ax.plot(*np.array([point-.3*c.radius*normal, point+.3*c.radius*normal]).T,
                ':', color='#555', lw=1)
    d = c.domain
    ax.set(xlabel='x', ylabel='y', aspect='equal', xlim=(d.xmin,d.xmax),
           ylim=(d.ymin,d.ymax), title=f'Two circle contacts | h={c.cell_size:g}, q={c.interior_points_per_side}')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=.2)
    fig_path.tight_layout()

    alpha = math.atan2(a[1]-center[1], a[0]-center[0])
    beta = math.atan2(b[1]-center[1], b[0]-center[0])
    width_a = math.acos(c.radius/np.linalg.norm(a-center))
    width_b = math.acos(c.radius/np.linalg.norm(b-center))
    ph, ps = np.meshgrid(np.linspace(-width_a,width_a,321),
                         np.linspace(-width_b,width_b,321), indexing='ij')
    p = center+c.radius*np.stack([np.cos(ph+alpha), np.sin(ph+alpha)], axis=-1)
    q = center+c.radius*np.stack([np.cos(ps+beta), np.sin(ps+beta)], axis=-1)
    first, middle, last = p-a, q-p, b-q
    l1, li, l3 = [np.linalg.norm(v,axis=-1) for v in (first,middle,last)]
    valid = li > 1e-10*c.radius
    cost = np.where(valid, c.index_outside*(l1+l3)+c.index_inside*li, np.nan)
    s1 = first/l1[...,None]
    si = np.divide(middle, li[...,None], out=np.full_like(middle,np.nan), where=valid[...,None])
    s3 = last/l3[...,None]
    tp = np.stack([-np.sin(ph+alpha), np.cos(ph+alpha)],axis=-1)
    tq = np.stack([-np.sin(ps+beta), np.cos(ps+beta)],axis=-1)
    gp = c.radius*np.sum((c.index_outside*s1-c.index_inside*si)*tp,axis=-1)
    gq = c.radius*np.sum((c.index_inside*si-c.index_outside*s3)*tq,axis=-1)
    x, y = np.degrees(ph), np.degrees(ps)

    def relative(point, origin):
        angle = math.atan2(point[1]-center[1],point[0]-center[0])-origin
        return math.degrees(math.atan2(math.sin(angle),math.cos(angle)))

    xg, yg = relative(entry,alpha), relative(exit_point,beta)
    straight_cost = c.index_outside*(np.linalg.norm(entry-a)+np.linalg.norm(b-exit_point))+c.index_inside*np.linalg.norm(exit_point-entry)
    candidates = []
    for sample in run.solution.second_surface_functional:
        p0, q0 = [run.graph.points[node] for node in (sample.first_surface_node,sample.second_surface_node)]
        candidates.append((relative(p0,alpha),relative(q0,beta),sample.value))
    candidates = np.asarray(candidates)

    fig_map, ax = plt.subplots(figsize=(9.5,7))
    colored = ax.pcolormesh(x,y,cost,shading='auto',cmap='viridis',rasterized=True)
    fig_map.colorbar(colored,ax=ax,label='Straight-branch optical length L(phi, psi)')
    for gradient, color, style, label in [
        (gp,'#ffed6a','-',r'$\partial L/\partial\phi=0$'),
        (gq,'#f49ac6','--',r'$\partial L/\partial\psi=0$')]:
        if np.nanmin(gradient) < 0 < np.nanmax(gradient):
            ax.contour(x,y,gradient,levels=[0],colors=[color],linestyles=[style],linewidths=1.8)
            ax.plot([],[],color=color,ls=style,lw=1.8,label=label)
    if show_graph_candidates:
        ax.scatter(candidates[:,0],candidates[:,1],s=10,color=red,alpha=.65,
                   label='Best graph entry for each exit')
    for i, ray in enumerate(run.references,1):
        xr, yr = relative(ray.entry,alpha), relative(ray.exit,beta)
        ax.scatter(xr,yr,marker='X',s=85,color='white',edgecolor='black',zorder=6,
                   label='Stationary pairs' if i==1 else None)
        offset = (7,-14) if yr > .8*math.degrees(width_b) else (7,7)
        ax.annotate(str(i),(xr,yr),xytext=offset,textcoords='offset points',color='white')
    ax.scatter(xg,yg,marker='*',s=240,color=red,edgecolor='white',zorder=8,clip_on=False,
               label='Contacts chosen by Dijkstra')
    ax.set(xlabel='Entry coordinate relative to CA (degrees)',
           ylabel='Exit coordinate relative to CB (degrees)',
           title='Full two-variable cost: both derivatives must vanish')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,fontsize=8)
    fig_map.subplots_adjust(bottom=.26,top=.91,left=.1,right=.96)

    fig_surface = plt.figure(figsize=(10,7.5))
    ax3 = fig_surface.add_subplot(111,projection='3d')
    ax3.plot_surface(x[::5,::5],y[::5,::5],cost[::5,::5],cmap='viridis',alpha=.65,linewidth=0)
    if show_graph_candidates:
        ax3.scatter(candidates[:,0],candidates[:,1],candidates[:,2],s=7,color=red,
                    depthshade=False,label='Graph costs (best entry for each exit)')
    for i,ray in enumerate(run.references,1):
        ax3.scatter(relative(ray.entry,alpha),relative(ray.exit,beta),ray.optical_path,
                    marker='x',color='black',s=70,depthshade=False,
                    label='Stationary rays' if i==1 else None)
    ax3.scatter(xg,yg,straight_cost,marker='s',s=50,color='#6c1740',depthshade=False,
                label='Straight cost at chosen graph contacts')
    ax3.scatter(xg,yg,run.metrics['numerical_optical_path'],marker='*',s=160,color=red,
                depthshade=False,label='Actual Dijkstra cost')
    ax3.set(xlabel='Entry coordinate (degrees)',ylabel='Exit coordinate (degrees)',
            zlabel='L',title='Continuous cost surface and actual graph costs')
    ax3.view_init(elev=27,azim=-132)
    ax3.legend(loc='upper left',fontsize=8)
    ax3.zaxis.labelpad=2
    fig_surface.subplots_adjust(left=.12,right=.94,bottom=.16,top=.91)
    print(f'Прямые ветви при контактах графа: {straight_cost:.9f}')
    print(f'Настоящая стоимость ломаной графа: {run.metrics["numerical_optical_path"]:.9f}')
    print('Координаты на карте задают положения контактов, а не углы падения.')
    return [fig_path,fig_map,fig_surface]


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

