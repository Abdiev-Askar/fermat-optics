from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

from ..analysis import approximate_polyline_hausdorff_distance, snell_law_residual
from ..constraints import OneTouchPath, one_touch_surface_path
from ..geometry import (
    Circle,
    Rectangle,
    continuous_circle_refraction_points,
    euclidean_distance,
)
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import CircleInterfaceOpticalWeight
from .flat_refraction import FlatRefractionMetrics


CIRCLE_STATUS_MESSAGES = {
    "no_stationary_ray": "На видимой дуге луч с одним преломлением не найден. Красная линия — только путь графа.",
    "outside_branch_not_visible": "Эталонные лучи найдены, но путь графа обходит границу; сравнение как обычных лучей неприменимо.",
    "graph_cost_below_stationary_reference": "Путь графа дешевле стационарного эталона: разные классы путей. Ошибки луча не вычисляются.",
    "reference_available": "Стационарный эталон найден. Точность пути графа оценивается по метрикам.",
}


@dataclass(frozen=True, slots=True)
class CurvedRefractionMetrics(FlatRefractionMetrics):

    continuous_contact: Point | None
    contact_error: float | None
    continuous_optical_path: float | None
    signed_optical_path_error: float | None
    relative_optical_path_error: float | None
    exact_incidence_deg: float | None
    exact_refraction_deg: float | None
    macro_incidence_deg: float | None
    macro_refraction_deg: float | None
    macro_incidence_error_deg: float | None
    macro_refraction_error_deg: float | None
    macro_snell_residual: float | None
    macro_snell_residual_normalized: float | None
    local_incidence_error_deg: float | None
    local_refraction_error_deg: float | None
    approximate_path_hausdorff: float | None
    stationary_contacts: tuple[Point, ...] = ()
    stationary_ray_count: int = 0
    comparison_status: str = "no_stationary_ray"
    numerical_contact_visible: bool = False
    graph_reference_opl_difference: float | None = None


@dataclass(frozen=True, slots=True)
class CurvedRefractionConfig:

    source: Point = (-5.0, 1.5)
    target: Point = (0.9, -0.7)
    circle_center: Point = (0.2, -0.1)
    circle_radius: float = 2.35
    domain: Rectangle = Rectangle(-6.0, 6.0, -5.0, 5.0)
    cell_size: float = 1.0
    interior_points_per_side: int = 7
    index_outside: float = 1.0
    index_inside: float = 1.5

    def __post_init__(self) -> None:
        MoserLatticeSpec(
            domain=self.domain,
            cell_size=self.cell_size,
            interior_points_per_side=self.interior_points_per_side,
        )
        for value, name in (
            (self.index_outside, "index_outside"),
            (self.index_inside, "index_inside"),
            (self.circle_radius, "circle_radius"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not all(math.isfinite(value) for value in self.circle_center):
            raise ValueError("Circle center coordinates must be finite.")
        if not self.domain.contains(self.source) or not self.domain.contains(self.target):
            raise ValueError("Source and target must lie inside the computational domain.")

        circle = self.interface
        if circle.signed_distance(self.source) * circle.signed_distance(self.target) >= 0.0:
            raise ValueError("Source and target must lie strictly on opposite circle sides.")
        if not (
            self.domain.xmin < self.circle_center[0] - self.circle_radius
            and self.circle_center[0] + self.circle_radius < self.domain.xmax
            and self.domain.ymin < self.circle_center[1] - self.circle_radius
            and self.circle_center[1] + self.circle_radius < self.domain.ymax
        ):
            raise ValueError("The circular interface must lie strictly inside the domain.")

    @property
    def interface(self) -> Circle:
        return Circle(self.circle_center, self.circle_radius)

    @property
    def source_index(self) -> float:
        return (
            self.index_outside
            if self.interface.signed_distance(self.source) > 0.0
            else self.index_inside
        )

    @property
    def target_index(self) -> float:
        return (
            self.index_outside
            if self.interface.signed_distance(self.target) > 0.0
            else self.index_inside
        )


@dataclass(frozen=True, slots=True)
class CurvedRefractionRun:
    config: CurvedRefractionConfig
    mesh: MoserMesh
    interface_nodes: tuple[int, ...]
    solution: OneTouchPath
    metrics: CurvedRefractionMetrics

    @property
    def path_points(self) -> tuple[Point, ...]:
        return tuple(self.mesh.graph.points[node_id] for node_id in self.solution.path)

    @property
    def status_message(self) -> str:
        return CIRCLE_STATUS_MESSAGES[self.metrics.comparison_status]


def run_curved_refraction(
    config: CurvedRefractionConfig = CurvedRefractionConfig(),
) -> CurvedRefractionRun:

    spec = MoserLatticeSpec(
        domain=config.domain,
        cell_size=config.cell_size,
        interior_points_per_side=config.interior_points_per_side,
    )
    interface = config.interface
    weight = CircleInterfaceOpticalWeight(
        index_outside=config.index_outside,
        index_inside=config.index_inside,
        interface=interface,
    )

    build_start = perf_counter()
    mesh = build_moser_mesh(
        spec,
        weight,
        extra_points=(config.source, config.target),
        conforming_interface=interface,
    )
    build_seconds = perf_counter() - build_start

    surface_tolerance = max(1e-11, spec.boundary_point_spacing * 1e-9)
    interface_nodes = interface.node_ids(
        mesh.graph.points,
        tolerance=surface_tolerance,
    )
    source_id = mesh.node_id(config.source)
    target_id = mesh.node_id(config.target)

    solve_start = perf_counter()
    solution = one_touch_surface_path(
        mesh.graph,
        source_id,
        target_id,
        interface_nodes,
    )
    solve_seconds = perf_counter() - solve_start

    numerical_contact = mesh.graph.points[solution.surface_node]
    stationary_contacts = continuous_circle_refraction_points(
        config.source,
        config.target,
        interface,
        config.source_index,
        config.target_index,
    )
    continuous_contact = stationary_contacts[0] if stationary_contacts else None
    continuous_optical_path = (
        config.source_index * euclidean_distance(config.source, continuous_contact)
        + config.target_index * euclidean_distance(continuous_contact, config.target)
    ) if continuous_contact is not None else None
    gap = (solution.optical_path - continuous_optical_path
           if continuous_optical_path is not None else None)
    outside_endpoint = (config.source if interface.signed_distance(config.source) > 0.0
                        else config.target)
    numerical_visible = interface.outside_chord_is_admissible(
        outside_endpoint, numerical_contact,
    )
    if not stationary_contacts:
        comparison_status = "no_stationary_ray"
    elif not numerical_visible:
        comparison_status = "outside_branch_not_visible"
    elif gap < -1e-10 * max(1.0, continuous_optical_path):
        comparison_status = "graph_cost_below_stationary_reference"
    else:
        comparison_status = "reference_available"
    comparable = comparison_status == "reference_available"
    signed_error = gap if comparable else None

    exact_i = exact_t = None
    if continuous_contact is not None:
        exact_i, exact_t, _, _ = snell_law_residual(
            config.source, continuous_contact, config.target,
            interface.normal(continuous_contact), config.source_index, config.target_index,
        )
    macro_i, macro_t, _, macro_residual = snell_law_residual(
        config.source,
        numerical_contact,
        config.target,
        interface.normal(numerical_contact),
        config.source_index,
        config.target_index,
    )

    contact_index = solution.path.index(solution.surface_node)
    if contact_index == 0 or contact_index == len(solution.path) - 1:
        raise RuntimeError("Refraction contact cannot be a path endpoint.")
    previous_point = mesh.graph.points[solution.path[contact_index - 1]]
    next_point = mesh.graph.points[solution.path[contact_index + 1]]
    local_i, local_t, _, local_residual = snell_law_residual(
        previous_point,
        numerical_contact,
        next_point,
        interface.normal(numerical_contact),
        config.source_index,
        config.target_index,
    )

    path_points = tuple(mesh.graph.points[node_id] for node_id in solution.path)
    hausdorff = None
    if comparable:
        hausdorff = approximate_polyline_hausdorff_distance(
            path_points, (config.source, continuous_contact, config.target),
            samples_per_segment=60,
        )
    interface_set = set(interface_nodes)
    contact_count = sum(node_id in interface_set for node_id in solution.path)
    residual_scale = max(config.source_index, config.target_index)

    metrics = CurvedRefractionMetrics(
        numerical_contact=numerical_contact,
        continuous_contact=continuous_contact,
        contact_error=(euclidean_distance(numerical_contact, continuous_contact)
                       if comparable else None),
        numerical_optical_path=solution.optical_path,
        continuous_optical_path=continuous_optical_path,
        signed_optical_path_error=signed_error,
        relative_optical_path_error=(signed_error / continuous_optical_path
                                    if comparable else None),
        exact_incidence_deg=math.degrees(exact_i) if exact_i is not None else None,
        exact_refraction_deg=math.degrees(exact_t) if exact_t is not None else None,
        macro_incidence_deg=math.degrees(macro_i) if numerical_visible else None,
        macro_refraction_deg=math.degrees(macro_t) if numerical_visible else None,
        macro_incidence_error_deg=math.degrees(abs(macro_i - exact_i)) if comparable else None,
        macro_refraction_error_deg=math.degrees(abs(macro_t - exact_t)) if comparable else None,
        macro_snell_residual=macro_residual if numerical_visible else None,
        macro_snell_residual_normalized=macro_residual / residual_scale if numerical_visible else None,
        local_incidence_deg=math.degrees(local_i),
        local_refraction_deg=math.degrees(local_t),
        local_incidence_error_deg=math.degrees(abs(local_i - exact_i)) if comparable else None,
        local_refraction_error_deg=math.degrees(abs(local_t - exact_t)) if comparable else None,
        local_snell_residual=local_residual,
        local_snell_residual_normalized=local_residual / residual_scale,
        approximate_path_hausdorff=hausdorff,
        interface_contact_count=contact_count,
        graph_nodes=mesh.graph.node_count,
        graph_edges=mesh.graph.edge_count,
        attempted_cell_chords=mesh.attempted_cell_chords,
        duplicate_chords_removed=mesh.duplicate_chords_removed,
        settled_nodes_total=(
            solution.from_start.settled_nodes + solution.from_end.settled_nodes
        ),
        edge_relaxations_total=(
            solution.from_start.edge_relaxations
            + solution.from_end.edge_relaxations
        ),
        build_seconds=build_seconds,
        solve_seconds=solve_seconds,
        conforming_cut_cells=mesh.conforming_cut_cells,
        surface_nodes=len(interface_nodes),
        rejected_interface_chords=mesh.rejected_interface_chords,
        stationary_contacts=stationary_contacts,
        stationary_ray_count=len(stationary_contacts),
        comparison_status=comparison_status,
        numerical_contact_visible=numerical_visible,
        graph_reference_opl_difference=gap,
    )
    return CurvedRefractionRun(
        config=config,
        mesh=mesh,
        interface_nodes=interface_nodes,
        solution=solution,
        metrics=metrics,
    )
