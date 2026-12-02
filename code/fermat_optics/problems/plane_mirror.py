from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..analysis import (
    approximate_polyline_hausdorff_distance,
    reflection_angle_residual,
)
from ..constraints import OneTouchPath, one_touch_surface_path
from ..geometry import (
    HorizontalLine,
    Rectangle,
    analytic_horizontal_reflection_point,
    euclidean_distance,
)
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import UniformOpticalWeight


@dataclass(frozen=True, slots=True)
class PlaneMirrorConfig:
    source: Point = (-3.0, 2.0)
    target: Point = (4.0, 3.0)
    mirror_y: float = 0.0
    domain: Rectangle = Rectangle(-6.0, 7.0, 0.0, 4.0)
    cell_size: float = 1.0
    interior_points_per_side: int = 7
    refractive_index: float = 1.0

    def __post_init__(self) -> None:
        MoserLatticeSpec(
            domain=self.domain,
            cell_size=self.cell_size,
            interior_points_per_side=self.interior_points_per_side,
        )
        if not self.domain.contains(self.source) or not self.domain.contains(self.target):
            raise ValueError("Source and target must lie inside the computational domain.")
        source_side = self.source[1] - self.mirror_y
        target_side = self.target[1] - self.mirror_y
        if source_side * target_side <= 0.0:
            raise ValueError("Source and target must lie strictly on the same side of the mirror.")
        if not self.domain.ymin <= self.mirror_y <= self.domain.ymax:
            raise ValueError("Mirror must cross the computational domain.")
        mirror_grid_coordinate = (self.mirror_y - self.domain.ymin) / self.cell_size
        if not math.isclose(
            mirror_grid_coordinate,
            round(mirror_grid_coordinate),
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise ValueError(
                "The plane mirror must coincide with a main-lattice row."
            )


@dataclass(frozen=True, slots=True)
class PlaneMirrorMetrics:
    numerical_contact: Point
    analytic_contact: Point
    contact_error: float
    numerical_optical_path: float
    analytic_optical_path: float
    signed_optical_path_error: float
    relative_optical_path_error: float
    macro_incidence_deg: float
    macro_reflection_deg: float
    macro_angle_residual_deg: float
    local_incidence_deg: float
    local_reflection_deg: float
    local_angle_residual_deg: float
    approximate_path_hausdorff: float
    mirror_contact_count: int
    graph_nodes: int
    graph_edges: int
    attempted_cell_chords: int
    duplicate_chords_removed: int
    settled_nodes_total: int
    edge_relaxations_total: int
    build_seconds: float
    solve_seconds: float

    def as_dict(self) -> dict[str, float | int | Point]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlaneMirrorRun:
    config: PlaneMirrorConfig
    mesh: MoserMesh
    surface_nodes: tuple[int, ...]
    solution: OneTouchPath
    metrics: PlaneMirrorMetrics

    @property
    def path_points(self) -> tuple[Point, ...]:
        return tuple(self.mesh.graph.points[node_id] for node_id in self.solution.path)


def run_plane_mirror(config: PlaneMirrorConfig = PlaneMirrorConfig()) -> PlaneMirrorRun:
    spec = MoserLatticeSpec(
        domain=config.domain,
        cell_size=config.cell_size,
        interior_points_per_side=config.interior_points_per_side,
    )
    weight = UniformOpticalWeight(config.refractive_index)

    build_start = perf_counter()
    mesh = build_moser_mesh(
        spec,
        weight,
        extra_points=(config.source, config.target),
    )
    build_seconds = perf_counter() - build_start

    source_id = mesh.node_id(config.source)
    target_id = mesh.node_id(config.target)
    mirror = HorizontalLine(config.mirror_y)
    surface_nodes = mirror.node_ids(
        mesh.graph.points,
        tolerance=max(1e-12, spec.boundary_point_spacing * 1e-11),
    )

    solve_start = perf_counter()
    solution = one_touch_surface_path(
        mesh.graph,
        source_id,
        target_id,
        surface_nodes,
    )
    solve_seconds = perf_counter() - solve_start

    numerical_contact = mesh.graph.points[solution.surface_node]
    analytic_contact = analytic_horizontal_reflection_point(
        config.source,
        config.target,
        config.mirror_y,
    )
    if not config.domain.contains(analytic_contact):
        raise ValueError("The analytic reflection point lies outside the finite domain.")
    analytic_optical_path = config.refractive_index * (
        euclidean_distance(config.source, analytic_contact)
        + euclidean_distance(analytic_contact, config.target)
    )
    signed_error = solution.optical_path - analytic_optical_path

    macro_incidence, macro_reflection, macro_residual = reflection_angle_residual(
        config.source,
        numerical_contact,
        config.target,
        mirror.normal(numerical_contact),
    )

    contact_index = solution.path.index(solution.surface_node)
    if contact_index == 0 or contact_index == len(solution.path) - 1:
        raise RuntimeError("Reflection contact cannot be a path endpoint.")
    previous_point = mesh.graph.points[solution.path[contact_index - 1]]
    next_point = mesh.graph.points[solution.path[contact_index + 1]]
    local_incidence, local_reflection, local_residual = reflection_angle_residual(
        previous_point,
        numerical_contact,
        next_point,
        mirror.normal(numerical_contact),
    )

    path_points = tuple(mesh.graph.points[node_id] for node_id in solution.path)
    analytic_path = (config.source, analytic_contact, config.target)
    hausdorff = approximate_polyline_hausdorff_distance(
        path_points,
        analytic_path,
        samples_per_segment=60,
    )
    mirror_set = set(surface_nodes)
    contact_count = sum(node_id in mirror_set for node_id in solution.path)

    metrics = PlaneMirrorMetrics(
        numerical_contact=numerical_contact,
        analytic_contact=analytic_contact,
        contact_error=euclidean_distance(numerical_contact, analytic_contact),
        numerical_optical_path=solution.optical_path,
        analytic_optical_path=analytic_optical_path,
        signed_optical_path_error=signed_error,
        relative_optical_path_error=signed_error / analytic_optical_path,
        macro_incidence_deg=math.degrees(macro_incidence),
        macro_reflection_deg=math.degrees(macro_reflection),
        macro_angle_residual_deg=math.degrees(macro_residual),
        local_incidence_deg=math.degrees(local_incidence),
        local_reflection_deg=math.degrees(local_reflection),
        local_angle_residual_deg=math.degrees(local_residual),
        approximate_path_hausdorff=hausdorff,
        mirror_contact_count=contact_count,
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
    )
    return PlaneMirrorRun(
        config=config,
        mesh=mesh,
        surface_nodes=surface_nodes,
        solution=solution,
        metrics=metrics,
    )
