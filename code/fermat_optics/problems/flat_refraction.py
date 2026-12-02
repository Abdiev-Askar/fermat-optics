from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..analysis import approximate_polyline_hausdorff_distance, snell_law_residual
from ..constraints import OneTouchPath, one_touch_surface_path
from ..geometry import (
    HorizontalLine,
    Rectangle,
    continuous_horizontal_refraction_point,
    euclidean_distance,
)
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import HorizontalInterfaceOpticalWeight


@dataclass(frozen=True, slots=True)
class FlatRefractionConfig:
    source: Point = (-3.0, 2.0)
    target: Point = (4.0, -3.0)
    interface_y: float = 0.0
    domain: Rectangle = Rectangle(-6.0, 7.0, -4.0, 4.0)
    cell_size: float = 1.0
    interior_points_per_side: int = 7
    index_above: float = 1.0
    index_below: float = 1.5

    def __post_init__(self) -> None:
        MoserLatticeSpec(
            domain=self.domain,
            cell_size=self.cell_size,
            interior_points_per_side=self.interior_points_per_side,
        )
        if not self.domain.contains(self.source) or not self.domain.contains(self.target):
            raise ValueError("Source and target must lie inside the computational domain.")
        source_side = self.source[1] - self.interface_y
        target_side = self.target[1] - self.interface_y
        if source_side * target_side >= 0.0:
            raise ValueError("Source and target must lie strictly on opposite interface sides.")
        if not self.domain.ymin < self.interface_y < self.domain.ymax:
            raise ValueError("The interface must cross the interior of the domain.")
        for value, name in (
            (self.index_above, "index_above"),
            (self.index_below, "index_below"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")

        interface_grid_coordinate = (
            self.interface_y - self.domain.ymin
        ) / self.cell_size
        if not math.isclose(
            interface_grid_coordinate,
            round(interface_grid_coordinate),
            rel_tol=0.0,
            abs_tol=1e-10,
        ):
            raise ValueError(
                "The flat interface must coincide with a main-lattice row."
            )

    @property
    def source_index(self) -> float:
        if self.source[1] > self.interface_y:
            return self.index_above
        return self.index_below

    @property
    def target_index(self) -> float:
        if self.target[1] > self.interface_y:
            return self.index_above
        return self.index_below


@dataclass(frozen=True, slots=True)
class FlatRefractionMetrics:
    numerical_contact: Point
    continuous_contact: Point
    contact_error: float
    numerical_optical_path: float
    continuous_optical_path: float
    signed_optical_path_error: float
    relative_optical_path_error: float
    exact_incidence_deg: float
    exact_refraction_deg: float
    macro_incidence_deg: float
    macro_refraction_deg: float
    macro_incidence_error_deg: float
    macro_refraction_error_deg: float
    macro_snell_residual: float
    macro_snell_residual_normalized: float
    local_incidence_deg: float
    local_refraction_deg: float
    local_incidence_error_deg: float
    local_refraction_error_deg: float
    local_snell_residual: float
    local_snell_residual_normalized: float
    approximate_path_hausdorff: float
    interface_contact_count: int
    graph_nodes: int
    graph_edges: int
    attempted_cell_chords: int
    duplicate_chords_removed: int
    settled_nodes_total: int
    edge_relaxations_total: int
    build_seconds: float
    solve_seconds: float
    conforming_cut_cells: int = 0
    surface_nodes: int = 0
    rejected_interface_chords: int = 0

    def as_dict(self) -> dict[str, float | int | Point]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FlatRefractionRun:
    config: FlatRefractionConfig
    mesh: MoserMesh
    interface_nodes: tuple[int, ...]
    solution: OneTouchPath
    metrics: FlatRefractionMetrics

    @property
    def path_points(self) -> tuple[Point, ...]:
        return tuple(self.mesh.graph.points[node_id] for node_id in self.solution.path)


def run_flat_refraction(
    config: FlatRefractionConfig = FlatRefractionConfig(),
) -> FlatRefractionRun:
    spec = MoserLatticeSpec(
        domain=config.domain,
        cell_size=config.cell_size,
        interior_points_per_side=config.interior_points_per_side,
    )
    weight = HorizontalInterfaceOpticalWeight(
        index_above=config.index_above,
        index_below=config.index_below,
        interface_y=config.interface_y,
    )

    build_start = perf_counter()
    mesh = build_moser_mesh(
        spec,
        weight,
        extra_points=(config.source, config.target),
    )
    build_seconds = perf_counter() - build_start

    source_id = mesh.node_id(config.source)
    target_id = mesh.node_id(config.target)
    interface = HorizontalLine(config.interface_y)
    interface_nodes = interface.node_ids(
        mesh.graph.points,
        tolerance=max(1e-12, spec.boundary_point_spacing * 1e-11),
    )

    solve_start = perf_counter()
    solution = one_touch_surface_path(
        mesh.graph,
        source_id,
        target_id,
        interface_nodes,
    )
    solve_seconds = perf_counter() - solve_start

    numerical_contact = mesh.graph.points[solution.surface_node]
    continuous_contact = continuous_horizontal_refraction_point(
        config.source,
        config.target,
        config.interface_y,
        config.source_index,
        config.target_index,
    )
    continuous_optical_path = (
        config.source_index * euclidean_distance(config.source, continuous_contact)
        + config.target_index * euclidean_distance(continuous_contact, config.target)
    )
    signed_error = solution.optical_path - continuous_optical_path

    exact_i, exact_t, _, _ = snell_law_residual(
        config.source,
        continuous_contact,
        config.target,
        interface.normal(continuous_contact),
        config.source_index,
        config.target_index,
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
    continuous_path = (config.source, continuous_contact, config.target)
    hausdorff = approximate_polyline_hausdorff_distance(
        path_points,
        continuous_path,
        samples_per_segment=60,
    )
    interface_set = set(interface_nodes)
    contact_count = sum(node_id in interface_set for node_id in solution.path)
    residual_scale = max(config.source_index, config.target_index)

    metrics = FlatRefractionMetrics(
        numerical_contact=numerical_contact,
        continuous_contact=continuous_contact,
        contact_error=euclidean_distance(numerical_contact, continuous_contact),
        numerical_optical_path=solution.optical_path,
        continuous_optical_path=continuous_optical_path,
        signed_optical_path_error=signed_error,
        relative_optical_path_error=signed_error / continuous_optical_path,
        exact_incidence_deg=math.degrees(exact_i),
        exact_refraction_deg=math.degrees(exact_t),
        macro_incidence_deg=math.degrees(macro_i),
        macro_refraction_deg=math.degrees(macro_t),
        macro_incidence_error_deg=math.degrees(abs(macro_i - exact_i)),
        macro_refraction_error_deg=math.degrees(abs(macro_t - exact_t)),
        macro_snell_residual=macro_residual,
        macro_snell_residual_normalized=macro_residual / residual_scale,
        local_incidence_deg=math.degrees(local_i),
        local_refraction_deg=math.degrees(local_t),
        local_incidence_error_deg=math.degrees(abs(local_i - exact_i)),
        local_refraction_error_deg=math.degrees(abs(local_t - exact_t)),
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
    )
    return FlatRefractionRun(
        config=config,
        mesh=mesh,
        interface_nodes=interface_nodes,
        solution=solution,
        metrics=metrics,
    )
