from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..geometry import Rectangle
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import RegionInterfaceOpticalWeight
from ..constraints import ordered_two_interface_path
from ..solver import dijkstra
from ..lens_geometry import ParabolicLens
from ..lens_analysis import analyze_lens_path


@dataclass(frozen=True, slots=True)
class LensConfig:
    source: Point = (-1., -5.)
    target: Point = (1., 8.)
    curvature: float = 0.02
    half_thickness: float = 3.0
    semi_aperture: float = 3.0
    kind: str = "biconvex"
    index_outside: float = 1.0
    index_inside: float = 1.5
    cell_size: float = 1.0
    interior_points_per_side: int = 7
    margin: float = 0.9
    mode: str = "through"
    reference_seeds: int = 13

    def __post_init__(self):
        if any(not math.isfinite(v) for p in (self.source, self.target) for v in p):
            raise ValueError("Coordinates must be finite.")
        if any(not math.isfinite(v) or v <= 0 for v in
                (self.cell_size, self.margin, self.index_outside, self.index_inside)):
            raise ValueError("h, margin and refractive indices must be positive.")
        if self.mode not in ("through", "free"): raise ValueError("Use mode through or free.")
        if self.source == self.target: raise ValueError("A and B must differ.")
        if not isinstance(self.reference_seeds, int) or self.reference_seeds < 3:
            raise ValueError("reference_seeds must be an integer >= 3.")
        lens = self.interface
        if self.mode == "through" and (lens.signed_distance(self.source) <= 1e-10 or lens.signed_distance(self.target) <= 1e-10):
            raise ValueError("For through mode, both endpoints must lie outside the lens.")
        spec = MoserLatticeSpec(self.domain, self.cell_size, self.interior_points_per_side)
        if spec.cells_x*spec.cells_y*(4*spec.intervals_per_side+4)**2 > 12_000_000:
            raise ValueError("Mesh too large for the interactive example; increase h or reduce q.")

    @property
    def interface(self):
        return ParabolicLens(self.curvature, self.half_thickness, self.semi_aperture, self.kind)

    @property
    def domain(self):
        a,b,h,m,w = self.source,self.target,self.cell_size,self.margin,self.semi_aperture
        height = max(self.half_thickness, self.interface.upper_y(w))
        return Rectangle(h*math.floor((min(a[0],b[0],-w)-m)/h),
                         h*math.ceil((max(a[0],b[0],w)+m)/h),
                         h*math.floor((min(a[1],b[1],-height)-m)/h),
                         h*math.ceil((max(a[1],b[1],height)+m)/h))


@dataclass(frozen=True, slots=True)
class LensRun:
    config: LensConfig
    mesh: MoserMesh
    path: tuple[int, ...]
    solution: object
    references: tuple[dict, ...]
    metrics: dict

    @property
    def path_points(self):
        return tuple(self.mesh.graph.points[u] for u in self.path)


def run_lens(config=LensConfig(), *, with_reference=True):
    lens = config.interface
    started = perf_counter()
    spec = MoserLatticeSpec(config.domain, config.cell_size, config.interior_points_per_side)
    weight = RegionInterfaceOpticalWeight(config.index_outside, config.index_inside, lens)
    mesh = build_moser_mesh(spec, weight, extra_points=(config.source, config.target), conforming_interface=lens)
    graph = mesh.graph
    tags = [lens.tags(p, 1e-8) for p in graph.points]
    outside = frozenset(i for i,p in enumerate(graph.points) if not tags[i] and lens.signed_distance(p) > 0)
    inside = frozenset(i for i,p in enumerate(graph.points) if not tags[i] and lens.signed_distance(p) < 0)
    entry = tuple(i for i,p in enumerate(graph.points) if tags[i] == ("lower",)
                  and lens.chord_is_admissible(config.source, p, 1, 1e-10))
    exit_nodes = tuple(i for i,p in enumerate(graph.points) if tags[i] == ("upper",)
                  and lens.chord_is_admissible(config.target, p, 1, 1e-10))
    build_seconds = perf_counter()-started
    started = perf_counter()
    if config.mode == "through":
        solution = ordered_two_interface_path(graph, mesh.node_id(config.source), mesh.node_id(config.target),
            entry, exit_nodes, before_nodes=outside, middle_nodes=inside, after_nodes=outside)
        path = solution.path
    else:
        solution = dijkstra(graph, mesh.node_id(config.source))
        path = solution.path_to(mesh.node_id(config.target))
    solve_seconds = perf_counter()-started
    references = ()
    started = perf_counter()
    if with_reference:
        from ..lens_reference import lens_stationary_references
        references = lens_stationary_references(config.source, config.target, lens,
            config.index_outside, config.index_inside, config.reference_seeds)
    reference_seconds = perf_counter()-started
    metrics = analyze_lens_path(config, mesh, path, references)
    metrics.update(build_seconds=build_seconds, solve_seconds=solve_seconds, reference_seconds=reference_seconds,
                   conforming_cut_cells=mesh.conforming_cut_cells, rejected_interface_chords=mesh.rejected_interface_chords,
                   entry_candidates=len(entry), exit_candidates=len(exit_nodes),
                   architecture="shared_moser_dijkstra", constraint_policy="ordered_first_contacts" if config.mode == "through" else "free")
    return LensRun(config, mesh, path, solution, references, metrics)


def lens_summary(run):
    return dict(config=asdict(run.config), domain=asdict(run.config.domain),
                metrics=run.metrics, path=run.path_points, stationary_rays=run.references,
                architecture="shared_moser_dijkstra")
