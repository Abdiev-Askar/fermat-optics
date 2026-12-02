from __future__ import annotations
from dataclasses import asdict, dataclass
import math
from time import perf_counter

from ..geometry import Rectangle
from ..graph import Point
from ..lattice import MoserLatticeSpec, MoserMesh, build_moser_mesh
from ..weights import RegionInterfaceOpticalWeight
from ..constraints import one_touch_surface_path
from ..solver import dijkstra
from ..parabola_geometry import ParabolicInterface
from ..parabola_analysis import analyze_parabola_path


@dataclass(frozen=True, slots=True)
class ParabolicRefractionConfig:
    source: Point = (-3., 10.)
    target: Point = (3., -1.5)
    coefficient: float = 1.0
    vertex: Point = (0., 0.)
    index_above: float = 1.0
    index_below: float = 1.5
    domain: Rectangle = Rectangle(-4., 4., -3., 12.)
    cell_size: float = 1.0
    interior_points_per_side: int = 7
    mode: str = 'single'

    def __post_init__(self):
        if any(not math.isfinite(v) for p in (self.source, self.target) for v in p):
            raise ValueError('Endpoint coordinates must be finite.')
        if any(not math.isfinite(v) or v <= 0 for v in (self.cell_size, self.index_above, self.index_below)):
            raise ValueError('h and both refractive indices must be positive and finite.')
        if self.mode not in ('single', 'free'): raise ValueError('Use mode single or free.')
        interface, domain = self.interface, self.aligned_domain
        if not domain.contains(self.source) or not domain.contains(self.target):
            raise ValueError('A/B outside the domain: expand X_MIN, X_MAX, Y_MIN, Y_MAX.')
        sa, sb = interface.signed_distance(self.source), interface.signed_distance(self.target)
        if abs(sa) < 1e-9 or abs(sb) < 1e-9 or sa*sb >= 0:
            raise ValueError('A and B must lie strictly on opposite sides of the parabola.')
        spec = MoserLatticeSpec(domain, self.cell_size, self.interior_points_per_side)
        if spec.cells_x*spec.cells_y*(6*spec.intervals_per_side+6)**2 > 12_000_000:
            raise ValueError('Mesh too large for the interactive example; increase h or reduce q.')

    @property
    def interface(self):
        return ParabolicInterface(self.coefficient, self.vertex)

    @property
    def aligned_domain(self):
        d, h = self.domain, self.cell_size
        return Rectangle(h*math.floor(d.xmin/h), h*math.ceil(d.xmax/h),
                         h*math.floor(d.ymin/h), h*math.ceil(d.ymax/h))

    @property
    def source_side(self):
        return 1 if self.interface.signed_distance(self.source) > 0 else -1

    @property
    def source_index(self):
        return self.index_above if self.source_side > 0 else self.index_below

    @property
    def target_index(self):
        return self.index_below if self.source_side > 0 else self.index_above


@dataclass(frozen=True, slots=True)
class ParabolicRefractionRun:
    config: ParabolicRefractionConfig
    mesh: MoserMesh
    interface_nodes: tuple[int, ...]
    path: tuple[int, ...]
    solution: object
    references: tuple[dict, ...]
    metrics: dict

    @property
    def path_points(self):
        return tuple(self.mesh.graph.points[i] for i in self.path)


def run_parabolic_refraction(config=ParabolicRefractionConfig(), *, with_reference=True):
    interface = config.interface
    spec = MoserLatticeSpec(config.aligned_domain, config.cell_size, config.interior_points_per_side)
    weight = RegionInterfaceOpticalWeight(config.index_above, config.index_below, interface)
    started = perf_counter()
    mesh = build_moser_mesh(spec, weight, extra_points=(config.source, config.target), conforming_interface=interface)
    nodes = interface.node_ids(mesh.graph.points, tolerance=1e-8)
    build_seconds = perf_counter()-started
    started = perf_counter()
    source, target = mesh.node_id(config.source), mesh.node_id(config.target)
    if config.mode == 'single':
        solution = one_touch_surface_path(mesh.graph, source, target, nodes)
        path = solution.path
    else:
        solution = dijkstra(mesh.graph, source)
        path = solution.path_to(target)
    solve_seconds = perf_counter()-started
    started = perf_counter()
    references = ()
    if with_reference:
        from ..parabola_reference import stationary_parabola_references
        references = stationary_parabola_references(config.source, config.target, interface,
            config.source_index, config.target_index, spec.domain)
    reference_seconds = perf_counter()-started
    metrics = analyze_parabola_path(config, mesh, path, references)
    metrics.update(build_seconds=build_seconds, solve_seconds=solve_seconds, reference_seconds=reference_seconds,
        architecture='shared_moser_dijkstra', constraint_policy='one_first_contact' if config.mode == 'single' else 'free',
        conforming_cut_cells=mesh.conforming_cut_cells, rejected_interface_chords=mesh.rejected_interface_chords,
        surface_nodes=len(nodes))
    return ParabolicRefractionRun(config, mesh, nodes, path, solution, references, metrics)


def parabola_summary(run):
    samples = [dict(point=run.mesh.graph.points[s.node_id], value=s.value)
               for s in run.solution.surface_functional] if run.config.mode == 'single' else []
    return dict(config=asdict(run.config), domain=asdict(run.mesh.spec.domain), metrics=run.metrics,
        path=run.path_points, surface_nodes=[run.mesh.graph.points[i] for i in run.interface_nodes],
        surface_functional=samples, stationary_rays=run.references, architecture='shared_moser_dijkstra')
