from dataclasses import asdict, dataclass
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
           title=f"Circle traversal | h={cfg.cell_size:g}, q={cfg.interior_points_per_side}\n{m['comparison_status'].replace('_',' ')}")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    if show: plt.show()
    else: plt.close(fig)
    return fig


def sphere_summary(run):
    return {"config": asdict(run.config), "domain": asdict(run.config.domain),
            "metrics": run.metrics, "stationary_rays": [asdict(ray) for ray in run.references]}
