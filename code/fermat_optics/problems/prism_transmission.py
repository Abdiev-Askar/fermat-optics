from __future__ import annotations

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
