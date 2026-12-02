import math
from .analysis import snell_law_residual, approximate_polyline_hausdorff_distance


def analyze_parabola_path(config, mesh, path_ids, references=()):
    graph, interface = mesh.graph, config.interface
    path = tuple(graph.points[i] for i in path_ids)
    contacts = [dict(index=i, point=p) for i, p in enumerate(path)
                if abs(interface.signed_distance(p)) <= 1e-8]
    signs = [interface.signed_distance(((p[0]+q[0])/2, (p[1]+q[1])/2))
             for p, q in zip(path, path[1:])]
    above = [v >= 0 for v in signs]
    gliding = sum(math.dist(p, q) for p, q, s in zip(path, path[1:], signs) if abs(s) < 1e-12)
    transitions = []
    for i in range(1, len(path)-1):
        if above[i-1] == above[i]: continue
        n1 = config.index_above if above[i-1] else config.index_below
        n2 = config.index_above if above[i] else config.index_below
        angles = snell_law_residual(path[i-1], path[i], path[i+1], interface.normal(path[i]), n1, n2)
        transitions.append(dict(index=i, point=path[i], incidence_deg=math.degrees(angles[0]),
            refraction_deg=math.degrees(angles[1]), local_snell_residual_normalized=angles[3]/max(n1, n2)))
    one = len(contacts) == len(transitions) == 1 and gliding < 1e-9
    visible = False
    macro = None
    if one:
        P = contacts[0]['point']
        sa, sb = config.source_side, -config.source_side
        visible = interface.chord_is_admissible(config.source, P, sa, 1e-9) and interface.chord_is_admissible(P, config.target, sb, 1e-9)
        if visible:
            macro = snell_law_residual(config.source, P, config.target, interface.normal(P), config.source_index, config.target_index)[3]/max(config.source_index, config.target_index)
    d = mesh.spec.domain
    box_distance = min(min(p[0]-d.xmin, d.xmax-p[0], p[1]-d.ymin, d.ymax-p[1]) for p in path)
    near_box = box_distance < .75*config.cell_size
    best = references[0] if references else None
    opl = graph.path_cost(path_ids)
    gap = (opl-best['opl'])/best['opl'] if best else None
    if not one: status = 'different_route_class'
    elif not best: status = 'stationary_reference_not_found'
    elif near_box: status = 'computational_boundary_near'
    elif not visible: status = 'contact_requires_detour'
    elif gap < -1e-8: status = 'below_found_stationary_branch'
    elif best['stationary_type'] != 'local_minimum': status = 'reference_not_a_local_minimum'
    else: status = 'same_route_class_comparison'
    comparable = status == 'same_route_class_comparison'
    bulk_angles = []
    contact_indices = {c['index'] for c in contacts}
    for i in range(1, len(path)-1):
        if i in contact_indices: continue
        u = (path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
        v = (path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
        cosine = (u[0]*v[0]+u[1]*v[1])/(math.hypot(*u)*math.hypot(*v))
        bulk_angles.append(math.degrees(math.acos(max(-1., min(1., cosine)))))
    return dict(comparison_status=status, route_class='one_smooth_refraction' if one else 'additional_contacts_or_crossings',
        numerical_optical_path=opl, continuous_optical_path=best['opl'] if best else None,
        graph_reference_relative_gap=gap, relative_optical_path_error=gap if comparable else None,
        numerical_contact=contacts[0]['point'] if one else None,
        continuous_contact=best['contact'] if best else None,
        contact_error=math.dist(contacts[0]['point'], best['contact']) if comparable else None,
        local_snell_max=max((v['local_snell_residual_normalized'] for v in transitions), default=None),
        macro_snell_residual_normalized=macro, max_bulk_turn_deg=max(bulk_angles, default=0.),
        approximate_path_hausdorff=approximate_polyline_hausdorff_distance(path, best['path'], samples_per_segment=100) if comparable else None,
        contacts=contacts, transitions=transitions, contact_count=len(contacts), crossing_count=len(transitions),
        boundary_gliding_length=gliding, straight_legs_admissible=visible, near_box=near_box, min_box_distance=box_distance,
        reference_count=len(references), reference_type=best['stationary_type'] if best else None,
        path_nodes=len(path), graph_nodes=graph.node_count, graph_edges=graph.edge_count)
