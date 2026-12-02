from __future__ import annotations

import math

from .analysis import point_to_segment_distance, snell_law_residual, approximate_polyline_hausdorff_distance
from .geometry import euclidean_distance


def lens_boundary_scan(path, lens, tolerance=1e-9):
    contacts, overlaps = [], []
    arclength = 0.0
    rim_distance = math.inf
    for k, (first, second) in enumerate(zip(path, path[1:])):
        length = euclidean_distance(first, second)
        for x in (-lens.semi_aperture, lens.semi_aperture):
            lo, hi = (x, lens.lower_y(x)), (x, lens.upper_y(x))
            rim_distance = min(rim_distance,
                point_to_segment_distance(first, lo, hi), point_to_segment_distance(second, lo, hi),
                point_to_segment_distance(lo, first, second), point_to_segment_distance(hi, first, second))
            if abs(first[0]-x) <= tolerance and abs(second[0]-x) <= tolerance:
                overlap = max(0, min(max(first[1], second[1]), hi[1])-max(min(first[1], second[1]), lo[1]))
                if overlap > tolerance: overlaps.append(dict(segment=k, face="rim", length=overlap))
        if lens.curvature == 0:
            for face, y in (("lower", -lens.half_thickness), ("upper", lens.half_thickness)):
                if abs(first[1]-y) <= tolerance and abs(second[1]-y) <= tolerance:
                    length_on = max(0, min(max(first[0], second[0]), lens.semi_aperture)-
                                    max(min(first[0], second[0]), -lens.semi_aperture))
                    if length_on > tolerance: overlaps.append(dict(segment=k, face=face, length=length_on))
        parameters = sorted(set((0., 1., *lens.segment_intersection_parameters(first, second, tolerance))))
        for t in parameters:
            point = (first[0]+t*(second[0]-first[0]), first[1]+t*(second[1]-first[1]))
            faces = lens.tags(point, 5*tolerance)
            if not faces: continue
            if "rim" in faces: rim_distance = 0.0
            event = dict(point=point, faces=faces, arclength=arclength+t*length,
                         index=k if t <= 1e-10 else (k+1 if t >= 1-1e-10 else None))
            if contacts and abs(event["arclength"]-contacts[-1]["arclength"]) <= 5*tolerance:
                continue
            contacts.append(event)
        arclength += length
    return dict(contacts=contacts, boundary_overlaps=overlaps,
                boundary_gliding_length=sum(v["length"] for v in overlaps),
                min_rim_distance=rim_distance,
                rim_contact=any("rim" in c["faces"] for c in contacts))


def analyze_lens_path(config, mesh, path_ids, references=()):
    graph, lens = mesh.graph, config.interface
    path = tuple(graph.points[u] for u in path_ids)
    material = [lens.signed_distance(((a[0]+b[0])/2, (a[1]+b[1])/2)) < -1e-11
                for a, b in zip(path, path[1:])]
    scan = lens_boundary_scan(path, lens)
    transitions = []
    for i in range(1, len(path)-1):
        if material[i-1] == material[i]: continue
        tags = lens.tags(path[i], 1e-8)
        face = tags[0] if len(tags) == 1 else "corner"
        n1 = config.index_inside if material[i-1] else config.index_outside
        n2 = config.index_inside if material[i] else config.index_outside
        local = snell_law_residual(path[i-1], path[i], path[i+1], lens.normal(path[i], face), n1, n2) if face != "corner" else None
        transitions.append(dict(index=i, point=path[i], face=face,
            local_snell_residual_normalized=local[3]/max(n1, n2) if local else None,
            signed_residual=local[2] if local else None,
            incidence_deg=math.degrees(local[0]) if local else None,
            refraction_deg=math.degrees(local[1]) if local else None))
    indices = {t["index"] for t in transitions}
    extras = [c for c in scan["contacts"] if c["index"] not in indices]
    two = [t["face"] for t in transitions] == ["lower", "upper"] and not material[0] and not material[-1]
    route_class = ("additional_boundary_contacts" if extras or scan["boundary_gliding_length"] > 1e-9 else
                   "two_smooth_refractions" if two else "air_bypass" if not any(material) else "other_route")
    d = config.domain
    box_distance = min(min(p[0]-d.xmin, d.xmax-p[0], p[1]-d.ymin, d.ymax-p[1]) for p in path)
    best = references[0] if references else None
    opl = graph.path_cost(path_ids)
    gap = (opl-best["opl"])/best["opl"] if best else None
    if route_class != "two_smooth_refractions": status = "different_route_class"
    elif not best: status = "stationary_reference_not_found"
    elif box_distance < 0.75*config.cell_size: status = "computational_boundary_near"
    elif gap < -1e-7: status = "below_found_stationary_branch"
    elif best["stationary_type"] != "local_minimum": status = "reference_not_a_local_minimum"
    else: status = "same_route_class_comparison"
    comparable = status == "same_route_class_comparison"
    local = [t["local_snell_residual_normalized"] for t in transitions]
    macro = []
    if two:
        P, Q = [t["point"] for t in transitions]
        for a, p, b, face, n1, n2 in [
            (config.source, P, Q, "lower", config.index_outside, config.index_inside),
            (P, Q, config.target, "upper", config.index_inside, config.index_outside)]:
            macro.append(snell_law_residual(a, p, b, lens.normal(p, face), n1, n2)[3]/max(n1,n2))
    bulk_angles = []
    for i in range(1, len(path)-1):
        if material[i-1] != material[i]: continue
        u = (path[i][0]-path[i-1][0], path[i][1]-path[i-1][1])
        v = (path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
        c = (u[0]*v[0]+u[1]*v[1])/(math.hypot(*u)*math.hypot(*v))
        bulk_angles.append(math.degrees(math.acos(max(-1., min(1., c)))))
    return dict(**scan, graph_status="discrete_minimum_found", route_class=route_class,
        comparison_status=status, transitions=transitions, extra_boundary_contacts=extras,
        near_rim=scan["min_rim_distance"] < 1.5*config.cell_size,
        near_rim_threshold=1.5*config.cell_size,
        near_box=box_distance < 0.75*config.cell_size, min_box_distance=box_distance,
        numerical_optical_path=opl, continuous_optical_path=best["opl"] if best else None,
        graph_reference_relative_gap=gap, relative_optical_path_error=gap if comparable else None,
        local_snell_max=max(local) if local and None not in local else None,
        macro_snell_max=max(macro, default=None), max_bulk_turn_deg=max(bulk_angles, default=0.),
        maximum_contact_error=max(euclidean_distance(t["point"], p) for t,p in
            zip(transitions, best["path"][1:3])) if comparable else None,
        approximate_path_hausdorff=approximate_polyline_hausdorff_distance(path, best["path"],
            samples_per_segment=100) if comparable else None,
        path_nodes=len(path), graph_nodes=graph.node_count, graph_edges=graph.edge_count,
        reference_count=len(references),
        reference_type=best["stationary_type"] if best else None,
        glass_length=sum(euclidean_distance(a,b) for a,b,in_glass in zip(path,path[1:],material) if in_glass))
