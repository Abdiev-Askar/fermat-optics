import math

import pytest

from fermat_optics.geometry import Circle, Rectangle
from fermat_optics.lattice import MoserLatticeSpec, build_moser_mesh
from fermat_optics.weights import CircleInterfaceOpticalWeight


@pytest.mark.parametrize('circle,cell,contacts,components', [
    (Circle((.2, -.1), 2.35), Rectangle(0, .25, 2, 2.25), 3, 1),
    (Circle((.2, -.1), 2.35), Rectangle(0, .25, 1.9998, 2.2498), 4, 2),
    (Circle((0, .4), 1.1), Rectangle(-1, 1, -1, 1), 6, 3),
    (Circle((0, 0), math.sqrt(1.25)), Rectangle(-1, 1, -1, 1), 8, 4),
    (Circle((0, 0), 1), Rectangle(-1.1, -.8, -.3, .3), 2, 1),
    (Circle((0, 0), 1), Rectangle(-2, 2, -2, 2), 0, 1),
    (Circle((0, 0), 1), Rectangle(-1, 1, -1, 1), 4, 1),
    (Circle((0, 0), 1), Rectangle(-2, 2, -2, 1), 1, 1),
    (Circle((0, 0), 1), Rectangle(-.5, .5, 1, 2), 1, 0),
    (Circle((0, 0), 1), Rectangle(1, 2, 0, 1), 1, 0),
    (Circle((0, 0), 1), Rectangle(2, 3, 2, 3), 0, 0),
    (Circle((0, 0), 3), Rectangle(-1, 1, -1, 1), 0, 0),
])
def test_arcs_cover_exactly_the_circle_inside_the_cell(circle, cell, contacts, components):
    hits = circle.rectangle_intersections(cell)
    arcs = circle.arc_intervals_in_rectangle(cell)
    assert len(hits) == contacts
    assert len(arcs) == components
    for start, end in arcs:
        assert 0 < end-start <= 2*math.pi+1e-12
        assert all(cell.contains(circle.point_at(start+(end-start)*k/200), 1e-10)
                   for k in range(201))
    for k in range(4001):
        angle = 2*math.pi*(k+.37)/4001
        point = circle.point_at(angle)
        if min(abs(point[0]-cell.xmin), abs(point[0]-cell.xmax),
               abs(point[1]-cell.ymin), abs(point[1]-cell.ymax)) < 1e-9:
            continue
        covered = any((angle-start) % (2*math.pi) <= end-start for start, end in arcs)
        assert covered == cell.contains(point, 0), (angle, arcs)
    nodes = circle.arc_points_in_rectangle(cell, 8)
    assert all(cell.contains(p, 1e-10) and abs(circle.signed_distance(p)) < 1e-10
               for p in nodes)
    assert all(any(math.dist(p, node) < 1e-10 for node in nodes) for p in hits)
    assert all(math.dist(a, b) > 1e-11 for i, a in enumerate(nodes) for b in nodes[i+1:])


def test_tangency_does_not_restart_the_q_subdivision():
    circle, cell = Circle((.2, -.1), 2.35), Rectangle(0, .25, 2, 2.25)
    nodes = circle.arc_points_in_rectangle(cell, 8)
    assert len(nodes) == 10
    assert any(math.dist(p, (.2, 2.25)) < 1e-12 for p in nodes)


def test_closed_circle_has_distinct_nodes_even_at_q_zero():
    circle = Circle((0, 0), 1)
    assert len(circle.arc_points_in_rectangle(Rectangle(-2, 2, -2, 2), 1)) == 4


def test_tangent_node_is_shared_by_both_cells_and_cannot_be_skipped():
    circle = Circle((.2, -.1), 2.35)
    spec = MoserLatticeSpec(Rectangle(0, .25, 2, 2.5), .25, 3)
    mesh = build_moser_mesh(spec, CircleInterfaceOpticalWeight(1, 1.5, circle),
                            conforming_interface=circle)
    tangent = mesh.node_id((.2, 2.25))
    matching = [i for i, p in enumerate(mesh.graph.points) if math.dist(p, (.2, 2.25)) < 1e-10]
    assert matching == [tangent]
    neighbors = [mesh.graph.points[e.target] for e in mesh.graph.adjacency[tangent]]
    assert any(p[1] > 2.25 for p in neighbors)
    assert any(p[1] < 2.25 for p in neighbors)
    left, right = mesh.node_id((0, 2.25)), mesh.node_id((.25, 2.25))
    assert not any(e.target == right for e in mesh.graph.adjacency[left])


@pytest.mark.parametrize('circle,cell,h', [
    (Circle((0, 0), math.sqrt(1.25)), Rectangle(-1, 1, -1, 1), 2),
    (Circle((0, 0), .4), Rectangle(-1, 1, -1, 1), 2),
    (Circle((.2, -.1), 2.35), Rectangle(0, .25, 1.9998, 2.2498), .25),
])
def test_graph_never_connects_through_an_unresolved_circle_contact(circle, cell, h):
    mesh = build_moser_mesh(MoserLatticeSpec(cell, h, 3),
                            CircleInterfaceOpticalWeight(1, 1.5, circle),
                            extra_points=((cell.xmin+.02, cell.ymin+.02),),
                            conforming_interface=circle)
    mesh.graph.validate()
    for i, edges in enumerate(mesh.graph.adjacency):
        for edge in edges:
            a, b = mesh.graph.points[i], mesh.graph.points[edge.target]
            roots = circle.segment_intersection_parameters(a, b, 1e-11)
            margin = 1e-8/math.dist(a, b)
            assert not any(margin < t < 1-margin for t in roots), (a, b, roots)


def test_tangent_visibility_and_graph_contact_policy_are_separate():
    circle = Circle((0, 0), 1)
    assert circle.outside_chord_is_admissible((-2, 1), (2, 1))
    assert not circle.outside_chord_is_admissible((-2, 1), (2, 1), allow_interior_tangency=False)
    assert circle.outside_chord_is_admissible((-2, 1), (0, 1), allow_interior_tangency=False)
