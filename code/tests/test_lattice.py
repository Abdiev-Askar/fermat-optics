import unittest

from fermat_optics.geometry import OrientedLine, Rectangle
from fermat_optics.lattice import MoserLatticeSpec, build_moser_mesh
from fermat_optics.weights import LineInterfaceOpticalWeight, UniformOpticalWeight


class MoserLatticeTests(unittest.TestCase):
    def test_one_cell_is_complete_and_has_unambiguous_resolution(self) -> None:
        spec = MoserLatticeSpec(
            domain=Rectangle(0.0, 1.0, 0.0, 1.0),
            cell_size=1.0,
            interior_points_per_side=1,
        )
        mesh = build_moser_mesh(spec, UniformOpticalWeight())

        self.assertEqual(spec.intervals_per_side, 2)
        self.assertEqual(spec.boundary_point_spacing, 0.5)
        self.assertEqual(mesh.graph.node_count, 8)
        self.assertEqual(mesh.graph.edge_count, 28)
        self.assertEqual(mesh.duplicate_chords_removed, 0)
        mesh.graph.validate()

    def test_shared_cell_boundary_edges_are_deduplicated(self) -> None:
        spec = MoserLatticeSpec(
            domain=Rectangle(0.0, 2.0, 0.0, 1.0),
            cell_size=1.0,
            interior_points_per_side=1,
        )
        mesh = build_moser_mesh(spec, UniformOpticalWeight())

        self.assertEqual(mesh.attempted_cell_chords, 56)
        self.assertEqual(mesh.graph.edge_count, 53)
        self.assertEqual(mesh.duplicate_chords_removed, 3)
        mesh.graph.validate()

    def test_off_lattice_endpoint_is_inserted_within_same_moser_rule(self) -> None:
        spec = MoserLatticeSpec(
            domain=Rectangle(0.0, 1.0, 0.0, 1.0),
            cell_size=1.0,
            interior_points_per_side=1,
        )
        point = (0.25, 0.25)
        mesh = build_moser_mesh(
            spec,
            UniformOpticalWeight(),
            extra_points=(point,),
        )

        self.assertEqual(mesh.graph.node_count, 9)
        self.assertEqual(mesh.graph.edge_count, 36)
        self.assertGreaterEqual(mesh.node_id(point), 0)
        mesh.graph.validate()

    def test_cut_cell_inserts_a_shared_bending_surface(self) -> None:
        spec = MoserLatticeSpec(
            domain=Rectangle(0.0, 1.0, 0.0, 1.0),
            cell_size=1.0,
            interior_points_per_side=1,
        )
        interface = OrientedLine((0.0, 0.25), (-0.5, 1.0))
        mesh = build_moser_mesh(
            spec,
            LineInterfaceOpticalWeight(1.0, 1.5, interface),
            conforming_interface=interface,
        )

        surface_nodes = interface.node_ids(mesh.graph.points, tolerance=1e-11)
        self.assertEqual(mesh.conforming_cut_cells, 1)
        self.assertEqual(len(surface_nodes), 3)
        for node_id, neighbors in enumerate(mesh.graph.adjacency):
            first_distance = interface.signed_distance(mesh.graph.points[node_id])
            for edge in neighbors:
                second_distance = interface.signed_distance(
                    mesh.graph.points[edge.target]
                )
                self.assertFalse(
                    first_distance > 1e-11 and second_distance < -1e-11
                )
                self.assertFalse(
                    first_distance < -1e-11 and second_distance > 1e-11
                )

        middle_surface = min(
            surface_nodes,
            key=lambda node_id: abs(mesh.graph.points[node_id][0] - 0.5),
        )
        neighbor_signs = {
            1 if interface.signed_distance(mesh.graph.points[edge.target]) > 1e-11 else -1
            for edge in mesh.graph.adjacency[middle_surface]
            if abs(interface.signed_distance(mesh.graph.points[edge.target])) > 1e-11
        }
        self.assertEqual(neighbor_signs, {-1, 1})
        mesh.graph.validate()


if __name__ == "__main__":
    unittest.main()
