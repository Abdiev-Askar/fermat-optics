import math
import unittest

from fermat_optics.geometry import Circle, OrientedLine
from fermat_optics.weights import (
    CircleInterfaceOpticalWeight,
    HorizontalInterfaceOpticalWeight,
    LineInterfaceOpticalWeight,
)


class HorizontalInterfaceWeightTests(unittest.TestCase):
    def test_transverse_edge_is_split_at_exact_intersection(self) -> None:
        weight = HorizontalInterfaceOpticalWeight(
            index_above=1.0,
            index_below=2.0,
            interface_y=0.0,
        )
        first = (0.0, 1.0)
        second = (3.0, -2.0)
        expected = math.sqrt(2.0) + 2.0 * math.sqrt(8.0)

        self.assertTrue(math.isclose(weight(first, second), expected, abs_tol=1e-13))
        self.assertTrue(math.isclose(weight(second, first), expected, abs_tol=1e-13))

    def test_edges_ending_on_interface_use_the_correct_half_plane(self) -> None:
        weight = HorizontalInterfaceOpticalWeight(1.2, 1.8)
        self.assertTrue(math.isclose(weight((0.0, 1.0), (1.0, 0.0)), 1.2 * math.sqrt(2)))
        self.assertTrue(math.isclose(weight((0.0, -1.0), (1.0, 0.0)), 1.8 * math.sqrt(2)))

    def test_invalid_indices_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            HorizontalInterfaceOpticalWeight(0.0, 1.5)


class LineInterfaceWeightTests(unittest.TestCase):
    def test_tilted_transverse_edge_is_split_at_exact_intersection(self) -> None:
        interface = OrientedLine((0.0, 0.0), (-1.0, 1.0))
        weight = LineInterfaceOpticalWeight(1.0, 2.0, interface)
        first = (0.0, 1.0)
        second = (1.0, 0.0)
        expected = 3.0 / math.sqrt(2.0)

        self.assertTrue(math.isclose(weight(first, second), expected, abs_tol=1e-13))
        self.assertTrue(math.isclose(weight(second, first), expected, abs_tol=1e-13))

    def test_tilted_edge_ending_on_interface_uses_endpoint_side(self) -> None:
        interface = OrientedLine((0.0, 0.0), (-1.0, 1.0))
        weight = LineInterfaceOpticalWeight(1.2, 1.8, interface)
        contact = (0.5, 0.5)

        self.assertTrue(
            math.isclose(weight((0.0, 1.0), contact), 1.2 / math.sqrt(2.0))
        )
        self.assertTrue(
            math.isclose(weight((1.0, 0.0), contact), 1.8 / math.sqrt(2.0))
        )


class CircleInterfaceWeightTests(unittest.TestCase):
    def test_nonintersecting_chord_uses_one_material(self) -> None:
        interface = Circle((0.0, 0.0), 1.0)
        weight = CircleInterfaceOpticalWeight(1.2, 1.8, interface)

        self.assertTrue(math.isclose(weight((-2.0, 2.0), (2.0, 2.0)), 4.8))

    def test_diameter_chord_is_split_at_both_exact_intersections(self) -> None:
        interface = Circle((0.0, 0.0), 1.0)
        weight = CircleInterfaceOpticalWeight(1.0, 1.5, interface)
        expected = 2.0 * 1.0 + 2.0 * 1.5

        self.assertTrue(math.isclose(weight((-2.0, 0.0), (2.0, 0.0)), expected))
        self.assertTrue(math.isclose(weight((2.0, 0.0), (-2.0, 0.0)), expected))

    def test_boundary_endpoint_uses_the_material_of_the_open_segment(self) -> None:
        interface = Circle((0.0, 0.0), 1.0)
        weight = CircleInterfaceOpticalWeight(1.2, 1.8, interface)

        self.assertTrue(math.isclose(weight((-2.0, 0.0), (-1.0, 0.0)), 1.2))
        self.assertTrue(math.isclose(weight((-1.0, 0.0), (0.0, 0.0)), 1.8))


if __name__ == "__main__":
    unittest.main()
