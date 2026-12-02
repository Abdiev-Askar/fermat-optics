import math
import unittest

from fermat_optics.graph import UndirectedGraphBuilder
from fermat_optics.solver import dijkstra, multi_source_dijkstra


class GraphSolverTests(unittest.TestCase):
    def test_dijkstra_returns_shortest_path_and_auditable_counts(self) -> None:
        builder = UndirectedGraphBuilder()
        for point in ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)):
            builder.add_node(point)
        builder.add_edge(0, 1, 1.0)
        builder.add_edge(1, 2, 1.0)
        builder.add_edge(0, 2, 3.0)
        builder.add_edge(0, 3, 0.5)
        graph = builder.freeze()
        graph.validate()

        result = dijkstra(graph, 0)
        self.assertEqual(result.path_to(2), (0, 1, 2))
        self.assertTrue(math.isclose(result.distances[2], 2.0))
        self.assertEqual(result.settled_nodes, 4)
        self.assertEqual(result.edge_relaxations, 8)

    def test_absorbing_node_is_reached_but_not_crossed(self) -> None:
        builder = UndirectedGraphBuilder()
        for x in range(4):
            builder.add_node((float(x), 0.0))
        for u in range(3):
            builder.add_edge(u, u + 1, 1.0)
        graph = builder.freeze()

        result = dijkstra(graph, 0, absorbing_nodes={1})
        self.assertEqual(result.distances[1], 1.0)
        self.assertTrue(math.isinf(result.distances[2]))
        self.assertTrue(math.isinf(result.distances[3]))

    def test_multi_source_uses_total_label_not_greedy_first_contact(self) -> None:
        builder = UndirectedGraphBuilder()
        for x in range(3):
            builder.add_node((float(x), 0.0))
        builder.add_edge(0, 2, 10.0)
        builder.add_edge(1, 2, 1.0)
        graph = builder.freeze()

        result = multi_source_dijkstra(
            graph,
            {0: 0.0, 1: 1.0},
            fixed_sources=True,
        )
        self.assertEqual(result.source_for(2), 1)
        self.assertEqual(result.path_to(2), (1, 2))
        self.assertTrue(math.isclose(result.distances[2], 2.0))

    def test_allowed_region_scaling_and_fixed_boundary_labels(self) -> None:
        builder = UndirectedGraphBuilder()
        for x in range(3):
            builder.add_node((float(x), 0.0))
        builder.add_edge(0, 1, 1.0)
        builder.add_edge(1, 2, 1.0)
        graph = builder.freeze()

        restricted = dijkstra(
            graph,
            0,
            allowed_nodes={0, 1},
            edge_scale=2.5,
        )
        self.assertTrue(math.isclose(restricted.distances[1], 2.5))
        self.assertTrue(math.isinf(restricted.distances[2]))

        fixed = multi_source_dijkstra(
            graph,
            {0: 0.0, 1: 5.0},
            fixed_sources=True,
        )
        self.assertTrue(math.isclose(fixed.distances[1], 5.0))
        self.assertEqual(fixed.source_for(1), 1)


if __name__ == "__main__":
    unittest.main()
