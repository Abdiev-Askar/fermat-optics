from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

Point = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Edge:

    target: int
    weight: float


@dataclass(frozen=True, slots=True)
class WeightedGraph:

    points: tuple[Point, ...]
    adjacency: tuple[tuple[Edge, ...], ...]

    def __post_init__(self) -> None:
        if len(self.points) != len(self.adjacency):
            raise ValueError("Every graph node must have one adjacency list.")

    @property
    def node_count(self) -> int:
        return len(self.points)

    @property
    def edge_count(self) -> int:

        return sum(len(neighbors) for neighbors in self.adjacency) // 2

    def edge_weight(self, u: int, v: int) -> float:
        for edge in self.adjacency[u]:
            if edge.target == v:
                return edge.weight
        raise KeyError(f"Nodes {u} and {v} are not adjacent.")

    def path_cost(self, path: Iterable[int]) -> float:
        node_ids = list(path)
        return sum(
            self.edge_weight(u, v)
            for u, v in zip(node_ids, node_ids[1:])
        )

    def validate(self) -> None:

        lookup = [
            {edge.target: edge.weight for edge in neighbors}
            for neighbors in self.adjacency
        ]
        for u, neighbors in enumerate(self.adjacency):
            targets: set[int] = set()
            for edge in neighbors:
                if edge.target == u:
                    raise ValueError(f"Self-loop at node {u}.")
                if not 0 <= edge.target < self.node_count:
                    raise ValueError(f"Edge from {u} has invalid target {edge.target}.")
                if edge.target in targets:
                    raise ValueError(f"Duplicate edge {u}->{edge.target}.")
                targets.add(edge.target)
                if not math.isfinite(edge.weight) or edge.weight <= 0.0:
                    raise ValueError(
                        f"Edge {u}->{edge.target} has non-positive or invalid weight."
                    )
                reverse = lookup[edge.target].get(u)
                if reverse is None or not math.isclose(
                    reverse, edge.weight, rel_tol=1e-13, abs_tol=1e-15
                ):
                    raise ValueError(f"Asymmetric edge between nodes {u} and {edge.target}.")


class UndirectedGraphBuilder:

    def __init__(self) -> None:
        self.points: list[Point] = []
        self._adjacency: list[dict[int, float]] = []

    def add_node(self, point: Point) -> int:
        node_id = len(self.points)
        self.points.append((float(point[0]), float(point[1])))
        self._adjacency.append({})
        return node_id

    def add_edge(self, u: int, v: int, weight: float) -> None:
        if u == v:
            return
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("Dijkstra requires every optical edge weight to be finite and positive.")

        old_weight = self._adjacency[u].get(v)
        if old_weight is None:
            self._adjacency[u][v] = weight
            self._adjacency[v][u] = weight
        elif not math.isclose(old_weight, weight, rel_tol=2e-13, abs_tol=2e-15):
            raise ValueError(
                "The same geometric edge received inconsistent optical weights."
            )

    def freeze(self) -> WeightedGraph:
        adjacency = tuple(
            tuple(Edge(target=v, weight=neighbors[v]) for v in sorted(neighbors))
            for neighbors in self._adjacency
        )
        return WeightedGraph(points=tuple(self.points), adjacency=adjacency)
