from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import AbstractSet, Mapping

from .graph import WeightedGraph


@dataclass(frozen=True, slots=True)
class DijkstraResult:
    source: int
    distances: tuple[float, ...]
    predecessors: tuple[int | None, ...]
    settled_nodes: int
    edge_relaxations: int

    def path_to(self, target: int) -> tuple[int, ...]:
        if math.isinf(self.distances[target]):
            raise ValueError(f"Node {target} is unreachable from source {self.source}.")

        path: list[int] = []
        current: int | None = target
        while current is not None:
            path.append(current)
            if current == self.source:
                break
            current = self.predecessors[current]
        if path[-1] != self.source:
            raise RuntimeError("Dijkstra predecessor chain does not reach the source.")
        path.reverse()
        return tuple(path)


@dataclass(frozen=True, slots=True)
class MultiSourceDijkstraResult:

    initial_labels: tuple[tuple[int, float], ...]
    distances: tuple[float, ...]
    predecessors: tuple[int | None, ...]
    roots: tuple[int | None, ...]
    settled_nodes: int
    edge_relaxations: int

    @property
    def sources(self) -> tuple[int, ...]:
        return tuple(node_id for node_id, _ in self.initial_labels)

    def source_for(self, target: int) -> int:
        if math.isinf(self.distances[target]):
            raise ValueError(f"Node {target} is unreachable from every source.")
        root = self.roots[target]
        if root is None:
            raise RuntimeError("Reachable node has no multi-source root.")
        return root

    def path_to(self, target: int) -> tuple[int, ...]:

        source = self.source_for(target)
        path: list[int] = []
        current: int | None = target
        while current is not None:
            path.append(current)
            if current == source:
                break
            current = self.predecessors[current]
        if path[-1] != source:
            raise RuntimeError("Multi-source predecessor chain does not reach its root.")
        path.reverse()
        return tuple(path)


def multi_source_dijkstra(
    graph: WeightedGraph,
    initial_distances: Mapping[int, float],
    *,
    absorbing_nodes: AbstractSet[int] = frozenset(),
    allowed_nodes: AbstractSet[int] | None = None,
    edge_scale: float = 1.0,
    fixed_sources: bool = False,
) -> MultiSourceDijkstraResult:

    if not initial_distances:
        raise ValueError("Multi-source Dijkstra requires at least one source.")
    if not math.isfinite(edge_scale) or edge_scale <= 0.0:
        raise ValueError("Dijkstra edge scale must be finite and positive.")

    labels: list[tuple[int, float]] = []
    for source, raw_distance in initial_distances.items():
        if not 0 <= source < graph.node_count:
            raise IndexError(f"Source node {source} is outside the graph.")
        if allowed_nodes is not None and source not in allowed_nodes:
            raise ValueError(f"Source node {source} is outside the allowed region.")
        distance = float(raw_distance)
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("Initial distances must be finite and non-negative.")
        labels.append((source, distance))
    labels.sort()

    distances = [math.inf] * graph.node_count
    predecessors: list[int | None] = [None] * graph.node_count
    roots: list[int | None] = [None] * graph.node_count
    queue: list[tuple[float, int]] = []
    source_set = {source for source, _ in labels}
    for source, distance in labels:
        distances[source] = distance
        roots[source] = source
        heapq.heappush(queue, (distance, source))

    settled = [False] * graph.node_count
    settled_count = 0
    relaxations = 0

    while queue:
        current_distance, u = heapq.heappop(queue)
        if settled[u] or current_distance > distances[u]:
            continue
        settled[u] = True
        settled_count += 1

        if u in absorbing_nodes and u not in source_set:
            continue

        for edge in graph.adjacency[u]:
            if allowed_nodes is not None and edge.target not in allowed_nodes:
                continue
            if fixed_sources and edge.target in source_set:
                continue
            relaxations += 1
            candidate = current_distance + edge_scale * edge.weight
            if candidate < distances[edge.target]:
                distances[edge.target] = candidate
                predecessors[edge.target] = u
                roots[edge.target] = roots[u]
                heapq.heappush(queue, (candidate, edge.target))

    return MultiSourceDijkstraResult(
        initial_labels=tuple(labels),
        distances=tuple(distances),
        predecessors=tuple(predecessors),
        roots=tuple(roots),
        settled_nodes=settled_count,
        edge_relaxations=relaxations,
    )


def dijkstra(
    graph: WeightedGraph,
    source: int,
    *,
    absorbing_nodes: AbstractSet[int] = frozenset(),
    allowed_nodes: AbstractSet[int] | None = None,
    edge_scale: float = 1.0,
) -> DijkstraResult:

    result = multi_source_dijkstra(
        graph,
        {source: 0.0},
        absorbing_nodes=absorbing_nodes,
        allowed_nodes=allowed_nodes,
        edge_scale=edge_scale,
        fixed_sources=False,
    )
    return DijkstraResult(
        source=source,
        distances=result.distances,
        predecessors=result.predecessors,
        settled_nodes=result.settled_nodes,
        edge_relaxations=result.edge_relaxations,
    )
