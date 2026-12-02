from __future__ import annotations

from dataclasses import dataclass
import math
from typing import AbstractSet, Iterable

from .graph import WeightedGraph, UndirectedGraphBuilder
from .solver import (
    DijkstraResult,
    MultiSourceDijkstraResult,
    dijkstra,
    multi_source_dijkstra,
)


@dataclass(frozen=True, slots=True)
class SurfaceFunctionalSample:
    node_id: int
    value: float


@dataclass(frozen=True, slots=True)
class OneTouchPath:
    path: tuple[int, ...]
    surface_node: int
    optical_path: float
    from_start: DijkstraResult
    from_end: DijkstraResult
    surface_functional: tuple[SurfaceFunctionalSample, ...]


@dataclass(frozen=True, slots=True)
class TwoInterfaceFunctionalSample:
    first_surface_node: int
    second_surface_node: int
    value: float


@dataclass(frozen=True, slots=True)
class OrderedTwoInterfacePath:

    path: tuple[int, ...]
    first_surface_node: int
    second_surface_node: int
    optical_path: float
    segment_paths: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    segment_optical_paths: tuple[float, float, float]
    from_start: DijkstraResult
    through_middle: MultiSourceDijkstraResult
    from_end: DijkstraResult
    second_surface_functional: tuple[TwoInterfaceFunctionalSample, ...]


def duplicate_contact_states(
    graph: WeightedGraph, surface_nodes: Iterable[int],
) -> tuple[WeightedGraph, dict[int, int]]:
    surface = frozenset(surface_nodes)
    builder = UndirectedGraphBuilder()
    for point in graph.points:
        builder.add_node(point)
    exits = {node: builder.add_node(graph.points[node]) for node in sorted(surface)}
    for u, neighbors in enumerate(graph.adjacency):
        for edge in neighbors:
            v = edge.target
            if v <= u:
                continue
            if u in surface and v in surface:
                builder.add_edge(u, exits[v], edge.weight)
                builder.add_edge(v, exits[u], edge.weight)
            else:
                for a in (u, exits[u]) if u in surface else (u,):
                    for b in (v, exits[v]) if v in surface else (v,):
                        builder.add_edge(a, b, edge.weight)
    return builder.freeze(), exits


def surface_distance_functional(
    graph: WeightedGraph,
    start: int,
    end: int,
    surface_nodes: Iterable[int],
    *,
    first_contact_only: bool = True,
) -> tuple[DijkstraResult, DijkstraResult, tuple[SurfaceFunctionalSample, ...]]:

    surface = frozenset(surface_nodes)
    if not surface:
        raise ValueError("Constraint surface contains no graph nodes.")
    if start in surface or end in surface:
        raise ValueError("One-touch endpoints must not lie on the constraint surface.")

    absorbing = surface if first_contact_only else frozenset()
    from_start = dijkstra(graph, start, absorbing_nodes=absorbing)
    from_end = dijkstra(graph, end, absorbing_nodes=absorbing)

    samples = tuple(
        SurfaceFunctionalSample(
            node_id=node_id,
            value=from_start.distances[node_id] + from_end.distances[node_id],
        )
        for node_id in sorted(surface)
        if math.isfinite(from_start.distances[node_id])
        and math.isfinite(from_end.distances[node_id])
    )
    if not samples:
        raise RuntimeError("No constraint-surface node is reachable from both endpoints.")
    return from_start, from_end, samples


def one_touch_surface_path(
    graph: WeightedGraph,
    start: int,
    end: int,
    surface_nodes: Iterable[int],
) -> OneTouchPath:

    surface = frozenset(surface_nodes)
    from_start, from_end, samples = surface_distance_functional(
        graph,
        start,
        end,
        surface,
        first_contact_only=True,
    )
    best = min(samples, key=lambda sample: (sample.value, sample.node_id))

    first_branch = from_start.path_to(best.node_id)
    reverse_second_branch = from_end.path_to(best.node_id)
    second_branch = tuple(reversed(reverse_second_branch))
    path = first_branch + second_branch[1:]

    contacts = [node_id for node_id in path if node_id in surface]
    if contacts != [best.node_id]:
        raise RuntimeError("One-touch surface invariant was violated.")
    recovered_cost = graph.path_cost(path)
    if not math.isclose(recovered_cost, best.value, rel_tol=2e-13, abs_tol=2e-13):
        raise RuntimeError("Recovered path cost disagrees with the distance functional.")

    return OneTouchPath(
        path=path,
        surface_node=best.node_id,
        optical_path=best.value,
        from_start=from_start,
        from_end=from_end,
        surface_functional=samples,
    )


def ordered_two_interface_path(
    graph: WeightedGraph,
    start: int,
    end: int,
    first_surface_nodes: Iterable[int],
    second_surface_nodes: Iterable[int],
    *,
    before_nodes: AbstractSet[int],
    middle_nodes: AbstractSet[int],
    after_nodes: AbstractSet[int],
    before_scale: float = 1.0,
    middle_scale: float = 1.0,
    after_scale: float = 1.0,
) -> OrderedTwoInterfacePath:

    first_surface = frozenset(first_surface_nodes)
    second_surface = frozenset(second_surface_nodes)
    if not first_surface or not second_surface:
        raise ValueError("Both ordered interfaces must contain graph nodes.")
    if first_surface & second_surface:
        raise ValueError("Ordered interfaces must have disjoint node sets.")
    if start in first_surface or start in second_surface:
        raise ValueError("Start node must lie away from both interfaces.")
    if end in first_surface or end in second_surface:
        raise ValueError("End node must lie away from both interfaces.")

    before_allowed = frozenset(before_nodes) | first_surface | {start}
    middle_allowed = (
        frozenset(middle_nodes) | first_surface | second_surface
    )
    after_allowed = frozenset(after_nodes) | second_surface | {end}

    from_start = dijkstra(
        graph,
        start,
        absorbing_nodes=first_surface,
        allowed_nodes=before_allowed,
        edge_scale=before_scale,
    )
    entry_labels = {
        node_id: from_start.distances[node_id]
        for node_id in first_surface
        if math.isfinite(from_start.distances[node_id])
    }
    if not entry_labels:
        raise RuntimeError("No first-interface node is reachable from the start.")

    through_middle = multi_source_dijkstra(
        graph,
        entry_labels,
        absorbing_nodes=second_surface,
        allowed_nodes=middle_allowed,
        edge_scale=middle_scale,
        fixed_sources=True,
    )
    from_end = dijkstra(
        graph,
        end,
        absorbing_nodes=second_surface,
        allowed_nodes=after_allowed,
        edge_scale=after_scale,
    )

    samples = tuple(
        TwoInterfaceFunctionalSample(
            first_surface_node=through_middle.source_for(node_id),
            second_surface_node=node_id,
            value=(
                through_middle.distances[node_id]
                + from_end.distances[node_id]
            ),
        )
        for node_id in sorted(second_surface)
        if math.isfinite(through_middle.distances[node_id])
        and math.isfinite(from_end.distances[node_id])
    )
    if not samples:
        raise RuntimeError("No ordered entry/exit pair is reachable.")
    best = min(
        samples,
        key=lambda sample: (
            sample.value,
            sample.second_surface_node,
            sample.first_surface_node,
        ),
    )

    first_path = from_start.path_to(best.first_surface_node)
    middle_path = through_middle.path_to(best.second_surface_node)
    reverse_last_path = from_end.path_to(best.second_surface_node)
    last_path = tuple(reversed(reverse_last_path))
    path = first_path + middle_path[1:] + last_path[1:]

    first_contacts = [node_id for node_id in path if node_id in first_surface]
    second_contacts = [node_id for node_id in path if node_id in second_surface]
    if first_contacts != [best.first_surface_node]:
        raise RuntimeError("First-interface one-contact invariant was violated.")
    if second_contacts != [best.second_surface_node]:
        raise RuntimeError("Second-interface one-contact invariant was violated.")
    if path.index(best.first_surface_node) >= path.index(best.second_surface_node):
        raise RuntimeError("Ordered-interface contact order was violated.")

    segment_costs = (
        before_scale * graph.path_cost(first_path),
        middle_scale * graph.path_cost(middle_path),
        after_scale * graph.path_cost(last_path),
    )
    recovered_cost = sum(segment_costs)
    if not math.isclose(recovered_cost, best.value, rel_tol=2e-13, abs_tol=2e-13):
        raise RuntimeError("Recovered staged path cost disagrees with its functional.")

    return OrderedTwoInterfacePath(
        path=path,
        first_surface_node=best.first_surface_node,
        second_surface_node=best.second_surface_node,
        optical_path=best.value,
        segment_paths=(first_path, middle_path, last_path),
        segment_optical_paths=segment_costs,
        from_start=from_start,
        through_middle=through_middle,
        from_end=from_end,
        second_surface_functional=samples,
    )
