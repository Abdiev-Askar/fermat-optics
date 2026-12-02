from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Hashable, Iterable, Protocol

from .geometry import Circle, OrientedLine, Rectangle
from .graph import Point, UndirectedGraphBuilder, WeightedGraph
from .weights import EdgeWeight

NodeKey = Hashable


class ConformingBoundary(Protocol):

    def signed_distance(self, point: Point) -> float: ...

    def points_in_rectangle(
        self, rectangle: Rectangle, intervals: int, tolerance: float,
    ) -> tuple[Point, ...]: ...

    def chord_is_admissible(
        self, first: Point, second: Point, material_side: int, tolerance: float,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class MoserLatticeSpec:

    domain: Rectangle
    cell_size: float
    interior_points_per_side: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.cell_size) or self.cell_size <= 0.0:
            raise ValueError("Cell size h must be finite and positive.")
        if (
            not isinstance(self.interior_points_per_side, int)
            or self.interior_points_per_side < 0
        ):
            raise ValueError("The number of interior side points must be a non-negative integer.")

        for extent, name in (
            (self.domain.width, "width"),
            (self.domain.height, "height"),
        ):
            cell_count = extent / self.cell_size
            if not math.isclose(cell_count, round(cell_count), rel_tol=0.0, abs_tol=1e-10):
                raise ValueError(
                    f"Domain {name} must be an integer multiple of cell size h."
                )

    @property
    def intervals_per_side(self) -> int:
        return self.interior_points_per_side + 1

    @property
    def boundary_point_spacing(self) -> float:
        return self.cell_size / self.intervals_per_side

    @property
    def cells_x(self) -> int:
        return round(self.domain.width / self.cell_size)

    @property
    def cells_y(self) -> int:
        return round(self.domain.height / self.cell_size)


@dataclass(frozen=True, slots=True)
class MoserMesh:
    graph: WeightedGraph
    spec: MoserLatticeSpec
    point_ids: dict[Point, int]
    cell_count: int
    attempted_cell_chords: int
    conforming_cut_cells: int = 0
    rejected_interface_chords: int = 0

    @property
    def duplicate_chords_removed(self) -> int:
        return self.attempted_cell_chords - self.graph.edge_count

    def node_id(self, point: Point, tolerance: float = 1e-11) -> int:
        direct = self.point_ids.get((float(point[0]), float(point[1])))
        if direct is not None:
            return direct
        for candidate, node_id in self.point_ids.items():
            if (
                abs(candidate[0] - point[0]) <= tolerance
                and abs(candidate[1] - point[1]) <= tolerance
            ):
                return node_id
        raise KeyError(f"Point {point} is not a node in this Moser mesh.")


def _cells_containing_coordinate(
    coordinate: float,
    lower: float,
    cell_size: float,
    cell_count: int,
    tolerance: float = 1e-11,
) -> tuple[int, ...]:
    scaled = (coordinate - lower) / cell_size
    nearest_integer = round(scaled)

    if math.isclose(scaled, nearest_integer, rel_tol=0.0, abs_tol=tolerance):
        candidates = (nearest_integer - 1, nearest_integer)
    else:
        candidates = (math.floor(scaled),)
    return tuple(index for index in candidates if 0 <= index < cell_count)


def build_moser_mesh(
    spec: MoserLatticeSpec,
    edge_weight: EdgeWeight,
    extra_points: Iterable[Point] = (),
    *,
    conforming_interface: OrientedLine | Circle | ConformingBoundary | None = None,
) -> MoserMesh:

    builder = UndirectedGraphBuilder()
    key_to_id: dict[NodeKey, int] = {}
    coordinate_to_key: dict[tuple[float, float], NodeKey] = {}
    cell_keys: dict[tuple[int, int], set[NodeKey]] = {}
    intervals = spec.intervals_per_side
    step = spec.boundary_point_spacing

    def coordinate_key(point: Point) -> tuple[float, float]:
        return (round(point[0], 12), round(point[1], 12))

    def lattice_point(key: tuple[int, int]) -> Point:
        gx, gy = key
        return (
            spec.domain.xmin + gx * step,
            spec.domain.ymin + gy * step,
        )

    def register_lattice_key(key: tuple[int, int]) -> int:
        node_id = key_to_id.get(key)
        if node_id is None:
            point = lattice_point(key)
            node_id = builder.add_node(point)
            key_to_id[key] = node_id
            coordinate_to_key[coordinate_key(point)] = key
        return node_id

    def register_coordinate(point: Point, category: str) -> NodeKey:
        rounded = coordinate_key(point)
        existing = coordinate_to_key.get(rounded)
        if existing is not None:
            return existing
        key: NodeKey = (category, rounded[0], rounded[1])
        key_to_id[key] = builder.add_node(point)
        coordinate_to_key[rounded] = key
        return key

    for cell_x in range(spec.cells_x):
        for cell_y in range(spec.cells_y):
            left = cell_x * intervals
            bottom = cell_y * intervals
            keys: set[NodeKey] = set()
            for offset in range(intervals + 1):
                keys.add((left + offset, bottom))
                keys.add((left + offset, bottom + intervals))
                keys.add((left, bottom + offset))
                keys.add((left + intervals, bottom + offset))
            for key in keys:
                register_lattice_key(key)  # type: ignore[arg-type]
            cell_keys[(cell_x, cell_y)] = keys

    rounded_extra_to_key: dict[tuple[float, float], NodeKey] = {}
    for point_index, raw_point in enumerate(extra_points):
        point = (float(raw_point[0]), float(raw_point[1]))
        if not spec.domain.contains(point):
            raise ValueError(f"Extra point {point} lies outside the lattice domain.")

        grid_x = round((point[0] - spec.domain.xmin) / step)
        grid_y = round((point[1] - spec.domain.ymin) / step)
        lattice_key = (grid_x, grid_y)
        lattice_coordinates = lattice_point(lattice_key)
        if (
            abs(lattice_coordinates[0] - point[0]) <= 1e-11
            and abs(lattice_coordinates[1] - point[1]) <= 1e-11
            and lattice_key in key_to_id
        ):
            key: NodeKey = lattice_key
        else:
            rounded = (round(point[0], 14), round(point[1], 14))
            key = rounded_extra_to_key.get(rounded, ("extra", point_index))
            if key not in key_to_id:
                key_to_id[key] = builder.add_node(point)
                rounded_extra_to_key[rounded] = key
                coordinate_to_key[coordinate_key(point)] = key

        containing_x = _cells_containing_coordinate(
            point[0], spec.domain.xmin, spec.cell_size, spec.cells_x
        )
        containing_y = _cells_containing_coordinate(
            point[1], spec.domain.ymin, spec.cell_size, spec.cells_y
        )
        for cell_x in containing_x:
            for cell_y in containing_y:
                cell_keys[(cell_x, cell_y)].add(key)

    cut_cells: set[tuple[int, int]] = set()
    interface_tolerance = max(1e-12, spec.cell_size * 1e-11)
    if conforming_interface is not None:
        for cell_x in range(spec.cells_x):
            for cell_y in range(spec.cells_y):
                cell = Rectangle(
                    spec.domain.xmin + cell_x * spec.cell_size,
                    spec.domain.xmin + (cell_x + 1) * spec.cell_size,
                    spec.domain.ymin + cell_y * spec.cell_size,
                    spec.domain.ymin + (cell_y + 1) * spec.cell_size,
                )
                if isinstance(conforming_interface, Circle):
                    interface_points = conforming_interface.arc_points_in_rectangle(
                        cell,
                        intervals,
                        tolerance=interface_tolerance,
                    )
                    if not interface_points:
                        continue
                elif not isinstance(conforming_interface, OrientedLine):
                    interface_points = conforming_interface.points_in_rectangle(
                        cell, intervals, interface_tolerance,
                    )
                    if not interface_points:
                        continue
                else:
                    corner_distances = (
                        conforming_interface.signed_distance((cell.xmin, cell.ymin)),
                        conforming_interface.signed_distance((cell.xmax, cell.ymin)),
                        conforming_interface.signed_distance((cell.xmax, cell.ymax)),
                        conforming_interface.signed_distance((cell.xmin, cell.ymax)),
                    )
                    if not (
                        min(corner_distances) < -interface_tolerance
                        and max(corner_distances) > interface_tolerance
                    ):
                        continue
                    intersections = conforming_interface.rectangle_intersections(
                        cell,
                        tolerance=interface_tolerance,
                    )
                    if len(intersections) != 2:
                        raise RuntimeError(
                            "A line cutting a convex main cell must have two boundary intersections."
                        )
                    first, second = intersections
                    interface_points = tuple(
                        (
                            first[0] + offset * (second[0] - first[0]) / intervals,
                            first[1] + offset * (second[1] - first[1]) / intervals,
                        )
                        for offset in range(intervals + 1)
                    )

                cut_cells.add((cell_x, cell_y))
                for point in interface_points:
                    key = register_coordinate(point, "interface")
                    cell_keys[(cell_x, cell_y)].add(key)

    attempted_chords = 0
    rejected_interface_chords = 0

    def connect_complete(node_ids: list[int], material_side: int = 0) -> None:
        nonlocal attempted_chords, rejected_interface_chords
        for first_id, second_id in combinations(node_ids, 2):
            first = builder.points[first_id]
            second = builder.points[second_id]
            if (conforming_interface is not None
                and not isinstance(conforming_interface, (Circle, OrientedLine))
                and not conforming_interface.chord_is_admissible(
                    first, second, material_side, interface_tolerance,
                )):
                rejected_interface_chords += 1
                continue
            if (
                isinstance(conforming_interface, Circle)
                and material_side > 0
                and not conforming_interface.outside_chord_is_admissible(
                    first,
                    second,
                    tolerance=interface_tolerance,
                    allow_interior_tangency=False,
                )
            ):
                rejected_interface_chords += 1
                continue
            attempted_chords += 1
            builder.add_edge(first_id, second_id, edge_weight(first, second))

    for cell_index, keys in cell_keys.items():
        node_ids = sorted(key_to_id[key] for key in keys)
        if conforming_interface is None or cell_index not in cut_cells:
            connect_complete(node_ids)
            continue

        positive_ids = [
            node_id
            for node_id in node_ids
            if conforming_interface.signed_distance(builder.points[node_id])
            >= -interface_tolerance
        ]
        negative_ids = [
            node_id
            for node_id in node_ids
            if conforming_interface.signed_distance(builder.points[node_id])
            <= interface_tolerance
        ]
        connect_complete(positive_ids, material_side=1)
        connect_complete(negative_ids, material_side=-1)

    graph = builder.freeze()
    point_ids = {point: node_id for node_id, point in enumerate(graph.points)}
    return MoserMesh(
        graph=graph,
        spec=spec,
        point_ids=point_ids,
        cell_count=spec.cells_x * spec.cells_y,
        attempted_cell_chords=attempted_chords,
        conforming_cut_cells=len(cut_cells),
        rejected_interface_chords=rejected_interface_chords,
    )
