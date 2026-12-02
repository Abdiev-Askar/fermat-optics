from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Protocol

from .geometry import Circle, OrientedLine, euclidean_distance
from .graph import Point


class EdgeWeight(Protocol):
    def __call__(self, first: Point, second: Point) -> float: ...


@dataclass(frozen=True, slots=True)
class UniformOpticalWeight:

    refractive_index: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.refractive_index) or self.refractive_index <= 0.0:
            raise ValueError("Refractive index must be finite and positive.")

    def __call__(self, first: Point, second: Point) -> float:
        return self.refractive_index * euclidean_distance(first, second)


@dataclass(frozen=True, slots=True)
class HorizontalInterfaceOpticalWeight:

    index_above: float
    index_below: float
    interface_y: float = 0.0
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_above, "index_above"),
            (self.index_below, "index_below"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.interface_y):
            raise ValueError("Interface coordinate must be finite.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    @property
    def interface_index(self) -> float:
        return 0.5 * (self.index_above + self.index_below)

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        first_offset = first[1] - self.interface_y
        second_offset = second[1] - self.interface_y
        first_on = abs(first_offset) <= self.tolerance
        second_on = abs(second_offset) <= self.tolerance

        if first_on and second_on:
            return self.interface_index * length
        if first_offset >= -self.tolerance and second_offset >= -self.tolerance:
            return self.index_above * length
        if first_offset <= self.tolerance and second_offset <= self.tolerance:
            return self.index_below * length

        parameter = -first_offset / (second_offset - first_offset)
        if not 0.0 < parameter < 1.0:
            raise RuntimeError("A transverse interface crossing was not bracketed.")
        first_length = parameter * length
        second_length = (1.0 - parameter) * length
        first_index = self.index_above if first_offset > 0.0 else self.index_below
        second_index = self.index_above if second_offset > 0.0 else self.index_below
        return first_index * first_length + second_index * second_length


@dataclass(frozen=True, slots=True)
class LineInterfaceOpticalWeight:

    index_positive: float
    index_negative: float
    interface: OrientedLine
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_positive, "index_positive"),
            (self.index_negative, "index_negative"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    @property
    def interface_index(self) -> float:
        return 0.5 * (self.index_positive + self.index_negative)

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        first_offset = self.interface.signed_distance(first)
        second_offset = self.interface.signed_distance(second)
        first_on = abs(first_offset) <= self.tolerance
        second_on = abs(second_offset) <= self.tolerance

        if first_on and second_on:
            return self.interface_index * length
        if first_offset >= -self.tolerance and second_offset >= -self.tolerance:
            return self.index_positive * length
        if first_offset <= self.tolerance and second_offset <= self.tolerance:
            return self.index_negative * length

        parameter = -first_offset / (second_offset - first_offset)
        if not 0.0 < parameter < 1.0:
            raise RuntimeError("A transverse line-interface crossing was not bracketed.")
        first_length = parameter * length
        second_length = (1.0 - parameter) * length
        first_index = (
            self.index_positive if first_offset > 0.0 else self.index_negative
        )
        second_index = (
            self.index_positive if second_offset > 0.0 else self.index_negative
        )
        return first_index * first_length + second_index * second_length


class ClosedRegionBoundary(Protocol):
    def signed_distance(self, point: Point) -> float: ...

    def segment_intersection_parameters(
        self, first: Point, second: Point, tolerance: float,
    ) -> tuple[float, ...]: ...


@dataclass(frozen=True, slots=True)
class RegionInterfaceOpticalWeight:

    index_outside: float
    index_inside: float
    interface: ClosedRegionBoundary
    tolerance: float = 1e-12

    def __post_init__(self) -> None:
        for value, name in (
            (self.index_outside, "index_outside"),
            (self.index_inside, "index_inside"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("Interface tolerance must be finite and non-negative.")

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        roots = self.interface.segment_intersection_parameters(
            first,
            second,
            tolerance=self.tolerance,
        )
        parameter_tolerance = self.tolerance / length
        interior_roots = tuple(
            root
            for root in roots
            if parameter_tolerance < root < 1.0 - parameter_tolerance
        )
        boundaries = (0.0, *interior_roots, 1.0)
        optical_length = 0.0
        for lower, upper in zip(boundaries, boundaries[1:]):
            if upper - lower <= parameter_tolerance:
                continue
            midpoint = 0.5 * (lower + upper)
            point = (
                first[0] + midpoint * (second[0] - first[0]),
                first[1] + midpoint * (second[1] - first[1]),
            )
            index = (
                self.index_outside
                if self.interface.signed_distance(point) >= 0.0
                else self.index_inside
            )
            optical_length += index * (upper - lower) * length
        return optical_length


class CircleInterfaceOpticalWeight(RegionInterfaceOpticalWeight):
    pass


@dataclass(frozen=True, slots=True)
class GaussLegendreOpticalWeight:

    refractive_index: Callable[[float, float], float]

    _nodes = (
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    )
    _weights = (
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    )

    def __call__(self, first: Point, second: Point) -> float:
        length = euclidean_distance(first, second)
        if length == 0.0:
            raise ValueError("An optical edge cannot have zero length.")

        total = 0.0
        for node, quadrature_weight in zip(self._nodes, self._weights):
            parameter = 0.5 * (node + 1.0)
            x = first[0] + parameter * (second[0] - first[0])
            y = first[1] + parameter * (second[1] - first[1])
            index = float(self.refractive_index(x, y))
            if not math.isfinite(index) or index <= 0.0:
                raise ValueError("Refractive-index field must remain finite and positive.")
            total += quadrature_weight * index
        return 0.5 * length * total
