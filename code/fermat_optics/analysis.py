from __future__ import annotations

import math
from typing import Iterable, Sequence

from .graph import Point


def _subtract(first: Point, second: Point) -> Point:
    return (first[0] - second[0], first[1] - second[1])


def _dot(first: Point, second: Point) -> float:
    return first[0] * second[0] + first[1] * second[1]


def _norm(vector: Point) -> float:
    return math.hypot(vector[0], vector[1])


def acute_angle_to_normal(direction: Point, normal: Point) -> float:

    denominator = _norm(direction) * _norm(normal)
    if denominator == 0.0:
        raise ValueError("Angle is undefined for a zero vector.")
    cosine = abs(_dot(direction, normal)) / denominator
    cosine = min(1.0, max(0.0, cosine))
    return math.acos(cosine)


def reflection_angle_residual(
    before: Point,
    contact: Point,
    after: Point,
    normal: Point,
) -> tuple[float, float, float]:

    incoming = _subtract(contact, before)
    outgoing = _subtract(after, contact)
    incidence = acute_angle_to_normal(incoming, normal)
    reflection = acute_angle_to_normal(outgoing, normal)
    return incidence, reflection, abs(incidence - reflection)


def snell_law_residual(
    before: Point,
    contact: Point,
    after: Point,
    normal: Point,
    index_before: float,
    index_after: float,
) -> tuple[float, float, float, float]:

    for value in (index_before, index_after):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Refractive indices must be finite and positive.")
    incoming = _subtract(contact, before)
    outgoing = _subtract(after, contact)
    incidence = acute_angle_to_normal(incoming, normal)
    refraction = acute_angle_to_normal(outgoing, normal)
    normal_length = _norm(normal)
    tangent = (-normal[1] / normal_length, normal[0] / normal_length)
    incoming_tangent = _dot(incoming, tangent) / _norm(incoming)
    outgoing_tangent = _dot(outgoing, tangent) / _norm(outgoing)
    signed = (
        index_before * incoming_tangent
        - index_after * outgoing_tangent
    )
    return incidence, refraction, signed, abs(signed)


def point_to_segment_distance(point: Point, first: Point, second: Point) -> float:
    segment = _subtract(second, first)
    denominator = _dot(segment, segment)
    if denominator == 0.0:
        return _norm(_subtract(point, first))
    relative = _subtract(point, first)
    parameter = min(1.0, max(0.0, _dot(relative, segment) / denominator))
    projection = (
        first[0] + parameter * segment[0],
        first[1] + parameter * segment[1],
    )
    return _norm(_subtract(point, projection))


def point_to_polyline_distance(point: Point, polyline: Sequence[Point]) -> float:
    if len(polyline) < 2:
        raise ValueError("A polyline must contain at least two points.")
    return min(
        point_to_segment_distance(point, first, second)
        for first, second in zip(polyline, polyline[1:])
    )


def sample_polyline(
    polyline: Sequence[Point],
    samples_per_segment: int = 50,
) -> tuple[Point, ...]:
    if len(polyline) < 2:
        raise ValueError("A polyline must contain at least two points.")
    if samples_per_segment < 1:
        raise ValueError("samples_per_segment must be positive.")

    samples: list[Point] = []
    for segment_index, (first, second) in enumerate(zip(polyline, polyline[1:])):
        start = 0 if segment_index == 0 else 1
        for index in range(start, samples_per_segment + 1):
            parameter = index / samples_per_segment
            samples.append(
                (
                    first[0] + parameter * (second[0] - first[0]),
                    first[1] + parameter * (second[1] - first[1]),
                )
            )
    return tuple(samples)


def approximate_polyline_hausdorff_distance(
    first: Sequence[Point],
    second: Sequence[Point],
    samples_per_segment: int = 50,
) -> float:

    first_samples = sample_polyline(first, samples_per_segment)
    second_samples = sample_polyline(second, samples_per_segment)
    first_to_second = max(
        point_to_polyline_distance(point, second) for point in first_samples
    )
    second_to_first = max(
        point_to_polyline_distance(point, first) for point in second_samples
    )
    return max(first_to_second, second_to_first)


def count_nodes_on_surface(path: Iterable[int], surface_nodes: set[int]) -> int:
    return sum(node_id in surface_nodes for node_id in path)
