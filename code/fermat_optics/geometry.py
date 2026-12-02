from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

from .graph import Point
from .circle_reference import stationary_circle_contacts


def real_quadratic_roots(a: float, b: float, c: float) -> tuple[float, ...]:
    scale = max(abs(a), abs(b), abs(c), 1e-30)
    if abs(a) <= 1e-13*scale:
        return (-c/b,) if abs(b) > 1e-13*scale else ()
    discriminant = b*b-4*a*c
    if discriminant < -1e-13*(b*b+abs(4*a*c)+1e-30):
        return ()
    root = math.sqrt(max(0.0, discriminant))
    q = -0.5*(b+math.copysign(root, b))
    if abs(q) < 1e-28:
        return (-b/(2*a),)
    return (q/a, c/q)


@dataclass(frozen=True, slots=True)
class Rectangle:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def __post_init__(self) -> None:
        values = (self.xmin, self.xmax, self.ymin, self.ymax)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Domain bounds must be finite.")
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError("Rectangle must have positive width and height.")

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    def contains(self, point: Point, tolerance: float = 1e-12) -> bool:
        x, y = point
        return (
            self.xmin - tolerance <= x <= self.xmax + tolerance
            and self.ymin - tolerance <= y <= self.ymax + tolerance
        )


@dataclass(frozen=True, slots=True)
class Circle:

    center: Point
    radius: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in self.center):
            raise ValueError("Circle center coordinates must be finite.")
        if not math.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("Circle radius must be finite and positive.")

    def signed_distance(self, point: Point) -> float:
        return euclidean_distance(point, self.center) - self.radius

    def normal(self, point: Point) -> Point:

        offset_x = point[0] - self.center[0]
        offset_y = point[1] - self.center[1]
        length = math.hypot(offset_x, offset_y)
        if length == 0.0:
            raise ValueError("The circle normal is undefined at its center.")
        return (offset_x / length, offset_y / length)

    def point_at(self, angle: float) -> Point:
        if not math.isfinite(angle):
            raise ValueError("Circle angle must be finite.")
        return (
            self.center[0] + self.radius * math.cos(angle),
            self.center[1] + self.radius * math.sin(angle),
        )

    def angle_of(self, point: Point) -> float:
        return math.atan2(point[1] - self.center[1], point[0] - self.center[0])

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )

    def segment_intersection_parameters(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> tuple[float, ...]:

        direction_x = second[0] - first[0]
        direction_y = second[1] - first[1]
        a = direction_x * direction_x + direction_y * direction_y
        if a == 0.0:
            raise ValueError("A segment must have positive length.")

        relative_x = first[0] - self.center[0]
        relative_y = first[1] - self.center[1]
        b = 2.0 * (relative_x * direction_x + relative_y * direction_y)
        c = (
            relative_x * relative_x
            + relative_y * relative_y
            - self.radius * self.radius
        )
        discriminant = b * b - 4.0 * a * c
        scale = max(
            self.radius,
            euclidean_distance(first, self.center),
            euclidean_distance(second, self.center),
            1.0,
        )
        discriminant_tolerance = 16.0 * a * scale * max(tolerance, 1e-15)
        if discriminant < -discriminant_tolerance:
            return ()
        if abs(discriminant) <= discriminant_tolerance:
            raw_roots = (-b / (2.0 * a),)
        else:
            square_root = math.sqrt(max(0.0, discriminant))
            raw_roots = (
                (-b - square_root) / (2.0 * a),
                (-b + square_root) / (2.0 * a),
            )

        parameter_tolerance = tolerance / math.sqrt(a)
        roots: list[float] = []
        for root in raw_roots:
            if root < -parameter_tolerance or root > 1.0 + parameter_tolerance:
                continue
            root = min(1.0, max(0.0, root))
            if not any(abs(root - existing) <= parameter_tolerance for existing in roots):
                roots.append(root)
        roots.sort()
        return tuple(roots)

    def segment_intersections(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        return tuple(
            (
                first[0] + parameter * (second[0] - first[0]),
                first[1] + parameter * (second[1] - first[1]),
            )
            for parameter in self.segment_intersection_parameters(
                first,
                second,
                tolerance,
            )
        )

    def rectangle_intersections(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        corners = (
            (rectangle.xmin, rectangle.ymin),
            (rectangle.xmax, rectangle.ymin),
            (rectangle.xmax, rectangle.ymax),
            (rectangle.xmin, rectangle.ymax),
        )
        intersections: list[Point] = []
        for first, second in zip(corners, corners[1:] + corners[:1]):
            for intersection in self.segment_intersections(first, second, tolerance):
                if not any(
                    euclidean_distance(intersection, existing) <= 4.0 * tolerance
                    for existing in intersections
                ):
                    intersections.append(intersection)
        intersections.sort(key=self.angle_of)
        return tuple(intersections)

    def arc_intervals_in_rectangle(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[tuple[float, float], ...]:

        contacts = self.rectangle_intersections(rectangle, tolerance)
        turn = 2.0 * math.pi
        if not contacts:
            cx, cy = self.center
            if (rectangle.contains((cx-self.radius, cy), tolerance)
                and rectangle.contains((cx+self.radius, cy), tolerance)
                and rectangle.contains((cx, cy-self.radius), tolerance)
                and rectangle.contains((cx, cy+self.radius), tolerance)):
                return ((0.0, turn),)
            return ()

        angles = [self.angle_of(point) for point in contacts]
        spans = [end-start for start, end in
                 zip(angles, angles[1:] + [angles[0]+turn])]
        inside = [rectangle.contains(self.point_at(start+span/2), tolerance)
                  for start, span in zip(angles, spans)]
        if all(inside):
            return ((angles[0], angles[0]+turn),)

        arcs = []
        for index in range(len(angles)):
            if not inside[index] or inside[index-1]:
                continue
            span = 0.0
            cursor = index
            while inside[cursor % len(angles)]:
                span += spans[cursor % len(angles)]
                cursor += 1
            arcs.append((angles[index], angles[index]+span))
        return tuple(arcs)

    def arc_points_in_rectangle(
        self,
        rectangle: Rectangle,
        intervals: int,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:

        if intervals < 1:
            raise ValueError("Arc interval count must be positive.")
        samples = list(self.rectangle_intersections(rectangle, tolerance))
        for start, end in self.arc_intervals_in_rectangle(rectangle, tolerance):
            closed = math.isclose(end-start, 2.0*math.pi, rel_tol=0.0, abs_tol=1e-13)
            count = max(4, intervals) if closed else intervals
            for offset in range(count if closed else count+1):
                point = self.point_at(start+offset*(end-start)/count)
                if not any(euclidean_distance(point, other) <= 4.0*tolerance
                           for other in samples):
                    samples.append(point)
        return tuple(samples)

    def outside_chord_is_admissible(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
        *,
        allow_interior_tangency: bool = True,
    ) -> bool:

        direction_x = second[0] - first[0]
        direction_y = second[1] - first[1]
        denominator = direction_x * direction_x + direction_y * direction_y
        if denominator == 0.0:
            return False
        center_offset_x = self.center[0] - first[0]
        center_offset_y = self.center[1] - first[1]
        parameter = (
            center_offset_x * direction_x + center_offset_y * direction_y
        ) / denominator
        parameter = min(1.0, max(0.0, parameter))
        closest = (
            first[0] + parameter * direction_x,
            first[1] + parameter * direction_y,
        )
        clearance = euclidean_distance(closest, self.center) - self.radius
        endpoint_margin = tolerance / math.sqrt(denominator)
        if (not allow_interior_tangency and abs(clearance) <= tolerance
            and endpoint_margin < parameter < 1.0-endpoint_margin):
            return False
        return clearance >= -tolerance


@dataclass(frozen=True, slots=True)
class LineSegment:

    first: Point
    second: Point

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (*self.first, *self.second)):
            raise ValueError("Segment endpoints must be finite.")
        if self.length == 0.0:
            raise ValueError("A line segment must have positive length.")

    @property
    def vector(self) -> Point:
        return (self.second[0] - self.first[0], self.second[1] - self.first[1])

    @property
    def length(self) -> float:
        return euclidean_distance(self.first, self.second)

    @property
    def unit_tangent(self) -> Point:
        vector_x, vector_y = self.vector
        return (vector_x / self.length, vector_y / self.length)

    def point_at(self, parameter: float) -> Point:
        if not math.isfinite(parameter) or not 0.0 <= parameter <= 1.0:
            raise ValueError("Segment parameter must lie in [0, 1].")
        vector_x, vector_y = self.vector
        return (
            self.first[0] + parameter * vector_x,
            self.first[1] + parameter * vector_y,
        )

    def parameter_of(self, point: Point) -> float:
        vector_x, vector_y = self.vector
        denominator = vector_x * vector_x + vector_y * vector_y
        return (
            (point[0] - self.first[0]) * vector_x
            + (point[1] - self.first[1]) * vector_y
        ) / denominator

    def contains(self, point: Point, tolerance: float = 1e-12) -> bool:
        parameter = self.parameter_of(point)
        if parameter < -tolerance / self.length:
            return False
        if parameter > 1.0 + tolerance / self.length:
            return False
        projection = self.point_at(min(1.0, max(0.0, parameter)))
        return euclidean_distance(point, projection) <= tolerance

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
        *,
        include_endpoints: bool = True,
    ) -> tuple[int, ...]:
        nodes: list[int] = []
        parameter_tolerance = tolerance / self.length
        for node_id, point in enumerate(points):
            if not self.contains(point, tolerance):
                continue
            parameter = self.parameter_of(point)
            if not include_endpoints and (
                parameter <= parameter_tolerance
                or parameter >= 1.0 - parameter_tolerance
            ):
                continue
            nodes.append(node_id)
        return tuple(nodes)

    def supporting_line_toward(self, positive_point: Point) -> OrientedLine:

        vector_x, vector_y = self.vector
        line = OrientedLine(self.first, (-vector_y, vector_x))
        distance = line.signed_distance(positive_point)
        if abs(distance) <= 1e-15:
            raise ValueError("Positive-side point must not lie on the segment line.")
        if distance > 0.0:
            return line
        return OrientedLine(self.first, (vector_y, -vector_x))


@dataclass(frozen=True, slots=True)
class Triangle:

    first: Point
    second: Point
    third: Point

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value)
            for point in self.vertices
            for value in point
        ):
            raise ValueError("Triangle vertices must be finite.")
        first_vector = (
            self.second[0] - self.first[0],
            self.second[1] - self.first[1],
        )
        second_vector = (
            self.third[0] - self.first[0],
            self.third[1] - self.first[1],
        )
        doubled_area = (
            first_vector[0] * second_vector[1]
            - first_vector[1] * second_vector[0]
        )
        if abs(doubled_area) <= 1e-15:
            raise ValueError("Triangle vertices must not be collinear.")

    @property
    def vertices(self) -> tuple[Point, Point, Point]:
        return (self.first, self.second, self.third)

    @property
    def centroid(self) -> Point:
        return (
            (self.first[0] + self.second[0] + self.third[0]) / 3.0,
            (self.first[1] + self.second[1] + self.third[1]) / 3.0,
        )

    @property
    def edges(self) -> tuple[LineSegment, LineSegment, LineSegment]:
        return (
            LineSegment(self.first, self.second),
            LineSegment(self.second, self.third),
            LineSegment(self.third, self.first),
        )

    @property
    def inward_lines(self) -> tuple[OrientedLine, OrientedLine, OrientedLine]:
        return tuple(
            edge.supporting_line_toward(self.centroid) for edge in self.edges
        )

    def contains(
        self,
        point: Point,
        tolerance: float = 1e-12,
        *,
        strict: bool = False,
    ) -> bool:
        distances = tuple(line.signed_distance(point) for line in self.inward_lines)
        if strict:
            return all(distance > tolerance for distance in distances)
        return all(distance >= -tolerance for distance in distances)


@dataclass(frozen=True, slots=True)
class HorizontalLine:

    y: float

    def signed_distance(self, point: Point) -> float:
        return point[1] - self.y

    def normal(self, _point: Point | None = None) -> Point:
        return (0.0, 1.0)

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )


@dataclass(frozen=True, slots=True)
class OrientedLine:

    point: Point
    normal_direction: Point

    def __post_init__(self) -> None:
        values = (*self.point, *self.normal_direction)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Line data must be finite.")
        if math.hypot(*self.normal_direction) == 0.0:
            raise ValueError("A line normal cannot be the zero vector.")

    @property
    def unit_normal(self) -> Point:
        length = math.hypot(*self.normal_direction)
        return (
            self.normal_direction[0] / length,
            self.normal_direction[1] / length,
        )

    @property
    def unit_tangent(self) -> Point:
        normal_x, normal_y = self.unit_normal
        return (normal_y, -normal_x)

    def signed_distance(self, point: Point) -> float:
        normal_x, normal_y = self.unit_normal
        return (
            (point[0] - self.point[0]) * normal_x
            + (point[1] - self.point[1]) * normal_y
        )

    def normal(self, _point: Point | None = None) -> Point:
        return self.unit_normal

    def tangential_coordinate(self, point: Point) -> float:
        tangent_x, tangent_y = self.unit_tangent
        return (
            (point[0] - self.point[0]) * tangent_x
            + (point[1] - self.point[1]) * tangent_y
        )

    def to_local(self, point: Point) -> Point:
        return (self.tangential_coordinate(point), self.signed_distance(point))

    def from_local(self, local_point: Point) -> Point:
        tangent_x, tangent_y = self.unit_tangent
        normal_x, normal_y = self.unit_normal
        return (
            self.point[0]
            + local_point[0] * tangent_x
            + local_point[1] * normal_x,
            self.point[1]
            + local_point[0] * tangent_y
            + local_point[1] * normal_y,
        )

    def point_at(self, tangential_coordinate: float) -> Point:
        return self.from_local((tangential_coordinate, 0.0))

    def node_ids(
        self,
        points: Iterable[Point],
        tolerance: float = 1e-12,
    ) -> tuple[int, ...]:
        return tuple(
            node_id
            for node_id, point in enumerate(points)
            if abs(self.signed_distance(point)) <= tolerance
        )

    def segment_intersection(
        self,
        first: Point,
        second: Point,
        tolerance: float = 1e-12,
    ) -> Point | None:

        first_distance = self.signed_distance(first)
        second_distance = self.signed_distance(second)
        first_on = abs(first_distance) <= tolerance
        second_on = abs(second_distance) <= tolerance
        if first_on and second_on:
            return None
        if first_distance > tolerance and second_distance > tolerance:
            return None
        if first_distance < -tolerance and second_distance < -tolerance:
            return None
        denominator = first_distance - second_distance
        if abs(denominator) <= tolerance:
            return None
        parameter = first_distance / denominator
        if parameter < -tolerance or parameter > 1.0 + tolerance:
            return None
        parameter = min(1.0, max(0.0, parameter))
        return (
            first[0] + parameter * (second[0] - first[0]),
            first[1] + parameter * (second[1] - first[1]),
        )

    def rectangle_intersections(
        self,
        rectangle: Rectangle,
        tolerance: float = 1e-12,
    ) -> tuple[Point, ...]:
        corners = (
            (rectangle.xmin, rectangle.ymin),
            (rectangle.xmax, rectangle.ymin),
            (rectangle.xmax, rectangle.ymax),
            (rectangle.xmin, rectangle.ymax),
        )
        intersections: list[Point] = []
        for first, second in zip(corners, corners[1:] + corners[:1]):
            intersection = self.segment_intersection(first, second, tolerance)
            if intersection is None:
                continue
            if not any(
                euclidean_distance(intersection, existing) <= tolerance
                for existing in intersections
            ):
                intersections.append(intersection)
        return tuple(intersections)


def euclidean_distance(first: Point, second: Point) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def reflect_across_horizontal_line(point: Point, y: float) -> Point:
    return (point[0], 2.0 * y - point[1])


def analytic_horizontal_reflection_point(
    source: Point,
    target: Point,
    mirror_y: float,
) -> Point:

    image = reflect_across_horizontal_line(source, mirror_y)
    denominator = target[1] - image[1]
    if abs(denominator) <= 1e-15:
        raise ValueError("The image-to-target line is parallel to the mirror.")
    parameter = (mirror_y - image[1]) / denominator
    return (
        image[0] + parameter * (target[0] - image[0]),
        mirror_y,
    )


def continuous_horizontal_refraction_point(
    source: Point,
    target: Point,
    interface_y: float,
    source_index: float,
    target_index: float,
    *,
    iterations: int = 100,
) -> Point:

    source_offset = source[1] - interface_y
    target_offset = target[1] - interface_y
    if source_offset * target_offset >= 0.0:
        raise ValueError("Refraction endpoints must lie strictly on opposite sides.")
    for value, name in ((source_index, "source_index"), (target_index, "target_index")):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if iterations < 1:
        raise ValueError("Bisection iteration count must be positive.")

    if math.isclose(source[0], target[0], rel_tol=0.0, abs_tol=1e-15):
        return (source[0], interface_y)

    source_height = abs(source_offset)
    target_height = abs(target_offset)

    def derivative(x_coordinate: float) -> float:
        source_dx = x_coordinate - source[0]
        target_dx = x_coordinate - target[0]
        return (
            source_index * source_dx / math.hypot(source_dx, source_height)
            + target_index * target_dx / math.hypot(target_dx, target_height)
        )

    lower = min(source[0], target[0])
    upper = max(source[0], target[0])
    lower_value = derivative(lower)
    upper_value = derivative(upper)
    if lower_value > 0.0 or upper_value < 0.0:
        raise RuntimeError("Continuous refraction minimizer was not bracketed.")

    for _ in range(iterations):
        midpoint = 0.5 * (lower + upper)
        if derivative(midpoint) < 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return (0.5 * (lower + upper), interface_y)


def continuous_line_refraction_point(
    source: Point,
    target: Point,
    interface: OrientedLine,
    source_index: float,
    target_index: float,
    *,
    iterations: int = 100,
) -> Point:

    source_local = interface.to_local(source)
    target_local = interface.to_local(target)
    contact_local = continuous_horizontal_refraction_point(
        source_local,
        target_local,
        0.0,
        source_index,
        target_index,
        iterations=iterations,
    )
    return interface.from_local(contact_local)


class NoStationaryCircleRayError(ValueError):
    pass


def continuous_circle_refraction_points(
    source: Point,
    target: Point,
    interface: Circle,
    source_index: float,
    target_index: float,
    *,
    angular_samples: int = 8192,
    iterations: int = 100,
) -> tuple[Point, ...]:
    if angular_samples < 32:
        raise ValueError("At least 32 angular samples are required.")
    return stationary_circle_contacts(
        source, target, interface.center, interface.radius,
        source_index, target_index, iterations=iterations,
    )


def continuous_circle_refraction_point(
    source: Point, target: Point, interface: Circle,
    source_index: float, target_index: float, *,
    angular_samples: int = 8192, iterations: int = 100,
) -> Point:
    contacts = continuous_circle_refraction_points(
        source, target, interface, source_index, target_index,
        angular_samples=angular_samples, iterations=iterations,
    )
    if not contacts:
        raise NoStationaryCircleRayError(
            "No stationary ray with one refraction was found on the visible arc."
        )
    return contacts[0]


@dataclass(frozen=True, slots=True)
class ContinuousTwoInterfacePath:

    first_parameter: float
    second_parameter: float
    first_contact: Point
    second_contact: Point
    optical_path: float


def continuous_two_interface_path(
    source: Point,
    target: Point,
    first_interface: LineSegment,
    second_interface: LineSegment,
    index_before: float,
    index_middle: float,
    index_after: float,
    *,
    iterations: int = 400,
    bisection_iterations: int = 100,
) -> ContinuousTwoInterfacePath:

    for value, name in (
        (index_before, "index_before"),
        (index_middle, "index_middle"),
        (index_after, "index_after"),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
    if iterations < 1 or bisection_iterations < 1:
        raise ValueError("Continuous optimizer iteration counts must be positive.")

    first_vector = first_interface.vector
    second_vector = second_interface.vector

    def dot(first: Point, second: Point) -> float:
        return first[0] * second[0] + first[1] * second[1]

    def subtract(first: Point, second: Point) -> Point:
        return (first[0] - second[0], first[1] - second[1])

    def normalized_projection(vector: Point, direction: Point) -> float:
        length = math.hypot(*vector)
        if length == 0.0:
            raise ValueError("Continuous benchmark encountered a zero ray segment.")
        return dot(vector, direction) / length

    def first_derivative(first_parameter: float, second_parameter: float) -> float:
        first_contact = first_interface.point_at(first_parameter)
        second_contact = second_interface.point_at(second_parameter)
        return (
            index_before
            * normalized_projection(subtract(first_contact, source), first_vector)
            + index_middle
            * normalized_projection(
                subtract(first_contact, second_contact), first_vector
            )
        )

    def second_derivative(first_parameter: float, second_parameter: float) -> float:
        first_contact = first_interface.point_at(first_parameter)
        second_contact = second_interface.point_at(second_parameter)
        return (
            index_middle
            * normalized_projection(
                subtract(second_contact, first_contact), second_vector
            )
            + index_after
            * normalized_projection(subtract(second_contact, target), second_vector)
        )

    def coordinate_minimum(derivative: Callable[[float], float]) -> float:
        lower = 0.0
        upper = 1.0
        if derivative(lower) >= 0.0:
            return lower
        if derivative(upper) <= 0.0:
            return upper
        for _ in range(bisection_iterations):
            midpoint = 0.5 * (lower + upper)
            if derivative(midpoint) < 0.0:
                lower = midpoint
            else:
                upper = midpoint
        return 0.5 * (lower + upper)

    first_parameter = 0.5
    second_parameter = 0.5
    for _ in range(iterations):
        previous_first = first_parameter
        previous_second = second_parameter
        first_parameter = coordinate_minimum(
            lambda value: first_derivative(value, second_parameter)
        )
        second_parameter = coordinate_minimum(
            lambda value: second_derivative(first_parameter, value)
        )
        if max(
            abs(first_parameter - previous_first),
            abs(second_parameter - previous_second),
        ) <= 2e-15:
            break

    first_contact = first_interface.point_at(first_parameter)
    second_contact = second_interface.point_at(second_parameter)
    optical_path = (
        index_before * euclidean_distance(source, first_contact)
        + index_middle * euclidean_distance(first_contact, second_contact)
        + index_after * euclidean_distance(second_contact, target)
    )
    return ContinuousTwoInterfacePath(
        first_parameter=first_parameter,
        second_parameter=second_parameter,
        first_contact=first_contact,
        second_contact=second_contact,
        optical_path=optical_path,
    )


def rotate_point(point: Point, angle_radians: float, origin: Point = (0.0, 0.0)) -> Point:

    if not math.isfinite(angle_radians):
        raise ValueError("Rotation angle must be finite.")
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    shifted_x = point[0] - origin[0]
    shifted_y = point[1] - origin[1]
    return (
        origin[0] + cosine * shifted_x - sine * shifted_y,
        origin[1] + sine * shifted_x + cosine * shifted_y,
    )
