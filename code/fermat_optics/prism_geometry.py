from __future__ import annotations

from dataclasses import dataclass, field
import math

from .geometry import Triangle, LineSegment, Rectangle, euclidean_distance
from .graph import Point


@dataclass(frozen=True, slots=True)
class PrismBoundary:
    vertices: tuple[Point, Point, Point]
    faces: tuple[LineSegment, ...] = field(init=False, repr=False)
    normals: tuple[Point, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if len(self.vertices) != 3:
            raise ValueError("Supply three non-collinear prism vertices.")
        vertices = tuple(tuple(float(v) for v in p) for p in self.vertices)
        triangle = Triangle(*vertices)
        faces = triangle.edges
        inward = [f.supporting_line_toward(triangle.centroid).normal() for f in faces]
        object.__setattr__(self, 'vertices', vertices)
        object.__setattr__(self, 'faces', faces)
        object.__setattr__(self, 'normals', tuple((-x, -y) for x, y in inward))

    def face_offset(self, point, face):
        start, normal = self.faces[face].first, self.normals[face]
        return sum((point[k]-start[k])*normal[k] for k in (0, 1))

    def signed_distance(self, point):
        return max(self.face_offset(point, i) for i in range(3))

    def tags(self, point, tolerance=1e-10):
        return tuple(i for i, face in enumerate(self.faces)
                     if face.contains(point, tolerance))

    def visible_faces(self, point, tolerance=1e-10):
        return tuple(i for i in range(3) if self.face_offset(point, i) > tolerance)

    def segment_intersection_parameters(self, first, second, tolerance=1e-12):
        dx, dy = second[0]-first[0], second[1]-first[1]
        length = math.hypot(dx, dy)
        if length <= tolerance:
            return ()
        te = tolerance/length
        roots = []
        for i, face in enumerate(self.faces):
            nx, ny = self.normals[i]
            start = self.face_offset(first, i)
            slope = dx*nx+dy*ny
            if abs(slope) > 1e-14*length:
                t = -start/slope
                if -te <= t <= 1+te:
                    t = max(0.0, min(1.0, t))
                    point = (first[0]+t*dx, first[1]+t*dy)
                    if face.contains(point, 4*tolerance):
                        roots.append(t)
            elif abs(start) <= tolerance:
                for point in (face.first, face.second):
                    t = ((point[0]-first[0])*dx+(point[1]-first[1])*dy)/length**2
                    if -te <= t <= 1+te:
                        roots.append(max(0.0, min(1.0, t)))
                for t, point in ((0.0, first), (1.0, second)):
                    if face.contains(point, tolerance):
                        roots.append(t)
        unique = []
        for t in sorted(roots):
            if not unique or t-unique[-1] > max(te, 1e-13):
                unique.append(t)
        return tuple(unique)

    def chord_is_admissible(self, first, second, material_side=0, tolerance=1e-12):
        length = euclidean_distance(first, second)
        if length <= tolerance:
            return False
        te = tolerance/length
        if any(te < t < 1-te for t in self.segment_intersection_parameters(first, second, tolerance)):
            return False
        midpoint = tuple((first[k]+second[k])/2 for k in (0, 1))
        side = self.signed_distance(midpoint)
        if abs(side) <= tolerance:
            return False
        if material_side > 0 and side < -tolerance:
            return False
        if material_side < 0 and side > tolerance:
            return False
        return True

    def points_in_rectangle(self, rectangle, intervals, tolerance=1e-12):
        points = []
        for face in self.faces:
            lo, hi = 0.0, 1.0
            for start, delta, lower, upper in zip(face.first, face.vector,
                    (rectangle.xmin, rectangle.ymin), (rectangle.xmax, rectangle.ymax)):
                if abs(delta) <= tolerance:
                    if not lower-tolerance <= start <= upper+tolerance:
                        lo, hi = 1.0, 0.0
                        break
                else:
                    a, b = sorted(((lower-start)/delta, (upper-start)/delta))
                    lo, hi = max(lo, a), min(hi, b)
            if lo > hi+tolerance/face.length:
                continue
            lo, hi = max(0., min(1., lo)), max(0., min(1., hi))
            if lo > hi:
                lo = hi = (lo+hi)/2
            points.extend(face.point_at(lo+(hi-lo)*k/intervals) for k in range(intervals+1))
        return tuple(dict.fromkeys(points))
