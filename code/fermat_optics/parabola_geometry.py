from __future__ import annotations
from dataclasses import dataclass
import math

from .geometry import Rectangle, real_quadratic_roots
from .graph import Point


@dataclass(frozen=True, slots=True)
class ParabolicInterface:
    coefficient: float = 1.0
    vertex: Point = (0.0, 0.0)

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.coefficient, *self.vertex)):
            raise ValueError('Parabola parameters must be finite.')

    def y_at(self, x):
        return self.vertex[1]+self.coefficient*(x-self.vertex[0])**2

    def slope_at(self, x):
        return 2*self.coefficient*(x-self.vertex[0])

    def point_at(self, x):
        return float(x), float(self.y_at(x))

    def signed_distance(self, point):
        return (point[1]-self.y_at(point[0]))/math.hypot(1., self.slope_at(point[0]))

    def normal(self, point):
        slope = self.slope_at(point[0])
        norm = math.hypot(1., slope)
        return -slope/norm, 1./norm

    def parameter_intervals(self, rectangle, tolerance=1e-12):
        left, right = rectangle.xmin, rectangle.xmax
        x0, y0 = self.vertex
        cuts = [left, right]
        for y in (rectangle.ymin, rectangle.ymax):
            cuts.extend(x0+r for r in real_quadratic_roots(self.coefficient, 0., y0-y)
                        if left-tolerance <= x0+r <= right+tolerance)
        cuts = sorted(set(min(right, max(left, x)) for x in cuts))
        pieces = [(lo, hi) for lo, hi in zip(cuts, cuts[1:])
                  if hi-lo > tolerance and rectangle.contains(self.point_at((lo+hi)/2), tolerance)]
        for x in cuts:
            if (rectangle.contains(self.point_at(x), tolerance)
                    and not any(lo-tolerance <= x <= hi+tolerance for lo, hi in pieces)):
                pieces.append((x, x))
        return tuple(sorted(pieces))

    def points_in_rectangle(self, rectangle, intervals, tolerance=1e-12):
        return tuple(dict.fromkeys(self.point_at(lo+(hi-lo)*k/intervals)
                     for lo, hi in self.parameter_intervals(rectangle, tolerance)
                     for k in range(intervals+1)))

    def segment_intersection_parameters(self, first, second, tolerance=1e-12):
        x, y = first[0]-self.vertex[0], first[1]-self.vertex[1]
        dx, dy = second[0]-first[0], second[1]-first[1]
        length = math.hypot(dx, dy)
        if length == 0: return ()
        te = tolerance/length
        roots = real_quadratic_roots(-self.coefficient*dx*dx,
            dy-2*self.coefficient*x*dx, y-self.coefficient*x*x)
        unique = []
        for t in sorted(min(1., max(0., t)) for t in roots if -te <= t <= 1+te):
            if not unique or t-unique[-1] > max(te, 1e-13): unique.append(t)
        return tuple(unique)

    def chord_is_admissible(self, first, second, material_side=0, tolerance=1e-12):
        length = math.dist(first, second)
        if length <= tolerance: return False
        te = tolerance/length
        if any(te < t < 1-te for t in self.segment_intersection_parameters(first, second, tolerance)):
            return False
        sign = self.signed_distance(((first[0]+second[0])/2, (first[1]+second[1])/2))
        if material_side > 0 and sign < -tolerance: return False
        if material_side < 0 and sign > tolerance: return False
        return True

    def node_ids(self, points, tolerance=1e-10):
        return tuple(i for i, p in enumerate(points) if abs(self.signed_distance(p)) <= tolerance)
