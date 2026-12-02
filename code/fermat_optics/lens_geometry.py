from __future__ import annotations

from dataclasses import dataclass
import math

from .geometry import Rectangle, euclidean_distance, real_quadratic_roots
from .graph import Point


_lens_quadratic_roots = real_quadratic_roots


@dataclass(frozen=True, slots=True)
class ParabolicLens:
    curvature: float = 0.02
    half_thickness: float = 3.0
    semi_aperture: float = 3.0
    kind: str = "biconvex"

    def __post_init__(self):
        if self.kind not in ("biconvex", "biconcave"):
            raise ValueError("Lens kind must be biconvex or biconcave.")
        if not all(math.isfinite(v) for v in (self.curvature, self.half_thickness, self.semi_aperture)):
            raise ValueError("Lens geometry must be finite.")
        if self.curvature < 0 or min(self.half_thickness, self.semi_aperture) <= 0:
            raise ValueError("Curvature must be nonnegative; thickness and aperture positive.")
        if self.kind == "biconvex" and self.upper_y(self.semi_aperture) <= 0:
            raise ValueError("The lens must have positive thickness at its rim.")

    @property
    def sign(self):
        return 1.0 if self.kind == "biconvex" else -1.0

    def lower_y(self, x):
        return -self.half_thickness+self.sign*self.curvature*x*x

    def upper_y(self, x):
        return -self.lower_y(x)

    def point_at(self, x, face):
        return (float(x), float(self.lower_y(x) if face == "lower" else self.upper_y(x)))

    def signed_distance(self, point):
        x, y = point
        normalizer = math.hypot(1.0, 2*self.curvature*x)
        return max(abs(x)-self.semi_aperture,
                   (self.lower_y(x)-y)/normalizer, (y-self.upper_y(x))/normalizer)

    def tags(self, point, tolerance=1e-10):
        x, y = point
        tags = []
        if abs(x) <= self.semi_aperture+tolerance:
            if abs(y-self.lower_y(x)) <= tolerance: tags.append("lower")
            if abs(y-self.upper_y(x)) <= tolerance: tags.append("upper")
        if (abs(abs(x)-self.semi_aperture) <= tolerance
                and self.lower_y(x)-tolerance <= y <= self.upper_y(x)+tolerance):
            tags.append("rim")
        return tuple(tags)

    def normal(self, point, face):
        x = point[0]
        if face == "lower": nx, ny = 2*self.sign*self.curvature*x, -1.0
        elif face == "upper": nx, ny = 2*self.sign*self.curvature*x, 1.0
        elif face == "rim": nx, ny = math.copysign(1, x), 0.0
        else: raise ValueError("A corner has no unique interface normal.")
        length = math.hypot(nx, ny)
        return nx/length, ny/length

    def segment_intersection_parameters(self, first, second, tolerance=1e-12):
        x, y = first
        dx, dy = second[0]-x, second[1]-y
        length = math.hypot(dx, dy)
        if length == 0: return ()
        te = tolerance/length
        roots = []
        for face in ("lower", "upper"):
            sign = self.sign if face == "lower" else -self.sign
            offset = -self.half_thickness if face == "lower" else self.half_thickness
            for t in _lens_quadratic_roots(-sign*self.curvature*dx*dx,
                        dy-2*sign*self.curvature*x*dx, y-offset-sign*self.curvature*x*x):
                if -te <= t <= 1+te and abs(x+t*dx) <= self.semi_aperture+tolerance:
                    roots.append(min(1.0, max(0.0, t)))
        if abs(dx) > 1e-30:
            for xx in (-self.semi_aperture, self.semi_aperture):
                t = (xx-x)/dx
                yy = y+t*dy
                if (-te <= t <= 1+te and self.lower_y(xx)-tolerance <= yy <= self.upper_y(xx)+tolerance):
                    roots.append(min(1.0, max(0.0, t)))
        unique = []
        for value in sorted(roots):
            if not unique or value-unique[-1] > max(te, 1e-13): unique.append(value)
        return tuple(unique)

    def points_in_rectangle(self, rectangle, intervals, tolerance=1e-12):
        left, right = max(rectangle.xmin, -self.semi_aperture), min(rectangle.xmax, self.semi_aperture)
        if left > right+tolerance: return ()
        points = []
        for face in ("lower", "upper"):
            sign = self.sign if face == "lower" else -self.sign
            offset = -self.half_thickness if face == "lower" else self.half_thickness
            cuts = [left, right]
            for y in (rectangle.ymin, rectangle.ymax):
                cuts.extend(x for x in _lens_quadratic_roots(sign*self.curvature, 0.0, offset-y)
                            if left-tolerance <= x <= right+tolerance)
            cuts = sorted(set(min(right, max(left, x)) for x in cuts))
            for x in cuts:
                p = self.point_at(x, face)
                if rectangle.contains(p, tolerance): points.append(p)
            for lo, hi in zip(cuts, cuts[1:]):
                if hi-lo <= tolerance: continue
                if not rectangle.contains(self.point_at((lo+hi)/2, face), tolerance): continue
                points.extend(self.point_at(lo+(hi-lo)*i/intervals, face) for i in range(intervals+1))
        for x in (-self.semi_aperture, self.semi_aperture):
            if not rectangle.xmin-tolerance <= x <= rectangle.xmax+tolerance: continue
            lo, hi = max(rectangle.ymin, self.lower_y(x)), min(rectangle.ymax, self.upper_y(x))
            if lo <= hi+tolerance:
                points.extend((x, lo+(hi-lo)*i/intervals) for i in range(intervals+1))
        return tuple(dict.fromkeys((float(x), float(y)) for x, y in points))

    def chord_is_admissible(self, first, second, material_side=0, tolerance=1e-12):
        length = euclidean_distance(first, second)
        if length <= tolerance: return False
        te = tolerance/length
        roots = self.segment_intersection_parameters(first, second, tolerance)
        if any(te < t < 1-te for t in roots): return False
        midpoint = ((first[0]+second[0])/2, (first[1]+second[1])/2)
        sign = self.signed_distance(midpoint)
        if material_side > 0 and sign < -tolerance: return False
        if material_side < 0 and sign > tolerance: return False
        return True
