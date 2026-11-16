"""Intercellular space in 3D: the geometry of rounded cells.

See ``doc/INTERCELLULAR_3D_PLAN.md``. A 3D cell is a prism, a 2D polygon
times a height interval. Rounding it by a radius ``r`` (the morphological
opening of the prism by a ball of radius ``r``) keeps flat faces where it
touches its neighbours and rounds every convex edge and corner; the
intercellular space is what opens between the rounded cells, along every line
where cells meet.

The rounded cell is known through its cross-sections, with 2D geometry only:

    inner      = polygon shrunk by r
    section(z) = inner grown by rho(z)
    rho(z)     = r along the cell, and sqrt(r^2 - d^2) at a distance
                 d = r - (distance to the end) from a rounded end.

Only real cell ends are rounded: the bottom and top faces of a segment are
cut faces, where the cell goes on in the next segment.

This module only computes geometry; nothing in the package calls it yet.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.polynomial.legendre import leggauss
from shapely.geometry import Polygon
from shapely.ops import polylabel

#: A cell's rounding radius is at most this fraction of its inscribed radius,
#: so that a narrow cell is rounded but never vanishes.
MAX_RADIUS_FRACTION = 0.9

#: Gauss-Legendre points for each rounded end, in the angle variable.
END_QUADRATURE_POINTS = 8

# Segments per quarter circle for the rounded parts (area error about 1e-5 of
# the rounded corners).
_QUAD_SEGS = 32


def inscribed_radius(polygon: Polygon) -> float:
    """Radius of the largest disc inside ``polygon``."""
    tol = 1e-4 * np.sqrt(polygon.area)
    return float(polylabel(polygon, tolerance=tol).distance(polygon.exterior))


def rounding_radius(polygon: Polygon, cell_diameter: float, fraction: float) -> float:
    """The rounding radius of a cell: ``fraction`` of its diameter, capped at
    ``MAX_RADIUS_FRACTION`` of its inscribed radius."""
    if fraction < 0:
        raise ValueError(f"fraction must be >= 0, got {fraction}")
    r = fraction * cell_diameter
    return min(r, MAX_RADIUS_FRACTION * inscribed_radius(polygon))


@dataclass(frozen=True)
class RoundedCell:
    """A prism ``polygon`` x [z0, z1] rounded by ``r``.

    ``round_bottom`` / ``round_top``: whether the end is a real cell end
    (rounded) or the cut face of the segment (flat, not rounded).
    """

    polygon: Polygon
    z0: float
    z1: float
    r: float
    round_bottom: bool = True
    round_top: bool = True

    def __post_init__(self):
        if self.z1 <= self.z0:
            raise ValueError(f"z1 must be above z0, got [{self.z0}, {self.z1}]")
        if self.r < 0:
            raise ValueError(f"r must be >= 0, got {self.r}")
        n_ends = int(self.round_bottom) + int(self.round_top)
        if n_ends and self.r * n_ends > self.z1 - self.z0:
            raise ValueError(f"r = {self.r} too large for a cell of height "
                             f"{self.z1 - self.z0} with {n_ends} rounded end(s)")

    # -- the shape ----------------------------------------------------------
    def inner(self) -> Polygon:
        """The polygon shrunk by ``r``: the section at a rounded end."""
        if self.r == 0:
            return self.polygon
        # Mitre joins keep reflex corners sharp, so growing back by r gives
        # them back exactly (a concave corner is not rounded).
        return _largest(self.polygon.buffer(-self.r, join_style="mitre",
                                            mitre_limit=1e6))

    def middle(self) -> Polygon:
        """The section along the cell, away from rounded ends."""
        if self.r == 0:
            return self.polygon
        return _largest(self.inner().buffer(self.r, quad_segs=_QUAD_SEGS))

    def rho(self, z: float) -> float:
        """How far the section reaches beyond ``inner`` at height ``z``."""
        d = 0.0
        if self.round_bottom and z < self.z0 + self.r:
            d = self.z0 + self.r - z
        if self.round_top and z > self.z1 - self.r:
            d = max(d, z - (self.z1 - self.r))
        return float(np.sqrt(max(self.r * self.r - d * d, 0.0)))

    def section(self, z: float) -> Optional[Polygon]:
        """The cross-section at height ``z``; ``None`` outside [z0, z1]."""
        if not (self.z0 <= z <= self.z1):
            return None
        if self.r == 0:
            return self.polygon
        rho = self.rho(z)
        if rho >= self.r:
            return self.middle()
        if rho <= 0:
            return self.inner()
        return _largest(self.inner().buffer(rho, quad_segs=_QUAD_SEGS))

    def end_face(self, end: str) -> Polygon:
        """The flat face at ``"bottom"`` or ``"top"``: ``inner`` at a rounded
        end, the whole polygon at a cut face."""
        if end not in ("bottom", "top"):
            raise ValueError(f"end must be 'bottom' or 'top', got {end!r}")
        rounded = self.round_bottom if end == "bottom" else self.round_top
        return self.inner() if rounded and self.r > 0 else self.polygon

    # -- measures -----------------------------------------------------------
    def volume(self) -> float:
        """Volume of the rounded cell.

        Exact along the cell (constant section); each rounded end is
        integrated with ``END_QUADRATURE_POINTS`` Gauss-Legendre points in the
        angle ``theta`` (z = r (1 - cos theta) from the end, rho = r sin theta),
        where the integrand is smooth.
        """
        if self.r == 0:
            return self.polygon.area * (self.z1 - self.z0)
        n_ends = int(self.round_bottom) + int(self.round_top)
        straight = (self.z1 - self.z0) - n_ends * self.r
        vol = self.middle().area * straight
        if n_ends:
            x, w = leggauss(END_QUADRATURE_POINTS)
            theta = 0.25 * np.pi * (x + 1.0)            # [0, pi/2]
            inner = self.inner()
            areas = np.array([_largest(inner.buffer(self.r * np.sin(t),
                                                    quad_segs=_QUAD_SEGS)).area
                              for t in theta])
            # dz = r sin(theta) dtheta; dtheta = pi/4 dx
            end = float(np.sum(w * areas * self.r * np.sin(theta)) * 0.25 * np.pi)
            vol += n_ends * end
        return vol


def contact_length(a: RoundedCell, b: RoundedCell, z: float,
                   tol: Optional[float] = None) -> float:
    """Length of the wall still shared by ``a`` and ``b`` at height ``z``.

    The wall is the common boundary of the two prisms; what is left of it is
    the part both rounded sections still reach. Zero when the wall is lost at
    that height (or when either cell is absent there).
    """
    sa, sb = a.section(z), b.section(z)
    if sa is None or sb is None:
        return 0.0
    if tol is None:
        tol = 1e-9 * np.sqrt(max(a.polygon.area, b.polygon.area))
    wall = a.polygon.boundary.intersection(b.polygon.buffer(tol))
    if wall.length <= 0:
        return 0.0
    return float(wall.intersection(sa.buffer(tol)).intersection(sb.buffer(tol)).length)


def end_wall_area(below: RoundedCell, above: RoundedCell) -> float:
    """Area of the end wall between two consecutive rows of one file: the
    overlap of the top face of ``below`` and the bottom face of ``above``."""
    return float(below.end_face("top").intersection(above.end_face("bottom")).area)


def _largest(geom) -> Polygon:
    """The largest polygon of ``geom`` (a buffer can split a thin cell)."""
    if geom.is_empty:
        return Polygon()
    if geom.geom_type == "Polygon":
        return geom
    return max(geom.geoms, key=lambda g: g.area)
