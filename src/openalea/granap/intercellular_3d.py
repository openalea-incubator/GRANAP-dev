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

Border rule (as in 2D): space opens only between cells that are rounded. Where
a rounded cell touches a cell that is not (another tissue), or the outside,
it keeps its shape: the part of the polygon near that border (``fixed``) is
never removed (:func:`border_region`).

The 3D network (``network_3d.Network3D``) reads the wall areas from here.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Iterable, Optional

import numpy as np
from numpy.polynomial.legendre import leggauss
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel, unary_union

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


def border_region(polygon: Polygon, border: Iterable[LineString], r: float) -> Optional[Polygon]:
    """The part of ``polygon`` that rounding by ``r`` must not remove, because
    it lies against a border (a cell that is not rounded, or the outside).

    ``border``: the lines of the polygon's outline on that border. The region
    is a strip of width ``r`` along them, plus, at each end of a border line
    (a corner shared with a rounded neighbour), a disc reaching as far along
    the other wall as rounding that corner would: ``r cot(alpha/2)`` for a
    corner of angle ``alpha``. ``None`` when there is no border.
    """
    lines = [ln for ln in border if ln is not None and not ln.is_empty and ln.length > 0]
    if not lines or r <= 0:
        return None
    parts = [ln.buffer(r * 1.001, quad_segs=_QUAD_SEGS) for ln in lines]
    coords = np.asarray(polygon.exterior.coords)[:-1]
    for ln in lines:
        for end in (ln.coords[0], ln.coords[-1]):
            alpha = _corner_angle(polygon, coords, end)
            reach = r / np.tan(alpha / 2) if alpha < np.pi else r
            parts.append(Point(end).buffer(max(reach, r) * 1.001, quad_segs=_QUAD_SEGS))
    return _largest_or_union(unary_union(parts).intersection(polygon))


@dataclass(frozen=True, eq=False)
class RoundedCell:
    """A prism ``polygon`` x [z0, z1] rounded by ``r``.

    ``round_bottom`` / ``round_top``: whether the end is a real cell end
    (rounded) or the cut face of the segment (flat, not rounded).
    ``fixed``: the part of the polygon never removed (see
    :func:`border_region`), or ``None``.
    """

    polygon: Polygon
    z0: float
    z1: float
    r: float
    round_bottom: bool = True
    round_top: bool = True
    fixed: Optional[Polygon] = None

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
    @cached_property
    def _inner(self) -> Polygon:
        if self.r == 0:
            return self.polygon
        # Mitre joins keep reflex corners sharp, so growing back by r gives
        # them back exactly (a concave corner is not rounded).
        return _largest(self.polygon.buffer(-self.r, join_style="mitre",
                                            mitre_limit=1e6))

    @cached_property
    def _middle(self) -> Polygon:
        if self.r == 0:
            return self.polygon
        return self._keep(self._inner.buffer(self.r, quad_segs=_QUAD_SEGS))

    def _keep(self, shape) -> Polygon:
        """``shape`` plus the fixed part of the polygon."""
        if self.fixed is not None and not self.fixed.is_empty:
            shape = shape.union(self.fixed)
        return _largest(shape)

    def inner(self) -> Polygon:
        """The section at a rounded end: the polygon shrunk by ``r`` (plus the
        fixed part)."""
        return self._keep(self._inner) if self.r > 0 else self.polygon

    def middle(self) -> Polygon:
        """The section along the cell, away from rounded ends."""
        return self._middle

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
        return self._keep(self._inner.buffer(rho, quad_segs=_QUAD_SEGS))

    def end_face(self, end: str) -> Polygon:
        """The flat face at ``"bottom"`` or ``"top"``: ``inner`` at a rounded
        end, the whole polygon at a cut face."""
        if end not in ("bottom", "top"):
            raise ValueError(f"end must be 'bottom' or 'top', got {end!r}")
        rounded = self.round_bottom if end == "bottom" else self.round_top
        return self.inner() if rounded and self.r > 0 else self.polygon

    def zone_breaks(self):
        """Heights where the section changes regime: the cell's ends and the
        limits of its rounded end zones."""
        zs = {self.z0, self.z1}
        if self.r > 0:
            if self.round_bottom:
                zs.add(self.z0 + self.r)
            if self.round_top:
                zs.add(self.z1 - self.r)
        return zs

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
            areas = np.array([self._keep(self._inner.buffer(self.r * np.sin(t),
                                                            quad_segs=_QUAD_SEGS)).area
                              for t in theta])
            # dz = r sin(theta) dtheta; dtheta = pi/4 dx
            end = float(np.sum(w * areas * self.r * np.sin(theta)) * 0.25 * np.pi)
            vol += n_ends * end
        return vol


def contact_length(a: RoundedCell, b: RoundedCell, z: float,
                   wall: Optional[LineString] = None,
                   tol: Optional[float] = None) -> float:
    """Length of the wall still shared by ``a`` and ``b`` at height ``z``.

    ``wall``: the wall's line (one of the walls between the two prisms); by
    default, their whole common boundary. What is left of it is the part both
    rounded sections still reach. Zero when the wall is lost at that height
    (or when either cell is absent there).
    """
    sa, sb = a.section(z), b.section(z)
    if sa is None or sb is None:
        return 0.0
    if tol is None:
        tol = 1e-9 * np.sqrt(max(a.polygon.area, b.polygon.area))
    if wall is None:
        wall = a.polygon.boundary.intersection(b.polygon.buffer(tol))
    if wall.length <= 0:
        return 0.0
    return float(wall.intersection(sa.buffer(tol)).intersection(sb.buffer(tol)).length)


def contact_area(a: RoundedCell, b: RoundedCell, z0: float, z1: float,
                 wall: Optional[LineString] = None) -> float:
    """Area of the wall shared by ``a`` and ``b`` over [z0, z1].

    The contact length is constant between the heights where either cell
    changes regime (a section shrunk below ``r`` never reaches the wall line,
    except through its fixed part, which does not change with z), so the area
    is exact: the sum of the contact at the middle of each interval times its
    length.
    """
    zs = sorted({z0, z1} | {z for c in (a, b) for z in c.zone_breaks() if z0 < z < z1})
    return float(sum(contact_length(a, b, 0.5 * (lo + hi), wall) * (hi - lo)
                     for lo, hi in zip(zs, zs[1:]) if hi > lo))


def end_wall_area(below: RoundedCell, above: RoundedCell) -> float:
    """Area of the end wall between two consecutive rows of one file: the
    overlap of the top face of ``below`` and the bottom face of ``above``."""
    return float(below.end_face("top").intersection(above.end_face("bottom")).area)


def space_touching(targets, polygons, sections, tol: Optional[float] = None,
                   reach: Optional[float] = None, band=None, grown: bool = False):
    """The space between cells that touches any of ``targets``.

    ``polygons``: the prism polygons of the cells around; ``sections``: their
    sections at one height, in the same order (the polygon itself for a cell
    that is not rounded). The space is the part of the polygons' union that no
    section covers; the result is its pieces within ``reach`` of a target
    (default ``2 tol``), or ``None``.

    The sections are grown by ``tol`` first, so that the float slivers left
    along the flat walls do not count as space. For repeated calls on the same
    cells: ``band``, the union of ``polygons`` computed once; ``grown=True``
    when the sections are already grown by ``tol``.
    """
    if tol is None:
        tol = 1e-9 * np.sqrt(max(p.area for p in polygons))
    if reach is None:
        reach = 2 * tol
    if band is None:
        band = unary_union(polygons)
    if not grown:
        sections = [s.buffer(tol) for s in sections if s is not None]
    gap = band.difference(unary_union([s for s in sections if s is not None]))
    if gap.is_empty:
        return None
    near = [g for g in getattr(gap, "geoms", [gap])
            if g.geom_type == "Polygon" and min(g.distance(t) for t in targets) <= reach]
    return _largest_or_union(unary_union(near)) if near else None


def junction_pocket(point, polygons, sections, tol: Optional[float] = None,
                    reach: Optional[float] = None):
    """The space at a 2D junction, in the cross-section of a channel: the
    piece of space (:func:`space_touching`) that reaches ``point``. ``None``
    when there is none (on a band border, the fixed parts close it).
    ``reach``: more than the default when ``point`` is a rounded junction key.
    """
    return space_touching([Point(point)], polygons, sections, tol, reach)


def integrate_over_z(f, breaks, n: int = END_QUADRATURE_POINTS) -> float:
    """Integral of ``f(z)`` over the sorted heights ``breaks``, with ``n``
    Gauss-Legendre points per interval in the variable u, z = a + (b - a)(1 -
    cos(pi u)) / 2: an area that varies like a square root at either end of an
    interval (a rounded cell end) becomes smooth in u.
    """
    x, w = leggauss(n)
    u = 0.5 * (x + 1.0)
    total = 0.0
    for a, b in zip(breaks, breaks[1:]):
        if b <= a:
            continue
        z = a + (b - a) * 0.5 * (1.0 - np.cos(np.pi * u))
        dz = (b - a) * 0.5 * np.pi * np.sin(np.pi * u)       # dz/du
        total += 0.5 * float(sum(wi * f(zi) * di for wi, zi, di in zip(w, z, dz)))
    return total


def _corner_angle(polygon: Polygon, coords: np.ndarray, point) -> float:
    """Interior angle of ``polygon`` at its vertex nearest ``point``."""
    k = int(np.argmin(np.hypot(coords[:, 0] - point[0], coords[:, 1] - point[1])))
    v, prev, nxt = coords[k], coords[k - 1], coords[(k + 1) % len(coords)]
    a, b = prev - v, nxt - v
    na, nb = np.hypot(*a), np.hypot(*b)
    if na == 0 or nb == 0:
        return np.pi
    ang = np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    # reflex when the turn at v goes the other way from the outline's orientation
    cross = (v[0] - prev[0]) * (nxt[1] - v[1]) - (v[1] - prev[1]) * (nxt[0] - v[0])
    ccw = polygon.exterior.is_ccw
    return float(ang if (cross > 0) == ccw else 2 * np.pi - ang)


def _largest(geom) -> Polygon:
    """The largest polygon of ``geom`` (a buffer can split a thin cell)."""
    if geom.is_empty:
        return Polygon()
    if geom.geom_type == "Polygon":
        return geom
    return max((g for g in geom.geoms if g.geom_type == "Polygon"),
               key=lambda g: g.area, default=Polygon())


def _largest_or_union(geom):
    """``geom`` as a polygon or multipolygon (drops lines and points)."""
    if geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return unary_union(polys) if polys else None
