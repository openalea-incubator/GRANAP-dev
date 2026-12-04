"""Geometry of rounded cells (intercellular_3d.py)."""

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from openalea.granap.intercellular_3d import (
    MAX_RADIUS_FRACTION, RoundedCell, border_region, contact_area, contact_length, end_wall_area,
    inscribed_radius, integrate_over_z, junction_pocket, rounding_radius,
    space_touching)


def rounded_box_volume(a, b, h, r, n_ends=2):
    """Exact volume of the box a x b x h with every edge rounded by r, when
    ``n_ends`` of its two ends are rounded (the others are flat cut faces)."""
    # along the box: the rounded rectangle, over the height that is not an end zone
    rect = a * b - (4 - np.pi) * r * r
    straight = h - n_ends * r
    # one rounded end: the rectangle shrunk by r, grown by rho = r sin(theta)
    # area(rho) = (a-2r)(b-2r) + 2 (a-2r + b-2r) rho + pi rho^2, integrated over the end
    inner, per = (a - 2 * r) * (b - 2 * r), 2 * ((a - 2 * r) + (b - 2 * r))
    end = inner * r + per * (np.pi * r * r / 4) + np.pi * (2 * r ** 3 / 3)
    return rect * straight + n_ends * end


def test_r_zero_is_the_prism():
    p = box(0, 0, 2, 1)
    c = RoundedCell(p, 0.0, 5.0, 0.0)
    assert c.section(2.5).equals(p)
    assert c.volume() == pytest.approx(10.0)
    assert c.end_face("top").equals(p)


def test_square_prism_matches_the_rounded_box():
    a, b, h, r = 2.0, 1.0, 5.0, 0.2
    c = RoundedCell(box(0, 0, a, b), 0.0, h, r)
    assert c.volume() == pytest.approx(rounded_box_volume(a, b, h, r), rel=1e-4)
    # the section along the cell: the rectangle with rounded corners
    assert c.section(2.5).area == pytest.approx(a * b - (4 - np.pi) * r * r, rel=1e-3)
    # at a rounded end: the rectangle shrunk by r
    assert c.section(0.0).area == pytest.approx((a - 2 * r) * (b - 2 * r), rel=1e-6)


def test_cut_faces_are_not_rounded():
    a, b, h, r = 2.0, 1.0, 5.0, 0.2
    c = RoundedCell(box(0, 0, a, b), 0.0, h, r, round_bottom=False)
    assert c.section(0.0).area == pytest.approx(c.section(2.5).area)
    assert c.end_face("bottom").area == pytest.approx(a * b)
    assert c.end_face("top").area == pytest.approx((a - 2 * r) * (b - 2 * r))
    assert c.volume() == pytest.approx(rounded_box_volume(a, b, h, r, n_ends=1), rel=1e-4)


def test_a_concave_corner_is_not_rounded():
    # an L shape: its reflex corner at (1, 1) stays on the outline
    L = Polygon([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])
    c = RoundedCell(L, 0.0, 5.0, 0.2)
    sec = c.section(2.5)
    assert sec.boundary.distance(Point(1, 1)) < 1e-9
    # its convex corners are rounded
    assert sec.boundary.distance(Point(2, 0)) > 0.05


def test_the_radius_is_capped_for_a_narrow_cell():
    thin = box(0, 0, 1.0, 0.1)
    r = rounding_radius(thin, cell_diameter=1.0, fraction=0.5)
    assert r == pytest.approx(MAX_RADIUS_FRACTION * inscribed_radius(thin), rel=1e-2)
    c = RoundedCell(thin, 0.0, 5.0, r)
    assert c.section(2.5).area > 0
    assert rounding_radius(box(0, 0, 1, 1), 1.0, 0.1) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        rounding_radius(thin, 1.0, -0.1)


def test_contact_length_shrinks_and_can_be_lost():
    # two squares side by side, sharing the wall x = 1, 0 <= y <= 1
    left = RoundedCell(box(0, 0, 1, 1), 0.0, 5.0, 0.1)
    right = RoundedCell(box(1, 0, 2, 1), 0.0, 5.0, 0.1)
    # along the cells, each end of the wall retreats by r (right-angle corners)
    assert contact_length(left, right, 2.5) == pytest.approx(1.0 - 2 * 0.1, abs=1e-6)
    # at the rounded end, both sections are shrunk by r
    assert contact_length(left, right, 0.0) == pytest.approx(0.0, abs=1e-6)
    # a short wall: two cells that touch over 0.15 only lose it with r = 0.1
    a = RoundedCell(box(0, 0, 1, 1), 0.0, 5.0, 0.1)
    b = RoundedCell(box(1, 0.85, 2, 1.85), 0.0, 5.0, 0.1)
    assert contact_length(a, b, 2.5) == pytest.approx(0.0, abs=1e-6)
    # not touching, or not at that height
    far = RoundedCell(box(3, 0, 4, 1), 0.0, 5.0, 0.1)
    assert contact_length(left, far, 2.5) == 0.0
    assert contact_length(left, right, 6.0) == 0.0


def test_end_wall_between_two_rows():
    p = box(0, 0, 1, 1)
    below = RoundedCell(p, 0.0, 2.0, 0.1)
    above = RoundedCell(p, 2.0, 4.0, 0.1)
    assert end_wall_area(below, above) == pytest.approx(0.8 * 0.8, rel=1e-6)
    # an unrounded pair keeps the whole face
    assert end_wall_area(RoundedCell(p, 0.0, 2.0, 0.0),
                         RoundedCell(p, 2.0, 4.0, 0.0)) == pytest.approx(1.0)


def test_bad_cells_are_rejected():
    with pytest.raises(ValueError):
        RoundedCell(box(0, 0, 1, 1), 1.0, 1.0, 0.1)
    with pytest.raises(ValueError):
        RoundedCell(box(0, 0, 1, 1), 0.0, 1.0, -0.1)
    with pytest.raises(ValueError):
        RoundedCell(box(0, 0, 1, 1), 0.0, 0.1, 0.1)   # two ends of 0.1 in 0.1
    with pytest.raises(ValueError):
        RoundedCell(box(0, 0, 1, 1), 0.0, 1.0, 0.1).end_face("side")


def test_border_keeps_the_contact_with_another_tissue():
    """A rounded cell next to a cell that is not rounded keeps its whole wall
    with it, at every height; its other corners are rounded."""
    a_poly, b_poly = box(0, 0, 1, 1), box(1, 0, 2, 1)
    shared = LineString([(1, 0), (1, 1)])
    r = 0.1
    a = RoundedCell(a_poly, 0.0, 5.0, r, fixed=border_region(a_poly, [shared], r))
    b = RoundedCell(b_poly, 0.0, 5.0, 0.0)
    for z in (0.0, 0.05, 2.5, 5.0):
        assert contact_length(a, b, z, shared) == pytest.approx(1.0, abs=1e-6)
    assert contact_area(a, b, 0.0, 5.0, shared) == pytest.approx(5.0, rel=1e-6)
    # the opposite corners, away from the border, are still rounded
    assert a.section(2.5).boundary.distance(Point(0, 0)) > 0.02
    assert border_region(a_poly, [], r) is None


def test_contact_area_of_two_rounded_squares():
    """Contact only where both cells are away from their rounded ends:
    (1 - 2r) x (h - 2r) for two squares side by side."""
    r, h = 0.1, 5.0
    left = RoundedCell(box(0, 0, 1, 1), 0.0, h, r)
    right = RoundedCell(box(1, 0, 2, 1), 0.0, h, r)
    assert contact_area(left, right, 0.0, h) == pytest.approx((1 - 2 * r) * (h - 2 * r), rel=1e-6)
    # staggered rows: the right cell starts higher; overlap [1, 5]
    up = RoundedCell(box(1, 0, 2, 1), 1.0, 6.0, r)
    assert contact_area(left, up, 1.0, h) == pytest.approx((1 - 2 * r) * (h - 1.0 - 2 * r), rel=1e-6)
    # an overlap shorter than 2r: both cells are in their end zones, no contact
    late = RoundedCell(box(1, 0, 2, 1), h - 0.15, h + 3.0, r)
    assert contact_area(left, late, h - 0.15, h) == 0.0


CORNER = (1 - np.pi / 4)     # space at one right-angle corner, in r^2 (0.215)
# The arcs are polygons (_QUAD_SEGS per quarter) just inside the circle: the
# pocket is about 3e-4 r^2 too large per corner, 0.15% of its area.
POCKET_REL = 2e-3


def test_pocket_of_four_squares_is_four_corners():
    r = 0.1
    polys = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(1, 1, 2, 2)]
    secs = [RoundedCell(p, 0.0, 5.0, r).middle() for p in polys]
    pocket = junction_pocket((1, 1), polys, secs)
    assert pocket.area == pytest.approx(4 * CORNER * r * r, rel=POCKET_REL)
    # only the pocket at the junction, not the free outer corners of the box
    assert pocket.distance(Point(0, 0)) > 0.5


def test_pocket_of_a_t_junction():
    """Two corners meet the straight side of a third cell: two corners of space."""
    r = 0.1
    polys = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 2, 2)]
    secs = [RoundedCell(p, 0.0, 5.0, r).middle() for p in polys]
    pocket = junction_pocket((1, 1), polys, secs)
    assert pocket.area == pytest.approx(2 * CORNER * r * r, rel=POCKET_REL)


def test_no_pocket_against_a_cell_that_is_not_rounded():
    """Border rule: the third cell is another tissue, so the two rounded cells
    keep their corners against it, and no space opens at the junction."""
    r = 0.1
    a, b, other = box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 2, 2)
    fa = border_region(a, [LineString([(0, 1), (1, 1)])], r)
    fb = border_region(b, [LineString([(1, 1), (2, 1)])], r)
    secs = [RoundedCell(a, 0.0, 5.0, r, fixed=fa).middle(),
            RoundedCell(b, 0.0, 5.0, r, fixed=fb).middle(), other]
    assert junction_pocket((1, 1), [a, b, other], secs) is None


def test_integrate_over_z_handles_a_square_root_at_the_ends():
    # area of the unit disc, as the integral of its width 2 sqrt(1 - z^2)
    f = lambda z: 2 * np.sqrt(max(1 - z * z, 0.0))
    assert integrate_over_z(f, [-1.0, 0.0, 1.0]) == pytest.approx(np.pi, rel=1e-6)


def test_ring_at_a_cell_end():
    """3 x 3 square files; only the centre file has a cell end, at z = 2. The
    space touching the centre cell within r of its end is what the two centre
    rows lose there, plus, at each of its 4 corners, the corners of the 3
    neighbours around it."""
    r, zb = 0.1, 2.0
    polys = [box(i, j, i + 1, j + 1) for i in range(3) for j in range(3)]
    centre = polys[4]
    around = [RoundedCell(p, 0.0, 4.0, r, round_bottom=False, round_top=False)
              for k, p in enumerate(polys) if k != 4]
    below = RoundedCell(centre, 0.0, zb, r, round_bottom=False)
    above = RoundedCell(centre, zb, 4.0, r, round_top=False)

    def area(z):
        secs = [c.middle() for c in around[:4]] + [(below if z < zb else above).section(z)] \
            + [c.middle() for c in around[4:]]
        ring = space_touching([centre], polys, secs)
        return 0.0 if ring is None else ring.area

    ring = integrate_over_z(area, [zb - r, zb, zb + r])
    lost_below = r * centre.area - (below.volume() - below.middle().area * (zb - r))
    lost_above = r * centre.area - (above.volume() - above.middle().area * (4.0 - zb - r))
    corners = 4 * 3 * CORNER * r * r * 2 * r
    assert ring == pytest.approx(lost_below + lost_above + corners, rel=POCKET_REL)
