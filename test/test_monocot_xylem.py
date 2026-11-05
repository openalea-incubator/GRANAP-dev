"""Tests for monocot arch-mode xylem (metaxylem ring + protoxylem) + pith,
star-mode xylem (star-shaped vessel region + phloem in the valleys), and the
default-mode metaxylem ring keeping its requested vessel sizes.

Visual scenario gallery lives in ``example/monocot_iris.py`` (arch) and
``example/monocot_xylem_gallery.py`` (all modes).
"""

import os
import sys

import numpy as np
from shapely.geometry import Point

sys.path.append(os.path.abspath(".."))

from openalea.granap.root_class import RootAnatomy
from openalea.granap.input_data import OrganInputData
from builders import without_air_spaces


SEED = 0


def make_arch_root(**xylem_overrides) -> RootAnatomy:
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("xylem", "xylem_layout", "arch")
    for field, value in xylem_overrides.items():
        data.set_value("xylem", field, value)
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()
    return root


def make_star_root(**xylem_overrides) -> RootAnatomy:
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("xylem", "xylem_layout", "star")
    for field, value in xylem_overrides.items():
        data.set_value("xylem", field, value)
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()
    return root


def cell_type_counts(root: RootAnatomy) -> dict:
    counts = {}
    for c in root.all_cells.cells:
        counts[c.type] = counts.get(c.type, 0) + 1
    return counts


def test_arch_mode_no_pith():
    """Arch mode without pith: metaxylem vessels exist."""
    root = make_arch_root()
    counts = cell_type_counts(root)
    assert "metaxylem" in counts, "Expected metaxylem cells in arch mode"
    assert counts["metaxylem"] > 0, "Expected at least one metaxylem cell"


def test_arch_mode_with_pith():
    """Arch mode with a pith: no vessels inside the pith circle, but stele
    (pith parenchyma) cells are present there."""
    pith_r = 0.05
    root = make_arch_root(pith_radius=pith_r)

    pith_circle = Point(0.0, 0.0).buffer(pith_r)

    vessels_in_pith = [
        c for c in root.all_cells.cells
        if c.type in ("metaxylem", "protoxylem") and pith_circle.contains(Point(c.x, c.y))
    ]
    assert len(vessels_in_pith) == 0, (
        f"Found {len(vessels_in_pith)} vessels inside the pith circle - expected 0"
    )

    stele_in_pith = [
        c for c in root.all_cells.cells
        if c.type == "stele" and pith_circle.contains(Point(c.x, c.y))
    ]
    assert len(stele_in_pith) > 0, "Expected stele (pith) cells inside the pith circle"


def test_arch_exact_metaxylem_count():
    """n_metaxylem places exactly that many metaxylem vessels (Voronoi groups)."""
    root = make_arch_root(n_xylem_poles=19, n_metaxylem=15, vessel_diameter=0.05)
    groups = {c.id_group for c in root.all_cells.cells if c.type == "metaxylem"}
    assert len(groups) == 15, f"Expected 15 metaxylem, got {len(groups)}"


def test_star_mode_produces_xylem_and_phloem():
    """Star mode packs xylem vessels into the star and phloem into the valleys."""
    root = make_star_root()
    counts = cell_type_counts(root)
    assert counts.get("xylem", 0) > 0, "Expected star xylem vessels"
    assert counts.get("phloem", 0) > 0, "Expected phloem strands in the valleys"


def test_star_mode_with_pith():
    """Star mode with a pith: no xylem vessels inside the pith circle, but stele
    (pith parenchyma) cells are present there."""
    pith_r = 0.04
    root = make_star_root(pith_radius=pith_r, radius_valley_side=0.05)

    pith_circle = Point(0.0, 0.0).buffer(pith_r)

    xylem_in_pith = [
        c for c in root.all_cells.cells
        if c.type == "xylem" and pith_circle.contains(Point(c.x, c.y))
    ]
    assert len(xylem_in_pith) == 0, (
        f"Found {len(xylem_in_pith)} xylem vessels inside the pith circle - expected 0"
    )

    stele_in_pith = [
        c for c in root.all_cells.cells
        if c.type == "stele" and pith_circle.contains(Point(c.x, c.y))
    ]
    assert len(stele_in_pith) > 0, "Expected stele (pith) cells inside the pith circle"


def test_star_phloem_sits_between_arms():
    """Phloem strands fall in the valleys (between arms), not on the arm axes."""
    n_peaks = 5
    root = make_star_root(n_xylem_poles=n_peaks)
    phloem = [c for c in root.all_cells.cells if c.type == "phloem"]
    assert phloem, "Expected phloem cells"

    # Arms point along 2*pi*k/n; valleys at the half-offset. Each phloem cell
    # should be nearer a valley angle than an arm angle.
    import numpy as np
    for c in phloem:
        theta = np.arctan2(c.y, c.x) % (2 * np.pi)
        # angular distance to the closest arm axis
        arm_gap = min(abs((theta - 2 * np.pi * k / n_peaks + np.pi) % (2 * np.pi) - np.pi)
                      for k in range(n_peaks))
        half = np.pi / n_peaks
        assert arm_gap > half * 0.5, (
            f"Phloem at theta={theta:.2f} too close to an arm axis (gap={arm_gap:.2f})"
        )


# -- default mode: realised metaxylem size -----------------------------------
# Each vessel is one Voronoi group seeded by a ring just inside its outline, and
# fit_metaxylem_sheath lays a ring of stele seeds half a stele cell outside it.
# The vessel's wall falls half-way between the two rings, so the vessel ring is
# inset by that same gap (tissue_class.seed_ring_inset) - otherwise the realised
# vessel overshoots by a near-constant amount that inflates small vessels most.

def test_seed_ring_inset_rule():
    from openalea.granap.tissue_class import seed_ring_inset
    assert seed_ring_inset(0.02) == 0.15 * 0.02, "no known gap: the generic 15% inset"
    assert seed_ring_inset(0.02, 0.006) == 0.006, "a known gap is used as the inset"
    assert seed_ring_inset(0.005, 0.006) == 0.9 * 0.005, "capped at 90% of the radius"


def test_place_packed_group_seed_gap_moves_the_ring():
    from openalea.granap.cell_manager import CellManager
    from openalea.granap.tissue_class import place_packed_group

    def ring_radius(**kw):
        cm = CellManager()
        place_packed_group(cm, [(0.0, 0.0, 0.02)], "metaxylem", **kw)
        return np.mean([np.hypot(c.x, c.y) for c in cm.cells])

    assert np.isclose(ring_radius(), 0.02 * 0.85, rtol=0.02), "default ring at 0.85 r"
    assert np.isclose(ring_radius(seed_gap=0.006), 0.014, rtol=0.02), "ring at r - seed_gap"


def test_default_metaxylem_keeps_requested_size():
    """Six vessels of clearly different sizes: each realised metaxylem cell matches
    its placed vessel to within a few percent, and the residual does not grow as
    the vessel shrinks (it did: 1.13 for the biggest .. 1.37 for the smallest)."""
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("stele", "thickness", 0.5)
    data.set_value("stele", "cell_diameter", 0.012)
    data.set_value("stele", "cell_diameter_center", 0.02)
    data.set_value("xylem", "xylem_layout", "default")
    data.set_value("xylem", "n_metaxylem", 6)
    data.set_value("xylem", "n_protoxylem", 0)
    data.set_value("xylem", "vessel_diameter", 0.0388)
    data.set_value("xylem", "vessel_diameter_sd", 0.0128)
    data.set_value("xylem", "vessel_diameter_distribution",
                   {"family": "empirical", "values": [0.020, 0.028, 0.035, 0.042, 0.050, 0.058]})
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()

    placed = root.vascular_polygons[:6]          # the vessels (sheath rings follow)
    final = [c.polygon for c in root.all_cells.cells if c.type == "metaxylem"]
    assert len(final) == 6
    ratios = []
    for p in placed:
        f = min(final, key=lambda q: q.centroid.distance(p.centroid))
        ratios.append(np.sqrt(f.area / p.area))  # realised / placed diameter
    assert 0.97 < min(ratios) and max(ratios) < 1.08, ratios
    assert max(ratios) - min(ratios) < 0.03, f"size-dependent inflation: {ratios}"


# -- two-way pizza slice -------------------------------------------------------
# pizza_slice used to build each wedge as a triangle (centre, start, end); at
# n_slices == 2 those points are collinear, the halves had zero area and both
# metaxylem collapsed onto the centre (then vanished from the mesh).

def test_pizza_slice_two_halves():
    from openalea.granap.geometry_collection import GeometryProcessor
    disc = Point(0, 0).buffer(0.3)
    halves = GeometryProcessor.pizza_slice(disc, 2)
    assert len(halves) == 2
    for h in halves:
        assert np.isclose(h.area, disc.area / 2, rtol=1e-6)


def test_default_two_metaxylem():
    """Default mode with 2 metaxylem: both exist, opposite each other."""
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("xylem", "xylem_layout", "default")
    data.set_value("xylem", "n_metaxylem", 2)
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()
    meta = [c.polygon for c in root.all_cells.cells if c.type == "metaxylem"]
    assert len(meta) == 2, f"Expected 2 metaxylem, got {len(meta)}"
    a, b = (np.array(p.centroid.coords[0]) for p in meta)
    assert np.linalg.norm(a - b) > 0.1, "metaxylem should sit apart, not at the centre"
    assert np.dot(a, b) < 0, "the two metaxylem should be on opposite sides"


def test_metaxylem_positions_two():
    from openalea.granap.root_monocot_class import MonocotRootAnatomy
    pts = MonocotRootAnatomy.metaxylem_positions(Point(0, 0).buffer(0.3), 2, 0.06)
    assert len(pts) == 2
    assert np.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) > 0.1



# -- one metaxylem rule for both layouts ---------------------------------------
# A vessel is a circle when it fits; crowded, a radial egg of the same area (up
# to ellipse_max_aspect); past that cap it is shrunk, with a warning.

def _crowded_root(shape: str, **xylem) -> RootAnatomy:
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("xylem", "xylem_layout", shape)
    data.set_value("xylem", "n_metaxylem", xylem.pop("n_metaxylem", 12))
    for field, value in xylem.items():
        data.set_value("xylem", field, value)
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()
    return root


def _vessels(root: RootAnatomy, n: int):
    if root.vascular_params["xylem_layout"] == "arch":
        return root._arch_meta_polys
    return root.vascular_polygons[:n]


def _aspect(poly) -> float:
    r = poly.minimum_rotated_rectangle
    x, y = r.exterior.coords.xy
    sides = sorted({round(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]), 9) for i in range(4)})
    return sides[-1] / sides[0]


def test_crowded_default_metaxylem_become_eggs_of_the_drawn_area():
    """16 vessels of 0.06 mm in a 0.4 mm stele do not all fit as circles: they
    become radial eggs that keep about the drawn area, where circles shrink."""
    def mean_d(**xylem):
        data = without_air_spaces(OrganInputData.for_root())
        data.set_value("stele", "thickness", 0.4)
        for field, value in dict(n_metaxylem=16, n_protoxylem=0,
                                 ellipse_max_aspect=3.0, **xylem).items():
            data.set_value("xylem", field, value)
        root = RootAnatomy(data, seed=SEED)
        root.generate_cells()
        vessels = root.vascular_polygons[:16]
        return np.mean([2 * np.sqrt(v.area / np.pi) for v in vessels]), vessels
    eggs, vessels = mean_d()
    circles, _ = mean_d(allow_ellipse=False)
    assert abs(eggs - 0.06) < 0.004, eggs
    assert eggs > circles + 0.003, (eggs, circles)
    assert max(_aspect(v) for v in vessels) > 1.3, "expected elongated vessels"


def test_crowded_metaxylem_do_not_overlap():
    for shape in ("default", "arch"):
        vessels = _vessels(_crowded_root(shape), 12)
        assert len(vessels) == 12, shape
        for i in range(12):
            for j in range(i + 1, 12):
                assert vessels[i].intersection(vessels[j]).area < 1e-9, (shape, i, j)


def test_metaxylem_past_the_cap_shrink_with_a_warning(caplog):
    with caplog.at_level("WARNING"):
        root = _crowded_root("default", allow_ellipse=False)
    assert "shrunk to fit" in caplog.text
    vessels = _vessels(root, 12)
    assert np.mean([2 * np.sqrt(v.area / np.pi) for v in vessels]) < 0.055


def test_uncrowded_metaxylem_give_no_warning(caplog):
    with caplog.at_level("WARNING"):
        RootAnatomy(without_air_spaces(OrganInputData.for_root()), seed=SEED).generate_cells()
    assert "shrunk to fit" not in caplog.text


def test_arch_metaxylem_have_a_sheath():
    root = make_arch_root(n_metaxylem=6)
    assert len(root._arch_meta_polys) == 6
    assert len(root._sheath_polygons) == 6


def test_zero_metaxylem_in_the_default_layout_is_none():
    data = without_air_spaces(OrganInputData.for_root())
    data.set_value("xylem", "n_metaxylem", 0)
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()
    assert not [c for c in root.all_cells.cells if c.type == "metaxylem"]


def test_zero_metaxylem_in_the_arch_layout_follows_the_poles():
    import pytest
    with pytest.warns(DeprecationWarning, match="n_xylem_poles"):
        root = make_arch_root(n_metaxylem=0, n_xylem_poles=7)
    assert len(root._arch_meta_polys) == 7


def test_old_metaxylem_count_name_is_still_accepted():
    import pytest
    from openalea.granap.input_data import RootXylemParams, complete_params
    data = without_air_spaces(OrganInputData.for_root())
    with pytest.warns(DeprecationWarning, match="n_metaxylem"):
        data.set_value("xylem", "n_vascular_bundles", 7)
    assert data["xylem"].n_metaxylem == 7
    with pytest.warns(DeprecationWarning):
        raw = complete_params([{"name": "xylem", "n_vascular_bundles": 4}], "root", 1)
    assert raw[0]["n_metaxylem"] == 4 and "n_vascular_bundles" not in raw[0]
    # A block written before the merge carries both counts; the layout says which.
    with pytest.warns(DeprecationWarning):
        assert RootXylemParams(n_vascular_bundles=3, n_metaxylem=0).n_metaxylem == 3
    assert RootXylemParams(n_vascular_bundles=3, n_metaxylem=9,
                           xylem_layout="arch").n_metaxylem == 9
