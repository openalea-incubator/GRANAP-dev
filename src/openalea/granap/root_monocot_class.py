"""Monocot root anatomy.

``MonocotRootAnatomy`` builds a monocot stele: either the 'default' ring of
discrete metaxylem bundles or the 'arch' variant (an evenly-spaced metaxylem
ring with a stele sheath and graded protoxylem poles).  Instantiate via
``RootAnatomy(input_data)`` - the factory in :mod:`openalea.granap.root_class`
dispatches to this class when ``planttype == 1``.
"""

import logging
import warnings

import numpy as np
from typing import List, Dict, Any
from collections import defaultdict

from shapely.geometry import Point, Polygon, LineString, MultiPoint, box
from shapely.ops import unary_union
from shapely.affinity import translate, scale as affine_scale, rotate
from shapely.prepared import prep

from openalea.granap.organ_class import Organ
from openalea.granap.layer_class import Layer, LayerPolygon
from openalea.granap.cell_class import Cell
from openalea.granap.cell_manager import CellManager
from openalea.granap.distribution import draw
from openalea.granap.geometry_collection import GeometryProcessor
from openalea.granap.generate_cell import CellGenerator
from openalea.granap.tissue_class import (
    place_packed_group, fill_by_packing, fill_along, fill_by_rings,
    TissueRecipe, Tissue, seed_ring_inset,
)
from openalea.granap.input_data import OrganInputData
from openalea.granap.math_functions import GRADIENT_FUNCTIONS, rescale
from openalea.granap.root_class import RootAnatomy



# ---------------------------------------------------------------------------
# Monocot subclass
# ---------------------------------------------------------------------------

log = logging.getLogger(__name__)


class MonocotRootAnatomy(RootAnatomy):
    """Monocot root: 'default' ring of metaxylem bundles, or 'arch' (an
    evenly-spaced metaxylem ring with a stele sheath + graded protoxylem poles)."""

    def _parse_vascular_params(self) -> None:
        # Absent xylem / phloem block: that tissue is not built.  The values are
        # then read from the model defaults and never used.
        xylem  = self._block("xylem")
        phloem = self._block("phloem")

        self.vascular_params.update({
            "xylem_diameter":         float(xylem["vessel_diameter"]),
            "xylem_diameter_sd":      float(xylem["vessel_diameter_sd"]),
            "xylem_diameter_distribution":      xylem.get("vessel_diameter_distribution"),
            "protoxylem_diameter":    float(xylem["protoxylem_diameter"]),
            "protoxylem_diameter_sd": float(xylem["protoxylem_diameter_sd"]),
            "protoxylem_diameter_distribution": xylem.get("protoxylem_diameter_distribution"),
            "protoxylem_width":       float(xylem["protoxylem_cluster_width"]),
            "protoxylem_height":      float(xylem["protoxylem_cluster_height"]),
            "n_metaxylem":            int(xylem["n_metaxylem"]),
            # Shared metaxylem shape rule (circle, radial egg, then shrink).
            "xylem_diameter_min":     float(xylem["vessel_diameter_min"]),
            "xylem_allow_ellipse":    bool(xylem["allow_ellipse"]),
            "xylem_ellipse_max_aspect": float(xylem["ellipse_max_aspect"]),
            "n_protoxylem":           int(xylem["n_protoxylem"]),
            "phloem_diameter":        float(phloem["sieve_diameter"]),
            "phloem_diameter_sd":     float(phloem["sieve_diameter_sd"]),
            "phloem_diameter_distribution":     phloem.get("sieve_diameter_distribution"),
            "phloem_width":           float(phloem["cluster_width"]),
            "phloem_height":          float(phloem["cluster_height"]),
            "relative_phloem":        float(phloem["relative_distance"]),
            "xylem_shape":            str(xylem["xylem_shape"]),
        })

        # Primary phloem is built only when its param entry is present (opt-out).
        self.has_primary_phloem = self._has_param("phloem")

        if self.vascular_params["xylem_shape"] == "star":
            # Star (actinostele) xylem: a star-shaped region packed with
            # size-graded vessels (shared base-class machinery), phloem in the
            # valleys.  Field names mirror the dicot xylem star.
            self.vascular_params.update({
                "n_vascular_peak":           int(xylem["n_vascular_peak"]),
                "inner_radius_xylem":        float(xylem["radius_valley_side"]),
                "outer_radius_xylem":        float(xylem["radius_peak_side"]),
                "arc_top_xylem":             float(xylem["arc_peak_side"]),
                "arc_bottom_xylem":          float(xylem["arc_valley_side"]),
                "pith_radius":               float(xylem["pith_radius"]),
                "xylem_diameter_max":        float(xylem["vessel_diameter"]),
                "xylem_diameter_min":        float(xylem["vessel_diameter_min"]),
                "xylem_diameter_sd":         float(xylem["vessel_diameter_sd"]),
                "xylem_diameter_distribution":         xylem.get("vessel_diameter_distribution"),
                "xylem_gradient_function":   str(xylem["gradient_function"]),
                "xylem_gradient_inflection": float(xylem["gradient_inflection"]),
                "xylem_gradient_steepness":  float(xylem["gradient_steepness"]),
                "xylem_gradient_asymmetry":  float(xylem["gradient_asymmetry"]),
                "xylem_enforce_gradient_min": float(xylem["enforce_gradient_min"]),
                "xylem_allow_ellipse":       bool(xylem["allow_ellipse"]),
                "xylem_ellipse_max_aspect":  float(xylem["ellipse_max_aspect"]),
                "xylem_packing_strategy":    str(xylem["packing_strategy"]),
                "xylem_first_vessel_shift":  float(xylem["first_vessel_shift"]),
                "xylem_direction":           str(xylem["direction"]),
            })

        if self.vascular_params["xylem_shape"] == "arch":
            self.vascular_params.update({
                # Metaxylem ring geometry + size.
                "xylem_diameter_max":        float(xylem["vessel_diameter"]),
                "xylem_diameter_min":        float(xylem["vessel_diameter_min"]),
                "xylem_diameter_sd":         float(xylem["vessel_diameter_sd"]),
                "xylem_diameter_distribution":         xylem.get("vessel_diameter_distribution"),
                "n_vascular_peak":           int(xylem["n_vascular_peak"]),
                "outer_radius_xylem":        float(xylem["outer_radius"]),
                "pith_radius":               float(xylem["pith_radius"]),
                # Protoxylem chain (outer band) + its size gradient.
                "protoxylem_diameter":       float(xylem["protoxylem_diameter"]),
                "protoxylem_diameter_sd":    float(xylem["protoxylem_diameter_sd"]),
                "protoxylem_diameter_distribution":    xylem.get("protoxylem_diameter_distribution"),
                "protoxylem_band_depth":     float(xylem["protoxylem_band_depth"]),
                "protoxylem_diameter_min":   float(xylem["protoxylem_diameter_min"]),
                "protoxylem_pole_width_inner": float(xylem["protoxylem_pole_width_inner"]),
                "protoxylem_pole_width_outer": float(xylem["protoxylem_pole_width_outer"]),
                "xylem_gradient_function":   str(xylem["gradient_function"]),
                "xylem_gradient_inflection": float(xylem["gradient_inflection"]),
                "xylem_gradient_steepness":  float(xylem["gradient_steepness"]),
                "xylem_gradient_asymmetry":  float(xylem["gradient_asymmetry"]),
                "relative_phloem":           float(phloem["relative_distance"]),
            })
            if self.vascular_params["n_metaxylem"] == 0:
                # Before the two counts were merged, 0 meant "one metaxylem per pole".
                warnings.warn("arch layout: n_metaxylem = 0 now means the same as "
                              "n_vascular_peak; set n_metaxylem explicitly",
                              DeprecationWarning, stacklevel=2)
                self.vascular_params["n_metaxylem"] = self.vascular_params["n_vascular_peak"]

        if not self._has_param("xylem"):
            # No xylem block: no xylem, and so no vascular tissue at all (the
            # phloem strands are placed relative to the xylem poles).
            self.vascular_params["n_metaxylem"] = 0
            self.vascular_params["n_vascular_peak"] = 0

    # ------------------------------------------------------------------
    # Vascular tissue
    # ------------------------------------------------------------------

    def _vascular_recipe(self, polygon: Polygon) -> TissueRecipe:
        """Declarative description of how a monocot stele is assembled.

        Built and run by the shared ``Organ._create_vascular_tissue`` scaffold;
        remove_cells_in_polygon + extend_cells happens later in
        ``Organ.generate_cells``.  Two variants share the same vocabulary; the
        build order is data, inspectable via ``recipe.describe()`` /
        ``recipe.plan()``.
        """
        recipe = TissueRecipe().bind(lambda: self.vascular_cells, self.rng)
        # Developmental series: place the prescribed tracked vessels instead of
        # packing (see ROOT_SERIES_PLAN / RootAnatomy.prescribe_vessels).
        if getattr(self, "_prescribed_vessels", None) is not None:
            # Developmental series: the metaxylem are the prescribed (tracked) vessels;
            # the protoxylem + phloem are regenerated per section around them (untracked),
            # reusing the same default-mode steps - their count follows n_metaxylem,
            # which the series sets to the metaxylem count for scaling.
            recipe.special("prescribed metaxylem",
                           lambda: self._place_prescribed_xylem(
                               polygon, seed_gap=self._metaxylem_sheath_gap()),
                           produces=("metaxylem",))
            recipe.special("metaxylem sheath",
                           lambda: self.fit_metaxylem_sheath(polygon),
                           produces=("stele",))
            recipe.special("phloem + protoxylem bundles",
                           lambda: self.fit_phloem_protoxylem_elements(polygon),
                           produces=("phloem", "protoxylem"))
            return recipe
        shape = self.vascular_params.get("xylem_shape", "default")
        if shape != "star" and self.vascular_params.get("n_metaxylem", 0) == 0:
            return recipe                       # no vascular bundles -> empty
        if shape == "star":
            # Star (actinostele) mode: a star-shaped xylem region packed with
            # size-graded vessels (shared base-class machinery, same as the dicot
            # primary xylem), then phloem strands in the valleys between arms.
            # No cambium - the phloem is positioned relative to the xylem star's
            # valley radius (see _phloem_valley_zones).
            if self.vascular_params.get("n_vascular_peak", 0) == 0:
                return recipe                   # no xylem arms -> empty
            recipe.fill("xylem star", self._xylem_star_region(polygon),
                        strategy="packing", produces=("xylem", "stele"),
                        record=self._record_xylem_vessels, **self._xylem_pack_kwargs())
            # Drop stele cells that are mostly engulfed by xylem vessels; the
            # point-level mask in generate_cells clips the rest.
            recipe.cleanup("clear stele engulfed by xylem",
                           self._remove_stele_engulfed_by_xylem)
            if self.has_primary_phloem:
                self._add_phloem_step(recipe, polygon)
        elif self.vascular_params.get("xylem_shape", "default") == "arch":
            # Arch mode, built inside-out: (1) evenly-spaced metaxylem ring,
            # (2) a stele-cell sheath around each metaxylem, (3) a graded
            # protoxylem chain per pole directed to its nearest metaxylem.
            recipe.special("arch metaxylem",
                           lambda: self._fit_arch_metaxylem(polygon),
                           produces=("metaxylem",))
            recipe.special("metaxylem sheath",
                           lambda: self.fit_metaxylem_sheath(polygon),
                           produces=("stele",))
            recipe.special("arch protoxylem",
                           lambda: self._fit_arch_protoxylem(),
                           produces=("protoxylem",))
            recipe.special("arch phloem",
                           lambda: self._fit_arch_phloem(polygon),
                           produces=("phloem",))
        else:
            # Bespoke placements (a single-vessel border fill, a cell-relative
            # sheath, and pizza-sliced bundles) - not plain region+fill, so they
            # stay `special` steps rather than declarative `fill`s.
            recipe.special("metaxylem ring",
                           lambda: self.fit_metaxylem_elements(polygon),
                           produces=("metaxylem",))
            recipe.special("metaxylem sheath",
                           lambda: self.fit_metaxylem_sheath(polygon),
                           produces=("stele",))
            recipe.special("phloem + protoxylem bundles",
                           lambda: self.fit_phloem_protoxylem_elements(polygon),
                           produces=("phloem", "protoxylem"))
        return recipe

    # ------------------------------------------------------------------
    # Star-mode phloem (valleys between the xylem star arms)
    # ------------------------------------------------------------------

    def _phloem_valley_zones(self, stele_polygon: Polygon):
        """Phloem regions in the valleys between the xylem star arms.

        Monocot roots have no cambium, so - unlike the dicot - the phloem band
        is positioned relative to the xylem star's *valley radius* (the arm
        bases) rather than a cambium radius: it sits between that valley radius
        and the stele edge, interpolated by ``relative_distance``.  Shape-first:
        each valley starts as an oriented ellipse, is clipped to the stele and
        carved out of the xylem star.  Returns the list of phloem
        :class:`Tissue`s (the recipe fills them by circle-packing).
        """
        p = self.vascular_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y
        n_peaks = p["n_vascular_peak"]

        width     = p["phloem_width"]
        height    = p["phloem_height"]
        cell_diam = p["phloem_diameter"]
        relative_distance = p["relative_phloem"]

        _, _, stele_r = GeometryProcessor._chebyshev_center(stele_polygon)
        # Inner bound of the phloem band = the xylem star's valley radius; there
        # is no cambium to offset from (the dicot uses its cambium valley radius).
        valley_r = min(p["inner_radius_xylem"], stele_r)
        r_center = (
            valley_r + (height / 2)
            + (stele_r - height - valley_r) * relative_distance
        )

        xylem_star = getattr(self, "xylem_star", None)
        min_area = np.pi * (cell_diam / 2) ** 2 * (1 - 0.0015)
        tissues = []
        for k in range(n_peaks):
            theta = 2 * np.pi * (k + 0.5) / n_peaks   # valleys sit between arms

            raw = self._oriented_ellipse(
                cx + r_center * np.cos(theta), cy + r_center * np.sin(theta),
                width, height, np.degrees(theta),
            )

            tissue = Tissue("phloem", raw).intersection(stele_polygon)
            if xylem_star is not None and not xylem_star.is_empty:
                tissue.difference(xylem_star)
            if tissue.is_empty or tissue.area < min_area:
                continue
            tissues.append(tissue)

        return tissues

    def _add_phloem_step(self, recipe: TissueRecipe, stele_polygon: Polygon) -> None:
        """Declarative phloem step: valley *regions* filled by circle-packing.

        Mirrors the dicot phloem step but with no cambium clearance (monocot has
        no cambium): the recorded region - used by the unified vascular mask in
        ``generate_cells`` to clear the stele seeds underneath - is the phloem
        footprint itself.  The regions are built lazily at build time because
        they are carved from the xylem star placed by the earlier fill step.
        """
        p = self.vascular_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y
        cell_diam = p["phloem_diameter"]
        cell_sd   = p["phloem_diameter_sd"]

        def record(tissue, _result):
            self.vascular_tissue_polygons.setdefault(tissue.tag, []).append(tissue.shape)

        recipe.fill_each(
            "phloem in valleys",
            lambda: self._phloem_valley_zones(stele_polygon),
            strategy="packing", produces=("phloem",), record=record,
            n_border=25, angle_center=(cx, cy),
            proportion=1.0, direction=None,
            diameter_max=cell_diam, diameter_min=cell_diam,
            diameter_sd=cell_sd, gradient_function="normal",
            distribution=p["phloem_diameter_distribution"],
        )

    # ------------------------------------------------------------------
    # Default ring-bundle methods
    # ------------------------------------------------------------------

    @staticmethod
    def metaxylem_positions(stele_polygon: Polygon, n: int, vessel_diameter: float):
        """The class's canonical metaxylem *centres* for ``n`` vessels - the same
        geometry as :meth:`fit_metaxylem_elements` (pizza-slice the stele into ``n``
        wedges, inscribe one vessel per wedge), minus the rng size jitter and cell
        seeding.  Pure geometry, so a caller (e.g. the developmental series) can ask
        "where would the class put ``n`` metaxylem?" without running the pipeline.
        Returns a list of ``(x, y)`` centres."""
        if n <= 0 or stele_polygon.is_empty:
            return []
        if n == 1:
            slices = [stele_polygon]
        else:
            slices = GeometryProcessor.pizza_slice(
                stele_polygon.buffer(-vessel_diameter / 4.0), n)
        out = []
        for s in slices:
            if s.is_empty:
                continue
            c = GeometryProcessor.fit_inner_ellipse(s, vessel_diameter / 2.0)["polygon"].centroid
            out.append((float(c.x), float(c.y)))
        return out

    def fit_metaxylem_elements(self, polygon):
        """Default layout: one metaxylem per wedge of the stele, at the wedge's
        deepest point (see :meth:`metaxylem_positions`), shaped by the shared rule
        of :meth:`_metaxylem_shape`."""
        n_xylem_cells = self.vascular_params["n_metaxylem"]
        if n_xylem_cells == 0:
            return
        elif n_xylem_cells == 1:
            slices = [polygon]
        else:
            slices = GeometryProcessor.pizza_slice(
                polygon.buffer(-self.vascular_params["xylem_diameter"] / 4), n_xylem_cells
            )
        cells_in_slices, list_xylem_polygons = self.vascular_elements_in_slice(
            slices, polygon.centroid)
        self.vascular_cells = cells_in_slices
        self.vascular_polygons = list_xylem_polygons

    def vascular_elements_in_slice(self, slices: List[Polygon], organ_center=None):
        """One metaxylem vessel per slice.  A vessel that fits is the circle
        inscribed at the slice's deepest point (unchanged); a crowded one keeps
        its outer edge there and grows inward as an egg of the same area."""
        list_xylem_polygons = []
        cells_in_slices = CellManager()
        ratios = []
        if organ_center is None:
            organ_center = unary_union(slices).centroid
        for i_slice, slice in enumerate(slices):
            xylem_diameter = draw(
                self.rng,
                self.vascular_params["xylem_diameter"],
                self.vascular_params["xylem_diameter_sd"],
                self.vascular_params["xylem_diameter_min"], None,
                self.vascular_params["xylem_diameter_distribution"],
            )
            target_r = xylem_diameter / 2
            fit = GeometryProcessor.fit_inner_ellipse(slice, target_r)
            circle = min(fit["axes"]) >= target_r * (1.0 - 1e-9)
            if circle:
                shape, ratio = fit["polygon"], 1.0          # the circle fits
            else:
                # Crowded: the egg's outer tip is the outer edge of the largest
                # circle at the slice's deepest point; it grows inward.
                # Half a sheath gap from the slice edges leaves one row of sheath
                # cells between two crowded neighbours.
                room = self._largest_polygon(slice.buffer(-self._metaxylem_sheath_gap())) or slice
                sx, sy, b_ins = GeometryProcessor._chebyshev_center(room)
                ox, oy = organ_center.x, organ_center.y
                theta = np.arctan2(sy - oy, sx - ox)
                r_tip = np.hypot(sx - ox, sy - oy) + b_ins
                shape, ratio = self._metaxylem_shape(
                    target_r, b_ins, theta, r_tip, room, (ox, oy))
                if shape is None:
                    shape, ratio = fit["polygon"], (min(fit["axes"]) / target_r) ** 2
                xylem_diameter = 2.0 * np.sqrt(shape.area / np.pi)
            ratios.append(ratio)
            self._seed_metaxylem(cells_in_slices, shape, xylem_diameter, i_slice,
                                 id_layer=i_slice, fixed_seeds=circle)
            list_xylem_polygons.append(shape)
        self._warn_shrunk_metaxylem(ratios)
        return cells_in_slices, list_xylem_polygons

    # ------------------------------------------------------------------
    # Metaxylem shape rule shared by the default and arch layouts
    # ------------------------------------------------------------------

    # Waist of the metaxylem egg, as a fraction of its major length measured
    # from the outer tip: the widest point sits toward the protoxylem band.
    _EGG_WAIST = 0.35

    @classmethod
    def _radial_egg(cls, center, theta: float, r_tip: float, a: float, b: float) -> Polygon:
        """A radial egg of semi-major ``a`` and half-width ``b`` whose outer tip
        is at ``r_tip`` from ``center`` along ``theta``.  ``a == b`` is a circle."""
        major = 2.0 * a
        a_out = max(cls._EGG_WAIST * major, b) if a > b * 1.02 else b
        a_in = major - a_out
        r_w = r_tip - a_out
        return GeometryProcessor.egg_polygon(
            center[0] + r_w * np.cos(theta), center[1] + r_w * np.sin(theta),
            a_out, a_in, b, np.degrees(theta))

    def _metaxylem_shape(self, target_r: float, b_max: float, theta: float,
                         r_tip: float, region: Polygon, center):
        """The largest metaxylem of drawn radius ``target_r`` that fits ``region``.

        The rule of both layouts: a circle when it fits; otherwise, with
        ``allow_ellipse``, a radial egg of the same area (outer tip at ``r_tip``,
        growing inward), narrower than ``b_max``, up to ``ellipse_max_aspect``;
        past that cap, the largest egg that fits (the vessel is shrunk).
        Returns ``(polygon, area / drawn area)``, or ``(None, 0)`` when not even a
        fifth of the drawn radius fits."""
        p = self.vascular_params
        max_aspect = p["xylem_ellipse_max_aspect"] if p["xylem_allow_ellipse"] else 1.0
        target = target_r * target_r
        best, best_ratio = None, 0.0
        # The tip lies on the region's edge: allow for rounding.
        room = prep(region.buffer(1e-3 * target_r))
        b = min(b_max, target_r)
        while b > 0.2 * target_r:
            a = max(b, min(target / b, max_aspect * b))
            while a >= b:
                ratio = a * b / target
                if ratio <= best_ratio:
                    break                       # cannot beat what fits already
                egg = self._radial_egg(center, theta, r_tip, a, b)
                if room.contains(egg):
                    best, best_ratio = egg, ratio
                    break
                if a <= b:
                    break
                a = max(b, a * 0.95)            # shorten the egg
            if best_ratio >= 0.999:
                break                           # full area: done
            b *= 0.97                           # narrower (and longer) egg
        return best, best_ratio

    def _seed_metaxylem(self, cells: CellManager, shape: Polygon, diameter: float,
                        group: int, id_layer: int = -1, fixed_seeds: bool = False) -> None:
        """Seed the border of one metaxylem vessel, one sheath gap inside its
        outline, so the wall between it and its sheath ring lands on the outline
        (see seed_ring_inset).  Seeds are no wider apart than the sheath cells
        (at least 25), so a large vessel keeps a smooth wall; ``fixed_seeds``
        keeps the 25 seeds the default-layout circles always had."""
        inset = seed_ring_inset(diameter / 2, self._metaxylem_sheath_gap())
        inner = GeometryProcessor.buffer_polygon(shape, -inset)
        if inner.is_empty or inner.geom_type != "Polygon":
            inner = shape
        x, y = inner.exterior.coords.xy
        # At least 25 seeds, and no wider apart than the sheath cells, so a large
        # vessel keeps a smooth wall against its sheath.
        n_seeds = 25 if fixed_seeds else max(
            25, int(np.ceil(inner.length / self.vascular_params["cell_diameter"])))
        coords = GeometryProcessor.resample_coords(np.column_stack((x, y)), target_n_points=n_seeds)
        center = shape.centroid
        for pt in coords[1:]:
            cells.add_cell(Cell.radial("metaxylem", pt[0], pt[1], diameter,
                                       group, center, id_layer=id_layer))

    def _warn_shrunk_metaxylem(self, ratios: List[float]) -> None:
        """One warning when some metaxylem had to be shrunk to fit."""
        shrunk = [r for r in ratios if r < 0.98]
        if shrunk:
            p = self.vascular_params
            log.warning(
                "%d of %d metaxylem shrunk to fit the stele (the smallest to %.0f%% of "
                "its drawn area): no room for %d vessels of %.3g mm. Raise "
                "ellipse_max_aspect, or lower n_metaxylem or vessel_diameter.",
                len(shrunk), len(ratios), 100 * min(shrunk), len(ratios),
                p["xylem_diameter"])

    def _metaxylem_sheath_gap(self) -> float:
        """Offset of the sheath seed ring from each metaxylem outline: half a stele
        cell.  The single source for both :meth:`fit_metaxylem_sheath` (which lays
        the ring there) and the metaxylem seed rings (inset by the same amount so
        the vessel/sheath wall lands on the vessel outline)."""
        return self.vascular_params["cell_diameter"] / 2.0

    def fit_metaxylem_sheath(self, stele_polygon: Polygon):
        """Add a ring of xylem parenchyma cells around each metaxylem vessel."""
        cell_diameter = self.vascular_params["cell_diameter"]
        center = stele_polygon.centroid

        next_id_group = max((c.id_group for c in self.all_cells.cells), default=0) + 1
        xylem_polygons = list(self.vascular_polygons)
        self._sheath_polygons = []
        # Crowded vessels sit close: a sheath seed of one must not fall inside
        # its neighbour.
        vessels = prep(unary_union(xylem_polygons)) if xylem_polygons else None

        for xylem_polygon in xylem_polygons:
            outer = xylem_polygon.buffer(cell_diameter*0.8).intersection(stele_polygon)
            if outer.is_empty:
                continue
            mid_ring = xylem_polygon.buffer(self._metaxylem_sheath_gap()).intersection(stele_polygon)
            if mid_ring.is_empty or mid_ring.geom_type != "Polygon":
                continue

            seed_coords = CellGenerator.cells_on_layer(mid_ring, cell_diameter)
            for pt in seed_coords[1:]:
                if vessels is not None and vessels.contains(Point(pt[0], pt[1])):
                    continue
                self.vascular_cells.add_cell(Cell.radial(
                    "stele", pt[0], pt[1], cell_diameter, next_id_group, center,
                ))
                next_id_group += 1

            ring_polygon = outer.difference(xylem_polygon)
            if not ring_polygon.is_empty:
                self.vascular_polygons.append(ring_polygon)
                self._sheath_polygons.append(ring_polygon)

    def fit_phloem_protoxylem_elements(self, polygon):
        # The protoxylem count is set directly, not scaled off the metaxylem:
        # poles are specified early at the apex while metaxylem differentiate
        # later, so a section can carry protoxylem and phloem with no metaxylem
        # left at all (the apex of a developmental series).
        n_protoxylem = int(self.vascular_params.get("n_protoxylem", 10))
        # One phloem strand per pole, alternating around the ring.  An EVEN
        # number of wedges is what makes the alternation wrap cleanly (an odd
        # count seats two protoxylem side by side at the seam), so the ring is
        # sliced 2 * n_protoxylem ways and every wedge is used -- n_protoxylem
        # poles and n_protoxylem strands, exactly as asked for.
        n_phloem = n_protoxylem
        if n_protoxylem == 0:
            self.protoxylem_polygons = []
            self.phloem_polygons = []
            return
        buffing_dist = max(
            self.vascular_params["protoxylem_diameter"],
            self.vascular_params["phloem_diameter"],
        )

        polygon = polygon.difference(polygon.buffer(-buffing_dist * 1.1))
        polygon = polygon.difference(unary_union(self.vascular_polygons))

        if polygon.is_empty:
            # The metaxylem fill the band the bundles would sit in - a heavily
            # fused series section can do this.  Nothing to place; say so rather
            # than dying inside pizza_slice on an empty centroid.
            log.warning("no room left for protoxylem/phloem: the vascular "
                           "elements fill the band (vessels too large for the stele)")
            self.protoxylem_polygons = []
            self.phloem_polygons = []
            return

        slices = GeometryProcessor.pizza_slice(polygon, n_phloem + n_protoxylem)

        self.protoxylem_polygons = []
        self.phloem_polygons = []

        for i, poly_slice in enumerate(slices):
            kind = "protoxylem" if i % 2 == 0 else "phloem"
            if kind == "phloem" and not self.has_primary_phloem:
                continue                    # no phloem block: the slice stays stele
            cells_in_slice, list_polygons = self._bundle_elements_in_slice(poly_slice, kind)
            self.vascular_cells.extend_cells(cells_in_slice.cells)
            self.vascular_polygons.extend(list_polygons)
            if kind == "protoxylem":
                self.protoxylem_polygons.extend(list_polygons)
            else:
                self.phloem_polygons.extend(list_polygons)

    def _bundle_elements_in_slice(self, slice_poly: Polygon, kind: str):
        """Pack one ``kind`` ('protoxylem' or 'phloem') bundle inscribed in a
        pizza slice.  The two differ only in which ``{kind}_width/height/diameter``
        params size the oriented ellipse and its packed cells.

        No local stele removal here: the bundle region is appended to
        ``vascular_polygons`` by the caller and the unified vascular mask in
        ``Organ.generate_cells`` clears every layer seed inside it.
        """
        p = self.vascular_params
        list_polygons = []
        cells_in_slice = CellManager()

        bundle_cx, bundle_cy, available_r = GeometryProcessor.get_inscribed_circle(slice_poly)
        radial_angle_deg = np.degrees(np.arctan2(bundle_cy, bundle_cx))

        parent_r = max(p[f"{kind}_width"], p[f"{kind}_height"]) / 2
        scale    = min(1.0, available_r / parent_r) if parent_r > 0 else 1.0
        width    = p[f"{kind}_width"]    * scale
        height   = p[f"{kind}_height"]   * scale
        diameter = p[f"{kind}_diameter"] * scale

        bundle = Tissue(kind, self._oriented_ellipse(
            bundle_cx, bundle_cy, width, height, radial_angle_deg))
        if bundle.is_empty or bundle.area < np.pi * (diameter / 2) ** 2 * (1 - 0.0015):
            return cells_in_slice, list_polygons

        fill_by_packing(
            cells_in_slice, bundle.shape, bundle.tag, rng=self.rng,
            n_border=24, id_base=self.vascular_cells.next_group_id(), angle_center=None,
            proportion=1.0, direction=None,
            diameter_max=diameter, diameter_sd=p[f"{kind}_diameter_sd"] * scale,
            distribution=p[f"{kind}_diameter_distribution"],
            gradient_function="normal",
        )

        list_polygons.append(bundle.shape)
        return cells_in_slice, list_polygons

    # ------------------------------------------------------------------
    # Arch mode: one metaxylem per arm + graded protoxylem chain per arm
    # ------------------------------------------------------------------

    def _arch_split_radius(self):
        """Radius separating the inner metaxylem zone from the outer protoxylem
        band, plus ``(pith_r, outer_r)``.  The band depth is measured inward from
        the pericycle side (``outer_r``); 0 defaults to 35%% of the radial span."""
        pith_r, outer_r = self._xylem_gradient_radial_range
        depth = self.vascular_params.get("protoxylem_band_depth", 0.0)
        if depth <= 0.0:
            depth = 0.35 * (outer_r - pith_r)
        return max(pith_r, outer_r - depth), pith_r, outer_r

    def _fit_arch_metaxylem(self, polygon: Polygon) -> None:
        """Place ``n_metaxylem`` metaxylem **evenly spaced** in a central ring,
        independent of the protoxylem poles.

        The metaxylem live in a solid annulus ``[pith_r, r_split]`` (clipped to
        the stele), sliced into ``n_metaxylem`` equal sectors.  In each sector a
        vessel of ``vessel_diameter`` (+/- ``vessel_diameter_sd``) is placed as a
        circle when it fits, or - when the sector is too tight for the vessels to
        fit side by side - an aspect-capped **radial ellipse** (falling back to
        the largest inscribed circle).  So the count is exactly ``n_metaxylem``,
        regularly spaced, and never tied to which arm has a protoxylem pole.
        The shape follows the rule shared with the default layout
        (:meth:`_metaxylem_shape`); a stele-cell sheath is added after."""
        p = self.vascular_params
        cx, cy = polygon.centroid.x, polygon.centroid.y
        _, _, stele_r = GeometryProcessor._chebyshev_center(polygon)
        outer_r = min(p["outer_radius_xylem"], stele_r)
        pith_r = max(0.0, min(p.get("pith_radius", 0.0), outer_r))
        self._xylem_gradient_center = (cx, cy)
        self._xylem_gradient_radial_range = (pith_r, outer_r)
        r_split, _, _ = self._arch_split_radius()
        # The vascular region is simply the stele clipped to outer_r (no star
        # outline): metaxylem fill the inner annulus [pith_r, r_split], protoxylem
        # and phloem the outer band [r_split, outer_r].
        self._arch_star = polygon.intersection(Point(cx, cy).buffer(outer_r, resolution=64))
        self._arch_split_r = r_split

        n_meta = p["n_metaxylem"]

        # Solid metaxylem ring [pith_r, r_split], clipped to the stele.
        ring = (Point(cx, cy).buffer(r_split, resolution=64)
                .difference(Point(cx, cy).buffer(pith_r, resolution=64)))
        meta_region = polygon.intersection(ring)
        if meta_region.is_empty or n_meta == 0:
            return

        d_meta, d_sd = p["xylem_diameter_max"], p["xylem_diameter_sd"]
        d_floor = p["xylem_diameter_min"]
        reach = 2.0 * r_split + 1.0                 # past the ring, for the sectors

        next_id = self.vascular_cells.next_group_id()
        self._arch_meta_polys, self._arch_meta_centers = [], []
        ratios = []
        for j in range(n_meta):
            theta = 2.0 * np.pi * j / n_meta
            target_r = 0.5 * draw(self.rng, d_meta, d_sd, d_floor, None,
                                  p["xylem_diameter_distribution"])
            # The vessel's sector of the ring, half a sheath gap from each side so
            # one row of sheath cells fits between two neighbours.
            if n_meta == 1:
                region = meta_region
            else:
                half = np.pi / n_meta
                arc = np.linspace(theta - half, theta + half, 16)
                sector = Polygon([(cx, cy)] + [(cx + reach * np.cos(t), cy + reach * np.sin(t))
                                               for t in arc])
                region = meta_region.intersection(sector.buffer(-self._metaxylem_sheath_gap()))
            region = self._largest_polygon(region)
            if region is None:
                continue
            # Outer tip on the protoxylem band (r_split); a crowded vessel grows inward.
            egg, ratio = self._metaxylem_shape(target_r, target_r, theta, r_split,
                                               region, (cx, cy))
            if egg is None:
                continue
            ratios.append(ratio)
            self._seed_metaxylem(self.vascular_cells, egg, 2.0 * np.sqrt(egg.area / np.pi),
                                 next_id + j)
            ctr = egg.centroid
            self._arch_meta_polys.append(egg)
            self._arch_meta_centers.append((ctr.x, ctr.y))
            self.vascular_polygons.append(egg)
        self._warn_shrunk_metaxylem(ratios)

    def _fit_arch_protoxylem(self) -> None:
        """Pack a graded protoxylem chain at each of the ``n_vascular_peak`` poles,
        each **directed to its nearest metaxylem**.

        Metaxylem and protoxylem are *not* forced onto the same arm.  For every
        pole (a peak tip at the pericycle) the nearest metaxylem centre is found
        and the protoxylem is packed into a straight **corridor** from that
        metaxylem out to the pole tip - so an aligned pole gets a radial file and
        an orphan pole (no metaxylem in its own arm) leans across to connect to
        the closest one.  Within the corridor the size gradient runs over
        ``[r_split, outer_r]`` (largest inner, smallest at the pericycle) and the
        cells are oriented toward that metaxylem."""
        if not hasattr(self, "_arch_star"):
            return
        cx, cy = self._xylem_gradient_center
        r_split = self._arch_split_r
        _, pith_r, outer_r = self._arch_split_radius()

        disc = Point(cx, cy).buffer(r_split, resolution=64)
        proto_region = self._arch_star.difference(disc)
        # Carve out the metaxylem already placed so the protoxylem never overlaps.
        meta_polys = list(self.vascular_polygons)
        if meta_polys:
            proto_region = proto_region.difference(unary_union(meta_polys))
        if proto_region.is_empty:
            return

        p = self.vascular_params
        d_max = p["protoxylem_diameter"]
        d_min = p["protoxylem_diameter_min"] or d_max * 0.4
        cell_d = self.vascular_params.get("cell_diameter", d_min)
        centers = getattr(self, "_arch_meta_centers", []) or [(cx, cy)]
        # Each pole is a tapered trapezoid: ``inner`` wide at the metaxylem end,
        # ``outer`` wide at the pericycle end.  Narrower poles leave more room for
        # the phloem valleys between them.
        w_inner = (p.get("protoxylem_pole_width_inner", 0.0) or d_max * 3.0)
        w_outer = (p.get("protoxylem_pole_width_outer", 0.0) or d_max * 3.0)
        next_id = self.vascular_cells.next_group_id()

        n = p["n_vascular_peak"]
        for k in range(n):
            theta = 2.0 * np.pi * k / n
            tip = np.array([cx + outer_r * np.cos(theta), cy + outer_r * np.sin(theta)])
            # Nearest metaxylem to this pole tip -> aim the corridor at it.
            mx, my = min(centers, key=lambda c: (c[0] - tip[0]) ** 2 + (c[1] - tip[1]) ** 2)
            m = np.array([mx, my])
            axis = tip - m
            L = np.hypot(*axis)
            if L < 1e-9:
                continue
            perp = np.array([-axis[1], axis[0]]) / L      # unit normal to the pole axis
            corridor = Polygon([
                m + perp * w_inner / 2.0, m - perp * w_inner / 2.0,   # inner end (metaxylem)
                tip - perp * w_outer / 2.0, tip + perp * w_outer / 2.0,  # outer end (pericycle)
            ])
            arm = self._largest_polygon(proto_region.intersection(corridor))
            if arm is None:
                continue
            placed = fill_by_packing(
                self.vascular_cells, arm, "protoxylem", rng=self.rng,
                n_border=20, id_base=next_id, angle_center=(mx, my),
                proportion=1.0, direction="center",
                diameter_max=d_max, diameter_min=d_min,
                diameter_sd=p["protoxylem_diameter_sd"],
                distribution=p["protoxylem_diameter_distribution"],
                gradient_function=p["xylem_gradient_function"],
                gradient_inflection=p["xylem_gradient_inflection"],
                gradient_steepness=p["xylem_gradient_steepness"],
                gradient_asymmetry=p["xylem_gradient_asymmetry"],
                gradient_center=(cx, cy),
                gradient_radial_range=(r_split, outer_r),
            )
            next_id += len(placed)
            new_polys = [poly for poly, _t, _g in placed]
            self.vascular_polygons.extend(new_polys)
            if new_polys:
                # Clear stele only from the small interstitial gaps *between* the
                # protoxylem cells (a morphological close of the vessel union),
                # not the whole corridor -- otherwise the mask empties the pole and
                # the protoxylem Voronoi cells blow up to fill it.  Then carve the
                # region so neighbouring poles don't double-fill the overlap.
                union = unary_union(new_polys)
                closed = union.buffer(cell_d).buffer(-cell_d)     # fill gaps <= ~2*cell_d
                self.vascular_tissue_polygons.setdefault("protoxylem", []).append(closed)
                proto_region = proto_region.difference(union)
                if proto_region.is_empty:
                    break

    def _fit_arch_phloem(self, polygon: Polygon) -> None:
        """Phloem sits in the outer band, in the valleys *between* the poles.

        Same radial band as the protoxylem (``[r_split, outer_r]``) but at the
        mid-pole angles, so xylem poles and phloem alternate around the ring.
        Each valley cluster is carved clear of every already-placed vessel."""
        if not hasattr(self, "_arch_star"):
            return
        p = self.vascular_params
        cx, cy = self._xylem_gradient_center
        r_split = self._arch_split_r
        _, _, outer_r = self._arch_split_radius()
        n = p["n_vascular_peak"]
        sieve_d = p["phloem_diameter"]

        width, height = p["phloem_width"], p["phloem_height"]
        r_center = 0.5 * (r_split + outer_r)             # mid-band

        band = (polygon.intersection(Point(cx, cy).buffer(outer_r, resolution=64))
                .difference(Point(cx, cy).buffer(r_split, resolution=64)))
        if self.vascular_polygons:
            # Clear of every vessel by half a sieve element; the sheath rings
            # are stele cells, so the phloem only has to stay out of them.
            sheath = getattr(self, "_sheath_polygons", [])
            vessels = [g for g in self.vascular_polygons if not any(g is r for r in sheath)]
            band = band.difference(unary_union(
                [g.buffer(sieve_d * 0.5) for g in vessels] + list(sheath)))
        if band.is_empty:
            return

        next_id = self.vascular_cells.next_group_id()
        for k in range(n):
            theta = 2.0 * np.pi * (k + 0.5) / n          # valley between poles k, k+1
            # A bounded ellipse cluster at the valley, clipped to the free band.
            raw = self._oriented_ellipse(
                cx + r_center * np.cos(theta), cy + r_center * np.sin(theta),
                width, height, np.degrees(theta), resolution=48,
            )
            cluster = self._largest_polygon(raw.intersection(band))
            if cluster is None:
                continue
            placed = fill_by_packing(
                self.vascular_cells, cluster, "phloem", rng=self.rng,
                n_border=16, id_base=next_id, angle_center=(cx, cy),
                proportion=1.0, direction=None,
                diameter_max=sieve_d, diameter_sd=p["phloem_diameter_sd"],
                distribution=p["phloem_diameter_distribution"],
                gradient_function="normal",
            )
            next_id += len(placed)
            # Record the whole cluster region (not just the sieve circles) so the
            # vascular mask clears stele parenchyma from the gaps *between* the
            # phloem cells, not only from inside them.
            if placed:
                self.vascular_tissue_polygons.setdefault("phloem", []).append(cluster)
