"""Dicot root anatomy.

``DicotRootAnatomy`` builds a dicot stele: star-shaped primary xylem with a
cambium and phloem, plus optional secondary growth (secondary xylem/phloem,
medullary rays, companion cells).  Instantiate via ``RootAnatomy(input_data)`` -
the factory in :mod:`openalea.granap.root_class` dispatches to this class when
``planttype == 2``.
"""

import numpy as np
import shapely as sp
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
from openalea.granap.geometry_collection import GeometryProcessor
from openalea.granap.generate_cell import CellGenerator
from openalea.granap.tissue_class import (
    place_packed_group, fill_by_packing, fill_along, fill_by_rings,
    TissueRecipe, Tissue,
)
from openalea.granap.input_data import OrganInputData
from openalea.granap.math_functions import GRADIENT_FUNCTIONS, rescale
from openalea.granap.root_class import RootAnatomy



# ---------------------------------------------------------------------------
# Dicot subclass
# ---------------------------------------------------------------------------

class DicotRootAnatomy(RootAnatomy):
    """Dicot root: star-shaped xylem with cambium and phloem; optional secondary growth."""

    def _parse_vascular_params(self) -> None:
        # Absent xylem / phloem / cambium block: that tissue is not built.  The
        # values are then read from the model defaults and never used.
        xylem   = self._block("xylem")
        phloem  = self._block("phloem")
        cambium = self._block("cambium")

        self.has_primary_phloem = self._has_param("phloem")
        self.has_primary_cambium = self._has_param("cambium")

        self.vascular_params.update({
            "xylem_diameter_max":        float(xylem["vessel_diameter"]),
            "xylem_diameter_min":        float(xylem["vessel_diameter_min"]),
            "xylem_diameter_sd":         float(xylem["vessel_diameter_sd"]),
            "xylem_diameter_distribution":         xylem.get("vessel_diameter_distribution"),
            "n_xylem_poles":           int(xylem["n_xylem_poles"]),
            "inner_radius_xylem":        float(xylem["radius_valley_side"]),
            "outer_radius_xylem":        float(xylem["radius_peak_side"]),
            "arc_top_xylem":             float(xylem["arc_peak_side"]),
            "arc_bottom_xylem":          float(xylem["arc_valley_side"]),
            "xylem_gradient_function":   str(xylem["gradient_function"]),
            "xylem_gradient_inflection": float(xylem["gradient_inflection"]),
            "xylem_gradient_steepness":  float(xylem["gradient_steepness"]),
            "xylem_gradient_asymmetry":  float(xylem["gradient_asymmetry"]),
            "xylem_enforce_gradient_min": float(xylem["enforce_gradient_min"]),
            "xylem_allow_ellipse":       bool(xylem["allow_ellipse"]),
            "xylem_ellipse_max_aspect":  float(xylem["ellipse_max_aspect"]),
            "xylem_packing_strategy":    str(xylem["packing_strategy"]),
            "xylem_first_vessel_shift":  float(xylem["first_vessel_shift"]),
            "pith_radius":               float(xylem["pith_radius"]),
            "xylem_direction":           str(xylem["gradient_direction"]),
            "phloem_diameter":           float(phloem["sieve_diameter"]),
            "phloem_diameter_sd":        float(phloem["sieve_diameter_sd"]),
            "phloem_diameter_distribution":        phloem.get("sieve_diameter_distribution"),
            "phloem_width":              float(phloem["cluster_width"]),
            "phloem_height":             float(phloem["cluster_height"]),
            "relative_phloem":           float(phloem["relative_distance"]),
            "cambium_cell_diameter":     float(cambium["cell_diameter"]),
            "cambium_cell_width":        float(cambium["cell_width"]),
            "cambium_primary_radius_valley_side":   float(cambium["radius_valley_side"]),
            "cambium_primary_radius_peak_side":   float(cambium["radius_peak_side"]),
            "cambium_primary_visible_distance": float(cambium["max_radius"]),
            "cambium_primary_arc_peak_side":    float(cambium["arc_peak_side"]),
            "cambium_primary_arc_valley_side": float(cambium["arc_valley_side"]),
        })

        if not self._has_param("xylem"):
            # No xylem block: no xylem, and so no vascular tissue at all (phloem
            # and cambium are placed relative to the xylem star).
            self.vascular_params["n_xylem_poles"] = 0

        # A switch: no secondary_growth block means no secondary growth.
        sec_growth = self._block("secondary_growth")
        self.vascular_params["secondary_growth"] = (self._has_param("secondary_growth")
                                                    and bool(sec_growth["value"]))
        self.has_secondary_phloem = False

        if self.vascular_params["secondary_growth"]:
            # Secondary growth needs its cambium; the secondary xylem is optional.
            sec_cam   = self._require_param("secondary_cambium")
            sec_xylem = self._block("secondary_xylem")
            self.has_secondary_xylem = self._has_param("secondary_xylem")
            self.secondary_xylem_params = {
                "vessel_sector_fraction":             float(sec_xylem["vessel_sector_fraction"]),
                "cell_diameter":          float(sec_xylem["cell_diameter"]),
                "cell_width":             float(sec_xylem["cell_width"]),
                "vessel_diameter":        float(sec_xylem["vessel_diameter"]),
                "vessel_diameter_sd":     float(sec_xylem["vessel_diameter_sd"]),
                "vessel_diameter_distribution":     sec_xylem.get("vessel_diameter_distribution"),
                "vessel_diameter_min":    float(sec_xylem["vessel_diameter_min"]),
                "gradient_function":      str(sec_xylem["gradient_function"]),
                "gradient_inflection":    float(sec_xylem["gradient_inflection"]),
                "gradient_steepness":     float(sec_xylem["gradient_steepness"]),
                "gradient_asymmetry":     float(sec_xylem["gradient_asymmetry"]),
                "enforce_gradient_min":   float(sec_xylem["enforce_gradient_min"]),
                "allow_ellipse":          bool(sec_xylem["allow_ellipse"]),
                "ellipse_max_aspect":     float(sec_xylem["ellipse_max_aspect"]),
                "packing_strategy":       str(sec_xylem["packing_strategy"]),
                "vessel_fraction":       float(sec_xylem["vessel_fraction"]),
                "n_rings":                 max(1, int(sec_xylem["n_rings"])),
                "must_be_adjacent":       bool(sec_xylem["must_be_adjacent"]),
                "parenchyma_diameter":    float(sec_xylem["parenchyma_diameter"]),
                "parenchyma_diameter_sd": float(sec_xylem["parenchyma_diameter_sd"]),
                "parenchyma_width":       float(sec_xylem["parenchyma_width"]),
            }
            self.secondary_cambium_params = {
                "cell_diameter":  float(sec_cam["cell_diameter"]),
                "cell_width":     float(sec_cam["cell_width"]),
                # Named relative to the primary xylem: radius_peak_side /
                # arc_peak_side are on the primary-xylem-peak side, radius_valley_side
                # / arc_valley_side on the primary-xylem-valley side.  The mapping to
                # the star's geometric r_min/r_max is done in
                # _build_secondary_cambium_polygon (the star is rotated half a period).
                "radius_peak_side":   float(sec_cam["radius_peak_side"]),
                "radius_valley_side": float(sec_cam["radius_valley_side"]),
                "arc_peak_side":      float(sec_cam["arc_peak_side"]),
                "arc_valley_side":    float(sec_cam["arc_valley_side"]),
                "n_peaks":        int(sec_cam["n_peaks"]),
                "ellipse_ratio":  float(sec_cam["ellipse_ratio"]),
                "n_layers":       max(1, int(sec_cam["n_layers"])),
                "shape":          str(sec_cam["shape"]),
                "profile":        list(sec_cam["profile"] or []),
                "exponent":       float(sec_cam["exponent"]),
            }

            # Secondary phloem is built only when its param entry is present
            # (opt-out): remove the "secondary_phloem" param to skip it entirely.
            sec_phloem = self._block("secondary_phloem")
            self.has_secondary_phloem = self._has_param("secondary_phloem")
            if self.has_secondary_phloem:
                self.secondary_phloem_params = {
                    "shape":               str(sec_phloem["shape"]),
                    "thickness":           float(sec_phloem["thickness"]),
                    "top_width":           float(sec_phloem["top_width"]),
                    "alive_thickness":      float(sec_phloem["alive_thickness"]),
                    "sieve_diameter":      float(sec_phloem["sieve_diameter"]),
                    "sieve_diameter_sd":   float(sec_phloem["sieve_diameter_sd"]),
                    "sieve_diameter_distribution":   sec_phloem.get("sieve_diameter_distribution"),
                    "sieve_diameter_min":  float(sec_phloem["sieve_diameter_min"]),
                    "prop_sieve":          float(sec_phloem["prop_sieve"]),
                    "companion_cell_diameter":  float(sec_phloem["companion_cell_diameter"]),
                    "companion_cell_width":     float(sec_phloem["companion_cell_width"]),
                    "parenchyma_diameter": float(sec_phloem["parenchyma_diameter"]),
                    "parenchyma_width":    float(sec_phloem["parenchyma_width"]),
                }

            med_rays = self._block("medullary_rays")
            self.medullar_rays_params = {
                "n_rays":         int(med_rays["n_rays"]),
                "ray_rate":    float(med_rays["ray_rate"]),
                "start_fraction":       float(med_rays["start_fraction"]),
                "start_fraction_sd":    float(med_rays["start_fraction_sd"]),
                "base_width":         float(med_rays["base_width"]),
                "cell_diameter":      float(med_rays["cell_diameter"]),
                "cell_width":         float(med_rays["cell_width"]),
                "allow_non_vascular": bool(med_rays["allow_non_vascular"]),
            }
            if not self._has_param("medullary_rays"):     # no block: no rays
                self.medullar_rays_params["n_rays"] = 0
                self.medullar_rays_params["ray_rate"] = 0.0

    # ------------------------------------------------------------------
    # Vascular tissue
    # ------------------------------------------------------------------

    def _vascular_recipe(self, polygon: Polygon) -> TissueRecipe:
        """Declarative description of how a dicot stele is assembled.

        Built and run by the shared ``Organ._create_vascular_tissue`` scaffold.
        A shared prefix (star xylem + clearing the stele it engulfs) is followed
        by either primary tissue (phloem + primary cambium) or, when
        ``secondary_growth`` is on, secondary xylem + secondary phloem.  The
        build order is data, inspectable via ``recipe.describe()`` / ``plan()``.
        """
        recipe = TissueRecipe().bind(lambda: self.vascular_cells, self.rng)
        if self.vascular_params.get("n_xylem_poles", 0) == 0:
            return recipe                       # no xylem peaks -> empty
        if getattr(self, "_prescribed_vessels", None):
            # Developmental series (ROOT_SERIES_PLAN): tracked vessels are
            # prescribed instead of packed; phloem/cambium/secondary growth then
            # regenerate around them (the "refit").
            self._xylem_star_region(polygon)    # xylem_star + pith side effects; not filled
            recipe.special("prescribed primary xylem",
                           lambda: self._place_prescribed_xylem(polygon),
                           produces=("metaxylem",))
            recipe.cleanup("clear stele engulfed by xylem",
                           self._remove_stele_engulfed_by_xylem)
            if self.has_primary_phloem:
                self._add_phloem_step(recipe, polygon)
            if self.vascular_params.get("secondary_growth", False):
                recipe.special("secondary xylem",
                               lambda: self.fit_secondary_xylem(polygon),
                               produces=("xylem", "stele", "cambium", "medullar_ray"))
                if self.has_secondary_phloem:
                    recipe.special("secondary phloem",
                                   lambda: self.fit_secondary_phloem(polygon),
                                   produces=("phloem", "companion_cell", "stele"))
            elif self.has_primary_cambium:
                recipe.special("primary cambium",
                               lambda: self.fit_primary_cambium_elements(polygon),
                               produces=("cambium",))
            return recipe
        recipe.fill("xylem star", self._xylem_star_region(polygon),
                    strategy="packing", produces=("xylem", "stele"),
                    record=self._record_xylem_vessels, **self._xylem_pack_kwargs())
        # Drop stele cells that are >=75% engulfed by xylem vessels (area-based);
        # cells below the threshold are kept whole and merely clipped against the
        # vessels by the unified point-level mask in Organ.generate_cells.
        recipe.cleanup("clear stele engulfed by xylem",
                       self._remove_stele_engulfed_by_xylem)
        if self.has_primary_phloem:
                self._add_phloem_step(recipe, polygon)
        if self.vascular_params.get("secondary_growth", False):
            # Secondary growth is bespoke (concentric ring fills + medullary rays +
            # companion cells), kept as `special` steps; see _build_*_polygon.
            recipe.special("secondary xylem",
                           lambda: self.fit_secondary_xylem(polygon),
                           produces=("xylem", "stele", "cambium", "medullar_ray"))
            if self.has_secondary_phloem:
                recipe.special("secondary phloem",
                               lambda: self.fit_secondary_phloem(polygon),
                               produces=("phloem", "companion_cell", "stele"))
        elif self.has_primary_cambium:
            # Primary cambium is a line fill along the star's visible arc (bespoke).
            recipe.special("primary cambium",
                           lambda: self.fit_primary_cambium_elements(polygon),
                           produces=("cambium",))
        return recipe

    # ------------------------------------------------------------------
    # Primary phloem (valleys between the star arms)
    # ------------------------------------------------------------------

    def _phloem_valley_zones(self, stele_polygon: Polygon):
        """Build the phloem regions: one :class:`Tissue` per valley between peaks.

        Shape-first - each valley starts as a ``Tissue("phloem", ellipse)`` and is
        shaped purely by region algebra: clipped to the stele and carved out of
        the xylem star.  Returns ``(tissues, adjustment)``; the cells are filled
        in later by the recipe's packing step.  ``adjustment`` is the clearance
        used when recording the region for the stele-clearing mask.
        """
        p = self.vascular_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y
        n_peaks = p["n_xylem_poles"]

        width     = p["phloem_width"]
        height    = p["phloem_height"]
        cell_diam = p["phloem_diameter"]
        relative_distance = p["relative_phloem"]
        if p["secondary_growth"]:
            cambium_distance = self.secondary_cambium_params["radius_valley_side"]
        else:
            cambium_distance = p["cambium_primary_radius_valley_side"]
        _, _, stele_r = GeometryProcessor._chebyshev_center(stele_polygon)
        minimal_distance = min(cambium_distance, stele_r)
        adjustment = self._phloem_adjustment()

        r_center = (
            minimal_distance + adjustment + (height / 2)
            + (stele_r - adjustment - height - minimal_distance) * relative_distance
        )

        xylem_star = getattr(self, "xylem_star", None)
        min_area = np.pi * (cell_diam / 2) ** 2 * (1 - 0.0015)
        tissues = []
        for k in range(n_peaks):
            theta = 2 * np.pi * (k + 0.5) / n_peaks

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

        return tissues, adjustment

    def _phloem_adjustment(self) -> float:
        """Clearance buffer used when recording phloem regions for the stele mask.

        One source of truth for both the valley geometry (:meth:`_phloem_valley_zones`)
        and the mask recording (:meth:`_add_phloem_step`).
        """
        return self.vascular_params.get("cambium_cell_diameter", 0.0) if self.vascular_params.get("secondary_growth", False) else self.secondary_cambium_params.get("cell_diameter", 0.0)

    def _add_phloem_step(self, recipe: TissueRecipe, stele_polygon: Polygon) -> None:
        """Declarative phloem step: valley *regions* filled by circle-packing.

        Shape-first vocabulary - the regions (:meth:`_phloem_valley_zones`, built
        lazily at recipe-build time because they are carved from the xylem star
        placed by an earlier step) are filled by the recipe's ``packing``
        strategy.  Each filled region is recorded (buffered by the phloem
        clearance) so the unified vascular mask in ``generate_cells`` clears the
        stele seeds underneath it.
        """
        p = self.vascular_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y
        cell_diam = p["phloem_diameter"]
        cell_sd   = p["phloem_diameter_sd"]
        adjustment = self._phloem_adjustment()

        def record(tissue, _result, adj=adjustment):
            self.vascular_tissue_polygons.setdefault(tissue.tag, []).append(
                GeometryProcessor.buffer_polygon(tissue.shape, adj / 2)
            )

        recipe.fill_each(
            "phloem in valleys",
            lambda: self._phloem_valley_zones(stele_polygon)[0],
            strategy="packing", produces=("phloem",), record=record,
            n_border=25, angle_center=(cx, cy),
            proportion=1.0, direction=None,
            diameter_max=cell_diam, diameter_min=cell_diam,
            diameter_sd=cell_sd, gradient_function="normal",
            distribution=p["phloem_diameter_distribution"],
        )

    # ------------------------------------------------------------------
    # Primary cambium
    # ------------------------------------------------------------------

    def fit_primary_cambium_elements(self, stele_polygon: Polygon):
        p = self.vascular_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y

        _, _, stele_r = GeometryProcessor._chebyshev_center(stele_polygon)

        raw_star = GeometryProcessor.oriented_star_polygon(
            n_branches=p["n_xylem_poles"],
            radius_peak_side=min(p["cambium_primary_radius_peak_side"], stele_r),
            radius_valley_side=min(p["cambium_primary_radius_valley_side"], stele_r),
            arc_peak_side=p["cambium_primary_arc_peak_side"],
            arc_valley_side=p["cambium_primary_arc_valley_side"],
        )
        star_coord = GeometryProcessor.smoothing_polygon(
            np.column_stack(raw_star.exterior.xy), smooth_factor=0.9, iterations=5,
        )
        # The cambium region is the star polygon; its cells are seeded along the
        # visible arc of the star's exterior (a line fill, via _render_layer).
        cambium = Tissue("cambium", Polygon(star_coord).buffer(0)).translate(cx, cy)
        if cambium.is_empty:
            return

        clip_circle = Point(cx, cy).buffer(p["cambium_primary_visible_distance"])
        visible_boundary = cambium.shape.exterior.intersection(clip_circle)
        if visible_boundary.is_empty:
            return

        self.cambium_star = visible_boundary
        self.vascular_tissue_polygons.setdefault(cambium.tag, []).append(
            visible_boundary.buffer(p["cambium_cell_diameter"] / 2)
        )

        cell_diam  = p["cambium_cell_diameter"]
        cell_width = p["cambium_cell_width"]

        thin_ring = visible_boundary.buffer(cell_diam / 2)
        # Batch the per-cell ring test with intersects_xy over arrays instead of
        # a shapely Point per cell
        stele_cells = [c for c in self.all_cells.cells if c.type in ("stele", "pericycle")]
        groups_to_delete = self._groups_intersecting(thin_ring, stele_cells)
        self.all_cells.cells = [
            c for c in self.all_cells.cells
            if c.type not in ("stele", "pericycle") or c.id_group not in groups_to_delete
        ]

        # Remove any phloem cells that encroach on the cambium ring
        phloem_cells = [c for c in self.vascular_cells.cells if c.type == "phloem"]
        groups_to_delete = self._groups_intersecting(thin_ring, phloem_cells)
        self.vascular_cells.cells = [
            c for c in self.vascular_cells.cells
            if c.type != "phloem" or c.id_group not in groups_to_delete
        ]

        xylem_union = unary_union(self.vascular_polygons) if self.vascular_polygons else None
        self._render_layer(visible_boundary, cambium.tag, cell_diam, cell_width, cx, cy, xylem_union)

    @staticmethod
    def _groups_intersecting(zone, cells) -> set:
        """id_groups of ``cells`` whose seed (x, y) intersects ``zone``.

        Vectorised ``intersects_xy`` over the cells' coordinates - replaces a
        per-cell ``zone.intersects(Point(c.x, c.y))`` (perf proposal (2)).
        """
        if not cells:
            return set()
        xs = np.fromiter((c.x for c in cells), float, len(cells))
        ys = np.fromiter((c.y for c in cells), float, len(cells))
        hit = sp.intersects_xy(zone, xs, ys)
        return {c.id_group for c, h in zip(cells, hit) if h}

    # ------------------------------------------------------------------
    # Secondary growth helpers
    # ------------------------------------------------------------------

    def _build_primary_cambium_polygon(self, stele_polygon: Polygon, cx: float, cy: float) -> Polygon:
        p = self.vascular_params
        _, _, stele_r = GeometryProcessor._chebyshev_center(stele_polygon)
        raw_star = GeometryProcessor.oriented_star_polygon(
            n_branches=p["n_xylem_poles"],
            radius_peak_side=min(p["cambium_primary_radius_peak_side"], stele_r),
            radius_valley_side=min(p["cambium_primary_radius_valley_side"], stele_r),
            arc_peak_side=p["cambium_primary_arc_peak_side"],
            arc_valley_side=p["cambium_primary_arc_valley_side"],
        )
        star_coords = GeometryProcessor.smoothing_polygon(
            np.column_stack(raw_star.exterior.xy), smooth_factor=0.9, iterations=5,
        )
        star = Polygon(star_coords).buffer(0)
        return translate(star, cx, cy).intersection(stele_polygon)

    def _build_secondary_cambium_polygon(self, stele_polygon: Polygon, cx: float, cy: float) -> Polygon:
        sc = self.secondary_cambium_params
        p  = self.vascular_params

        # All shapes come from the shared contour helper, then are clipped to the
        # stele.  Sized in absolute mm (no isotropic stele-radius clamp, so an
        # ellipse / focus_ellipse stays elongated instead of collapsing to the
        # stele's inscribed circle).
        #
        # * 'star' - oriented_star_polygon orients the arm toward whichever side
        #   owns the larger radius.  With the default radius_valley_side >
        #   radius_peak_side the arm points to the primary-xylem *valleys*, where
        #   the cambium produces secondary xylem and bulges outward (the star is
        #   offset half a period); for a diarch (2 peaks) the secondary cambium
        #   then runs perpendicular to the primary xylem.  Laplacian-smoothed.
        # * 'focus_ellipse' - one smooth best-fit superellipse (axes from the
        #   measured profile, exponent least-squares fitted) for a mature ring.
        # * 'circle' / 'ellipse' - a plain ring sized by radius_valley_side.
        shape = sc.get("shape", "star")
        n_peaks = int(sc.get("n_peaks", 0)) or p["n_xylem_poles"]
        contour = GeometryProcessor.contour_polygon(
            shape, cx=cx, cy=cy,
            radius=sc["radius_valley_side"], ellipse_ratio=sc.get("ellipse_ratio", 0.75),
            n_branches=n_peaks,
            radius_peak_side=sc["radius_peak_side"],
            radius_valley_side=sc["radius_valley_side"],
            arc_peak_side=sc["arc_peak_side"], arc_valley_side=sc["arc_valley_side"],
            profile=sc.get("profile"), exponent=sc.get("exponent", 4.0),
            smooth=0.9 if shape == "star" else None,
        )
        return contour.intersection(stele_polygon)

    @staticmethod
    def _radial_strip(cx: float, cy: float, theta: float, width: float, r_outer: float,
                      r_inner: float = 0.0) -> Polygon:
        """Constant-tangential-width radial strip centred on ``theta``.

        A rectangle of tangential width ``width`` running from ``r_inner`` (default
        the stele centre) out to ``r_outer`` along the ``theta`` direction - the
        phloem-band footprint of a medullary ray, whose cells are filled at constant
        tangential ``base_width`` (so a rectangle matches the ray better than an
        angular wedge, which would taper).  ``r_inner`` lets a ray start partway out
        (rate-driven rays that appear as the root thickens).
        """
        strip = box(r_inner, -width / 2.0, r_outer, width / 2.0)
        strip = rotate(strip, theta, origin=(0.0, 0.0), use_radians=True)
        return translate(strip, cx, cy)

    @staticmethod
    def _cambium_local_frame(cam_ext, cx: float, cy: float, theta: float, r_far: float):
        """Anchor point on the cambium at ``theta`` plus local (tangent, normal).

        The stomata principle (see ``CellGenerator.create_stomata``): orientation
        comes from the *local boundary tangent*, not the radial direction from the
        organ centre.  A ray cast from the centre at ``theta`` meets the cambium
        exterior (star-shaped about the centre, so a single hit) at ``P``; the
        tangent is read from the boundary either side of ``P`` and the outward
        normal is its perpendicular, flipped to point away from the centre.

        Returns ``(P, (tx, ty), (nx, ny))`` or ``None`` if the ray misses.
        """
        ray   = LineString([(cx, cy), (cx + r_far * np.cos(theta), cy + r_far * np.sin(theta))])
        inter = ray.intersection(cam_ext)
        if inter.is_empty:
            return None
        pts = [inter] if inter.geom_type == "Point" else [g for g in inter.geoms if g.geom_type == "Point"]
        if not pts:
            return None
        pt = max(pts, key=lambda p: (p.x - cx) ** 2 + (p.y - cy) ** 2)

        L   = cam_ext.length
        s   = cam_ext.project(pt)
        eps = max(L * 1e-3, 1e-5)
        a   = cam_ext.interpolate((s - eps) % L)
        b   = cam_ext.interpolate((s + eps) % L)
        tx, ty = b.x - a.x, b.y - a.y
        tn     = np.hypot(tx, ty) or 1.0
        tx, ty = tx / tn, ty / tn
        nx, ny = ty, -tx                       # perpendicular to the tangent
        if nx * (pt.x - cx) + ny * (pt.y - cy) < 0:
            nx, ny = -nx, -ny                  # make it point outward
        return (pt.x, pt.y), (tx, ty), (nx, ny)

    @staticmethod
    def _phloem_trapeze_curved(cam_ext, cx: float, cy: float, P, tangent, normal,
                               base_arc_half_width: float, top_width: float,
                               height: float, n: int = 40) -> Polygon:
        """Trapeze standing on the cambium at ``P``, oriented by the local tangent
        frame (the stomata principle) with its base **following the cambium curve**.

        The base is an arc of the cambium exterior spanning ``2*base_arc_half_width``
        of arc length centred on ``P`` (pushed slightly inward so the caller's band
        intersection clips cleanly); the arm then tapers to ``top_width`` at
        ``height`` along the outward local ``normal``.

        Curving the base along the contour - rather than the earlier straight
        chord along the local tangent - is what fixes the inverted taper: on a
        convex cambium a straight base chord bows out to a larger radius, so once
        clipped to the annular band the wide base landed at the *outer* edge
        (pinched at the cambium, wide at the tip).  The arm still leans along the
        local normal, so it is not forced to point at the stele centre.
        """
        (px, py), (tx, ty), (nx, ny) = P, tangent, normal
        L     = cam_ext.length
        s0    = cam_ext.project(Point(px, py))
        inset = height * 0.3

        # Curved base: sample the cambium exterior over +/-base_arc_half_width of arc
        # length around P, each point pushed radially inward by ``inset`` so the
        # base sits just inside the band's inner edge.
        base = []
        for si in np.linspace(s0 - base_arc_half_width, s0 + base_arc_half_width, n):
            q = cam_ext.interpolate(si % L)
            dx, dy = q.x - cx, q.y - cy
            d = np.hypot(dx, dy) or 1.0
            base.append((q.x - dx / d * inset, q.y - dy / d * inset))

        hw = top_width / 2.0
        tcx, tcy = px + nx * (height + inset), py + ny * (height + inset)
        top_r = (tcx + tx * hw, tcy + ty * hw)   # +tangent (increasing-arc) side
        top_l = (tcx - tx * hw, tcy - ty * hw)   # -tangent side
        return Polygon(base + [top_r, top_l]).buffer(0)

    def _phloem_compartments(self) -> list:
        """``(center_theta, base_half_width)`` for each phloem compartment.

        A compartment is the angular sector between two consecutive rays inside a
        vessel zone - bounded by the parenchyma rays at the zone edges
        (``theta_v +/- half_width``) and by any medullary rays in between.  Each one
        becomes its own tapering trapeze, so the phloem is split medullary<->medullary
        and medullary<->parenchyma rather than spanning the whole zone as one block.
        """
        hw = self._secondary_vessel_half_width
        comps = []
        for theta_v in self._secondary_vessel_thetas:
            # Medullary-ray offsets (signed, wrapped to +/-pi) that fall in this zone.
            offsets = []
            for m in self._secondary_medullar_thetas:
                off = (m - theta_v + np.pi) % (2.0 * np.pi) - np.pi
                if abs(off) < hw:
                    offsets.append(off)
            offsets.sort()

            bounds = [-hw, *offsets, hw]
            for a, b in zip(bounds[:-1], bounds[1:]):
                comp_hw = (b - a) / 2.0
                if comp_hw > 1e-6:
                    comps.append((theta_v + (a + b) / 2.0, comp_hw))
        return comps

    def _fill_zone_with_cells(
        self,
        fill_zone,
        cell_diameter: float,
        cell_width: float,
        cell_type: str,
        cx: float,
        cy: float,
        start_id: int,
        erosion_polygon=None,
    ) -> int:
        """Fill a polygon zone with parenchyma seeds on concentric inward rings."""
        return fill_by_rings(
            self.vascular_cells, fill_zone, cell_diameter, cell_width, cell_type,
            cx, cy, start_id, erosion_polygon=erosion_polygon,
        )

    @staticmethod
    def _angular_wedge(cx: float, cy: float, theta_center: float,
                       half_angle: float, r_outer: float, n_arc: int = 50) -> Polygon:
        """Pie-wedge polygon: apex at ``(cx, cy)``, spanning ``theta_center +/- half_angle``
        out to radius ``r_outer`` along ``n_arc`` arc points.

        The shared building block for the secondary-xylem vessel slices and the
        medullary-ray corridors (both then intersected with their annular zone).
        """
        arc_angles = np.linspace(theta_center - half_angle, theta_center + half_angle, n_arc)
        return Polygon([(cx, cy)] + [
            (cx + r_outer * np.cos(a), cy + r_outer * np.sin(a)) for a in arc_angles
        ])

    @staticmethod
    def _bisect_circular(occupied: list) -> float:
        """Midpoint of the widest gap around a circle of thetas in ``[0, 2pi)``.

        ``occupied`` is a sorted list; returns the angle that splits the largest
        arc between consecutive rays (opposite the sole ray when there is one, and
        ``0`` when empty).  Used to place a newly-initiated medullary ray so it
        subdivides the coarsest existing gap.
        """
        m = len(occupied)
        if m == 0:
            return 0.0
        if m == 1:
            return (occupied[0] + np.pi) % (2.0 * np.pi)
        best_mid, best_gap = 0.0, -1.0
        for i in range(m):
            lo = occupied[i]
            hi = occupied[(i + 1) % m] + (2.0 * np.pi if i + 1 == m else 0.0)
            if hi - lo > best_gap:
                best_gap = hi - lo
                best_mid = (lo + hi) / 2.0
        return best_mid % (2.0 * np.pi)

    @staticmethod
    def _bisect_bounded(bounds: list) -> float:
        """Midpoint of the widest interior gap in a sorted, bounded list.

        ``bounds`` includes the two slice edges (the parenchyma rays); returns the
        angle bisecting the largest interval, so a new ray stays inside the pizza
        slice and evenly subdivides it.
        """
        best_mid, best_gap = bounds[0], -1.0
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi - lo > best_gap:
                best_gap = hi - lo
                best_mid = (lo + hi) / 2.0
        return best_mid

    def _new_ray_start_radii(self, n_new: int, span_base: float, span: float,
                             sd_mm: float, pc_r: float, r_outer: float) -> list:
        """Start radii for the ``n_new`` rate-driven rays.

        Spread evenly across ``[span_base, r_outer]`` (density = the rate, so the
        ray count grows linearly with radius) then jittered by ``sd_mm`` and sorted
        ascending, so inner-appearing rays are placed before outer ones.
        """
        radii = []
        for j in range(n_new):
            r = span_base + (j + 0.5) / n_new * span
            if sd_mm > 0.0:
                r += self.rng.normal(0.0, sd_mm)
            radii.append(max(pc_r, min(r_outer * 0.999, r)))
        radii.sort()
        return radii

    def _build_medullar_ray_polygons(
        self,
        annular_zone,
        vessel_zones: list,
        primary_cambium_polygon,
        cx: float,
        cy: float,
        r_outer_wedge: float,
        r_outer: float,
        n_peaks: int,
        vessel_sector_fraction: float,
        mr_params: dict,
    ) -> list:
        """Build constant-width radial-strip polygons for each medullary ray.

        ``n_rays`` initial rays start at the primary cambium (full radial
        extent); ``ray_rate`` adds more rays that *start* further out
        (``r_inner = r_j``), so ray density grows toward the periphery as in real
        wood.  New rays are placed by bisecting the widest current angular gap.

        When allow_non_vascular=False, rays live within the secondary xylem pizza
        slices (initial rays even per slice, new rays round-robin + bisected within
        a slice).  When allow_non_vascular=True (or vessel_sector_fraction >= 1) they span the
        full circle.

        Each corridor is a rectangle of constant tangential width ``base_width``
        (via ``_radial_strip``), not an angular wedge - so the ray keeps the same
        physical width whatever the radius.

        Returns a list of (polygon, theta_c) tuples.
        """
        n_rays = mr_params["n_rays"]
        rate       = mr_params.get("ray_rate", 0.0)
        if n_rays <= 0 and rate <= 0.0:
            return []

        base_width         = mr_params["base_width"]
        allow_non_vascular = mr_params["allow_non_vascular"]

        # Radial span over which rate-driven rays are initiated, and their count.
        _, _, pc_r = GeometryProcessor._chebyshev_center(primary_cambium_polygon)
        annulus    = max(r_outer - pc_r, 0.0)
        span_base  = pc_r + mr_params.get("start_fraction", 0.0) * annulus
        span       = max(r_outer - span_base, 0.0)
        n_new      = int(round(rate * span)) if rate > 0.0 else 0
        sd_mm      = mr_params.get("start_fraction_sd", 0.0) * annulus

        # Clip zone: full annulus, or the union of the vessel pizza slices.
        if allow_non_vascular:
            clip_zone = annular_zone
        else:
            valid_zones = [z for z in vessel_zones if z is not None and not z.is_empty]
            if not valid_zones:
                return []
            clip_zone = unary_union(valid_zones)

        # rays :: list of (theta, r_inner) - initial rays start at 0 (clipped to
        # the annulus inner edge = the cambium); rate-driven rays start at r_j.
        rays: list = []

        if allow_non_vascular or vessel_sector_fraction >= 1.0:
            # One circular container.
            initial = [2.0 * np.pi * k / n_rays for k in range(n_rays)] \
                if n_rays > 0 else []
            rays.extend((th, 0.0) for th in initial)
            occupied = sorted(t % (2.0 * np.pi) for t in initial)
            for r_j in self._new_ray_start_radii(n_new, span_base, span, sd_mm, pc_r, r_outer):
                th = self._bisect_circular(occupied)
                occupied.append(th)
                occupied.sort()
                rays.append((th, r_j))
        else:
            # Per-pizza-slice containers; slice edges act as parenchyma-ray bounds.
            full_angle = 2.0 * np.pi / n_peaks
            half_width = full_angle * vessel_sector_fraction / 2.0
            rays_pp    = n_rays // n_peaks      # initial rays per peak
            extra      = n_rays % n_peaks       # first `extra` peaks get one more
            slice_bounds: list = []
            for pk in range(n_peaks):
                theta_zone = 2.0 * np.pi * (pk + 0.5) / n_peaks
                n_r        = rays_pp + (1 if pk < extra else 0)
                slice_initial = []
                for j in range(n_r):
                    offset = (2.0 * (j + 1) / (n_r + 1) - 1.0) * half_width
                    th = theta_zone + offset
                    slice_initial.append(th)
                    rays.append((th, 0.0))
                slice_bounds.append(
                    [theta_zone - half_width, *sorted(slice_initial), theta_zone + half_width]
                )
            for i, r_j in enumerate(
                self._new_ray_start_radii(n_new, span_base, span, sd_mm, pc_r, r_outer)
            ):
                bounds = slice_bounds[i % n_peaks]   # round-robin across slices
                th = self._bisect_bounded(bounds)
                bounds.append(th)
                bounds.sort()
                rays.append((th, r_j))

        result = []
        for theta_c, r_inner in rays:
            # Constant tangential width at every radius (rectangle, not wedge); a
            # rate-driven ray starts partway out at r_inner.
            raw_strip = self._radial_strip(cx, cy, theta_c, base_width, r_outer_wedge, r_inner)
            poly      = raw_strip.intersection(clip_zone)
            if not poly.is_empty:
                result.append((poly, theta_c))
        return result

    def _seed_radial_cell(self, cell_type: str, px: float, py: float,
                          theta_mid: float, r: float, d_cell: float,
                          lane_width: float, id_group: int,
                          border_cos, border_sin, border_scale: float = 0.7) -> None:
        """Seed one radially-oriented elliptical cell as ``len(border_cos)`` border
        points sharing ``id_group``.

        The radial semi-axis is ``d_cell/2`` and the tangential one is
        ``lane_width/2`` (both scaled by ``border_scale``), the border sampled at
        the precomputed ``border_cos``/``border_sin`` angles and rotated to point
        along ``theta_mid``.  Shared by the medullary-ray and ray-parenchyma fills.
        """
        a_rad = d_cell * 0.5 * border_scale
        b_tan = lane_width * 0.5 * border_scale
        cos_t, sin_t = np.cos(theta_mid), np.sin(theta_mid)
        for j in range(len(border_cos)):
            er = a_rad * border_cos[j]
            et = b_tan * border_sin[j]
            self.vascular_cells.add_cell(Cell(
                type=cell_type,
                x=px + er * cos_t - et * sin_t,
                y=py + er * sin_t + et * cos_t,
                diameter=d_cell,
                id_cell=id_group, id_group=id_group,
                angle=theta_mid, radius=r,
                area=np.pi * a_rad * b_tan,
            ))

    def _fill_medullar_rays(
        self,
        medullar_poly,
        theta_c: float,
        cx: float,
        cy: float,
        mr_params: dict,
        start_id: int,
    ) -> int:
        """Fill a medullary ray polygon with medullar_ray cells.

        The tangential width is held constant at base_width at every radius by
        recomputing the angular half-extent as base_width / (2 * r) at each
        step.  The number of lanes (= ceil(base_width / cell_width)) is fixed,
        so cells neither grow wider nor require lane splitting as radius increases.
        """
        if medullar_poly is None or medullar_poly.is_empty:
            return start_id

        d_cell     = mr_params["cell_diameter"]
        w_cell     = mr_params["cell_width"]
        base_width = mr_params["base_width"]
        n_lanes    = max(1, int(np.ceil(base_width / max(w_cell, 1e-9))))
        lane_width = base_width / n_lanes   # constant tangential width per lane

        geoms = list(medullar_poly.geoms) if hasattr(medullar_poly, "geoms") else [medullar_poly]

        n_border   = 25
        phi        = np.linspace(0.0, 2.0 * np.pi, n_border, endpoint=False)
        border_cos = np.cos(phi)
        border_sin = np.sin(phi)

        next_id = start_id

        for geom in geoms:
            if geom.is_empty or geom.geom_type != "Polygon":
                continue

            radii   = [np.hypot(x - cx, y - cy) for x, y in geom.exterior.coords]
            r_inner = min(radii)
            r_outer = max(radii)

            lanes = np.arange(n_lanes)

            # Start half a cell before the estimated inner boundary so the
            # first valid seed sits flush against the primary cambium edge
            # rather than leaving a gap that Voronoi inflates.
            r = max(r_inner - d_cell / 2.0, d_cell / 2.0)
            while r <= r_outer:
                # Recompute angular range at each r to keep arc width = base_width
                half_angle_r = base_width / (2.0 * r)
                theta_lo_r   = theta_c - half_angle_r
                theta_hi_r   = theta_c + half_angle_r

                # All lanes at this radius, one vectorised containment test
                # instead of a shapely Point per lane
                theta_mid = theta_lo_r + (lanes + 0.5) * (theta_hi_r - theta_lo_r) / n_lanes
                px = cx + r * np.cos(theta_mid)
                py = cy + r * np.sin(theta_mid)
                inside = sp.contains_xy(geom, px, py)

                for lane in range(n_lanes):
                    if not inside[lane]:
                        continue
                    id_group = next_id
                    next_id += 1
                    self._seed_radial_cell(
                        "medullar_ray", px[lane], py[lane], theta_mid[lane], r,
                        d_cell, lane_width, id_group, border_cos, border_sin,
                    )

                r += d_cell

        return next_id

    def _fill_ray_parenchyma(
        self,
        vessel_zones: list,
        annular_zone,
        cx: float,
        cy: float,
        sx: dict,
        r_outer: float,
        n_peaks: int,
        start_id: int,
    ) -> int:
        """Fill angular gaps between pizza slices with radially-oriented ray parenchyma."""
        valid_zones = [z for z in vessel_zones if z is not None and not z.is_empty]
        if not valid_zones or annular_zone is None or annular_zone.is_empty:
            return start_id
        if r_outer <= 0.0:
            return start_id

        d_cell          = sx["parenchyma_diameter"]
        w_cell          = sx["parenchyma_width"]
        sd_cell         = sx["parenchyma_diameter_sd"]
        split_threshold = w_cell + 3.0 * sd_cell
        vessel_sector_fraction      = sx["vessel_sector_fraction"]

        full_angle = 2.0 * np.pi / n_peaks
        half_slice = full_angle * vessel_sector_fraction / 2.0
        gap_half   = full_angle / 2.0 - half_slice
        if gap_half <= 0.0:
            return start_id

        zones_union = unary_union(valid_zones)
        ray_zone    = annular_zone.difference(zones_union)
        if ray_zone.is_empty:
            return start_id

        n_border   = 15
        phi        = np.linspace(0.0, 2.0 * np.pi, n_border, endpoint=False)
        border_cos = np.cos(phi)
        border_sin = np.sin(phi)

        next_id = start_id

        for k in range(n_peaks):
            theta_c  = 2.0 * np.pi * k / n_peaks
            theta_lo = theta_c - gap_half
            theta_hi = theta_c + gap_half

            r_start = max(self.vascular_params["cambium_primary_radius_valley_side"], d_cell)
            init_spacing = w_cell / r_start
            n_init = max(1, int(np.ceil((theta_hi - theta_lo) / init_spacing)))
            lines  = list(np.linspace(theta_lo, theta_hi, n_init + 1))
            thresholds = [
                float(np.clip(
                    self.rng.uniform(0.7, 1.3) * split_threshold,
                    0.5 * split_threshold, 1.5 * split_threshold,
                ))
                for _ in range(len(lines) - 1)
            ]

            r = r_start + d_cell / 2.0
            while r <= r_outer:
                new_lines      = [lines[0]]
                new_thresholds = []
                noise_scale    = 0.1 * split_threshold
                for i in range(len(lines) - 1):
                    a1, a2 = lines[i], lines[i + 1]
                    thr = thresholds[i]
                    if (a2 - a1) * r > thr:
                        new_lines.append((a1 + a2) / 2.0)
                        t_left = float(np.clip(
                            thr + self.rng.normal(0, noise_scale),
                            0.5 * split_threshold, 1.5 * split_threshold,
                        ))
                        t_right = float(np.clip(
                            thr + self.rng.normal(0, noise_scale),
                            0.5 * split_threshold, 1.5 * split_threshold,
                        ))
                        new_thresholds.extend([t_left, t_right])
                    else:
                        new_thresholds.append(thr)
                    new_lines.append(a2)
                lines      = sorted(new_lines)
                thresholds = new_thresholds

                # One vectorised containment test over all segments at this
                # radius instead of a shapely Point per segment
                la = np.asarray(lines[:-1])
                lb = np.asarray(lines[1:])
                theta_mid_arr = (la + lb) / 2.0
                px_arr = cx + r * np.cos(theta_mid_arr)
                py_arr = cy + r * np.sin(theta_mid_arr)
                inside = sp.contains_xy(ray_zone, px_arr, py_arr)

                for i in range(len(lines) - 1):
                    if not inside[i]:
                        continue
                    lane_arc_width = (lines[i + 1] - lines[i]) * r
                    id_group = next_id
                    next_id += 1
                    self._seed_radial_cell(
                        "stele", px_arr[i], py_arr[i], theta_mid_arr[i], r,
                        d_cell, lane_arc_width, id_group, border_cos, border_sin,
                    )

                r += d_cell

        return next_id

    def _render_secondary_cambium(self, secondary_cambium_polygon, primary_cambium_polygon,
                                  sc: dict, cx: float, cy: float) -> None:
        """Render the secondary cambium as ``n_layers`` concentric cell files and
        record the cambial *zone* for the unified stele-clearing mask.

        The zone is recorded as an ANNULUS (secondary cambium minus the primary
        cambium), not the filled star: the filled polygon contains the origin, so
        the mask would clear every stele parenchyma seed in the core - including
        the interstitial stele between the primary xylem vessels, leaving those
        vessels' Voronoi cells to blow up.  Subtracting the primary cambium keeps
        the primary xylem exactly as primary growth renders it while still
        clearing the secondary-xylem/cambium band.
        """
        for k in range(sc.get("n_layers", 1)):
            ring = (secondary_cambium_polygon if k == 0
                    else secondary_cambium_polygon.buffer(-k * sc["cell_diameter"]))
            if ring.is_empty:
                break
            for g in (ring.geoms if hasattr(ring, "geoms") else [ring]):
                if g.geom_type == "Polygon" and not g.is_empty:
                    self._render_layer(g, "cambium", sc["cell_diameter"], sc["cell_width"], cx, cy)
        self.vascular_tissue_polygons.setdefault("cambium", []).append(
            secondary_cambium_polygon.difference(primary_cambium_polygon)
        )

    def _build_secondary_vessel_zones(self, annular_zone, half_width: float,
                                      r_outer_wedge: float, n_peaks: int, sx: dict,
                                      cx: float, cy: float) -> list:
        """The angular wedges (one per vascular peak) the secondary-xylem vessels
        pack into.  ``vessel_sector_fraction >= 1`` fills the whole annulus as a single zone;
        otherwise each wedge is clipped to the annulus and lightly smoothed.  A
        wedge too small for the minimum vessel is recorded as ``None`` so the
        per-peak indexing stays aligned with the phloem arms.
        """
        vessel_zones: List = []
        min_area = np.pi * (sx["vessel_diameter_min"] / 2) ** 2
        if sx["vessel_sector_fraction"] >= 1.0:
            if not annular_zone.is_empty and annular_zone.area >= min_area:
                vessel_zones.append(annular_zone)
            return vessel_zones
        for k in range(n_peaks):
            theta = 2.0 * np.pi * (k + 0.5) / n_peaks
            if half_width < 1e-9:
                vessel_zones.append(None)
                continue
            raw_wedge = self._angular_wedge(cx, cy, theta, half_width, r_outer_wedge)
            zone = raw_wedge.intersection(annular_zone)
            if zone.is_empty or zone.area < min_area:
                vessel_zones.append(None)
                continue
            if zone.geom_type == "Polygon":
                zone_coords = GeometryProcessor.smoothing_polygon(
                    np.column_stack(zone.exterior.xy), smooth_factor=0.3, iterations=3,
                )
                smoothed = Polygon(zone_coords).buffer(0)
                if not smoothed.is_empty and smoothed.geom_type == "Polygon":
                    zone = smoothed
            vessel_zones.append(zone)
        return vessel_zones

    def _prepare_medullar_rays(self, annular_zone, vessel_zones, primary_cambium_polygon,
                               cx: float, cy: float, r_outer_wedge: float, r_outer: float,
                               n_peaks: int, sx: dict, sc: dict, mr_params: dict):
        """Build the medullary-ray corridor polygons (before vessel packing so they
        can cut the vessel zones), share their angles/width with
        :meth:`fit_secondary_phloem`, and clear cambium seeds inside them.

        Returns ``(medullar_ray_polys, medullar_union)`` - ``([], None)`` when no
        medullary rays are requested.  ``r_outer`` is the real outer xylem radius,
        over which rate-driven rays are initiated.
        """
        if mr_params.get("n_rays", 0) <= 0 and mr_params.get("ray_rate", 0.0) <= 0.0:
            return [], None
        medullar_ray_polys = self._build_medullar_ray_polygons(
            annular_zone, vessel_zones, primary_cambium_polygon,
            cx, cy, r_outer_wedge, r_outer, n_peaks, sx["vessel_sector_fraction"], mr_params,
        )
        # Share medullary-ray angles + width with fit_secondary_phloem
        # (they are the thin walls between phloem trapezes).
        self._secondary_medullar_thetas = [theta for _, theta in medullar_ray_polys]
        self._secondary_medullar_base_width = mr_params.get("base_width", 0.0)
        if not medullar_ray_polys:
            return medullar_ray_polys, None
        all_mr_geoms = []
        for poly, _ in medullar_ray_polys:
            if hasattr(poly, "geoms"):
                all_mr_geoms.extend(g for g in poly.geoms if not g.is_empty)
            elif not poly.is_empty:
                all_mr_geoms.append(poly)
        if not all_mr_geoms:
            return medullar_ray_polys, None
        medullar_union = unary_union(all_mr_geoms)
        # Remove cambium seeds that fall inside the medullary ray corridors.
        # Vectorised containment over the cambium seeds instead of a shapely
        # Point per cell
        mr_cambium_zone = medullar_union.buffer(sc["cell_diameter"])
        cambium = [c for c in self.vascular_cells.cells if c.type == "cambium"]
        remove_ids: set = set()
        if cambium:
            xs = np.fromiter((c.x for c in cambium), float, len(cambium))
            ys = np.fromiter((c.y for c in cambium), float, len(cambium))
            inside = sp.contains_xy(mr_cambium_zone, xs, ys)
            remove_ids = {id(c) for c, h in zip(cambium, inside) if h}
        self.vascular_cells.cells = [
            c for c in self.vascular_cells.cells if id(c) not in remove_ids
        ]
        return medullar_ray_polys, medullar_union

    @staticmethod
    def _build_annual_bands(secondary_cambium_polygon, primary_cambium_polygon, n_rings: int):
        """Radial growth-ring bands of the secondary-xylem annulus, following the
        secondary-cambium contour buffered inward in equal steps.  Returns a list
        of ``(band_polygon, r_inner, r_outer)`` or ``None`` when ``n_rings <= 1``.
        """
        if n_rings <= 1:
            return None
        _, _, sc_r = GeometryProcessor._chebyshev_center(secondary_cambium_polygon)
        _, _, pc_r = GeometryProcessor._chebyshev_center(primary_cambium_polygon)
        step = max(sc_r - pc_r, 0.0) / n_rings
        if step <= 0:
            return None
        annual_bands = []
        prev = secondary_cambium_polygon
        for k in range(1, n_rings):
            inner_contour = secondary_cambium_polygon.buffer(-k * step)
            annual_bands.append(
                (prev.difference(inner_contour), sc_r - k * step, sc_r - (k - 1) * step)
            )
            prev = inner_contour
        annual_bands.append((prev, pc_r, sc_r - (n_rings - 1) * step))
        return annual_bands

    def fit_secondary_xylem(self, stele_polygon: Polygon) -> None:
        """Build secondary xylem between the primary and secondary cambium."""
        p   = self.vascular_params
        sx  = self.secondary_xylem_params
        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y
        n_peaks = p["n_xylem_poles"]

        primary_cambium_polygon = self._build_primary_cambium_polygon(stele_polygon, cx, cy)
        if primary_cambium_polygon is None or primary_cambium_polygon.is_empty:
            return

        secondary_cambium_polygon = self._build_secondary_cambium_polygon(stele_polygon, cx, cy)
        if secondary_cambium_polygon is None or secondary_cambium_polygon.is_empty:
            return

        sc = self.secondary_cambium_params
        self._render_secondary_cambium(secondary_cambium_polygon, primary_cambium_polygon, sc, cx, cy)

        # Reserve the full cambial band for the cambium files.  The n_layers
        # concentric files occupy the outer ``n_layers * cell_diameter`` shell of
        # the secondary cambium (buffered inward, above).  The secondary xylem
        # (vessels + axial parenchyma) must stop at the innermost file, otherwise
        # xylem parenchyma packs on top of the inner cambium layers.
        cambium_band_depth = sc.get("n_layers", 1) * sc["cell_diameter"]
        xylem_boundary = secondary_cambium_polygon.buffer(-cambium_band_depth)
        if xylem_boundary.is_empty:
            xylem_boundary = secondary_cambium_polygon

        annular_zone = xylem_boundary.difference(primary_cambium_polygon)
        shrinked_sec_cambium_pol = GeometryProcessor.buffer_polygon(
            secondary_cambium_polygon, +sc["cell_diameter"] / 1.5, 0
        )
        buffed_annular_zone = shrinked_sec_cambium_pol.difference(primary_cambium_polygon)

        if buffed_annular_zone.is_empty:
            return

        # Remove stele parenchyma seeds from the annular zone (secondary growth replaces them)
        if self.has_secondary_xylem:
            self.all_cells.remove_cells_in_polygon(buffed_annular_zone)

        full_angle_per_slice = 2.0 * np.pi / n_peaks
        half_width = full_angle_per_slice * sx["vessel_sector_fraction"] / 2.0

        # Vessel-zone geometry shared with fit_secondary_phloem: each phloem arm is
        # a trapeze behind a vessel zone, centred on the valley angle
        # 2*pi*(k+0.5)/n_peaks with the same angular half-width.  When vessel_sector_fraction
        # >= 1 the vessel zone fills the whole annulus (no discrete arms).
        self._secondary_vessel_half_width = half_width
        self._secondary_vessel_thetas = (
            [2.0 * np.pi * (k + 0.5) / n_peaks for k in range(n_peaks)]
            if sx["vessel_sector_fraction"] < 1.0 else []
        )
        if not self.has_secondary_xylem:
            return                  # no secondary_xylem block: the zone keeps its stele cells

        # Outer radius used for wedge construction (large enough to always cover the annular zone)
        minx, miny, maxx, maxy = secondary_cambium_polygon.bounds
        r_outer_wedge = max(maxx - cx, cx - minx, maxy - cy, cy - miny) * 1.5

        # Real outer xylem radius (inner edge of the cambium band); the span over
        # which rate-driven medullary rays are initiated.
        r_outer = max(
            np.hypot(x - cx, y - cy)
            for x, y in secondary_cambium_polygon.exterior.coords
        ) - cambium_band_depth

        vessel_zones = self._build_secondary_vessel_zones(
            annular_zone, half_width, r_outer_wedge, n_peaks, sx, cx, cy,
        )

        # Build medullary ray polygons BEFORE pack_circles so they can cut the vessel zones
        mr_params = self.medullar_rays_params
        medullar_ray_polys, medullar_union = self._prepare_medullar_rays(
            annular_zone, vessel_zones, primary_cambium_polygon,
            cx, cy, r_outer_wedge, r_outer, n_peaks, sx, sc, mr_params,
        )

        all_vessel_polys: List[Polygon] = []
        next_id = self.vascular_cells.next_group_id()

        # Annual growth rings: divide the secondary-xylem annulus radially into
        # n_rings bands that follow the secondary-cambium contour.
        annual_bands = self._build_annual_bands(
            secondary_cambium_polygon, primary_cambium_polygon, sx.get("n_rings", 1),
        )

        for original_zone in vessel_zones:
            if original_zone is None or original_zone.is_empty:
                continue

            # Split the vessel zone by medullary rays; each fragment is filled independently
            if medullar_union is not None and not medullar_union.is_empty:
                remaining = original_zone.difference(medullar_union)
            else:
                remaining = original_zone

            if remaining.is_empty:
                sub_zones = []
            elif hasattr(remaining, "geoms"):
                sub_zones = [g for g in remaining.geoms if g.geom_type == "Polygon" and not g.is_empty]
            else:
                sub_zones = [remaining] if remaining.geom_type == "Polygon" else []

            for zone in sub_zones:
                # Split the fragment into annual-ring bands (or keep it whole when
                # n_rings == 1); each band is packed + filled independently.
                if annual_bands is None:
                    band_pieces = [(zone, None)]
                else:
                    band_pieces = []
                    for band_poly, r_in_b, r_out_b in annual_bands:
                        zb = zone.intersection(band_poly)
                        if zb.is_empty:
                            continue
                        for g in (zb.geoms if hasattr(zb, "geoms") else [zb]):
                            if g.geom_type == "Polygon" and not g.is_empty:
                                band_pieces.append((g, (r_in_b, r_out_b)))

                for piece, grr in band_pieces:
                    packed = GeometryProcessor.pack_circles(
                        piece,
                        proportion=sx["vessel_fraction"],
                        direction="center",
                        diameter_max=sx["vessel_diameter"],
                        diameter_min=sx["vessel_diameter_min"],
                        diameter_sd=sx["vessel_diameter_sd"],
                        distribution=sx.get("vessel_diameter_distribution"),
                        gradient_function=sx["gradient_function"],
                        gradient_inflection=sx["gradient_inflection"],
                        gradient_steepness=sx["gradient_steepness"],
                        gradient_asymmetry=sx["gradient_asymmetry"],
                        enforce_gradient_min=sx["enforce_gradient_min"],
                        allow_ellipse=sx["allow_ellipse"],
                        ellipse_max_aspect=sx["ellipse_max_aspect"],
                        pack_strategy=sx["packing_strategy"],
                        adjacent=sx["must_be_adjacent"],
                        gradient_center=(cx, cy),
                        gradient_radial_range=grr,
                        rng=self.rng,
                    )
                    # Seed one vessel per packed circle - the shared pack-and-seed verb.
                    placed_out = place_packed_group(
                        self.vascular_cells, packed, "xylem",
                        n_border=25, id_base=next_id, angle_center=None,
                    )
                    next_id += len(packed)
                    zone_vessel_polys: List[Polygon] = [placed for placed, _t, _g in placed_out]
                    all_vessel_polys.extend(zone_vessel_polys)

                    if zone_vessel_polys:
                        vessel_union_in_zone = unary_union(zone_vessel_polys)
                        # Vessels are seeded as an inset border ring, so each vessel's
                        # final Voronoi cell grows slightly past its packed circle. An
                        # axial-parenchyma seed dropped just outside the circle then gets
                        # clipped to a sliver that renders inside the vessel (tagged
                        # "stele"). Keep the axial fill clear of that rim by subtracting
                        # the vessels buffered out by half a parenchyma cell, so no axial
                        # seed lands where a vessel will expand.
                        vessel_clearance = sx["cell_diameter"] * 0.5
                        axial_zone = piece.difference(
                            vessel_union_in_zone.buffer(vessel_clearance)
                        )
                    else:
                        axial_zone = piece

                    erosion_poly = secondary_cambium_polygon if sx["vessel_sector_fraction"] >= 1.0 else piece
                    next_id = self._fill_zone_with_cells(
                        axial_zone, sx["cell_diameter"], sx["cell_width"], "stele",
                        cx, cy, next_id, erosion_polygon=erosion_poly,
                    )

        ray_annular_zone = xylem_boundary.difference(primary_cambium_polygon)
        # Only exclude medullary areas from the ray zone when they can extend
        # into the gap region (allow_non_vascular=True).  When False, medullary
        # rays are fully inside the vessel pizza slices
        if (medullar_union is not None and not medullar_union.is_empty
                and mr_params.get("allow_non_vascular", False)):
            # Small outward buffer prevents ray-parenchyma seeds from landing
            # right on the corridor wall
            mr_exclusion = medullar_union.buffer(mr_params.get("cell_diameter", 0.025) / 2.0)
            ray_annular_zone = ray_annular_zone.difference(mr_exclusion)

        if not ray_annular_zone.is_empty:
            next_id = self._fill_ray_parenchyma(
                vessel_zones, ray_annular_zone, cx, cy, sx, r_outer, n_peaks, next_id,
            )

        # Fill medullary ray zones with medullar_ray cells
        for poly, theta_c in medullar_ray_polys:
            next_id = self._fill_medullar_rays(poly, theta_c, cx, cy, mr_params, next_id)

        self.vascular_polygons.extend(all_vessel_polys)

    def fit_secondary_phloem(self, stele_polygon: Polygon) -> None:
        """Build secondary phloem outside the cambium.

        The phloem occupies a band that follows the secondary cambium contour
        (the cambium polygon buffered outward by ``height``).  With
        ``shape="trapeze"`` (default) one tapering trapeze sits in each
        *compartment* - the angular sector between two consecutive rays
        (medullary<->medullary or medullary<->parenchyma) - with a wide base at the
        cambium narrowing to ``top_width`` at the band's outer edge.  With
        ``shape="band"`` the whole buffered-cambium band is used directly as a
        single continuous ring, skipping the per-compartment trapeze carving.
        Either way the thin medullary-ray strips still subdivide the region, and
        every resulting arm is split radially into an alive sub-zone (sieve tubes
        + companion cells + parenchyma) near the cambium and a dead sub-zone
        (sieve tubes + parenchyma) beyond ``alive_thickness``.
        """
        sp = self.secondary_phloem_params

        cx, cy = stele_polygon.centroid.x, stele_polygon.centroid.y

        secondary_cambium_polygon = self._build_secondary_cambium_polygon(stele_polygon, cx, cy)
        if secondary_cambium_polygon is None or secondary_cambium_polygon.is_empty:
            return

        # Band following the cambium contour, buffered outward by the phloem height.
        band = secondary_cambium_polygon.buffer(sp["thickness"]).difference(secondary_cambium_polygon)
        if band.is_empty:
            return

        # Outer radius large enough for the medullary strips to always cross the band.
        minx, miny, maxx, maxy = band.bounds
        r_outer = max(maxx - cx, cx - minx, maxy - cy, cy - miny) * 1.5

        # One tapering trapeze per compartment (between consecutive rays), each
        # standing perpendicular on the cambium surface - unless shape="band",
        # which uses the whole buffered-cambium ring directly.
        cam_ext = secondary_cambium_polygon.exterior
        if sp.get("shape", "trapeze") == "band":
            arms = band
        elif self._secondary_vessel_thetas:
            masks = []
            for center, comp_hw in self._phloem_compartments():
                frame = self._cambium_local_frame(cam_ext, cx, cy, center, r_outer)
                if frame is None:
                    continue
                P, tangent, normal = frame
                r_P     = np.hypot(P[0] - cx, P[1] - cy)
                base_hw = comp_hw * r_P                       # arc-length half-width
                top_w   = min(sp["top_width"], 2.0 * base_hw)
                masks.append(self._phloem_trapeze_curved(
                    cam_ext, cx, cy, P, tangent, normal, base_hw, top_w, sp["thickness"],
                ))
            arms = band.intersection(unary_union(masks)) if masks else band
        else:
            arms = band

        # Subtract the thin medullary-ray strips that subdivide each trapeze.
        if self._secondary_medullar_thetas and self._secondary_medullar_base_width > 0:
            strips = [
                self._radial_strip(cx, cy, theta, self._secondary_medullar_base_width, r_outer)
                for theta in self._secondary_medullar_thetas
            ]
            arms = arms.difference(unary_union(strips))

        if arms.is_empty:
            return

        self.vascular_tissue_polygons.setdefault("secondary_phloem", []).append(arms)

        # Radially split into alive (near cambium) and dead (outer) sub-zones.
        alive_annulus = secondary_cambium_polygon.buffer(sp["alive_thickness"])
        alive_zone    = arms.intersection(alive_annulus)
        dead_zone     = arms.difference(alive_annulus)

        next_id = self.vascular_cells.next_group_id()

        next_id = self._fill_phloem_zone(alive_zone, alive=True,  cx=cx, cy=cy, sp=sp, start_id=next_id)
        next_id = self._fill_phloem_zone(dead_zone,  alive=False, cx=cx, cy=cy, sp=sp, start_id=next_id)

    def _fill_phloem_zone(
        self,
        zone,
        alive: bool,
        cx: float,
        cy: float,
        sp: dict,
        start_id: int,
    ) -> int:
        """Place sieve tubes (+ companion cells when alive=True), then fill the
        parenchyma ground tissue around them.

        The sieve/companion circles are carved out of the parenchyma: the
        parenchyma packs the arm minus their footprints, hugging them so every
        sieve/companion stays bounded by neighbouring seeds and the Voronoi
        renders it at its true size (filling the parenchyma as a free lattice and
        merely deleting the cells under the sieves leaves voids the sieves and the
        adjacent cambium balloon into).
        """
        if zone is None or zone.is_empty:
            return start_id

        sub_zones = (
            [g for g in zone.geoms if g.geom_type == "Polygon" and not g.is_empty]
            if hasattr(zone, "geoms")
            else ([zone] if zone.geom_type == "Polygon" else [])
        )

        min_area = np.pi * (sp["sieve_diameter_min"] / 2) ** 2
        next_id  = start_id

        # The Voronoi renders a packed cell ~half a neighbouring parenchyma cell
        # wider than its packed circle (negligible for big xylem vessels, but it
        # visibly bloats the small sieve/companion - the parenchyma has to be small
        # *relative to* the cell for it to render true, exactly as for xylem). We
        # keep the packing at the requested diameter (so the count/spacing set by
        # prop_sieve is unchanged), then shrink each seeded circle by this
        # parenchyma-derived amount; it grows back to the requested size on render.
        voronoi_grow = 0.25 * (sp["parenchyma_diameter"] + sp["parenchyma_width"])
        sieve_r_floor = sp["parenchyma_diameter"] * 0.4

        for arm_zone in sub_zones:
            if arm_zone.is_empty or arm_zone.area < min_area:
                continue
            
            proportion = sp["prop_sieve"] * sp["sieve_diameter"] ** 2 / (sp["sieve_diameter"]**2 + (sp["companion_cell_diameter"] * sp["companion_cell_width"]))

            packed = GeometryProcessor.pack_circles(
                arm_zone,
                proportion=proportion,
                direction=None,
                diameter_max=sp["sieve_diameter"],
                diameter_min=sp["sieve_diameter_min"],
                diameter_sd=sp["sieve_diameter_sd"],
                distribution=sp.get("sieve_diameter_distribution"),
                gradient_function="normal",
                rng=self.rng,
            )

            sieve_polys:     list = []
            sieve_centers:   list = []   # (pcx, pcy, r) of each placed sieve
            companion_polys: list = []

            # prop_sieve is the fraction of the arm occupied by sieve *and*
            # companion cells together, the rest being parenchyma.
            combined_budget = sp["prop_sieve"] * arm_zone.area
            comp_area_each  = (np.pi * (sp["companion_cell_diameter"] / 2) * (sp["companion_cell_width"]/2)) if alive else 0.0
            combined_area   = 0.0

            # Pass 1 - seed every sieve element.  Packed at the requested diameter
            # (so prop_sieve's count/spacing is unchanged), then each circle is
            # scaled down by the parenchyma-derived voronoi growth (floored at
            # sieve_r_floor, never grown past the packed radius) so it renders at
            # its true size instead of ballooning into the surrounding parenchyma.
            # The shrunk radius is what companions and the parenchyma fill hug.
            for pcx, pcy, r in packed:
                # Budget on the rendered (packed) size; keep at least one sieve.
                increment = np.pi * r ** 2 + comp_area_each
                if sieve_polys and combined_area + increment > combined_budget:
                    break

                r_draw      = min(r, max(r - voronoi_grow / 3, sieve_r_floor))
                actual_diam = r_draw * 2
                placed      = Point(pcx, pcy).buffer(r_draw, resolution=32)
                placed_buff = placed.buffer(-r_draw * 0.15)
                if placed_buff.is_empty:
                    continue

                bx, by = placed_buff.exterior.coords.xy
                border_coords = GeometryProcessor.resample_coords(
                    np.column_stack((bx, by)), target_n_points=25
                )
                id_group = next_id
                next_id += 1
                for border_pt in border_coords[1:]:
                    self.vascular_cells.add_cell(Cell.radial(
                        "phloem", border_pt[0], border_pt[1], actual_diam, id_group, (cx, cy),
                    ))
                sieve_polys.append(placed)
                sieve_centers.append((pcx, pcy, r_draw))
                combined_area += increment

            # Pass 2 - one companion cell beside each sieve (alive only).  Built
            # after all sieves so it can be rejected if it overlaps ANY sieve (not
            # just the ones placed so far), which is what produced companion cells
            # nested inside a neighbouring sieve.
            if alive and sieve_polys:
                sieve_union = unary_union(sieve_polys)
                comp_d = max(sp["companion_cell_diameter"] - voronoi_grow, sp["companion_cell_width"])
                n_dirs = 8
                for pcx, pcy, r in sieve_centers:
                    comp_r = comp_d / 2
                    # Try candidate positions spread all the way around the sieve,
                    # starting from a random angle, so the companion sits on a random
                    # side rather than always the same (tangential) one.
                    theta0 = self.rng.uniform(0.0, 2 * np.pi)
                    for k in range(n_dirs):
                        angle = theta0 + 2 * np.pi * k / n_dirs
                        ccx = pcx + (r + comp_r * 1.05) * np.cos(angle)
                        ccy = pcy + (r + comp_r * 1.05) * np.sin(angle)
                        comp_pt = Point(ccx, ccy)
                        if not arm_zone.contains(comp_pt):
                            continue
                        comp_circle = comp_pt.buffer(comp_r)
                        if comp_circle.intersects(sieve_union):
                            continue   # would overlap a sieve -> would nest inside it
                        if any(comp_circle.intersects(c) for c in companion_polys):
                            continue
                        comp_buff = comp_circle.buffer(-comp_r * 0.15)
                        if comp_buff.is_empty:
                            continue
                        bx, by = comp_buff.exterior.coords.xy
                        border_c = GeometryProcessor.resample_coords(
                            np.column_stack((bx, by)), target_n_points=16
                        )
                        id_group = next_id
                        next_id += 1
                        for border_pt in border_c[1:]:
                            self.vascular_cells.add_cell(Cell.radial(
                                "companion_cell", border_pt[0], border_pt[1],
                                sp["companion_cell_diameter"], id_group, (cx, cy),
                            ))
                        companion_polys.append(comp_circle)
                        break   # one companion per sieve

            # Parenchyma ground tissue - fill the arm minus the sieve/companion
            # footprints so it packs around them (one hole per sieve/companion), no
            # overlaps.  Hug the holes (initial_space=0): the default ring erosion
            # leaves a cell-wide moat around every sieve that its Voronoi cell then
            # balloons into (rendering far above prop_sieve); hugging bounds each
            # sieve at its true size so the rendered split matches prop_sieve.
            placed_union = (
                unary_union(sieve_polys + companion_polys)
                if (sieve_polys or companion_polys) else Polygon()
            )
            fill_zone = arm_zone.difference(placed_union)
            if not fill_zone.is_empty:
                next_id = fill_by_rings(
                    self.vascular_cells, fill_zone,
                    sp["parenchyma_diameter"], sp["parenchyma_width"],
                    "stele", cx, cy, next_id,
                    erosion_polygon=fill_zone,
                    initial_space=0.0,
                )

        return next_id
