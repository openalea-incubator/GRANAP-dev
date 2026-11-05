import json
import math
import re
import xml.etree.ElementTree as ET
import copy
import warnings
from typing import List, Dict, Any, Tuple, Optional, Union, Literal
from pydantic import BaseModel, Field, create_model, model_validator

from openalea.granap.distribution import Distribution


# ===========================================================================
# Base config
# ===========================================================================

# Old field names still accepted, per model: {model class name: {old: new}}.
# An old name is renamed (with a DeprecationWarning) wherever a block is read:
# model construction, ``set_value`` and the raw dicts completed for an organ.
_XYLEM_RENAMES = {"n_vascular_peak": "n_xylem_poles", "direction": "gradient_direction"}
FIELD_RENAMES: Dict[str, Dict[str, str]] = {
    "RootXylemParams": {**_XYLEM_RENAMES, "xylem_shape": "xylem_layout",
                        "n_vascular_bundles": "n_metaxylem",
                        "protoxylem_cluster_width": "protoxylem_width",
                        "protoxylem_cluster_height": "protoxylem_height"},
    "DicotXylemParams": dict(_XYLEM_RENAMES),
    "DicotCambiumParams": {"visible_distance": "max_radius"},
    "DicotSecondaryXylemParams": {"prop_stele": "vessel_sector_fraction",
                                  "prop_vessel_ring": "vessel_fraction",
                                  "n_ring": "n_rings"},
    "DicotSecondaryPhloemParams": {"height": "thickness",
                                   "alive_distance": "alive_thickness",
                                   "companion_diameter": "companion_cell_diameter",
                                   "companion_width": "companion_cell_width"},
    "DicotMedullaryRaysParams": {"n_medullar": "n_rays", "n_medullar_rate": "ray_rate",
                                 "start_radius": "start_fraction",
                                 "start_radius_sd": "start_fraction_sd"},
    "VascularBundleParams": {"focus_exponent": "exponent"},
}

# Old block names still accepted: {old: new}.
BLOCK_RENAMES: Dict[str, str] = {"medullar_rays": "medullary_rays"}


def new_block_name(name: Any) -> Any:
    """The current name of block ``name`` (with a DeprecationWarning if it was renamed)."""
    new = BLOCK_RENAMES.get(name) if isinstance(name, str) else None
    if new is None:
        return name
    warnings.warn(f"block '{name}' is now called '{new}'", DeprecationWarning, stacklevel=3)
    return new


def _old_name_wins(clsname: str, old: str, data: Dict[str, Any]) -> bool:
    """When a block carries both the old and the new name, which one to keep.

    The root xylem used to have two metaxylem counts: ``n_vascular_bundles``
    for the default layout and ``n_metaxylem`` for the arch layout.  A block
    written before the merge carries both, so the layout says which was used.
    Otherwise the new name wins."""
    if clsname == "RootXylemParams" and old == "n_vascular_bundles":
        layout = data.get("xylem_layout", data.get("xylem_shape", "default"))
        return layout != "arch"
    return False


def rename_old_fields(clsname: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """``data`` with the old field names of model ``clsname`` renamed."""
    renames = FIELD_RENAMES.get(clsname)
    if not renames or not any(old in data for old in renames):
        return data
    data = dict(data)
    for old, new in renames.items():
        if old not in data:
            continue
        value = data.pop(old)
        if new in data and not _old_name_wins(clsname, old, data):
            continue
        data[new] = value
        warnings.warn(f"{data.get('name', clsname)}: '{old}' is now called '{new}'",
                      DeprecationWarning, stacklevel=4)
    return data


class BaseParams(BaseModel):
    model_config = {"validate_assignment": True}

    @model_validator(mode="before")
    @classmethod
    def _accept_old_names(cls, data):
        """Old field names (``FIELD_RENAMES``) are still accepted."""
        if isinstance(data, dict):
            return rename_old_fields(cls.__name__, data)
        return data


def _distribution_field(label: str):
    """``(type, FieldInfo)`` of an optional size-distribution field: the shape of the
    per-element jitter of ``label`` (see :mod:`openalea.granap.distribution`).  None =
    normal, exactly as before the field existed."""
    return (Optional[Distribution], Field(default=None, title=f"{label} Distribution",
        description=f"Shape of the per-element {label.lower()} jitter, moment-matched to its "
                    f"mean and SD: None/'normal' (default), 'lognormal', 'gamma', 'logistic', "
                    f"'uniform' or 'empirical' (with measured values). E.g. "
                    f"{{'family': 'lognormal'}}."))


# ===========================================================================
# Shared param factories
# ===========================================================================
# Many params share the same field layout and differ only in their defaults, so
# the field definitions (type + constraints + GUI title/description) live once in
# these factories.  Each factory emits a normal, named Pydantic model via
# ``create_model`` - so ``EpidermisParams(...)`` / ``CortexParams(...)`` etc. are
# constructed and imported exactly as before, and ``to_dict_list()`` is unchanged.

def _layer_params(clsname: str, name: str, label: str, *, cell_diameter: float,
                  n_layers: int, shift: float, order: int,
                  cell_width: Optional[float] = None,
                  axial_height: Optional[float] = None):
    """An ordered 'layer' tissue: a ring of cells peeled inward by ``n_layers``.

    Shared by every peeled layer (epidermis / exodermis / cortex / endodermis /
    pericycle / phellem / phellogen / phelloderm / sclerenchyma and the needle
    mesophyll / hypodermis / ...).  ``label`` is woven into the field descriptions
    (e.g. "Diameter of the cortical cells").  ``cell_width=None`` omits the width
    field (the needle epidermis / hypodermis have no separate tangential width).
    ``axial_height`` is the out-of-plane (longitudinal) cell extent used by the
    3D extrusion pipeline (see generate_cell_3d); left unset (None) it has no
    effect on 2D generation.
    """
    fields: Dict[str, Any] = {
        "name": (str, name),
        "cell_diameter": (float, Field(default=cell_diameter, ge=0.00001,
            title="Cell Diameter", description=f"Diameter of the {label} cells")),
    }
    if cell_width is not None:
        fields["cell_width"] = (float, Field(default=cell_width, ge=0.00001,
            title="Cell Width", description=f"Width of the {label} cells"))
    fields["n_layers"] = (int, Field(default=n_layers, ge=1,
        title="Number of Layers", description=f"Number of {label} layers"))
    fields["shift"] = (float, Field(default=shift, ge=0.0, le=1.0,
        title="Shift", description=f"Shift of the {label} cells from 0 to 1"))
    # A sort key: a fractional order puts a layer between two others (e.g. 3.5).
    fields["order"] = (float, Field(default=order, ge=0,
        title="Order", description=f"Order of the {label} cells (outer = larger; fractions allowed)"))
    fields["axial_height"] = (Optional[float], Field(default=axial_height, ge=0.00001,
        title="Axial Height", description=f"Out-of-plane (longitudinal) extent of the {label} cells, used by the 3D pipeline. Unset (None) = 2D-only generation."))
    return create_model(clsname, __base__=BaseParams, **fields)


def _ground_region_params(clsname: str, name: str, *, thickness: float,
                          cell_diameter: float, cell_diameter_center: float,
                          inflection: float, cavity_radius: Optional[float] = None):
    """A central ground region with a radial cell-size gradient.

    Shared by the root ``stele`` variants and the stem ``pith``: a central-region
    thickness plus a five_pl/linear size gradient from the edge (``cell_diameter``)
    to the centre (``cell_diameter_center``).  ``cavity_radius`` (pith only) adds the
    hollow/fistular medullary cavity field just after ``thickness``.
    """
    fields: Dict[str, Any] = {
        "name": (str, name),
        "thickness": (float, Field(default=thickness, ge=0.00001, title="Thickness")),
    }
    if cavity_radius is not None:
        fields["cavity_radius"] = (float, Field(default=cavity_radius, ge=0.0,
            title="Medullary Cavity Radius",
            description="Radius (mm) of the central medullary cavity (hollow/fistular pith). 0 = solid pith of parenchyma cells; >0 hollows the centre out to this radius (the wheat-culm / bamboo case). The cavity is a true void - no cells - like a large protoxylem lacuna."))
    fields["cell_diameter"] = (float, Field(default=cell_diameter, ge=0.00001,
        title="Cell Diameter (edge)", description="Cell diameter at the region periphery (lower bound of the size gradient)."))
    fields["cell_diameter_center"] = (float, Field(default=cell_diameter_center, ge=0.00001,
        title="Cell Diameter (center)", description="Cell diameter at the region center (upper bound). Set equal to cell_diameter to disable the gradient."))
    fields["size_gradient_function"] = (Literal["five_pl", "linear"], Field(default="five_pl",
        title="Size Gradient Function", description="Shape function used for the radial cell-size gradient."))
    fields["size_gradient_inflection"] = (float, Field(default=inflection, ge=0.001, le=1.0,
        title="Size Gradient Inflection", description="Normalized radial position of the gradient inflection point (0 = center, 1 = edge). Used by five_pl."))
    fields["size_gradient_steepness"] = (float, Field(default=3.0, ge=0.1,
        title="Size Gradient Steepness", description="Hill coefficient - sharpness of the size transition. Used by five_pl."))
    fields["size_gradient_asymmetry"] = (float, Field(default=1.0, ge=0.1,
        title="Size Gradient Asymmetry", description="Asymmetry exponent of the size gradient. Used by five_pl."))
    fields["axial_height"] = (Optional[float], Field(default=None, ge=0.00001,
        title="Axial Height", description="Out-of-plane (longitudinal) extent of this region's cells, used by the 3D pipeline. Unset (None) = 2D-only generation."))
    return create_model(clsname, __base__=BaseParams, **fields)


# ===========================================================================
# Layer defaults
# ===========================================================================

class LayerDefaultParams(BaseParams):
    name                : str   = "default"
    cell_diameter_default: float = Field(default=0.01,  ge=0.00001) # No upper limit
    cell_width_default  : float = Field(default=0.01,  ge=0.00001) # No upper limit
    shift_default       : float = Field(default=0.0,   ge=0.0, le=1.0)
    n_layers_default    : int   = Field(default=1,     ge=1) # No upper limit
    order_default       : int   = Field(default=0,     ge=0) # No upper limit
    # Out-of-plane (longitudinal) cell extent used by the 3D extrusion
    # pipeline (see generate_cell_3d). None = unset; 2D is unaffected.
    axial_height_default: Optional[float] = Field(default=None, ge=0.00001)


# ===========================================================================
# Root anatomy defaults 
# ===========================================================================

class PlantTypeParams(BaseParams):
    name  : str = "planttype"
    value : int = 1
    organ : str = "root"

class BaseShapeParams(BaseParams):
    name         : str = "base_shape"
    shape        : Literal["circle", "ellipse", "square", "rectangle", "triangle", "star", "focus_ellipse"] = Field(
        default="circle", title="Base Shape",
        description="Outline of the organ cross-section. 'circle' (default) is auto-sized from the layers; box shapes use width/height; 'star' uses the inner/outer radius and arc parameters below; 'focus_ellipse' is a superellipse (measured profile or width/height + exponent).")
    width        : float = Field(default=0.0, ge=0.0, title="Width",
        description="Total width (x extent). 0 = auto (match the default circle's diameter). Used by ellipse/square/rectangle/triangle/focus_ellipse.")
    height       : float = Field(default=0.0, ge=0.0, title="Height",
        description="Total height (y extent). 0 = auto (match the default circle's diameter). Used by ellipse/rectangle/triangle/focus_ellipse.")
    # Star outline (mirrors the xylem star parameters).
    n_peaks      : int   = Field(default=5,    ge=2,       title="Star Peaks",        description="Number of star arms. Only used when shape='star'.")
    radius_valley_side : float = Field(default=0.4,  ge=0.00001, title="Star Valley Radius", description="Valley radius between arms. Only used when shape='star'.")
    radius_peak_side   : float = Field(default=0.6,  ge=0.00001, title="Star Peak Radius",   description="Tip (peak) radius of each arm. Only used when shape='star'.")
    arc_peak_side      : float = Field(default=0.05, ge=0.00001, title="Star Arc at Peak",   description="Arc length of each arm at radius_peak_side. Only used when shape='star'.")
    arc_valley_side    : float = Field(default=0.10, ge=0.00001, title="Star Arc at Valley", description="Arc length of each arm at radius_valley_side. Only used when shape='star'.")
    # Focus-ellipse (superellipse) outline.
    profile      : List[Tuple[float, float]] = Field(default_factory=list, title="Measured Contour Profile",
        description="shape='focus_ellipse' only (preferred): a list of (major_pos, minor_width) mm measurements best-fitted to one superellipse (major axis along +y). Empty = use width/height + exponent instead.")
    exponent     : float = Field(default=4.0, gt=0.0, title="Focus-Ellipse Exponent",
        description="shape='focus_ellipse' with no profile: superellipse fullness (2 = plain ellipse, >2 = fuller/blunter flanks).")

class InterCellularSpacesParams(BaseParams):
    name      : str             = "inter_cellular_spaces"
    tissue    : List[str]       = Field(default=["cortex", "exodermis"], title="Tissue", description="One or more tissue names to apply intercellular spaces to. Adjacent tissues in the list will have spaces generated at their shared boundary.")
    smoothness: Union[float, List[float]] = Field(default=[0.05, 0.05], title="Smoothness", description="Smoothness per tissue (0-1). Provide a single float applied to all tissues, or a list with one value per tissue.")

    @model_validator(mode="after")
    def _check_smoothness_length(self) -> "InterCellularSpacesParams":
        if isinstance(self.smoothness, list):
            if len(self.smoothness) != len(self.tissue):
                raise ValueError(
                    f"smoothness has {len(self.smoothness)} value(s) but tissue has {len(self.tissue)} entry/entries - "
                    "lengths must match, or provide a single float applied to all tissues."
                )
        return self


class AerenchymaParams(BaseParams):
    name                  : str   = "aerenchyma"
    tissue                : Union[str, List[str]] = Field(default="cortex", title="Tissue", description="One or more tissue names to convert to aerenchyma. A list is treated as a single contiguous region (only the innermost ring of that combined region is preserved).")
    aerenchyma_proportion : float = Field(default=0.01, ge=0.0, le=1.0, title = "Aerenchyma Proportion", description = "Proportion of aerenchyma from 0 to 1")
    aerenchyma_type       : int   = Field(default=1, ge=1, le=2, title = "Aerenchyma Type", description = "Type of aerenchyma to generate (1 or 2)")
    n_files               : int   = Field(default=2,   ge=1, title = "Number of Files", description = "Number of files to generate aerenchyma from")


EpidermisParams  = _layer_params("EpidermisParams",  "epidermis",  "epidermal",  cell_diameter=0.015, cell_width=0.015, n_layers=1, shift=0.5, order=6)
ExodermisParams  = _layer_params("ExodermisParams",  "exodermis",  "exodermal",  cell_diameter=0.03,  cell_width=0.03,  n_layers=1, shift=0.0, order=5)
CortexParams     = _layer_params("CortexParams",     "cortex",     "cortical",   cell_diameter=0.04,  cell_width=0.04,  n_layers=5, shift=0.0, order=4)
EndodermisParams = _layer_params("EndodermisParams", "endodermis", "endodermal", cell_diameter=0.02,  cell_width=0.03,  n_layers=1, shift=0.0, order=3)
PericycleParams  = _layer_params("PericycleParams",  "pericycle",  "pericycle",  cell_diameter=0.01,  cell_width=0.009, n_layers=1, shift=0.0, order=2)
PhellemParams    = _layer_params("PhellemParams",    "phellem",    "phellem",    cell_diameter=0.015, cell_width=0.025, n_layers=3, shift=0.0, order=4)
PhellogenParams  = _layer_params("PhellogenParams",  "phellogen",  "phellogen",  cell_diameter=0.01,  cell_width=0.02,  n_layers=1, shift=0.0, order=3)
PhellodermParams = _layer_params("PhellodermParams", "phelloderm", "phelloderm", cell_diameter=0.01,  cell_width=0.015, n_layers=4, shift=0.0, order=2)

# Stem central ground tissue (pith).  Mirrors SteleParams: the central region
# thickness + a radial cell-size gradient (plus the optional hollow medullary
# cavity).  Used by StemAnatomy (monocot ground tissue / dicot pith) the way the
# "stele" param drives the root centre.
PithParams = _ground_region_params("PithParams", "pith",
    thickness=0.8, cell_diameter=0.01, cell_diameter_center=0.03, inflection=0.3,
    cavity_radius=0.0)


# Sclerenchyma (fibres / sclereids): a structural tissue of small, densely
# packed cells.  As an *ordered layer* it forms a subepidermal / hypodermal fibre
# ring; the same tissue also appears as a bundle sheath / cap (see
# VascularBundleParams.sheath), built by the bundle machinery, not as a layer.
SclerenchymaParams = _layer_params("SclerenchymaParams", "sclerenchyma", "sclerenchyma (fibre)",
                                   cell_diameter=0.008, cell_width=0.008, n_layers=2, shift=0.0, order=5)


# One vascular bundle's internal arrangement (the *topology* of xylem / phloem /
# cambium within an envelope).  Cell-level sizing (vessel / sieve / cambium cell
# diameters + gradients) is read from the reused xylem / phloem / cambium params;
# this class only says how those tissues are laid out.  Fields are grouped by the
# mode that uses them (same convention as RootXylemParams' default/arch/star).
class VascularBundleParams(BaseParams):
    name             : str = "vascular_bundle"

    @model_validator(mode="before")
    @classmethod
    def _expand_group_kwargs(cls, data):
        """v2 nested authoring: accept grouped sub-model kwargs (``envelope=...``,
        ``xylem_face=...``, ``sheath=...`` - see ``BUNDLE_GROUP_MODELS``) and flatten
        them into the flat fields, so the storage/emission/consumer contract stays flat
        (72 flat fields) while construction can be nested.  Pure flat construction (no
        group key present) passes through untouched; an explicit flat kwarg wins over a
        value coming from a group block."""
        if not isinstance(data, dict):
            return data
        groups = {m["group"] for m in FIELD_META.get("VascularBundleParams", {}).values()}
        if not groups.intersection(data):
            return data                              # flat construction - no-op
        data = dict(data)
        # Three group names (sheath / placement / ring_shape) are ALSO flat field
        # names, so only expand a group key whose value is a sub-model or dict - a
        # scalar there is the flat field of the same name and must be left alone.
        for g in [k for k in data if k in groups]:
            block = data[g]
            if isinstance(block, BaseModel):
                block = block.model_dump()
            elif not isinstance(block, dict):
                continue                             # scalar -> it's the flat field
            data.pop(g)
            for k, v in block.items():
                if k != "name":
                    data.setdefault(k, v)            # explicit flat kwarg wins
        return data

    # -- kind (dicot eustele pattern) ---------------------------------------
    kind             : str = Field(default="", title="Bundle Kind", description="Dicot eustele only. A label identifying this bundle spec (e.g. 'big', 'small') so a bundle_pattern can place several bundle geometries around one ring. '' (default) is the single-kind legacy behaviour - the ring is filled with n_bundles copies of this spec.")
    # -- stele arrangement (dicot stem only) --------------------------------
    arrangement      : Literal["fascicular", "continuous"] = Field(default="fascicular", title="Stele Arrangement", description="Dicot stem only. 'fascicular' (default) = the discrete-bundle eustele built from this spec (Helianthus, most herbaceous dicots). 'continuous' = a non-fascicular vascular cylinder - an uninterrupted ring of xylem / cambium / phloem built from the separate vascular_cylinder spec instead (Linum, Ricinus, rapidly-woody dicots); the bundle fields below (n_bundles, envelope, layout) are then ignored. Ignored under monocot (scattered) and when secondary_growth is on.")
    # -- type ---------------------------------------------------------------
    bundle_type      : Literal["collateral", "bicollateral", "concentric"] = Field(default="collateral", title="Bundle Type", description="'collateral' = xylem inner / phloem outer (+/- cambium between); 'bicollateral' = phloem on both sides of the xylem; 'concentric' = one tissue rings the other (see concentric_type).")
    concentric_type  : Literal["amphivasal", "amphicribral"] = Field(default="amphivasal", title="Concentric Type", description="Concentric only. 'amphivasal' = xylem surrounds a phloem core; 'amphicribral' = phloem surrounds a xylem core.")
    has_cambium      : bool  = Field(default=True,  title="Has Cambium", description="Banded types only. True = open bundle (a fascicular cambium strip between xylem and outer phloem); False = closed (no cambium, e.g. monocots).")
    # -- envelope -----------------------------------------------------------
    width            : float = Field(default=0.12, ge=0.00001, title="Envelope Width",  description="Tangential extent of the bundle envelope (mm).")
    height           : float = Field(default=0.18, ge=0.00001, title="Envelope Height", description="Radial extent of the bundle envelope (mm).")
    shape            : Literal["ellipse", "circle", "focus_ellipse", "egg"] = Field(default="ellipse", title="Envelope Shape", description="Envelope outline. 'circle' is natural for concentric bundles; 'focus_ellipse' is a superellipse (fuller/pointier flanks via exponent); 'egg' is a teardrop whose wider lobe is offset toward one pole via egg_waist.")
    exponent         : float = Field(default=4.0, ge=0.5, title="Focus Ellipse Exponent", description="shape='focus_ellipse' only: superellipse exponent. 2 = classic ellipse; >2 = fuller/blunter flanks; <2 = pointier toward a diamond. Keeps the width/height bounding box fixed.")
    egg_waist        : float = Field(default=0.6, gt=0.0, lt=1.0, title="Egg Waist", description="shape='egg' only: radial fraction of the envelope on the outer (phloem-pole) side of the widest point. 0.5 = symmetric; >0.5 puts the fatter lobe toward the organ surface (phloem), <0.5 toward the centre (protoxylem).")
    phloem_outward   : bool  = Field(default=True, title="Phloem Outward", description="True (default) = phloem faces the organ surface, xylem faces the centre (normal orientation); False flips it.")
    # -- banded layout (collateral / bicollateral): radial shares, auto-normalised
    xylem_fraction   : float = Field(default=0.5,  ge=0.0, le=1.0, title="Xylem Fraction",   description="Banded types: radial share of the envelope given to xylem.")
    phloem_fraction  : float = Field(default=0.35, ge=0.0, le=1.0, title="Phloem Fraction",  description="Banded types: radial share given to the (outer) phloem.")
    cambium_fraction : float = Field(default=0.08, ge=0.0, le=1.0, title="Cambium Fraction", description="Banded open bundles: radial share given to the fascicular cambium strip.")
    inner_phloem_fraction : float = Field(default=0.0, ge=0.0, le=1.0, title="Inner Phloem Fraction", description="Bicollateral only: radial share given to the inner phloem band.")
    inner_cambium    : bool  = Field(default=True, title="Inner Cambium", description="Bicollateral only: add a cambium strip on the inner phloem side too, so the cambium flanks both faces of the xylem (default). Set False for the textbook arrangement where only the outer face has a fascicular cambium.")
    # -- concentric layout --------------------------------------------------
    core_width       : float = Field(default=0.08, ge=0.00001, title="Core Width",  description="Concentric only: tangential extent of the inner core (mm). Size it (vs the vessel/sieve diameter) so the core holds a cluster of conducting cells, not a single one.")
    core_height      : float = Field(default=0.08, ge=0.00001, title="Core Height", description="Concentric only: radial extent of the inner core (mm). Size it (vs the vessel/sieve diameter) so the core holds a cluster of conducting cells, not a single one.")
    # -- monocot 'face' xylem (xylem_layout = 'face') -----------------------
    # Layout (inner=centre-facing pole -> outer=surface-facing pole):
    #   [ lacuna | protoxylem region(s) ] .... metaxylem vessel(s) at the middle
    #   .... phloem cluster (outer half).  Metaxylem is placed first (single
    #   vessels at the radial centre); the protoxylem bundle(s) + optional lacuna
    #   sit in the inner half; the phloem cluster sits in the outer half.
    xylem_layout     : Literal["packed", "files", "face"] = Field(default="packed", title="Xylem Layout", description="'packed' = many size-graded vessels in one open zone (concentric / generic); 'files' = the realistic dicot arrangement - thin radial parenchyma strips split the xylem into endarch radial files (small protoxylem inner, large metaxylem toward the cambium), vessels parenchyma-separated; 'face' = the monocot mask - metaxylem at the radial middle, a protoxylem bundle (+ optional lacuna) toward the centre, and the phloem cluster toward the surface.")
    n_xylem_files    : int   = Field(default=3, ge=1, title="Number of Xylem Files", description="xylem_layout='files' only: number of radial vessel files the xylem is split into by thin parenchyma strips. 1 = a single open compartment (endarch gradient, no strips).")
    xylem_file_jitter : float = Field(default=0.3, ge=0.0, title="Xylem File Jitter", description="xylem_layout='files' only: how much the radial file strips are perturbed in position and angle (0 = a rigid, evenly-spaced grid; ~0.3 = a light, natural irregularity).")
    n_metaxylem      : int   = Field(default=2, ge=1, title="Number of Metaxylem", description="Face layout: number of metaxylem vessels placed at the radial middle. Each is a single vessel (not a packed region); the canonical monocot bundle has 2.")
    metaxylem_diameter    : float = Field(default=0.04, ge=0.00001, title="Metaxylem Diameter", description="Metaxylem vessel diameter (mm). Keep it under the bundle size so there is room for the protoxylem, lacuna and phloem.")
    metaxylem_diameter_sd : float = Field(default=0.003, ge=0.0,     title="Metaxylem Diameter SD", description="SD of metaxylem diameter (per-vessel size jitter).")
    metaxylem_diameter_min : float = Field(default=0.02, ge=0.00001, title="Metaxylem Diameter (min)", description="Lower clip on the jittered metaxylem diameter.")
    metaxylem_diameter_distribution : Optional[Distribution] = _distribution_field("Metaxylem Diameter")[1]
    metaxylem_gap    : float = Field(default=0.04, ge=0.0, title="Metaxylem Gap", description="Tangential spacing between the metaxylem vessels (mm).")
    n_protoxylem     : int   = Field(default=1, ge=0, title="Number of Protoxylem", description="Number of protoxylem bundles in the inner half. Each is a small region packed with protoxylem vessels; the bundles are spread tangentially. Default 1.")
    protoxylem_diameter    : float = Field(default=0.03, ge=0.00001, title="Protoxylem Diameter", description="Protoxylem vessel diameter (mm) when packing a protoxylem bundle - smaller than the metaxylem.")
    protoxylem_diameter_sd : float = Field(default=0.00001, ge=0.0,     title="Protoxylem Diameter SD", description="SD of protoxylem vessel diameter.")
    protoxylem_diameter_min : float = Field(default=0.025, ge=0.00001, title="Protoxylem Diameter (min)", description="Lower clip on the packed protoxylem vessel diameter.")
    protoxylem_diameter_distribution : Optional[Distribution] = _distribution_field("Protoxylem Diameter")[1]
    protoxylem_width  : float = Field(default=0.032, ge=0.00001, title="Protoxylem Bundle Width",  description="Tangential extent of each protoxylem bundle region (mm) - the region packed with protoxylem vessels.")
    protoxylem_height : float = Field(default=0.032, ge=0.00001, title="Protoxylem Bundle Height", description="Radial extent of each protoxylem bundle region (mm).")
    protoxylem_relative_distance : float = Field(default=0.6, ge=0.0, le=1.0, title="Protoxylem Relative Distance", description="Where the protoxylem bundle sits along the inner (centre-facing) half of the bundle: 0 = bundle centre (near the metaxylem), 1 = inner edge (near the organ centre).")
    lacuna           : bool  = Field(default=True, title="Protoxylem Lacuna", description="Carve an air cavity adjacent to the protoxylem, on its inner (centre-facing) side, as forms when the protoxylem tears during elongation. The lacuna and protoxylem together are kept within the inner half of the bundle.")
    lacuna_width     : float = Field(default=0.03,  ge=0.00001, title="Lacuna Width",  description="Tangential extent of each protoxylem lacuna (mm).")
    lacuna_height    : float = Field(default=0.02, ge=0.00001, title="Lacuna Height", description="Radial extent of each protoxylem lacuna (mm).")
    # -- sclerenchyma sheath ------------------------------------------------
    sheath           : Literal["none", "ring", "caps", "both"] = Field(default="none", title="Sclerenchyma Sheath", description="Fibre sheath around the bundle. 'ring' = full envelope ring; 'caps' = fibre caps at the two radial poles; 'both' = caps + thin ring; 'none' = no fibres, but a thin parenchyma bundle-sheath ring is still placed (every bundle gets a sheath).")
    sheath_thickness : float = Field(default=0.0055, ge=0.00001, title="Sheath Thickness", description="Radial/tangential depth of the bundle sheath ring / caps (mm).")
    n_caps_layers_outward : int = Field(default=0, ge=0, title="Fibre Cap Layers (outward pole)", description="Asymmetric sclerenchyma cap on the OUTWARD (surface-facing) radial pole - the phloem pole when phloem_outward=True. The cap extends the bundle outside its envelope by this many fibre-cell layers (depth = n x sclerenchyma_cell_diameter), hugging the outward half of the envelope contour. This is the layer count at the pole itself; by default the cap keeps it all the way to the flanks - see n_caps_layers_outward_flank to thin it toward them. 0 = no outward cap. Independent of the symmetric 'caps'/'ring' sheath; use a different count here than n_caps_layers_inward for an asymmetric cap (e.g. a fibre cap only over the phloem).")
    n_caps_layers_outward_flank : Optional[int] = Field(default=None, ge=0, title="Fibre Cap Layers (outward flanks)", description="Layer count of the outward fibre cap at its flanks - the bundle's two tangential sides, where the outward half of the envelope meets the inward half. Between the flanks (0°) and the outward pole (90°, n_caps_layers_outward layers) the count changes linearly with the angle around the envelope centre, each layer stopping where the interpolated count rounds below it; so the cap is thickest over the pole and thins toward the sides (e.g. 2 here and 5 at the pole gives 2 / 3 / 4 / 5 layers at about 0° / 30° / 60° / 90°). None (default) = no taper: n_caps_layers_outward layers everywhere. Values above n_caps_layers_outward are clamped to it. Ignored when n_caps_layers_outward is 0.")
    n_caps_layers_inward  : int = Field(default=0, ge=0, title="Fibre Cap Layers (inward pole)", description="Asymmetric sclerenchyma cap on the INWARD (centre-facing) radial pole - the xylem pole when phloem_outward=True. Extends the bundle outside its envelope by this many fibre-cell layers (depth = n x sclerenchyma_cell_diameter). 0 = no inward cap. See n_caps_layers_outward.")
    sclerenchyma_cell_diameter : float = Field(default=0.005, ge=0.00001, title="Sheath Cell Diameter", description="Diameter (radial) of the sclerenchyma (fibre) cells in the sheath.")
    sclerenchyma_cell_width : float = Field(default=0.005, ge=0.00001, title="Sheath Cell Width", description="Tangential width of the sclerenchyma (fibre) cells in the sheath. Raise it (with the diameter) to use fewer, larger fibres.")
    outer_sheath     : bool  = Field(default=True, title="Outer Bundle Sheath", description="Wrap the bundle in one extra file of 'bundle sheath' cells just outside the envelope, sized at the mean of the (inner) sheath cell and the surrounding ground-tissue cell - a transition layer between the bundle and the ground tissue. Set False to omit it.")
    # -- ground parenchyma + phloem composition (cells that fill the bundle) -
    prop_vessel      : float = Field(default=0.5, ge=0.0, le=1.0, title="Proportion Vessels", description="Fraction of the (packed) xylem zone occupied by vessels; the rest is xylem parenchyma packed around them.")
    prop_sieve       : float = Field(default=0.5, ge=0.0, le=1.0, title="Proportion Sieve", description="Fraction of the phloem ellipse occupied by sieve elements + companion cells together; the rest is parenchyma.")
    phloem_width     : float = Field(default=0.045, ge=0.00001, title="Phloem Ellipse Width",  description="Tangential extent of the phloem ellipse (the sieve-element + companion-cell cluster) in a banded bundle (mm).")
    phloem_height    : float = Field(default=0.035, ge=0.00001, title="Phloem Ellipse Height", description="Radial extent of the phloem ellipse (mm). Keep it small relative to the bundle height to leave room for phloem_relative_distance to move the cluster.")
    phloem_relative_distance : float = Field(default=0.5, ge=0.0, le=1.0, title="Phloem Relative Distance", description="Where the phloem ellipse sits along the bundle's radial axis within the phloem region: 0 = inner edge (near the metaxylem), 1 = outer edge (near the surface). Lets the sieve elements be placed near or far from the metaxylem.")
    parenchyma_diameter : float = Field(default=0.008, ge=0.00001, title="Parenchyma Diameter", description="Diameter of the ground parenchyma cells that fill the bundle around the conducting cells (and the non-fibre bundle sheath).")
    parenchyma_width : float = Field(default=0.008, ge=0.00001, title="Parenchyma Width", description="Tangential width of the ground parenchyma cells.")
    sieve_diameter_min : float = Field(default=0.006, ge=0.00001, title="Sieve Diameter (min)", description="Lower bound of the sieve-element diameter when packing the phloem.")
    companion_cell_diameter : float = Field(default=0.004, ge=0.00001, title="Companion Cell Diameter", description="Radial extent of the companion cell placed beside each sieve element (sieve elements are far smaller than xylem vessels).")
    companion_cell_width : float = Field(default=0.004, ge=0.00001, title="Companion Cell Width", description="Tangential extent of the companion cell placed beside each sieve element.")
    # -- eustele ring shape (dicot / ring-monocot) --------------------------
    # The ring bundles are placed along a drawn contour - the cambium ring. Each
    # bundle is oriented along the contour's outward normal with its *cambium*
    # sitting on the contour, so in secondary growth the fascicular cambia join
    # into one continuous ring (see DicotStemAnatomy._build_cambium_ring).
    ring_shape       : Literal["circle", "ellipse", "star", "outline"] = Field(default="circle", title="Cambium Ring Shape", description="Dicot eustele: outline the bundle ring follows. 'circle' = the pith/cortex boundary (radius auto-derived); 'ellipse' = that circle flattened by ring_ellipse_ratio; 'star' = a lobed ring set by the same absolute peak/valley radii + arcs as the root xylem/cambium star (below); 'outline' = the pith/cortex boundary itself, so the ring follows any base_shape. Monocot atactostele, placement 'even': 'outline' lays the ring along the pith edge, or along the organ outline for a ring past the pith (peripheral bundles), instead of a circle (see radius); the other shapes keep the circle.")
    ring_ellipse_ratio : float = Field(default=0.75, gt=0.0, le=1.0, title="Ring Ellipse Ratio", description="ring_shape='ellipse' only: height/width of the ring ellipse (1 = circle, <1 = flattened vertically).")
    # Star ring (ring_shape='star'): the SAME parameterisation as the root xylem /
    # cambium and the stem secondary cambium - absolute radii (mm from the organ
    # centre) and arc lengths, not a derived-radius + amplitude shorthand.
    n_peaks            : int   = Field(default=5,    ge=2,       title="Star Peaks",          description="ring_shape='star' only: number of lobes (arms) of the bundle ring.")
    radius_peak_side   : float = Field(default=0.4,  ge=0.00001, title="Star Peak Radius",    description="ring_shape='star' only: arm-tip (peak) radius of the bundle ring, mm from the organ centre (absolute, like the root xylem star).")
    radius_valley_side : float = Field(default=0.34, ge=0.00001, title="Star Valley Radius",  description="ring_shape='star' only: valley radius between the arms, mm from the organ centre.")
    arc_peak_side      : float = Field(default=0.12, ge=0.00001, title="Star Arc at Peak",    description="ring_shape='star' only: arc length of each arm at radius_peak_side (arm-tip width).")
    arc_valley_side    : float = Field(default=0.10, ge=0.00001, title="Star Arc at Valley",  description="ring_shape='star' only: arc length of each arm at radius_valley_side (valley width).")
    # -- placement ----------------------------------------------------------
    n_bundles        : int   = Field(default=8, ge=0, title="Number of Bundles", description="How many bundles: evenly spaced ring slots (dicot eustele) or scattered count (monocot atactostele).")
    # Radial band + spacing (monocot atactostele only). A stem may carry several
    # vascular_bundle specs, each owning an annulus [radius_min, radius_max) so the
    # bundle kind can vary with radial distance; a single default spec (0, 0) fills
    # the whole ground tissue with one kind.
    radius_min       : float = Field(default=0.0, ge=0.0, title="Band Inner Radius", description="Monocot atactostele, placement 'random'/'spaced' only. Inner radius (mm from the stem centre) of the annulus this bundle spec fills; a scattered bundle uses the spec whose band contains its centre. Default 0. (placement='even' ignores this - it uses the single 'radius' instead.)")
    radius_max       : float = Field(default=0.0, ge=0.0, title="Band Outer Radius", description="Monocot atactostele, placement 'random'/'spaced' only. Outer radius (mm) of the annulus; 0 = unbounded (out to the pith edge). May exceed the pith radius to place bundles in the cortex/rind (clamped to the epidermis). A single spec at (0, 0) makes the whole ground tissue one kind - the default. (placement='even' ignores this - it uses the single 'radius' instead.)")
    radius           : float = Field(default=0.0, ge=0.0, title="Ring Radius", description="Monocot atactostele, placement 'even' only. The single radius (mm from the stem centre) of the evenly-spaced ring the bundles sit on. May exceed the pith radius to place the ring in the cortex/rind (clamped to the epidermis). 0 = fall back to half the pith radius. With ring_shape='outline' this is the ring's equivalent radius: up to the pith radius the ring is the pith edge offset inward, past it the organ outline offset inward (bundles in the cortex/rind, following the surface); 0 = just inside the pith edge (half a bundle height plus the clearance).")
    placement        : Literal["random", "even", "spaced"] = Field(default="spaced", title="Placement Method", description="Monocot atactostele only. 'random' = bundles scattered by rejection sampling (non-overlapping, but can clump and leave uneven gaps); 'spaced' = best-candidate sampling - each bundle is placed at the roomiest spot (farthest from those already placed), so the band fills evenly while staying irregular/natural; 'even' = bundles equally spaced on a ring at the single 'radius' (circumference / n_bundles apart).")
    n_candidates     : int   = Field(default=8, ge=1, title="Placement Candidates", description="placement='spaced' only: how many candidate spots each bundle weighs before taking the roomiest. Higher = more even spacing (bundles pushed harder into the biggest gaps) but may fit fewer than n_bundles in a tight band; lower = closer to 'random' and fits more. 1 is equivalent to 'random'.")
    angle            : float = Field(default=0.0, title="Even Placement Angle", description="Monocot 'even' placement only (degrees). Angular phase of the evenly-spaced ring: rotates all slots by this offset. Give two close-radius bands a half-step offset (180/n_bundles) to interleave a bundle of one band between each bundle of the other. Ignored for 'random'.")


# A repeating angular pattern of bundle *kinds* around the dicot eustele ring.
# The kinds are separate ``vascular_bundle`` specs (each with its own geometry),
# identified by their ``kind`` label; ``sequence`` gives their order within one
# repeat and ``repeats`` tiles that group around the ring.  Present this param
# only for a mixed-kind eustele - with no ``bundle_pattern`` the ring is the plain
# n_bundles copies of the single ``vascular_bundle`` spec.
class BundlePatternParams(BaseParams):
    name          : str       = "bundle_pattern"
    sequence      : List[str] = Field(default_factory=list, title="Bundle Kind Sequence", description="Bundle 'kind' labels for one repeat, in angular order (e.g. ['big', 'small', 'small']). Each label must match a vascular_bundle spec's 'kind'. The whole tiled sequence is placed at equal angular spacing, so each kind is equidistant from its next occurrence and the others fall evenly between.")
    repeats       : int       = Field(default=1, ge=1, title="Pattern Repeats", description="How many times the sequence is tiled around the ring. sequence=['big','small','small'] with repeats=4 places 12 bundles, the 'big' ones equally spaced with two 'small' evenly between each pair.")
    spacing       : Literal["distance", "angle", "grouped"] = Field(default="distance", title="Bundle Spacing", description="How the sequence is laid out around the ring. 'distance' (default) = the whole tiled sequence at equal arc-length spacing (bundles evenly spread). 'angle' = equal angular step from the centre (differs from 'distance' on an ellipse/star). 'grouped' = each repeat's sequence is packed as one tight cluster centred in its share of the ring, leaving empty valleys between clusters - use it (with a star ring + align_to_arms) for lobed stems where each lobe carries one group of bundles (e.g. hemp).")
    angle         : float     = Field(default=0.0, title="Pattern Angle", description="Angular offset (degrees) rotating the whole pattern around the ring - orients which direction the first kind (the sequence's first bundle) points, e.g. to line the 'big' bundles up with a chosen axis. Composes with align_to_arms.")
    align_to_arms : bool      = Field(default=True, title="Align First Kind to Star Arms", description="When the ring is a 'star' and repeats == the ring's n_peaks, phase the first bundle of each repeat onto a star arm (so the leading kind sits on the arms). Ignored for circle/ellipse rings or a mismatched arm count.")




class VascularCylinderParams(BaseParams):
    """Non-fascicular (continuous) dicot-stem vascular cylinder.

    Used instead of ``vascular_bundle`` when that spec's ``arrangement`` is
    ``continuous``: an uninterrupted ring of xylem / cambium / phloem laid down as
    a cylinder from the start (rather than discrete strands that later fuse).  The
    cylinder sits on the pith/cortex boundary - an endarch xylem annulus toward the
    pith (small protoxylem inner -> large metaxylem outer), a continuous cambium ring
    on the boundary, and a phloem annulus toward the cortex.  Vessel / sieve / cambium
    *cell* sizes reuse the ``xylem`` / ``phloem`` / ``cambium`` param blocks; this
    block owns only the cylinder geometry and the ground-cell composition.
    """
    name             : str = "vascular_cylinder"
    # -- radial geometry ----------------------------------------------------
    xylem_thickness  : float = Field(default=0.13, ge=0.00001, title="Xylem Thickness", description="Radial extent (mm) of the xylem annulus, measured inward from the cambium ring toward the pith.")
    phloem_thickness : float = Field(default=0.055, ge=0.00001, title="Phloem Thickness", description="Radial extent (mm) of the phloem annulus, measured outward from the cambium ring toward the cortex.")
    # -- ring shape (shared with the eustele ring_shape family) -------------
    ring_shape       : Literal["circle", "ellipse", "star", "outline"] = Field(default="circle", title="Cylinder Ring Shape", description="Outline the cylinder follows. 'circle' = the pith/cortex boundary (radius auto-derived); 'ellipse' = flattened by ring_ellipse_ratio; 'star' = a lobed ring set by the same absolute peak/valley radii + arcs as the root/eustele star (below); 'outline' = the pith/cortex boundary itself, so the cylinder follows any base_shape.")
    ring_ellipse_ratio : float = Field(default=0.75, gt=0.0, le=1.0, title="Ring Ellipse Ratio", description="ring_shape='ellipse' only: height/width of the ring ellipse (1 = circle, <1 = flattened vertically).")
    # Star ring (ring_shape='star'): same absolute peak/valley parameterisation as
    # the root and the eustele bundle ring.
    n_peaks            : int   = Field(default=5,    ge=2,       title="Star Peaks",          description="ring_shape='star' only: number of lobes (arms) of the cylinder.")
    radius_peak_side   : float = Field(default=0.4,  ge=0.00001, title="Star Peak Radius",    description="ring_shape='star' only: arm-tip (peak) radius of the cylinder, mm from the organ centre (absolute, like the root xylem star).")
    radius_valley_side : float = Field(default=0.34, ge=0.00001, title="Star Valley Radius",  description="ring_shape='star' only: valley radius between the arms, mm from the organ centre.")
    arc_peak_side      : float = Field(default=0.12, ge=0.00001, title="Star Arc at Peak",    description="ring_shape='star' only: arc length of each arm at radius_peak_side.")
    arc_valley_side    : float = Field(default=0.10, ge=0.00001, title="Star Arc at Valley",  description="ring_shape='star' only: arc length of each arm at radius_valley_side.")
    # -- xylem files (radial vessel lines) ----------------------------------
    # Optional thin radial parenchyma strips *inside the xylem annulus only* (the
    # cambium ring and the phloem annulus stay continuous).  They cut the xylem into
    # tangential compartments so the vessel packer fills each in a radial row - the
    # same 'files' texture the dicot vascular bundle's xylem uses.  Mirrors
    # VascularBundleParams.xylem_layout / n_xylem_files.
    xylem_layout     : Literal["packed", "files"] = Field(default="packed", title="Xylem Layout", description="How the xylem annulus is organised. 'packed' (default) = a fully continuous, un-lined ring of vessels + parenchyma. 'files' = the vessels are forced into radial files (lines) separated by thin parenchyma strips, like the dicot bundle's xylem.")
    n_xylem_files    : int   = Field(default=0, ge=0, title="Number of Xylem Files", description="xylem_layout='files' only: number of radial vessel files the xylem annulus is split into by thin parenchyma strips. 0 (default) = auto: as many files as fit one vessel-file per (vessel + strip) of circumference, so every xylem pole reads as its own radial line. 1 = a single open compartment (no strips).")
    xylem_file_jitter : float = Field(default=0.3, ge=0.0, title="Xylem File Jitter", description="xylem_layout='files' only: how much each file's angular position is perturbed (0 = a rigid, evenly-spaced grid) so the files don't read as mechanical rows.")
    # -- ground-cell composition (fills the annuli around the conducting cells) -
    prop_vessel      : float = Field(default=0.6, ge=0.0, le=1.0, title="Proportion Vessels", description="Fraction of the xylem annulus occupied by vessels; the rest is xylem parenchyma packed around them.")
    prop_sieve       : float = Field(default=0.5, ge=0.0, le=1.0, title="Proportion Sieve", description="Fraction of the phloem annulus occupied by sieve elements + companion cells together; the rest is phloem parenchyma.")
    parenchyma_diameter : float = Field(default=0.008, ge=0.00001, title="Parenchyma Diameter", description="Diameter of the ground parenchyma cells filling the annuli and the xylem files.")
    parenchyma_width : float = Field(default=0.008, ge=0.00001, title="Parenchyma Width", description="Tangential width of the ground parenchyma cells.")
    sieve_diameter_min : float = Field(default=0.006, ge=0.00001, title="Sieve Diameter (min)", description="Lower bound of the sieve-element diameter when packing the phloem.")
    companion_cell_diameter : float = Field(default=0.004, ge=0.00001, title="Companion Cell Diameter", description="Radial extent of the companion cell placed beside each sieve element.")
    companion_cell_width : float = Field(default=0.004, ge=0.00001, title="Companion Cell Width", description="Tangential extent of the companion cell placed beside each sieve element.")


# Monocotyledon-specific layers
SteleParams = _ground_region_params("SteleParams", "stele",
    thickness=0.27, cell_diameter=0.01, cell_diameter_center=0.02, inflection=0.3)


# --- Shared xylem field groups --------------------------------------------
# The star-xylem organs (root stele + dicot-stem eustele) and the leaf vein all
# size their vessels the same way; the field *definitions* live once in these
# group factories and each organ passes its own *defaults*.  (Descriptions/titles
# are metadata, not emitted by to_dict_list, so one canonical wording covers every
# organ.)  Each returns a ``{field: (type, FieldInfo)}`` dict for ``create_model``.

def _vessel_sizing_fields(*, vessel_diameter: float, vessel_diameter_min: float,
                          vessel_diameter_sd: float) -> Dict[str, Any]:
    """Vessel diameter + its min floor + per-vessel jitter and its shape (every xylem
    uses these)."""
    return {
        "vessel_diameter":     (float, Field(default=vessel_diameter, ge=0.00001, title="Vessel Diameter", description="Metaxylem vessel diameter (upper bound of the size gradient).")),
        "vessel_diameter_min": (float, Field(default=vessel_diameter_min, ge=0.00001, title="Vessel Diameter (min)", description="Lower bound / floor of the vessel size gradient.")),
        "vessel_diameter_sd":  (float, Field(default=vessel_diameter_sd, ge=0.0, title="Vessel Diameter SD", description="Standard deviation added per vessel.")),
        "vessel_diameter_distribution": _distribution_field("Vessel Diameter"),
    }


def _size_gradient_fields(*, gradient_inflection: float, gradient_steepness: float,
                          gradient_function: str = "five_pl", gradient_asymmetry: float = 1.0,
                          enforce_gradient_min: float = 0.0) -> Dict[str, Any]:
    """The centre-to-tip vessel size gradient (shared by the root & dicot-stem stars)."""
    return {
        "gradient_function":    (Literal["five_pl", "linear"], Field(default=gradient_function, title="Gradient Function", description="Shape function for the vessel size gradient.")),
        "gradient_inflection":  (float, Field(default=gradient_inflection, ge=0.001, le=1.0, title="Gradient Inflection", description="Normalized position of the gradient inflection point (0 = centre, 1 = tip).")),
        "gradient_steepness":   (float, Field(default=gradient_steepness, ge=0.1, title="Gradient Steepness", description="Hill coefficient - sharpness of the size transition.")),
        "gradient_asymmetry":   (float, Field(default=gradient_asymmetry, ge=0.1, title="Gradient Asymmetry", description="Asymmetry exponent of the size gradient.")),
        "enforce_gradient_min": (float, Field(default=enforce_gradient_min, ge=0.0, le=1.0, title="Enforce Gradient Minimum", description="Radial extent in [0, 1] over which the gradient minimum is enforced (0 disables, 1 everywhere).")),
    }


def _xylem_star_fields(*, n_xylem_poles: int, radius_valley_side: float, radius_peak_side: float,
                       arc_peak_side: float, arc_valley_side: float) -> Dict[str, Any]:
    """The star (actinostele / eustele) arm geometry - arm count + valley/peak radii + arcs."""
    return {
        "n_xylem_poles":    (int,   Field(default=n_xylem_poles, ge=1, title="Number of Poles/Arms", description="Number of xylem star arms (poles), alternating with the phloem valleys.")),
        "radius_valley_side": (float, Field(default=radius_valley_side, ge=0.00001, title="Valley Radius", description="Valley-side radius of the star arms from the centre.")),
        "radius_peak_side":   (float, Field(default=radius_peak_side, ge=0.00001, title="Peak Radius", description="Peak-side (arm-tip) radius of the star arms from the centre.")),
        "arc_peak_side":      (float, Field(default=arc_peak_side, ge=0.00001, title="Arc Length at Peak", description="Arc length of each arm at radius_peak_side (peak width).")),
        "arc_valley_side":    (float, Field(default=arc_valley_side, ge=0.00001, title="Arc Length at Valley", description="Arc length of each arm at radius_valley_side (valley/base width).")),
    }


def _vessel_packing_fields(*, allow_ellipse: bool, ellipse_max_aspect: float = 2.0,
                           packing_strategy: str = "space", first_vessel_shift: float = 0.7,
                           direction: Optional[str] = "center", pith_radius: float = 0.0) -> Dict[str, Any]:
    """How vessels are packed into the region (ellipse fallback, strategy, seeding, pith hole)."""
    return {
        "allow_ellipse":      (bool,  Field(default=allow_ellipse, title="Allow Ellipse Vessels", description="Fit an area-matched radial ellipse where a target-diameter circle is too tight, instead of shrinking the vessel.")),
        "ellipse_max_aspect": (float, Field(default=ellipse_max_aspect, ge=1.0, title="Ellipse Max Aspect", description="Maximum major/minor axis ratio for ellipse vessels.")),
        "packing_strategy":   (Literal["space", "target"], Field(default=packing_strategy, title="Packing Strategy", description="'space' = space-first Apollonian fill; 'target' = size-first gradient-driven radial fill.")),
        "first_vessel_shift": (float, Field(default=first_vessel_shift, ge=0.0, le=1.0, title="First Vessel Shift", description="Maximum random displacement of the first vessel as a fraction of its inscribed radius.")),
        "gradient_direction": (Optional[str], Field(default=direction, title="Gradient Direction", description="Size gradient direction: 'center', 'edge', 'middle', or None (random).")),
        "pith_radius":        (float, Field(default=pith_radius, ge=0.0, title="Pith Radius", description="Inner radius left free of vessels (0 = runs to the centre).")),
    }


# Root-stele xylem: the four shared star groups (root defaults) + root-only fields
# for the arch mode (protoxylem chains, metaxylem ring) and the discrete-vessel ring.
_root_xylem_extra_fields: Dict[str, Any] = {
    "protoxylem_diameter":     (float, Field(default=0.01, ge=0.00001, title="Protoxylem Diameter", description="Diameter of protoxylem elements.")),
    "protoxylem_diameter_sd":  (float, Field(default=0.001, ge=0.0, title="Protoxylem Diameter SD", description="Standard deviation of protoxylem element diameter.")),
    "protoxylem_diameter_min": (float, Field(default=0.0, ge=0.0, title="Protoxylem Diameter (min)", description="Arch mode: smallest protoxylem diameter (outer edge of the band); 0 defaults to 0.4 * protoxylem_diameter.")),
    "protoxylem_diameter_distribution": _distribution_field("Protoxylem Diameter"),
    "protoxylem_width":  (float, Field(default=0.015, ge=0.00001, title="Protoxylem Bundle Width", description="Tangential width of the protoxylem ellipse.")),
    "protoxylem_height": (float, Field(default=0.01, ge=0.00001, title="Protoxylem Bundle Height", description="Radial height of the protoxylem ellipse.")),
    "protoxylem_band_depth":   (float, Field(default=0.0, ge=0.0, title="Protoxylem Band Depth", description="Arch mode: radial depth of the outer band holding the protoxylem chains + phloem; 0 defaults to 35%% of the span.")),
    "protoxylem_pole_width_inner": (float, Field(default=0.0, ge=0.0, title="Protoxylem Pole Width (inner)", description="Arch mode: tangential width of each protoxylem pole at its inner end; 0 defaults to 3 * protoxylem_diameter.")),
    "protoxylem_pole_width_outer": (float, Field(default=0.0, ge=0.0, title="Protoxylem Pole Width (outer)", description="Arch mode: tangential width of each protoxylem pole at its outer end; 0 defaults to 3 * protoxylem_diameter.")),
    "n_protoxylem":       (int,   Field(default=10, ge=0, title="Number of Protoxylem", description="Protoxylem bundle count, set directly. Independent of the metaxylem count: protoxylem poles are specified early at the root apex and metaxylem differentiate later, so the apex of a developmental series can carry protoxylem and phloem with no metaxylem left at all. 0 means no protoxylem (and no phloem).")),
    "xylem_layout":        (Literal["default", "arch", "star"], Field(default="default", title="Xylem Layout", description="'default' = ring of discrete vessels; 'arch' = metaxylem ring + graded protoxylem chains + valley phloem; 'star' = actinostele arms with a radial size gradient.")),
    "n_metaxylem":        (int,   Field(default=5, ge=0, title="Number of Metaxylem", description="Number of metaxylem vessels, in both the default and the arch layout. A vessel is a circle when it fits; when the vessels are too crowded it becomes a radial egg of the same area (allow_ellipse, up to ellipse_max_aspect), and past that cap it is shrunk with a warning. 0 is legal in the default layout: the apex of a developmental series can run out of metaxylem while still carrying protoxylem and phloem (see n_protoxylem). In the arch layout 0 means the same as n_xylem_poles (deprecated). Old name: n_vascular_bundles.")),
    "outer_radius":       (float, Field(default=0.15, ge=0.00001, title="Outer Radius", description="Arch mode: radius of the pericycle side where the poles reach; capped at the stele radius.")),
}

RootXylemParams = create_model("RootXylemParams", __base__=BaseParams,
    name=(str, "xylem"),
    **_vessel_sizing_fields(vessel_diameter=0.06, vessel_diameter_min=0.01, vessel_diameter_sd=0.005),
    **_size_gradient_fields(gradient_inflection=0.7, gradient_steepness=5.0),
    **_xylem_star_fields(n_xylem_poles=5, radius_valley_side=0.05, radius_peak_side=0.22,
                         arc_peak_side=0.03, arc_valley_side=0.03),
    **_vessel_packing_fields(allow_ellipse=True),
    **_root_xylem_extra_fields,
)


def _phloem_params(clsname: str, *, sieve_diameter: float, sieve_diameter_sd: float = 0.001,
                   cluster_width: Optional[float] = None, cluster_height: Optional[float] = None,
                   relative_distance: Optional[float] = None):
    """A phloem param set: sieve-element sizing (always) + an optional phloem-cluster
    ellipse (cluster_width/height + relative_distance).

    Shared by every ``phloem`` bundle spec (root star, dicot-stem bundle, leaf vein);
    the field *definitions* live here once and each organ passes its own *defaults*.
    Omit the cluster args for a sizing-only phloem (the leaf vein reads its cluster
    extent from the vascular_bundle spec instead).
    """
    fields: Dict[str, Any] = {
        "name": (str, "phloem"),
        "sieve_diameter": (float, Field(default=sieve_diameter, ge=0.00001,
            title="Sieve Diameter", description="Diameter of phloem sieve elements.")),
        "sieve_diameter_sd": (float, Field(default=sieve_diameter_sd, ge=0.0,
            title="Sieve Diameter SD", description="Standard deviation of phloem sieve diameter.")),
        "sieve_diameter_distribution": _distribution_field("Sieve Diameter"),
    }
    if cluster_width is not None:
        fields["cluster_width"] = (float, Field(default=cluster_width, ge=0.00001,
            title="Phloem Bundle Width", description="Tangential width of the phloem ellipse."))
        fields["cluster_height"] = (float, Field(default=cluster_height, ge=0.00001,
            title="Phloem Bundle Height", description="Radial height of the phloem ellipse."))
        fields["relative_distance"] = (float, Field(default=relative_distance, ge=0.0, le=1.0,
            title="Relative Distance", description="Relative distance of the phloem from the xylem inner radius / cambium."))
    return create_model(clsname, __base__=BaseParams, **fields)


RootPhloemParams = _phloem_params("RootPhloemParams", sieve_diameter=0.025,
    cluster_width=0.025, cluster_height=0.025, relative_distance=0.5)

# Dicotyledon-specific layers
SteleDicotParams = _ground_region_params("SteleDicotParams", "stele",
    thickness=0.65, cell_diameter=0.015, cell_diameter_center=0.03, inflection=0.2)


# Dicot-stem eustele xylem: the same four shared star groups, dicot defaults (no
# root-only arch/protoxylem fields).
DicotXylemParams = create_model("DicotXylemParams", __base__=BaseParams,
    name=(str, "xylem"),
    **_xylem_star_fields(n_xylem_poles=3, radius_valley_side=0.1, radius_peak_side=0.22,
                         arc_peak_side=0.03, arc_valley_side=0.05),
    **_vessel_sizing_fields(vessel_diameter=0.08, vessel_diameter_min=0.02, vessel_diameter_sd=0.002),
    **_size_gradient_fields(gradient_inflection=0.7, gradient_steepness=1.0),
    **_vessel_packing_fields(allow_ellipse=False),
)



DicotPhloemParams = _phloem_params("DicotPhloemParams", sieve_diameter=0.012,
    cluster_width=0.1, cluster_height=0.05, relative_distance=0.8)


class BundleCambiumParams(BaseParams):
    """Cambium cell sizing for a vascular bundle - the fascicular cambium of a dicot
    stem bundle or a dicot leaf vein.  Base = just the cell diameter; the dicot-stem
    ring adds its star-placement fields (see ``DicotCambiumParams``)."""
    name          : str   = "cambium"
    cell_diameter : float = Field(default=0.01, ge=0.00001, title="Cell Diameter", description="Diameter of cambium cells.")


# Leaf vein cambium: just the cell diameter (placement is handled by the bundle).
class LeafBundleCambiumParams(BundleCambiumParams):
    """Cambium cell sizing for dicot leaf veins (ignored by closed monocot veins)."""


class DicotCambiumParams(BundleCambiumParams):
    cell_width       : float = Field(default=0.02,   ge=0.00001, title="Cell Width",       description="Width of cambium cells (tangential).")
    n_layers         : int   = Field(default=2, ge=1, title="Cambium Layers", description="Stem: number of concentric cambium cell files. In the fascicular cambium strip and, under secondary growth, in the continuous cambium ring - a thicker meristematic zone reads as several cell layers.")
    # for primary growth
    max_radius : float = Field(default=0.8,  ge=0.0, title="Primary Max Radius", description="Maximum radius at which primary cambium is differentiated. Cambium matures first in the valleys between xylem arms. Increase toward the stele edge for a more mature (complete ring) cambium.")
    radius_valley_side : float = Field(default=0.11,  ge=0.00001, title="Primary Valley Radius",   description="Valley-side radius of the cambium ring from the stele centre at primary growth.")
    radius_peak_side   : float = Field(default=0.28,  ge=0.00001, title="Primary Peak Radius",     description="Peak-side radius of the cambium star arms from the stele centre at primary growth. Should be close to the stele radius.")
    arc_peak_side       : float = Field(default=0.05,  ge=0.00001, title="Arc Length at Peak",       description="Arc length of each arm at radius_peak_side (peak width).")
    arc_valley_side     : float = Field(default=0.07,  ge=0.00001, title="Arc Length at Valley",     description="Arc length of each arm at radius_valley_side (valley/base width).")

# Dicot secondary stele - same as SteleDicotParams but a wider default thickness
# (secondary growth needs room for the secondary xylem annulus).
DicotSecondarySteleParams = _ground_region_params("DicotSecondarySteleParams", "stele",
    thickness=1.0, cell_diameter=0.015, cell_diameter_center=0.03, inflection=0.2)


class DicotSecondaryGrowthParams(BaseParams):
    name         : str   = "secondary_growth"
    value        : bool  = True

class DicotSecondaryXylemParams(BaseParams):
    name                : str   = "secondary_xylem"
    vessel_sector_fraction          : float = Field(default=0.8,  ge=0.0, le=1.0, title="Vessel Sector Fraction",       description="Angular fraction of each valley between xylem peaks that is occupied by a vessel pizza-slice zone (0-1). 1.0 means slices tile the full circle; 0.5 means each slice is half as wide. In the dicot stem this is the angular *cap* each secondary-xylem sector flares up to (see flare_angle).")
    flare_angle         : float = Field(default=30.0, ge=0.0, le=90.0, title="Secondary Xylem Flare Angle", description="Dicot stem only. Tilt (degrees, from the radial direction) of each secondary-xylem sector's side edges: the sector starts at the vascular-bundle width against the primary xylem and flares outward at this angle until it reaches the vessel_sector_fraction angular cap. So adjacent sectors stay separate near the pith and only merge into a continuous cylinder further out (0 = straight radial sides that never widen).")
    cell_diameter       : float = Field(default=0.015,  ge=0.00001, title="Cell Diameter",                description="Diameter of axial parenchyma cells that fill the non-vessel area inside each pizza-slice zone.")
    cell_width          : float = Field(default=0.015,  ge=0.00001, title="Cell Width",                   description="Tangential width of axial parenchyma cells.")
    vessel_diameter     : float = Field(default=0.1,  ge=0.00001, title="Vessel Diameter (max)",         description="Maximum secondary xylem vessel diameter (upper bound of the size gradient).")
    vessel_diameter_sd  : float = Field(default=0.005, ge=0.0,     title="Vessel Diameter SD",           description="Standard deviation added to each vessel diameter after gradient sampling.")
    vessel_diameter_min : float = Field(default=0.03,  ge=0.00001, title="Vessel Diameter (min)",        description="Minimum secondary xylem vessel diameter (lower bound of the size gradient).")
    vessel_diameter_distribution : Optional[Distribution] = _distribution_field("Vessel Diameter")[1]
    gradient_function   : Literal["five_pl", "linear", "uniform", "gaussian"] = Field(default="five_pl", title="Gradient Function",        description="Vessel diameter distribution: five_pl/linear use a centre-to-edge gradient; uniform samples from [min, max]; gaussian samples from N((max+min)/2, sd).")
    gradient_inflection : float = Field(default=0.5,   ge=0.001, le=1.0,  title="Gradient Inflection",  description="Normalized distance of the gradient inflection point (0 = centre, 1 = tip). Used by five_pl.")
    gradient_steepness  : float = Field(default=8.0,   ge=0.1,            title="Gradient Steepness",   description="Hill coefficient - sharpness of the vessel size transition. Used by five_pl.")
    gradient_asymmetry  : float = Field(default=1.0,   ge=0.1,            title="Gradient Asymmetry",   description="Asymmetry exponent of the vessel size gradient. Used by five_pl.")
    enforce_gradient_min: float = Field(default=0.0,   ge=0.0, le=1.0, title="Enforce Gradient Minimum", description="Radial extent in [0, 1] (same axis as gradient_inflection) over which the gradient minimum is enforced: where the local gradient position t <= this value, no vessel smaller than the gradient-prescribed diameter is placed (a spot too tight for the local target is left empty). 0 disables it, 1 enforces it everywhere.")
    allow_ellipse       : bool  = Field(default=False, title="Allow Ellipse Vessels", description="If True, when a tight/elongated spot is too narrow for a target-diameter circle, fit an area-matched ellipse elongated along the spot instead of shrinking the vessel.")
    ellipse_max_aspect  : float = Field(default=2.0,   ge=1.0, title="Ellipse Max Aspect", description="Maximum major/minor axis ratio for ellipse vessels, so they don't become slivers.")
    packing_strategy    : Literal["space", "target"] = Field(default="space", title="Packing Strategy", description="'space' (default): space-first Apollonian fill. 'target': size-first gradient-driven radial fill (big vessels first at the gradient radius, ellipse if too narrow, then small cells fill the rest).")
    n_rings              : int   = Field(default=1
                                        ,     ge=1,       title="Number of Rings",              description="Number of secondary xylem growth rings to generate.")
    vessel_fraction    : float = Field(default=0.3,   ge=0.0, le=1.0, title="Vessel Fraction", description="Stop packing vessels when (total vessel area) / (pizza-slice zone area) reaches this fraction.")
    must_be_adjacent    : bool  = Field(default=False, title="Must Be Adjacent",                         description="If True, each new vessel circle must be tangent to at least one already-placed circle (first circle is always placed freely).")
    parenchyma_diameter    : float = Field(default=0.025,  ge=0.00001, title="Parenchyma Diameter",      description="Mean cell diameter for ray parenchyma zones (angular gaps between pizza slices).")
    parenchyma_diameter_sd : float = Field(default=0.001, ge=0.0,     title="Parenchyma Diameter SD",   description="Standard deviation of ray parenchyma cell diameter.")
    parenchyma_width       : float = Field(default=0.015,  ge=0.00001, title="Parenchyma Width",         description="Buffer distance used to shape the transition zone near pizza-slice boundaries and as the tangential cell width near the outer cambium.")

class DicotSecondaryPhloemParams(BaseParams):
    name: str = "secondary_phloem"

    # -- Primary phloem remnant (dicot stem) -----------------------------------
    keep_primary: bool = Field(default=False, title="Keep Primary Phloem",
        description="Dicot stem only. If True, a thin primary-phloem remnant is placed "
                    "just outside the secondary phloem band (one arm per bundle) - the "
                    "displaced, usually crushed primary phloem. Off by default because "
                    "secondary growth crushes it; turn on to render it explicitly.")

    # -- Zone geometry ---------------------------------------------------------
    thickness: float = Field(default=0.15, ge=0.00001, title="Phloem Thickness",
        description="Radial thickness of the secondary phloem band, measured outward "
                    "from the secondary cambium contour. The band is the secondary "
                    "cambium polygon buffered outward by this thickness; the medullary and "
                    "parenchyma rays carve it into trapezes.")
    top_width: float = Field(default=0.04, ge=0.00001, title="Phloem Tip Width",
        description="Tangential arc length of each phloem trapeze at its outer (top) "
                    "edge. Smaller than the vessel-zone base width makes the arm taper "
                    "inward toward the outside; set close to the base width for a "
                    "near-rectangular arm. Only used when shape='trapeze'.")

    shape: Literal["trapeze", "band"] = Field(default="trapeze", title="Phloem Shape",
        description="'trapeze' = one tapering arm per compartment between the medullary "
                    "rays (the botanical default; uses top_width). 'band' = a single "
                    "continuous ring, the whole secondary cambium buffered outward by "
                    "thickness, with no per-compartment trapeze carving. Medullary-ray strips "
                    "still subdivide the band when secondary medullary rays are configured.")

    # -- Alive sieve zone ------------------------------------------------------
    alive_thickness: float = Field(default=0.1, ge=0.0, title="Alive Thickness (mm)",
        description="Radial distance from the cambium boundary within which sieve "
                    "elements are alive and have companion cells. Beyond this they are dead.")

    # -- Sieve elements (same size for living and dead) ------------------------
    sieve_diameter:     float = Field(default=0.022, ge=0.00001, title="Sieve Diameter")
    sieve_diameter_sd:  float = Field(default=0.001, ge=0.0,     title="Sieve Diameter SD")
    sieve_diameter_min: float = Field(default=0.020, ge=0.00001, title="Sieve Diameter Min")
    sieve_diameter_distribution: Optional[Distribution] = _distribution_field("Sieve Diameter")[1]
    prop_sieve:         float = Field(default=0.3,  ge=0.0, le=1.0, title="Sieve Proportion",
        description="Stop packing sieve circles when their area reaches this fraction of the zone.")

    # -- Companion cells (one per living sieve element) ------------------------
    companion_cell_diameter: float = Field(default=0.01, ge=0.00001, title="Companion Cell Diameter")
    companion_cell_width:    float = Field(default=0.002, ge=0.00001, title="Companion Cell Width")

    # -- Phloem parenchyma -----------------------------------------------------
    parenchyma_diameter: float = Field(default=0.012, ge=0.00001, title="Parenchyma Diameter")
    parenchyma_width:    float = Field(default=0.012, ge=0.00001, title="Parenchyma Width")


class SecondaryCambiumParams(BaseParams):
    """Dicot secondary cambium - one contour saying where the cambium sits.

    Shared by the root (:class:`~openalea.granap.root_dicot_class.DicotRootAnatomy`)
    and the stem (:class:`~openalea.granap.stem_dicot_class.DicotStemAnatomy`).
    Both describe the cambium by its **radius** from the organ centre and pick a
    contour from the shared ``circle`` / ``ellipse`` / ``star`` / ``focus_ellipse``
    family; the secondary xylem fills the annulus between the primary cambium /
    bundle ring and this contour, the secondary phloem sits just outside it.

    Organ differences: on the **root** a ``star`` cambium is rotated half a period
    so its arms point into the primary-xylem valleys (``radius_valley_side`` is the
    outer, bulging side there) and the contour is clipped to the stele; on the
    **stem** the contour is a plain concentric outline and the stem's outer radius
    grows outward to ``radius_valley_side`` to make room.  The radii must therefore
    stay within the stele on a root and beyond the primary bundle ring on a stem.
    """
    name             : str   = "secondary_cambium"
    cell_diameter    : float = Field(default=0.01,  ge=0.00001, title="Cell Diameter",    description="Diameter of secondary cambium cells.")
    cell_width       : float = Field(default=0.02,  ge=0.00001, title="Cell Width",       description="Tangential width of secondary cambium cells.")
    n_layers         : int   = Field(default=1,     ge=1,       title="Number of Layers", description="Number of concentric cambium cell files (the cambial zone). 1 = a single ring; higher values add rings buffered inward by one cell diameter each.")

    # Contour family (shared with base_shape / the eustele ring).
    shape : Literal["circle", "ellipse", "star", "focus_ellipse"] = Field(default="star", title="Cambium Contour",
        description="Outline of the secondary cambium. 'circle' / 'ellipse' = a smooth ring sized by "
                    "radius_valley_side (ellipse flattened by ellipse_ratio); 'star' = a lobed contour "
                    "(radius_peak_side / radius_valley_side + arcs; on a root the arms point into the "
                    "primary-xylem valleys); 'focus_ellipse' = a best-fit superellipse from a measured profile.")

    # Radii (mm from the organ centre) - the cambium position for every shape.
    radius_valley_side : float = Field(default=0.45,  ge=0.00001, title="Cambium Radius / Valley Radius", description="Outer cambium radius. For 'circle'/'ellipse' this is the ring radius; for 'star' the valley-side radius (on a root the bulging, primary-xylem-valley side). Root: <= the stele radius. Stem: the radius the organ grows out to (must exceed the primary bundle ring).")
    radius_peak_side   : float = Field(default=0.40,  ge=0.00001, title="Star Peak Radius", description="shape='star' only: the peak-side radius (on a root, the inner primary-xylem-peak side; must exceed the primary cambium radius so the secondary cambium encloses it).")
    arc_peak_side      : float = Field(default=0.20,  ge=0.00001, title="Arc Length at Peak",   description="shape='star' only: arc length at radius_peak_side (peak-side width of each arm).")
    arc_valley_side    : float = Field(default=0.10,  ge=0.00001, title="Arc Length at Valley",  description="shape='star' only: arc length at radius_valley_side (valley-side width of each arm).")
    n_peaks            : int   = Field(default=0,      ge=0,       title="Star Peaks", description="shape='star' only: number of arms. 0 = follow the primary vascular pattern (root: n_xylem_poles; stem: a smooth default).")
    ellipse_ratio      : float = Field(default=0.75,  gt=0.0, le=1.0, title="Ellipse Ratio", description="shape='ellipse' only: height/width of the cambium ellipse (1 = circle, <1 = flattened).")

    # Focus-ellipse (superellipse) contour.
    profile : List[Tuple[float, float]] = Field(default_factory=list, title="Measured Contour Profile",
        description="shape='focus_ellipse' only. A list of (major_pos, minor_width) mm measurements best-fitted "
                    "to one superellipse: the widest point sets the minor axis, the farthest point (tip, width->0) "
                    "the major axis, and the exponent is least-squares fitted to the rest. Major axis along +y.")
    exponent : float = Field(default=4.0, gt=0.0, title="Focus-Ellipse Exponent",
        description="shape='focus_ellipse' with no profile: superellipse fullness (2 = plain ellipse, >2 = fuller flanks).")


class DicotMedullaryRaysParams(BaseParams):
    name               : str   = "medullary_rays"
    n_rays         : int   = Field(default=6,     ge=0,       title="Number of Medullary Rays",  description="Initial number of medullary rays present from the primary cambium. When allow_non_vascular is False they are distributed evenly within the vessel zones; when True they are distributed uniformly around the full circle. Additional rays that appear further out are set by ray_rate.")
    ray_rate    : float = Field(default=0.0,   ge=0.0,     title="Medullary Ray Rate",        description="Rate of new medullary rays initiated per mm of radius across the secondary-xylem annulus, so ray density increases toward the periphery (as in real wood). E.g. 50 adds ~10 new rays every 0.2 mm. 0 disables it (fixed n_rays).")
    start_fraction       : float = Field(default=0.0,   ge=0.0, le=1.0, title="New-Ray Start Fraction", description="Fraction of the secondary-xylem annulus (0 = primary cambium, 1 = secondary cambium) at which rate-driven rays begin to appear.")
    start_fraction_sd    : float = Field(default=0.0,   ge=0.0,     title="New-Ray Start Fraction SD",  description="Per-ray random jitter on the start radius of rate-driven rays, as a fraction of the annulus span, so new rays appear gradually rather than all at once.")
    base_width         : float = Field(default=0.005, ge=0.00001, title="Base Width",               description="Constant tangential width of each medullary ray.")
    cell_diameter      : float = Field(default=0.025, ge=0.00001, title="Cell Diameter",            description="Radial diameter of medullary ray cells.")
    cell_width         : float = Field(default=0.005, ge=0.00001, title="Cell Width",               description="Tangential width of each lane within the ray (determines number of lanes = base_width / cell_width).")
    allow_non_vascular : bool  = Field(default=False,              title="Allow Non-Vascular Area", description="If True, medullary rays span the full annular zone. If False, rays are placed only within secondary xylem vessel zones.")


DicotMedularRaysParams = DicotMedullaryRaysParams      # old class name

# ===========================================================================
# Needle anatomy defaults
# ===========================================================================

class NeedlePlantTypeParams(BaseParams):
    name     : str   = "planttype"
    value    : int   = 3
    organ    : str   = "needle"
    width    : float = Field(default=1.8, ge=0.00001, title = "Width", description = "Width of the needle")
    thickness: float = Field(default=1.1, ge=0.00001, title = "Thickness", description = "Thickness of the needle")


class CentralCylinderParams(BaseParams):
    name            : str   = "central_cylinder"
    shape           : str   = "half_ellipse"
    cell_diameter   : float = Field(default=0.02,  ge=0.00001, title = "Cell Diameter", description = "Diameter of the central cylinder cells")
    layer_thickness : float = Field(default=0.43,  ge=0.00001, title = "Layer Thickness", description = "Thickness of the central cylinder layers")
    layer_length    : float = Field(default=1.05,  ge=0.00001, title = "Layer Length", description = "Length of the central cylinder layers")
    vascular_width  : float = Field(default=0.15,  ge=0.00001, title = "Vascular Width", description = "Width of the vascular bundles")
    vascular_height : float = Field(default=0.2,   ge=0.00001, title = "Vascular Height", description = "Height of the vascular bundles")


class TransfusionTissueParams(BaseParams):
    name                        : str   = "transfusion_tissue"
    tracheids_diameter          : float = Field(default=0.05, ge=0.00001, title = "Tracheids Diameter", description = "Diameter of the tracheids")
    parenchyma_diameter         : float = Field(default=0.03, ge=0.00001, title = "Parenchyma Diameter", description = "Diameter of the parenchyma cells")
    transfusion_tracheids_ratio : float = Field(default=0.5,  ge=0.0, title = "Transfusion Tracheids Ratio", description = "Ratio of transfusion tracheids to parenchyma cells")
    n_layers                    : int   = Field(default=2,    ge=1, title = "Number of Layers", description = "Number of transfusion tissue layers")
    transfusion_type            : bool  = Field(default=False, title = "Transfusion Type", description = "If True, differentiate into tracheids and parenchyma during tessellation using type-specific cell radii")


class XylemParams(BaseParams):
    name         : str   = "xylem"
    n_files      : int   = Field(default=10,    ge=1, title = "Number of Xylem Vessels", description = "Number of xylem vessels to generate")
    cell_diameter: float = Field(default=0.007, ge=0.00001, title = "Cell Diameter", description = "Diameter of the xylem vessels")
    n_clusters   : int   = Field(default=4,     ge=1, title = "Number of Clusters", description = "Number of clusters of xylem vessels")


class PhloemParams(BaseParams):
    name         : str   = "phloem"
    n_files      : int   = Field(default=8,     ge=1, title = "Number of Phloem Bundles", description = "Number of phloem bundles to generate")
    cell_diameter: float = Field(default=0.003, ge=0.00001, title = "Cell Diameter", description = "Diameter of the phloem cells")


class CambiumParams(BaseParams):
    name         : str   = "cambium"
    cell_diameter: float = Field(default=0.002, ge=0.00001, title = "Cell Diameter", description = "Diameter of the cambium cells")


class StrasburgerCellsParams(BaseParams):
    name          : str   = "Strasburger cells"
    cell_diameter : float = Field(default=0.05,  ge=0.00001, title = "Cell Diameter", description = "Diameter of the Strasburger cells")


class ResinDuctParams(BaseParams):
    name         : str   = "resin_duct"
    diameter     : float = Field(default=0.1,  ge=0.00001, title = "Diameter", description = "Diameter of the resin duct")
    n_files      : int   = Field(default=3,    ge=1, title = "Number of Resin Ducts", description = "Number of resin ducts to generate")
    cell_diameter: float = Field(default=0.02, ge=0.00001, title = "Cell Diameter", description = "Diameter of the resin duct cells")


class NeedleInterCellularSpacesParams(BaseParams):
    name      : str             = "inter_cellular_spaces"
    tissue    : List[str]       = Field(default=["mesophyll", "endodermis"], title="Tissue", description="One or more tissue names to apply intercellular spaces to. Adjacent tissues in the list will have spaces generated at their shared boundary.")
    smoothness: Union[float, List[float]] = Field(default=[0.01, 0.01], title="Smoothness", description="Smoothness per tissue (0-1). Provide a single float applied to all tissues, or a list with one value per tissue.")

    @model_validator(mode="after")
    def _check_smoothness_length(self) -> "NeedleInterCellularSpacesParams":
        if isinstance(self.smoothness, list):
            if len(self.smoothness) != len(self.tissue):
                raise ValueError(
                    f"smoothness has {len(self.smoothness)} value(s) but tissue has {len(self.tissue)} entry/entries - "
                    "lengths must match, or provide a single float applied to all tissues."
                )
        return self


class NeedleAerenchymaParams(BaseParams):
    name                 : str   = "aerenchyma"
    tissue               : Union[str, List[str]] = Field(default="mesophyll", title="Tissue", description="One or more tissue names to convert to aerenchyma. A list is treated as a single contiguous region (only the innermost ring of that combined region is preserved).")
    aerenchyma_proportion: float = Field(default=0.0, ge=0.0, le=1.0, title = "Aerenchyma Proportion", description = "Proportion of aerenchyma in the mesophyll")
    aerenchyma_type      : int   = 1
    n_files              : int   = Field(default=2,   ge=1, title = "Number of Aerenchyma", description = "Number of aerenchyma to generate")


class StomataParams(BaseParams):
    name       : str   = "stomata"
    n_files    : int   = Field(default=4,     ge=1, title = "Number of Stomata", description = "Number of stomata to generate")
    width      : float = Field(default=0.025, ge=0.00001, title = "Width", description = "Width of the stomata")
    depth      : float = Field(default=0.06,  ge=0.00001, title = "Depth", description = "Depth of the stomata")
    sub_chamber: float = Field(default=0.04,  ge=0.00001, title = "Sub Chamber", description = "Sub chamber of the stomata")


NeedleEndodermisParams = _layer_params("NeedleEndodermisParams", "endodermis", "endodermal", cell_diameter=0.02,   cell_width=0.05,  n_layers=1, shift=0.5, order=3)
MesophyllParams        = _layer_params("MesophyllParams",        "mesophyll",  "mesophyll",  cell_diameter=0.08,   cell_width=0.045, n_layers=3, shift=0.5, order=4)
HypodermisParams       = _layer_params("HypodermisParams",       "hypodermis", "hypodermal", cell_diameter=0.0225,                   n_layers=2, shift=0.5, order=5)
NeedleEpidermisParams  = _layer_params("NeedleEpidermisParams",  "epidermis",  "epidermal",  cell_diameter=0.02,                     n_layers=1, shift=0.5, order=6)


# ===========================================================================
# Leaf params (typed, like every other organ).  A leaf is a flat slab (see
# leaf_class.py): a folded/ribbed lamina outline + a transverse vein row + stomata.
# ===========================================================================

class LeafPlantTypeParams(PlantTypeParams):
    """Leaf global geometry (the 'planttype' entry): the slab outline and how it is
    shaped (custom thickness profile, fold, twist, rounded margins).  Extends the base
    planttype (name/value/organ) with the leaf's slab-shape fields."""
    value : int = Field(default=1, ge=1, le=2, title="Plant Type", description="1 = monocot leaf (uniform mesophyll, 'face' veins), 2 = dicot leaf (dorsiventral palisade/spongy, collateral veins).")
    organ : str = "leaf"
    width     : float = Field(default=4.0, ge=0.00001, title="Width", description="Leaf width (x extent) - the straight tip-to-tip chord, mm.")
    thickness : float = Field(default=0.45, ge=0.00001, title="Thickness", description="Lamina thickness (y extent) at the centre, mm. Used for the default elliptical profile when thickness_profile is empty.")
    thickness_profile : List[Tuple[float, float]] = Field(default_factory=list, title="Thickness Profile", description="Optional measured half-width profile: a list of (x, thickness) mm control points from the centre outward, linearly interpolated (symmetric in x, 0 beyond the last point). Overrides the elliptical thickness. Empty = plain ellipse from width/thickness.")
    fold_sag    : float = Field(default=0.0, ge=0.0, title="Fold Sag", description="Folded (keeled) leaf: how far the mid-line sags below the tip-to-tip chord at the centre, mm (a smooth raised-cosine, 0 at the tips). The adaxial surface then hugs the chord while the abaxial swings out into a keel. 0 = flat, straight leaf.")
    fold_width  : float = Field(default=0.0, ge=0.0, title="Fold Width", description="Span of the fold sag, mm (the cosine reaches 0 at +/-fold_width/2). 0 = the whole leaf width.")
    edge_radius : float = Field(default=0.0, ge=0.0, title="Edge Radius", description="Morphological-opening radius (mm) that rounds the sharp convex features (the thin pointed margins / tips, a narrow keel point) so they don't render as spikes. 0 = no rounding; ~half an epidermis cell blunts the tips.")
    twist_amplitude : float = Field(default=0.0, ge=0.0, title="Twist Amplitude", description="Bend depth (mm) of the mid-line sine - a leaf that is not perfectly straight. 0 = straight.")
    twist_waves     : float = Field(default=1.0, ge=0.0, title="Twist Waves", description="Number of half-bends of the twist sine across the width.")
    outline_smooth  : Optional[float] = Field(default=None, ge=0.0, title="Outline Smoothing", description="Along-surface Gaussian smoothing length (mm) of the outline. None = OUTLINE_SMOOTH_CELLS epidermis cell diameters.")


LeafEpidermisParams = _layer_params("LeafEpidermisParams", "epidermis", "epidermal",
                                    cell_diameter=0.030, cell_width=0.035, n_layers=1, shift=0.3, order=3)


class _LeafGroundParams(BaseParams):
    """A leaf mesophyll ground tissue filling the lamina core (no 'order' - a central
    fill, not a peeled ring)."""
    name          : str   = "mesophyll"
    cell_diameter : float = Field(default=0.045, ge=0.00001, title="Cell Diameter", description="Cell diameter (radial/vertical extent) of the ground cells.")
    cell_width    : float = Field(default=0.045, ge=0.00001, title="Cell Width", description="Cell width (tangential/horizontal extent). Set larger than the diameter for flat cells, smaller for columnar (palisade) cells.")


class LeafMesophyllParams(_LeafGroundParams):
    """Monocot leaf: a single uniform mesophyll tissue (no palisade/spongy split)."""
    name : str = "mesophyll"


class LeafPalisadeParams(_LeafGroundParams):
    """Dicot leaf: adaxial palisade - elongated columnar cells (diameter tall > width),
    peeled as a fixed number of layers/files down from the adaxial (upper) surface."""
    name          : str   = "palisade"
    cell_diameter : float = Field(default=0.075, ge=0.00001, title="Cell Diameter", description="Vertical (columnar) extent of the palisade cells - larger than cell_width so the cells stand up.")
    cell_width    : float = Field(default=0.020, ge=0.00001, title="Cell Width", description="Narrow tangential width of the palisade cells.")
    n_layers      : int   = Field(default=2, ge=1, title="Number of Layers", description="How many palisade cell layers (files) to peel from the adaxial surface inward. The spongy tissue fills whatever remains below them.")


class LeafSpongyParams(_LeafGroundParams):
    """Dicot leaf: abaxial spongy - big roundish cells (intercellular air is added by
    an inter_cellular_spaces entry)."""
    name          : str   = "spongy"
    cell_diameter : float = Field(default=0.048, ge=0.00001, title="Cell Diameter", description="Diameter of the (big, roundish) spongy cells.")
    cell_width    : float = Field(default=0.048, ge=0.00001, title="Cell Width", description="Width of the spongy cells.")


class LeafVascularBundleParams(BaseParams):
    """One leaf vein size-class: a transverse bundle (xylem adaxial / phloem abaxial),
    the raised-cosine rib it raises on the lamina, and optional sclerenchyma girders.
    Several specs give vein size-classes (midrib / minor). Bundle-internal fields not
    listed here (parenchyma, sheath, caps, metaxylem, phloem split, ...) take their
    defaults from ``vascular_bundle.BUNDLE_SPEC_DEFAULTS``."""
    name        : str = "vascular_bundle"
    # -- type ---------------------------------------------------------------
    bundle_type : Literal["collateral", "bicollateral", "concentric"] = Field(default="collateral", title="Bundle Type", description="Vein bundle type; leaves are collateral (xylem inner/adaxial, phloem outer/abaxial).")
    has_cambium : bool  = Field(default=False, title="Has Cambium", description="False (monocot 'face' vein, closed) or True (dicot collateral, a fascicular cambium between xylem and phloem).")
    xylem_layout: Literal["packed", "files", "face"] = Field(default="face", title="Xylem Layout", description="'face' = the monocot mask (metaxylem middle, protoxylem + optional lacuna toward the centre, phloem toward the abaxial surface); 'files' = the dicot radial files; 'packed' = one open zone.")
    lacuna      : bool  = Field(default=True, title="Protoxylem Lacuna", description="'face' layout: carve a protoxylem air lacuna (the substomatal/vein air space).")
    sheath      : Literal["none", "ring", "caps", "both"] = Field(default="both", title="Sclerenchyma Sheath", description="Fibre sheath around the vein ('both' = caps + ring; 'none' = only a thin parenchyma bundle sheath).")
    # -- envelope + orientation --------------------------------------------
    shape          : Literal["ellipse", "circle", "focus_ellipse", "egg"] = Field(default="ellipse", title="Envelope Shape", description="Vein envelope outline.")
    width          : float = Field(default=0.12, ge=0.00001, title="Envelope Width", description="Tangential extent of the vein envelope (mm). Widest class is placed first, so a midrib yields the minor veins around it.")
    height         : float = Field(default=0.16, ge=0.00001, title="Envelope Height", description="Radial (adaxial-abaxial) extent of the vein envelope (mm).")
    phloem_outward : bool  = Field(default=True, title="Phloem Outward", description="True = phloem faces the abaxial surface, xylem the adaxial (the normal leaf orientation).")
    relative_distance : float = Field(default=0.5, ge=0.0, le=1.0, title="Relative Distance", description="Where the vein sits through the local (ribbed) lamina thickness: 0 = abaxial (lower) face, 0.5 = mid-plane, 1 = adaxial (upper) face.")
    # -- rib (each vein reshapes the lamina; negative = a sunken groove) -----
    rib_adaxial_height : float = Field(default=0.02, title="Rib Height (adaxial)", description="How much this vein reshapes the upper (adaxial) surface - a raised cosine (mm). Positive = a rib bulging out; NEGATIVE = a groove / sunken channel dipping in (e.g. the adaxial channel over a keeled midrib); 0 = flat.")
    rib_adaxial_width  : float = Field(default=0.25, ge=0.00001, title="Rib Width (adaxial)", description="Full tangential width of the adaxial rib/groove (mm); the bump is exactly 0 beyond +/-width/2.")
    rib_abaxial_height : float = Field(default=0.06, title="Rib Height (abaxial)", description="How much this vein reshapes the lower (abaxial) surface - the keel side usually bulges more (mm). Positive = a keel bulging out; NEGATIVE = a dimple dipping in; 0 = flat.")
    rib_abaxial_width  : float = Field(default=0.30, ge=0.00001, title="Rib Width (abaxial)", description="Full tangential width of the abaxial rib/keel (mm).")
    # -- sclerenchyma girders (grass-style struts to both epidermes) --------
    girder_adaxial     : bool  = Field(default=False, title="Girder (adaxial)", description="Fill a sclerenchyma triangle from this vein to the adaxial epidermis (base at the epidermis, apex at the vein).")
    girder_abaxial     : bool  = Field(default=False, title="Girder (abaxial)", description="Fill a sclerenchyma triangle from this vein to the abaxial epidermis.")
    girder_base_width  : float = Field(default=0.10, ge=0.00001, title="Girder Base Width", description="Tangential width of the girder triangle's base against the epidermis (mm).")
    girder_cell_diameter : float = Field(default=0.012, ge=0.00001, title="Girder Cell Diameter", description="Diameter of the sclerenchyma (fibre) cells filling the girder.")
    girder_cell_width    : float = Field(default=0.012, ge=0.00001, title="Girder Cell Width", description="Width of the girder fibre cells.")
    # -- placement ----------------------------------------------------------
    n_bundles     : int   = Field(default=7, ge=0, title="Number of Veins", description="How many veins of this size-class to place along the mid-plane.")
    span_fraction : float = Field(default=0.75, ge=0.0, le=1.0, title="Span Fraction", description="Fraction of the leaf width the vein row spans (centred), for 'even'/'center'/'scatter' placement.")
    placement     : Literal["even", "scatter", "center", "explicit"] = Field(default="even", title="Placement", description="'even' = endpoints-included row; 'center' = row centred on x=0 (a midrib at n=1); 'scatter' = an interleaved row offset half a step; 'explicit' = at the exact x_positions.")
    x_positions   : List[float] = Field(default_factory=list, title="Explicit Positions", description="placement='explicit' only: the exact x (mm) of each vein of this class.")
    # -- bundle internals commonly tuned per leaf ---------------------------
    prop_vessel      : float = Field(default=0.5, ge=0.0, le=1.0, title="Proportion Vessels", description="Fraction of the packed xylem zone occupied by vessels (the rest is xylem parenchyma).")
    n_metaxylem      : int   = Field(default=2, ge=0, title="Number of Metaxylem", description="'face' layout: metaxylem vessels at the radial middle (0 for a small vein with only protoxylem + phloem).")
    n_protoxylem     : int   = Field(default=1, ge=0, title="Number of Protoxylem", description="'face' layout: protoxylem bundles toward the centre.")
    protoxylem_diameter     : float = Field(default=0.03,  ge=0.00001, title="Protoxylem Diameter", description="Protoxylem vessel diameter (mm).")
    protoxylem_diameter_min : float = Field(default=0.025, ge=0.00001, title="Protoxylem Diameter (min)", description="Lower clip on the packed protoxylem diameter.")
    protoxylem_width  : float = Field(default=0.032, ge=0.00001, title="Protoxylem Bundle Width", description="Tangential extent of each protoxylem bundle region (mm).")
    protoxylem_height : float = Field(default=0.032, ge=0.00001, title="Protoxylem Bundle Height", description="Radial extent of each protoxylem bundle region (mm).")
    phloem_width      : float = Field(default=0.05, ge=0.00001, title="Phloem Ellipse Width", description="Tangential extent of the phloem (sieve + companion) cluster (mm).")
    phloem_height     : float = Field(default=0.04, ge=0.00001, title="Phloem Ellipse Height", description="Radial extent of the phloem cluster (mm).")
    sieve_diameter_min: float = Field(default=0.006, ge=0.00001, title="Sieve Diameter (min)", description="Lower bound of the sieve-element diameter when packing the phloem.")
    # -- arc / cylinder-slice vein (a pie slice of a continuous vascular cylinder) --
    arc_degrees          : float = Field(default=0.0, ge=0.0, le=360.0, title="Arc Degrees", description="0 = an ordinary compact bundle. >0 turns this vein into a slice of a vascular cylinder: concentric xylem/cambium/phloem arcs spanning this angle (e.g. 70), xylem adaxial -> phloem abaxial.")
    arc_radius           : float = Field(default=0.25, ge=0.00001, title="Arc Radius", description="Radius of curvature of the cylinder slice (mm); larger = flatter arc. The arc's tangential width is arc_radius x arc_degrees (in radians).")
    arc_xylem_thickness  : float = Field(default=0.05, ge=0.00001, title="Arc Xylem Thickness", description="Radial thickness of the xylem arc (adaxial, toward the curvature centre), mm.")
    arc_phloem_thickness : float = Field(default=0.035, ge=0.00001, title="Arc Phloem Thickness", description="Radial thickness of the phloem arc (abaxial), mm.")
    arc_cambium_thickness: float = Field(default=0.015, ge=0.00001, title="Arc Cambium Thickness", description="Radial thickness of the cambium band between the xylem and phloem arcs, mm.")
    arc_xylem_large_side : Literal["cambium", "inner"] = Field(default="cambium", title="Arc Large-Vessel Side", description="Which face of the xylem arc carries the large vessels (the xylem vessel_diameter), grading to vessel_diameter_min on the other face. 'cambium' (default) = large toward the cambium, small on the inner (curvature-centre, adaxial) face - the usual endarch maturation; 'inner' = the reverse, large on the inner face and small against the cambium.")
    arc_sclerenchyma_thickness : float = Field(default=0.0, ge=0.0, title="Arc Sclerenchyma Thickness", description="Radial thickness (mm) of a sclerenchyma (fibre) arc laid concentrically outside the phloem arc, over the same angular span - the fibrous / suberised sheath that caps the phloem of many major veins. Its cells are tagged 'sclerenchyma'. 0 (default) = no band.")
    arc_sclerenchyma_cell_diameter : float = Field(default=0.01, ge=0.00001, title="Arc Sclerenchyma Cell Diameter", description="Radial diameter of the cells filling the sclerenchyma arc (used only when arc_sclerenchyma_thickness > 0); the band holds about thickness / diameter cell layers.")
    arc_sclerenchyma_cell_width    : float = Field(default=0.01, ge=0.00001, title="Arc Sclerenchyma Cell Width", description="Tangential width of the cells filling the sclerenchyma arc (used only when arc_sclerenchyma_thickness > 0).")
    n_xylem_files        : int   = Field(default=0, ge=0, title="Number of Xylem Files", description="Arc vein with xylem_layout='files': number of radial xylem files (angular compartments) across the arc. 0 = a single packed arc.")
    arc_ray_width        : float = Field(default=0.0, ge=0.0, title="Arc Xylem Ray Width", description="Arc vein with xylem_layout='files': tangential width (mm) of a ray of thin parenchyma cells laid between neighbouring xylem files, along the full depth of the xylem arc. Its cells are tagged 'medullar_ray'. 0 (default) = no rays, the files touch.")
    arc_ray_cell_width   : float = Field(default=0.005, ge=0.00001, title="Arc Xylem Ray Cell Width", description="Tangential width of one lane of ray cells (used only when arc_ray_width > 0); the ray holds about arc_ray_width / arc_ray_cell_width lanes.")
    arc_ray_cell_length  : float = Field(default=0.012, ge=0.00001, title="Arc Xylem Ray Cell Length", description="Radial length of the ray cells (used only when arc_ray_width > 0).")
    # -- undifferentiated mesophyll region around the vein (dicot leaf) --------
    mesophyll_region_width  : float = Field(default=0.0, ge=0.0, title="Mesophyll Region Width", description="Dicot leaf only: replace the palisade/spongy in a full-thickness tangential band of this width (mm) centred on the vein with undifferentiated mesophyll - the common ground tissue around a major vein. 0 = off (keep palisade/spongy up to the vein).")
    mesophyll_cell_diameter : float = Field(default=0.03, ge=0.00001, title="Mesophyll Cell Diameter", description="Cell diameter of the mesophyll filling the region (used only when mesophyll_region_width > 0).")
    mesophyll_cell_width    : float = Field(default=0.03, ge=0.00001, title="Mesophyll Cell Width", description="Cell width of the mesophyll filling the region (used only when mesophyll_region_width > 0).")


# Leaf-vein xylem: just the shared vessel-sizing trio (leaf-scaled), read by build_bundle.
LeafBundleXylemParams = create_model("LeafBundleXylemParams", __base__=BaseParams,
    name=(str, "xylem"),
    **_vessel_sizing_fields(vessel_diameter=0.045, vessel_diameter_min=0.012, vessel_diameter_sd=0.003),
)


# Leaf-vein phloem: sieve sizing only (the cluster extent comes from the
# vascular_bundle spec's phloem_width/height).
LeafBundlePhloemParams = _phloem_params("LeafBundlePhloemParams", sieve_diameter=0.008)


class InterBundleAerenchymaParams(BaseParams):
    """Monocot leaf: an air lacuna in the mesophyll between each pair of veins, built
    root-style (the mesophyll cells inside the region are converted to air and fused).
    Two sizing modes: an ellipse (width/height) on the mid-plane, or margins holding
    the lacuna off the bundles and faces (used when any *_margin > 0)."""
    name           : str = "inter_bundle_aerenchyma"
    tissue         : str = Field(default="mesophyll", title="Tissue", description="Ground tissue the lacuna is carved from.")
    width          : float = Field(default=0.10, ge=0.0, title="Lacuna Width", description="Ellipse mode: tangential extent of the lacuna (mm).")
    height         : float = Field(default=0.24, ge=0.0, title="Lacuna Height", description="Ellipse mode: radial extent of the lacuna (mm).")
    side_margin    : float = Field(default=0.0, ge=0.0, title="Side Margin", description="Margin mode (any margin > 0): mesophyll kept beside each bundle (mm). The lacuna is an ellipse inscribed in the remaining gap.")
    adaxial_margin : float = Field(default=0.0, ge=0.0, title="Adaxial Margin", description="Margin mode: mesophyll kept below the adaxial (upper) face (mm).")
    abaxial_margin : float = Field(default=0.0, ge=0.0, title="Abaxial Margin", description="Margin mode: mesophyll kept above the abaxial (lower) face (mm).")


class LeafAerenchymaParams(BaseParams):
    """Dicot-leaf aerenchyma: irregular air lacunae **scattered** through the ground
    tissue (unlike the monocot ``inter_bundle_aerenchyma``, one tidy lacuna per
    vein-gap).  Random tissue cells are converted to air until their combined area
    reaches ``aerenchyma_proportion`` of the tissue; touching air is then fused, and
    the un-picked cells left standing become the lacuna walls.  On a leaf slab the
    root/stem radial aerenchyma is meaningless, so this replaces it."""
    name          : str   = "aerenchyma"
    tissue        : str   = Field(default="spongy", title="Tissue", description="Ground tissue the air lacunae are carved from.")
    aerenchyma_proportion : float = Field(default=0.5, ge=0.0, le=1.0, title="Aerenchyma Proportion", description="Target fraction of the tissue area converted to air (dicot: high - 'almost everywhere').")


class LeafStomataParams(BaseParams):
    """Amphistomatous leaf stomata: counts per face (split along the mid-line), reusing
    the needle stomata geometry."""
    name        : str = "stomata"
    n_adaxial   : int = Field(default=10, ge=0, title="Stomata (adaxial)", description="Number of stomata on the upper (adaxial) face.")
    n_abaxial   : int = Field(default=10, ge=0, title="Stomata (abaxial)", description="Number of stomata on the lower (abaxial) face (usually denser in a dicot).")
    edge_margin : float = Field(default=0.12, ge=0.0, le=0.5, title="Edge Margin", description="Fraction of each epidermis run skipped at both ends, so no stoma sits at the tips where the two faces meet.")
    width       : float = Field(default=0.035, ge=0.00001, title="Width", description="Stoma width.")
    depth       : float = Field(default=0.03, ge=0.00001, title="Depth", description="Stoma depth.")
    sub_chamber : float = Field(default=0.06, ge=0.00001, title="Sub Chamber", description="Substomatal chamber (air space) size.")


def _monocot_leaf_vein(**kw: Any) -> LeafVascularBundleParams:
    """The monocot 'face' vein (metaxylem eyes + protoxylem + a lacuna), leaf-scaled -
    the class defaults already describe it; ``kw`` overrides per size-class."""
    return LeafVascularBundleParams(**kw)


def _dicot_leaf_vein(**kw: Any) -> LeafVascularBundleParams:
    """A dicot collateral vein (xylem / cambium / phloem in radial files, no metaxylem
    eyes, no lacuna); a touch more keeled underneath.  ``kw`` overrides per size-class."""
    base = dict(has_cambium=True, xylem_layout="files", lacuna=False, sheath="none",
                prop_vessel=0.7, rib_abaxial_height=0.10, rib_abaxial_width=0.32)
    base.update(kw)
    return LeafVascularBundleParams(**base)


def default_monocot_leaf_params() -> List[BaseParams]:
    """Monocot leaf: the palisade/spongy distinction is not clear, so the mesophyll
    is a **single uniform tissue** (big parenchyma) with intercellular air (and
    substomatal chambers near the stomata); amphistomatous."""
    return [
        LeafPlantTypeParams(value=1, width=4.0, thickness=0.45),
        LeafEpidermisParams(),
        LeafMesophyllParams(),
        _monocot_leaf_vein(),
        LeafBundleXylemParams(),
        LeafBundlePhloemParams(),
        LeafBundleCambiumParams(),
        # Air near the stomata comes from the substomatal chambers; aerenchyma is a
        # lacuna in the mesophyll between each pair of veins.
        InterBundleAerenchymaParams(width=0.09, height=0.16),
        LeafStomataParams(n_adaxial=10, n_abaxial=10),   # ~equal both faces
    ]


def default_dicot_leaf_params() -> List[BaseParams]:
    """Dicot leaf: dorsiventral palisade (adaxial) / spongy (abaxial); two vein
    size-classes (a central **midrib** + scattered **minor** veins), each with its
    own rib; stomata denser on the abaxial face (a few adaxial)."""
    midrib = _dicot_leaf_vein(n_bundles=1, placement="center", span_fraction=0.0,
                              width=0.18, height=0.24,
                              rib_adaxial_height=0.035, rib_adaxial_width=0.40,
                              rib_abaxial_height=0.12, rib_abaxial_width=0.50)   # big keeled midrib
    minor = _dicot_leaf_vein(n_bundles=8, placement="scatter", span_fraction=0.85,
                             width=0.08, height=0.11,
                             rib_adaxial_height=0.012, rib_adaxial_width=0.14,
                             rib_abaxial_height=0.035, rib_abaxial_width=0.20)    # small ribs
    return [
        LeafPlantTypeParams(value=2, width=4.0, thickness=0.45),
        LeafEpidermisParams(),
        # Both are central fills (no 'order'); the core is split at the mid-plane.
        LeafPalisadeParams(),   # adaxial, elongated columnar
        LeafSpongyParams(),     # abaxial, big roundish
        midrib,
        minor,
        LeafBundleXylemParams(),
        LeafBundlePhloemParams(),
        LeafBundleCambiumParams(),
        # Spongy = big parenchyma with lots of intercellular air (ICS module).
        InterCellularSpacesParams(tissue=["spongy"], smoothness=0.22),
        LeafStomataParams(n_adaxial=3, n_abaxial=12),    # abaxial-denser
    ]


# ===========================================================================
# Parameter metadata registry (sidecar - no change to the emitted params)
# ===========================================================================
# ``VascularBundleParams`` carries 72 flat fields, but only ~8 matter for any one
# bundle; the rest are either mode-gated (active only for a given bundle_type /
# xylem_layout / sheath / placement) or advanced tuning.  This registry records,
# per field: which **group** it belongs to, its **tier** (primary vs advanced),
# and the **mode gate** under which it is active - WITHOUT touching the Field
# declarations, so ``to_dict_list()`` is byte-for-byte unchanged (the equivalence
# golden stays green).  It drives a grouped/filtered ``describe`` view and a lint
# that flags dead knobs (a mode-gated field set while its mode is off).
#
# active_when = (gate_field, {allowed values}) - the field is meaningful only when
# ``params[gate_field] in allowed``; None = always active.

def _build_bundle_field_meta() -> Dict[str, Dict[str, Any]]:
    _BANDED = {"collateral", "bicollateral"}
    # group -> (default active_when, [fields])
    groups: Dict[str, Any] = {
        "type":              (None, ["kind", "arrangement", "bundle_type", "concentric_type", "has_cambium"]),
        "envelope":          (None, ["width", "height", "shape", "exponent", "egg_waist", "phloem_outward"]),
        "banded_layout":     (("bundle_type", _BANDED),
                              ["xylem_fraction", "phloem_fraction", "cambium_fraction", "inner_phloem_fraction", "inner_cambium"]),
        "concentric_layout": (("bundle_type", {"concentric"}), ["core_width", "core_height"]),
        "xylem_face":        (("xylem_layout", {"face"}),
                              ["xylem_layout", "n_xylem_files", "xylem_file_jitter", "n_metaxylem",
                               "metaxylem_diameter", "metaxylem_diameter_sd", "metaxylem_diameter_min",
                               "metaxylem_diameter_distribution",
                               "metaxylem_gap", "n_protoxylem", "protoxylem_diameter", "protoxylem_diameter_sd",
                               "protoxylem_diameter_min", "protoxylem_diameter_distribution", "protoxylem_width", "protoxylem_height",
                               "protoxylem_relative_distance", "lacuna", "lacuna_width", "lacuna_height"]),
        "sheath":            (None, ["sheath", "sheath_thickness", "n_caps_layers_outward",
                               "n_caps_layers_outward_flank", "n_caps_layers_inward",
                               "sclerenchyma_cell_diameter", "sclerenchyma_cell_width", "outer_sheath"]),
        "composition":       (None, ["prop_vessel", "prop_sieve", "phloem_width", "phloem_height", "phloem_relative_distance",
                               "parenchyma_diameter", "parenchyma_width", "sieve_diameter_min",
                               "companion_cell_diameter", "companion_cell_width"]),
        "ring_shape":        (("ring_shape", {"star"}),
                              ["ring_shape", "ring_ellipse_ratio", "n_peaks", "radius_peak_side",
                               "radius_valley_side", "arc_peak_side", "arc_valley_side"]),
        "placement":         (None, ["n_bundles", "radius_min", "radius_max", "radius", "placement", "n_candidates", "angle"]),
    }
    # Per-field gate overrides (finer than the group default).
    gate: Dict[str, Any] = {
        "concentric_type": ("bundle_type", {"concentric"}),
        "has_cambium":     ("bundle_type", _BANDED),
        "exponent":        ("shape", {"focus_ellipse"}),
        "egg_waist":       ("shape", {"egg"}),
        "inner_phloem_fraction": ("bundle_type", {"bicollateral"}),
        "inner_cambium":         ("bundle_type", {"bicollateral"}),
        "xylem_layout":    None, "n_xylem_files": ("xylem_layout", {"files"}),
        "xylem_file_jitter": ("xylem_layout", {"files"}),
        "ring_shape":      None, "ring_ellipse_ratio": ("ring_shape", {"ellipse"}),
        "radius":          ("placement", {"even"}), "angle": ("placement", {"even"}),
        "radius_min":      ("placement", {"random", "spaced"}),
        "radius_max":      ("placement", {"random", "spaced"}),
        "n_candidates":    ("placement", {"spaced"}),
    }
    # Primary tier: the fields presets actually move + the single most fundamental
    # type choice.  Everything else defaults to advanced (mode detail / tuning).
    primary = {"bundle_type", "has_cambium", "arrangement", "width", "height",
               "xylem_layout", "sheath", "prop_vessel", "n_bundles"}
    meta: Dict[str, Dict[str, Any]] = {}
    for group, (default_gate, fields) in groups.items():
        for f in fields:
            meta[f] = {
                "group": group,
                "tier": "primary" if f in primary else "advanced",
                "active_when": gate[f] if f in gate else default_gate,
            }
    return meta


# classname -> {field -> {group, tier, active_when}}
FIELD_META: Dict[str, Dict[str, Dict[str, Any]]] = {
    "VascularBundleParams": _build_bundle_field_meta(),
}


def _build_bundle_group_models() -> Dict[str, type]:
    """v2 nested sub-models, one per bundle field-group, **derived from the flat
    ``VascularBundleParams`` fields** (same annotations + FieldInfo, so there is a
    single source of truth and no default can drift).  These let you author a bundle
    group-by-group - ``VascularBundleParams(envelope=BUNDLE_GROUP_MODELS['envelope'](width=0.5))``
    - while the bundle stays flat internally (see ``_expand_group_kwargs``)."""
    import copy as _copy
    from collections import defaultdict
    src = VascularBundleParams.model_fields
    g2f: Dict[str, list] = defaultdict(list)
    for field, m in FIELD_META["VascularBundleParams"].items():
        g2f[m["group"]].append(field)
    models: Dict[str, type] = {}
    for group, fields in g2f.items():
        fdefs = {f: (src[f].annotation, _copy.deepcopy(src[f])) for f in fields}
        models[group] = create_model("Bundle_" + group, __base__=BaseParams, **fdefs)
    return models


# group name -> a sub-model carrying that group's fields (envelope, xylem_face, ...)
BUNDLE_GROUP_MODELS: Dict[str, type] = _build_bundle_group_models()


def _field_is_active(meta: Dict[str, Any], values: Dict[str, Any]) -> bool:
    """Is a field meaningful given the current param values? (its mode gate holds)."""
    aw = meta.get("active_when")
    if not aw:
        return True
    gate_field, allowed = aw
    return values.get(gate_field) in allowed

def _preset_names() -> List[str]:
    return [n for n in dir(OrganInputData)
            if n.startswith("for_") and callable(getattr(OrganInputData, n))]


_MOVED_CACHE: Optional[Dict[str, set]] = None


def _preset_moved_fields() -> Dict[str, set]:
    """classname -> {fields any preset sets to a non-default} (the primary set)."""
    global _MOVED_CACHE
    if _MOVED_CACHE is None:
        moved: Dict[str, set] = {}
        for pm in _preset_names():
            try:
                data = getattr(OrganInputData, pm)()
            except Exception:
                continue
            for p in data.params:
                if not isinstance(p, BaseModel):
                    continue
                cls = type(p)
                name = cls.__name__
                defaults = {k: f.default for k, f in cls.model_fields.items()}
                seen = moved.setdefault(name, set())
                for k, d in defaults.items():
                    if getattr(p, k) != d:
                        seen.add(k)
        _MOVED_CACHE = moved
    return _MOVED_CACHE


# ---rendering (algorithm-tuning) knobs - quarantined from anatomy ------
RENDERING_KNOBS: set = {
    "packing_strategy", "first_vessel_shift", "n_candidates", "xylem_file_jitter",
    "allow_ellipse", "ellipse_max_aspect", "enforce_gradient_min",
    "gradient_function", "gradient_steepness", "gradient_asymmetry", "gradient_inflection",
    "edge_radius",
    "size_gradient_function", "size_gradient_inflection",
    "size_gradient_steepness", "size_gradient_asymmetry", "first_vessel_shift",
}


# Core anatomical knobs - the sizing / count / identity decisions a user makes to
# describe anatomy, always primary if a class carries them. 
CORE_KNOBS: set = {
    "value", "organ", "tissue", "thickness", "cavity_radius",
    "cell_diameter", "cell_width", "cell_diameter_center", "n_layers",
    "width", "height", "shape", "bundle_type", "has_cambium", "arrangement",
    "sheath", "prop_vessel", "n_bundles", "n_files",
    "vessel_diameter", "vessel_diameter_min", "sieve_diameter",
    "n_xylem_poles", "n_metaxylem", "n_protoxylem",
    "xylem_layout", "aerenchyma_proportion", "n_rays", "n_rings",
}


def _field_tier(cls: str, field: str) -> str:
    """Tier of a field.  Rendering (algorithm) knobs are always advanced; the bundle's
    curated registry wins next; otherwise a field is primary iff it is a core anatomical
    knob or some preset moves it - else advanced."""
    if field in RENDERING_KNOBS:
        return "advanced"
    reg = FIELD_META.get(cls)
    if reg and field in reg:
        return reg[field]["tier"]
    if field in CORE_KNOBS or field in _preset_moved_fields().get(cls, set()):
        return "primary"
    return "advanced"


def _tier_of(cls: str, field: str, primary: Optional[set]) -> str:
    """Tier of a field: from the organ's ``primary`` set when given (see
    ``PRIMARY_FIELDS``), else the class-level rule of :func:`_field_tier`."""
    if primary is None:
        return _field_tier(cls, field)
    return "primary" if field in primary else "advanced"


def _field_kind(field: str) -> str:
    """'rendering' for algorithm-tuning knobs, else 'anatomy'."""
    return "rendering" if field in RENDERING_KNOBS else "anatomy"


def describe_params(model, *, tier: Optional[str] = None, active_only: bool = False,
                    hide_rendering: bool = False, primary: Optional[set] = None) -> str:
    """A grouped, human-readable view of a param model's fields - the antidote to a
    72-field flat wall.  ``tier='primary'`` shows only the primary knobs; ``active_only``
    hides fields whose mode gate is off for the current values; ``hide_rendering`` drops
    the algorithm-tuning knobs.  Works for any param model: the bundle uses its curated
    groups/gates, every other class falls back to auto-tiering (preset-derived) with a
    single group."""
    from collections import defaultdict
    cls = type(model).__name__ if isinstance(model, BaseModel) else str(model)
    values = model.model_dump() if isinstance(model, BaseModel) else dict(model)
    reg = FIELD_META.get(cls)
    fields_all = [k for k in values if k != "name"]
    by_group: Dict[str, list] = defaultdict(list)
    group_order: List[str] = []
    for field in fields_all:
        m = reg.get(field) if reg else None
        group = m["group"] if m else "params"
        ftier = _tier_of(cls, field, primary)
        if tier and ftier != tier:
            continue
        if active_only and m and not _field_is_active(m, values):
            continue
        if hide_rendering and _field_kind(field) == "rendering":
            continue
        if group not in group_order:
            group_order.append(group)
        by_group[group].append(field)
    lines = [f"{cls} (tier={tier or 'all'}, active_only={active_only}, hide_rendering={hide_rendering}):"]
    for group in group_order:
        lines.append(f"  [{group}]")
        for field in by_group[group]:
            star = "*" if _tier_of(cls, field, primary) == "primary" else " "
            kind = "~" if _field_kind(field) == "rendering" else " "
            lines.append(f"   {star}{kind} {field} = {values.get(field)!r}")
    return "\n".join(lines)


# ===========================================================================
# OrganInputData
# ===========================================================================

class OrganInputData(BaseModel):
    """
    A unified data structure for handling Organ initialization parameters
    from different sources (Python dicts, XML files, or built-in defaults).

    `params` holds either Pydantic BaseParams models (typed, validated) or
    plain dicts (from XML / from_dict_list). Use to_dict_list() to get a
    uniform list of plain dicts for downstream consumption.
    """
    model_config = {"validate_assignment": True, "arbitrary_types_allowed": True}

    params: List[Any]
    source: Optional[str] = None      # where the values come from (parameter files)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Return params as a plain list of dicts (for backward compatibility)."""
        result = []
        for p in self.params:
            if isinstance(p, BaseModel):
                result.append(p.model_dump())
            else:
                result.append(p)
        return result

    def describe(self, *, tier: Optional[str] = "primary", active_only: bool = True,
                 hide_rendering: bool = False) -> str:
        """A curated, per-block view of this organ's parameters.  Defaults show only the
        **primary** knobs that are **active** for the current modes - the handful a user
        actually decides - instead of the full flat surface.  Pass ``tier=None`` for all
        tiers, ``hide_rendering=True`` to drop algorithm-tuning knobs."""
        dicts = self.to_dict_list()
        organ = organ_of(dicts)
        growth = any(d.get("name") == "secondary_growth" and d.get("value") for d in dicts)
        out = []
        for p in self.params:
            name = p.get("name") if isinstance(p, dict) else getattr(p, "name", "?")
            if active_only and not growth and name in SECONDARY_BLOCKS:
                continue                    # secondary growth is off: these blocks do nothing
            primary = primary_fields(organ, name, p) if organ else None
            body = describe_params(p, tier=tier, active_only=active_only,
                                   hide_rendering=hide_rendering, primary=primary)
            # keep only blocks that still have at least one field after filtering
            if body.count("\n") >= 1:
                out.append(f"# {name}\n{body}")
        return "\n\n".join(out)

    def lint(self) -> List[str]:
        """Flag **dead knobs**: a mode-gated field set to a non-default while its mode
        is off (e.g. a ``metaxylem_gap`` tuned on a bundle whose ``xylem_layout`` is not
        'face').  Such a value is silently ignored downstream, so it is almost always a
        mistake.  Returns a list of human-readable warnings (empty = clean); uses the
        ``FIELD_META`` registry, so only registered params (VascularBundleParams today)
        are checked."""
        warnings_out: List[str] = []
        for p in self.params:
            values = p.model_dump() if isinstance(p, BaseModel) else dict(p)
            cls = type(p).__name__ if isinstance(p, BaseModel) else None
            meta = FIELD_META.get(cls) if cls else None
            if not meta:
                continue
            fields = type(p).model_fields
            for field, m in meta.items():
                if field not in fields:
                    continue
                default = fields[field].default
                if values.get(field) != default and not _field_is_active(m, values):
                    gate_field, allowed = m["active_when"]
                    warnings_out.append(
                        f"{values.get('name', cls)}.{field}={values.get(field)!r} is set but "
                        f"inactive: it only applies when {gate_field} in {sorted(allowed)} "
                        f"(here {gate_field}={values.get(gate_field)!r}) - the value is ignored."
                    )
        return warnings_out

    def get(self, name: str) -> Optional[Any]:
        """Retrieve a param entry by its `name` field, or None if absent.

        Prefer ``data[name]`` / ``data.name`` for typed access with autocomplete;
        this stays for callers that want the None-on-miss behaviour.
        """
        name = new_block_name(name)
        for p in self.params:
            n = p.get("name") if isinstance(p, dict) else getattr(p, "name", None)
            if n == name:
                return p
        return None

    def names(self) -> List[str]:
        """The `name` of every param entry (the keys accepted by ``get`` / ``[]``)."""
        return [
            (p.get("name") if isinstance(p, dict) else getattr(p, "name", None))
            for p in self.params
        ]

    def _nth(self, name: str, index: int = 0) -> Any:
        """The ``index``-th param entry named ``name`` (0 = the first); raises a
        KeyError when there is no such entry."""
        name = new_block_name(name)
        entries = [p for p in self.params
                   if (p.get("name") if isinstance(p, dict) else getattr(p, "name", None)) == name]
        if index >= len(entries):
            raise KeyError(f"No param {name!r} number {index} ({len(entries)} present). "
                           f"Available: {', '.join(map(str, self.names()))}")
        return entries[index]

    def _require(self, name: str) -> Any:
        """Return the param entry named ``name`` or raise a KeyError listing the
        available names."""
        entry = self.get(name)
        if entry is None:
            raise KeyError(
                f"No param named {name!r}. Available: {', '.join(map(str, self.names()))}"
            )
        return entry

    def __getitem__(self, name: str) -> Any:
        """Typed access by name: ``data['xylem'].vessel_diameter = 0.03``.

        Returns the live param entry (Pydantic model or raw dict), so assigning
        to a field of a model triggers validation.
        """
        return self._require(name)

    def __getattr__(self, name: str) -> Any:
        """Attribute access by param name: ``data.xylem.vessel_diameter = 0.03``.

        Only reached when normal attribute lookup fails, so real fields/methods
        (``params``, ``set_value``, ...) always take precedence; a param whose name
        shadows one of those stays reachable via ``data[name]``.
        """
        # Avoid recursion before ``params`` exists (during pydantic init).
        try:
            params = object.__getattribute__(self, "__dict__").get("params")
        except AttributeError:
            params = None
        if params:
            for p in params:
                n = p.get("name") if isinstance(p, dict) else getattr(p, "name", None)
                if n == name:
                    return p
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute or param named {name!r}"
        )

    def set_value(self, name: str, field: str, value: Any, index: int = 0) -> "OrganInputData":
        """Update one field on a named param entry; returns ``self`` for chaining.
        ``index`` picks among entries sharing a name (e.g. the vein classes of a leaf).

        Model-backed entries validate the value (and the *field name* - an unknown
        field raises with the list of valid fields).  Raw-dict entries (e.g. from
        ``from_xml``) can't be schema-checked, so setting a field that isn't
        already present warns (it's usually a typo) but still applies.
        """
        entry = self._require(name) if index == 0 else self._nth(name, index)
        if isinstance(entry, BaseModel):
            fields = type(entry).model_fields
            new = FIELD_RENAMES.get(type(entry).__name__, {}).get(field)
            if new is not None:
                warnings.warn(f"{name}: '{field}' is now called '{new}'",
                              DeprecationWarning, stacklevel=2)
                field = new
            if field not in fields:
                raise AttributeError(
                    f"{name!r} has no field {field!r}. "
                    f"Valid fields: {', '.join(fields)}"
                )
            setattr(entry, field, value)  # triggers Pydantic validation
        else:
            if field != "name" and field not in entry:
                warnings.warn(
                    f"set_value({name!r}, {field!r}, ...): {field!r} is not an existing "
                    f"field on this raw-dict param - adding it as a new key (typo?). "
                    f"Existing fields: {', '.join(k for k in entry if k != 'name')}",
                    stacklevel=2,
                )
            entry[field] = value          # raw dict - no schema validation
        return self

    def _set_block(self, name: str, index: int, fields: Dict[str, Any]) -> None:
        """Set several fields of one entry at once, validated together (a model
        may check one field against another, e.g. ``tissue`` vs ``smoothness``)."""
        entry = self._nth(name, index)
        if not isinstance(entry, BaseModel):
            entry.update(fields)
            return
        fields = rename_old_fields(type(entry).__name__, fields)
        unknown = set(fields) - set(type(entry).model_fields)
        if unknown:
            raise AttributeError(f"{name!r} has no field {sorted(unknown)}. "
                                 f"Valid fields: {', '.join(type(entry).model_fields)}")
        new = type(entry).model_validate({**entry.model_dump(), **fields})
        self.params = [new if p is entry else p for p in self.params]

    def set_values(self, name: str, **fields: Any) -> "OrganInputData":
        """Update several fields on one param entry in a single call; returns
        ``self``.  ``data.set_values('xylem', n_xylem_poles=6, outer_radius=0.16)``."""
        for field, value in fields.items():
            self.set_value(name, field, value)
        return self

    def remove_param(self, name: str) -> "OrganInputData":
        """Drop the param entry named ``name`` if present; returns ``self`` for chaining.

        A tissue whose param entry is absent is skipped at build time (e.g. a root
        with no ``secondary_phloem`` entry builds no secondary phloem), so removing
        the entry is how you opt a tissue out entirely. Removing an absent name is a
        no-op - the goal is simply "this param is not present".
        """
        name = new_block_name(name)
        self.params = [
            p for p in self.params
            if (p.get("name") if isinstance(p, dict) else getattr(p, "name", None)) != name
        ]
        return self

    def validate(self, raise_on_error: bool = False) -> List[str]:
        """Check cross-field geometry constraints that otherwise fail silently
        (an empty or distorted render rather than an error).

        Returns a list of human-readable problem descriptions (empty when the
        config is sound).  With ``raise_on_error=True`` raises ``ValueError``
        instead.  Only constraints whose params are present are checked, so it is
        safe for any organ type.
        """
        def fld(param_name: str, field: str) -> Any:
            entry = self.get(param_name)
            if entry is None:
                return None
            return entry.get(field) if isinstance(entry, dict) else getattr(entry, field, None)

        issues: List[str] = []

        # A star's inner (valley) radius must be below its outer (tip) radius.
        for pname, inner, outer, label in (
            ("xylem", "radius_valley_side", "radius_peak_side", "xylem star"),
            ("cambium", "radius_valley_side", "radius_peak_side", "primary cambium")
        ):
            lo, hi = fld(pname, inner), fld(pname, outer)
            # inner == outer is a valid degenerate star (a circle); only an
            # inverted radius (inner > outer) is broken.
            if lo is not None and hi is not None and lo > hi:
                issues.append(f"{label}: {inner} ({lo}) must be <= {outer} ({hi}).")

        # Secondary cambium must enclose the primary cambium.
        if fld("secondary_growth", "value"):
            sc_in = fld("secondary_cambium", "radius_peak_side")
            pc_out = fld("cambium", "radius_peak_side")
            if sc_in is not None and pc_out is not None and sc_in < pc_out:
                issues.append(
                    f"secondary growth: secondary_cambium.radius_peak_side ({sc_in}) must "
                    f"exceed or equal the primary cambium.radius_peak_side ({pc_out}) so it encloses "
                    "the primary cambium."
                )

        if raise_on_error and issues:
            raise ValueError(
                "Invalid anatomy configuration:\n  - " + "\n  - ".join(issues)
            )
        return issues

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dict_list(cls, dict_list: List[Dict[str, Any]]) -> "OrganInputData":
        """Create OrganInputData from a plain list of dicts (no validation)."""
        return cls(params=dict_list)

    @classmethod
    def from_xml(cls, xml_path: str) -> "OrganInputData":
        """Parse a GRANAR-style XML file into OrganInputData.

        Each parsed dict is merged with the defaults from the corresponding
        Pydantic model (if one exists for that name), so all fields are
        guaranteed to be present downstream.
        """
        # Map param name to Pydantic model that holds its defaults
        _DEFAULTS_BY_NAME: Dict[str, BaseParams] = {
            "planttype":             PlantTypeParams(),
            "base_shape":            BaseShapeParams(),
            "stele":                 SteleParams(),
            "xylem":                 RootXylemParams(),
            "phloem":                RootPhloemParams(),
            "inter_cellular_spaces": InterCellularSpacesParams(),
            "aerenchyma":            AerenchymaParams(),
            "epidermis":             EpidermisParams(),
            "exodermis":             ExodermisParams(),
            "cortex":                CortexParams(),
            "endodermis":            EndodermisParams(),
            "pericycle":             PericycleParams(),
        }

        # Translate legacy GRANAR XML attribute names into current field names.
        # Format: { tag_name: { old_attr: new_attr, ... } }
        _ATTR_RENAMES: Dict[str, Dict[str, str]] = {
            "planttype": {
                "param": "value",
            },
            "stele": {
                "layer_diameter": "thickness",
            },
            "xylem": {
                "cell_diameter": "protoxylem_diameter",
                "max_size":      "vessel_diameter",
                "n_files":       "n_metaxylem",
            },
            "aerenchyma": {
                "proportion": "aerenchyma_proportion",
                "type":       "aerenchyma_type",
            },
        }

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # --- Pass 1: collect raw dicts with per-tag renames applied ----------
        raw: Dict[str, Dict[str, Any]] = {}   # keyed by tag name (last wins)
        ordered_tags: List[str] = []
        for child in root:
            param_dict: Dict[str, Any] = {"name": child.tag}
            for key, value in child.attrib.items():
                try:
                    param_dict[key] = float(value)
                except ValueError:
                    param_dict[key] = value
            # Rename legacy XML attribute names to current field names
            renames = _ATTR_RENAMES.get(child.tag, {})
            for old_key, new_key in renames.items():
                if old_key in param_dict:
                    param_dict[new_key] = param_dict.pop(old_key)
            # Legacy GRANAR XML expressed the protoxylem count as a ratio to the
            # metaxylem ("ratio"). That parameter is gone -- protoxylem poles are
            # now set directly -- so convert old files to the count they used to
            # produce rather than silently falling back to the default.
            if child.tag == "xylem" and "ratio" in param_dict:
                ratio = param_dict.pop("ratio")
                if "n_protoxylem" not in param_dict:
                    n_meta = param_dict.get("n_metaxylem", 0)
                    param_dict["n_protoxylem"] = max(0, int(math.ceil(float(ratio) * float(n_meta))) - 1)
            raw[child.tag] = param_dict
            ordered_tags.append(child.tag)

        # --- Pass 2: apply Pydantic defaults and emit warnings ---------------
        import warnings
        params = []
        for tag in ordered_tags:
            param_dict = raw[tag]
            if tag in _DEFAULTS_BY_NAME:
                defaults = _DEFAULTS_BY_NAME[tag].model_dump()
                missing = {k: v for k, v in defaults.items() if k not in param_dict}
                if missing:
                    lines = "\n".join(f"    {k} = {v}" for k, v in missing.items())
                    print(
                        f"[from_xml] '{tag}': the following fields were not found in the XML "
                        f"and have been set to their defaults:\n{lines}"
                    )
                param_dict = {**defaults, **param_dict}
            params.append(param_dict)
        
        return cls(params=params)


    # ------------------------------------------------------------------
    # Parameter files: a template plus the values that differ
    # ------------------------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "OrganInputData":
        """An organ from a parameter file (YAML; see ``to_file`` for the format).

        ``template`` names the organ template to start from (a key of
        ``TEMPLATES``; leave it out to start from no block at all), ``set``
        changes fields of the template's blocks, ``add`` appends blocks the
        template does not have and ``remove`` drops blocks (a missing tissue is
        not built).  A block repeated under one name (the vein classes of a leaf)
        is addressed as ``name[i]``, ``i`` from 0.  An unknown block or field is
        an error.
        """
        import yaml
        with open(path) as f:
            spec = yaml.safe_load(f) or {}
        unknown = set(spec) - {"template", "source", "set", "add", "remove"}
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        template = spec.get("template")
        if template is None:
            data = cls(params=[])
        elif template in TEMPLATES:
            data = getattr(cls, TEMPLATES[template])()
        else:
            raise ValueError(f"{path}: unknown template {template!r}; one of {sorted(TEMPLATES)}")
        data.source = spec.get("source")
        for name in spec.get("remove") or []:          # remove first, then set, then add
            data.remove_param(name)
        for key, fields in (spec.get("set") or {}).items():
            name, index = _block_key(key)
            data._set_block(name, index, fields)
        for block in spec.get("add") or []:
            data.params.append(dict(block))
        return data

    def to_file(self, path: str, template: Optional[str] = None,
                source: Optional[str] = None) -> None:
        """Write this organ as a parameter file: only what differs from ``template``
        (a key of ``TEMPLATES``; None = every block under ``add``).  ``source``
        defaults to ``self.source``.  ``from_file`` reads it back."""
        import yaml
        base = (getattr(OrganInputData, TEMPLATES[template])().to_dict_list()
                if template is not None else [])
        mine = self.to_dict_list()
        spec: Dict[str, Any] = {"template": template,
                                "source": source if source is not None else self.source}
        def count(blocks):
            out: Dict[str, int] = {}
            for b in blocks:
                out[b["name"]] = out.get(b["name"], 0) + 1
            return out
        n_base, n_mine = count(base), count(mine)
        # A name whose block count differs from the template (more or fewer vein
        # classes, ...) cannot be patched block by block: remove it and add all.
        replaced = {n for n in n_base if n_mine.get(n, 0) not in (0, n_base[n])}
        removed = sorted(n for n in n_base if n_mine.get(n, 0) == 0 or n in replaced)
        ref_blocks = _keyed_blocks([b for b in base if b["name"] not in replaced])
        changed: Dict[str, Any] = {}
        added: List[Dict[str, Any]] = []
        for key, block in _keyed_blocks(mine).items():
            ref = ref_blocks.get(key)
            if ref is None:
                added.append(_plain(block))
                continue
            diff = {k: _plain(v) for k, v in block.items()
                    if k != "name" and _plain(v) != _plain(ref.get(k))}
            if diff:
                changed[key] = diff
        if changed:
            spec["set"] = changed
        if added:
            spec["add"] = added
        if removed:
            spec["remove"] = removed
        with open(path, "w") as f:
            yaml.safe_dump(spec, f, sort_keys=False, default_flow_style=None, width=100)

    @classmethod
    def for_root(cls) -> "OrganInputData":
        """Return OrganInputData pre-loaded with default root anatomy parameters."""
        return cls(params=[
            PlantTypeParams(),
            SteleParams(),
            RootXylemParams(),
            RootPhloemParams(),
            InterCellularSpacesParams(),
            AerenchymaParams(),
            EpidermisParams(),
            ExodermisParams(),
            CortexParams(),
            EndodermisParams(),
            PericycleParams(),
        ])
    
    @classmethod
    def for_dicot_root(cls) -> "OrganInputData":
        """Return OrganInputData pre-loaded with default dicot root anatomy parameters.

        Secondary growth is disabled by default (DicotSecondaryGrowthParams value=False).
        To enable it, call ``data.set_value("secondary_growth", "value", True)`` and
        increase the stele thickness (SteleDicotParams.thickness >= 1.0 is recommended
        so that the secondary cambium fits within the stele boundary).
        """
        data = cls(params=[
            PlantTypeParams(value=2),
            SteleDicotParams(),
            DicotXylemParams(),
            DicotPhloemParams(),
            DicotCambiumParams(),
            DicotSecondaryGrowthParams(value=False),
            DicotSecondaryXylemParams(),
            SecondaryCambiumParams(),
            DicotSecondaryPhloemParams(),
            InterCellularSpacesParams(),
            AerenchymaParams(),
            EpidermisParams(),
            ExodermisParams(),
            CortexParams(),
            EndodermisParams(),
            PericycleParams(),
        ])

        return data
    
    @classmethod
    def for_woody_dicot(cls) -> "OrganInputData":
        """Return OrganInputData pre-loaded with default dicot root anatomy parameters.

        Secondary growth is disabled by default (DicotSecondaryGrowthParams value=False).
        To enable it, call ``data.set_value("secondary_growth", "value", True)`` and
        increase the stele thickness (SteleDicotParams.thickness >= 1.0 is recommended
        so that the secondary cambium fits within the stele boundary).
        """
        data = cls(params=[
            PlantTypeParams(value=2),
            SteleDicotParams(),
            DicotXylemParams(),
            DicotPhloemParams(),
            DicotCambiumParams(),
            DicotSecondaryGrowthParams(value=False),
            DicotSecondaryXylemParams(),
            SecondaryCambiumParams(),
            DicotSecondaryPhloemParams(),
            PhellemParams(),
            PhellogenParams(),
            PhellodermParams(),
            DicotMedullaryRaysParams(),
        ])

        data.set_value("secondary_growth", "value", True)
        data.set_value("stele", "thickness", 1.2)

        return data

    @classmethod
    def for_dicot_secondary(cls) -> "OrganInputData":
        """Dicot root preset with secondary growth enabled (single growth ring).

        Convenience over :meth:`for_dicot_root` - the schema is unchanged; this
        bundles the ``set_value`` calls that make secondary growth fit and look
        sensible (the growth *case* is a choice of values, not a new param set).
        """
        data = cls.for_dicot_root()
        data.set_value("secondary_growth", "value", True)

        return data

    @classmethod
    def for_monocot_stem(cls) -> "OrganInputData":
        """Monocot stem preset (atactostele).

        Ground tissue (``pith``) with an epidermis + narrow cortex; the vascular
        bundles are scattered *through* the ground tissue with no cambium.  The
        scattered-bundle placement is built by ``MonocotStemAnatomy``.
        """
        return cls(params=[
            PlantTypeParams(value=1, organ="stem"),
            PithParams(),
            RootXylemParams(),
            # Stem-bundle sieve elements are small (the root default 0.025 is a
            # metaxylem-scale vessel); keep them well under the metaxylem eyes.
            RootPhloemParams(sieve_diameter=0.008, sieve_diameter_sd=0.001),
            VascularBundleParams(
                bundle_type="collateral", has_cambium=False,
                xylem_layout="face", lacuna=True,
                sheath="both", n_bundles=15,
                width=0.11, height=0.17,
            ),
            SclerenchymaParams(),
            InterCellularSpacesParams(tissue=["cortex"], smoothness=0.05),
            AerenchymaParams(tissue="cortex", aerenchyma_proportion=0.0),
            EpidermisParams(),
            CortexParams(n_layers=5),
        ])

    @classmethod
    def for_dicot_stem(cls) -> "OrganInputData":
        """Dicot stem preset (eustele).

        A central pith ringed by discrete collateral vascular bundles (xylem
        inner / phloem outer / cambium between), then cortex + epidermis.  The
        bundle-ring placement is built by ``DicotStemAnatomy``.
        """
        return cls(params=[
            PlantTypeParams(value=2, organ="stem"),
            PithParams(),
            # Stem-bundle vessels are smaller than the root star-xylem defaults so
            # several graded vessels fit in each bundle (big near the cambium).
            DicotXylemParams(vessel_diameter=0.045, vessel_diameter_min=0.012,
                             vessel_diameter_sd=0.004, gradient_inflection=0.5),
            DicotPhloemParams(),
            DicotCambiumParams(),
            # Primary growth by default: fascicular cambium only. Flip
            # secondary_growth.value True for the full secondary growth (a closed
            # secondary cambium ring producing secondary xylem inward + secondary
            # phloem outward, with parenchyma rays between the bundle positions).
            DicotSecondaryGrowthParams(value=False),
            # Radius-described (like the root): the secondary cambium sits at
            # radius_valley_side mm from the centre; the secondary-xylem annulus is
            # [primary-ring radius (pith thickness/2 = 0.4) .. 0.75], so the stem
            # grows outward by 0.35 mm + the secondary phloem.
            SecondaryCambiumParams(shape="circle", n_layers=2, radius_valley_side=0.75),
            # Stem secondary xylem/phloem reuse the root's param sets, tuned smaller
            # for a stem (used only when secondary_growth.value is True).
            DicotSecondaryXylemParams(
                vessel_sector_fraction=0.85, flare_angle=30.0, n_rings=3,
                vessel_diameter=0.04, vessel_diameter_min=0.012,
                vessel_diameter_sd=0.004, vessel_fraction=0.1,
                cell_diameter=0.01, cell_width=0.01,
                parenchyma_diameter=0.01, parenchyma_width=0.01,
            ),
            # Secondary-xylem medullary rays (radial parenchyma files cutting the
            # xylem sectors); density can grow outward via ray_rate.
            DicotMedullaryRaysParams(
                n_rays=16, base_width=0.01, cell_diameter=0.01,
                cell_width=0.01, allow_non_vascular=False,
            ),
            DicotSecondaryPhloemParams(
                thickness=0.08, top_width=0.04, alive_thickness=0.05,
                sieve_diameter=0.014, sieve_diameter_min=0.008,
                companion_cell_diameter=0.006, companion_cell_width=0.006,
                parenchyma_diameter=0.01, parenchyma_width=0.01,
            ),
            VascularBundleParams(
                bundle_type="collateral", has_cambium=True,
                xylem_layout="files", sheath="none", n_bundles=8,
                width=0.13, height=0.2, prop_vessel=0.7,
                ring_shape="circle",
            ),
            InterCellularSpacesParams(tissue=["cortex"], smoothness=0.05),
            AerenchymaParams(tissue="cortex", aerenchyma_proportion=0.0),
            EpidermisParams(),
            CortexParams(n_layers=3),
        ])

    @classmethod
    def for_dicot_stem_continuous(cls) -> "OrganInputData":
        """Dicot stem preset with a continuous (non-fascicular) vascular cylinder.

        The same pith / cortex / epidermis as :meth:`for_dicot_stem`, but the
        discrete bundle ring is replaced by an uninterrupted cylinder of xylem
        (endarch) / cambium / phloem, built by ``ContinuousDicotStemAnatomy`` from
        the ``vascular_cylinder`` spec.  The ``vascular_bundle`` spec is still
        present - its ``arrangement="continuous"`` is what selects the cylinder -
        but its bundle-ring fields are ignored.  Set ``vascular_cylinder.xylem_layout``
        to ``"files"`` to force the xylem vessels into radial files (lines).
        """
        return cls(params=[
            PlantTypeParams(value=2, organ="stem"),
            PithParams(),
            DicotXylemParams(vessel_diameter=0.045, vessel_diameter_min=0.012,
                             vessel_diameter_sd=0.004, gradient_inflection=0.5),
            DicotPhloemParams(),
            DicotCambiumParams(),
            DicotSecondaryGrowthParams(value=False),
            VascularBundleParams(arrangement="continuous"),
            VascularCylinderParams(
                xylem_thickness=0.13, phloem_thickness=0.055,
                ring_shape="circle", xylem_layout="packed", prop_vessel=0.6,
            ),
            InterCellularSpacesParams(tissue=["cortex"], smoothness=0.05),
            AerenchymaParams(tissue="cortex", aerenchyma_proportion=0.0),
            EpidermisParams(),
            CortexParams(n_layers=3),
        ])

    @classmethod
    def for_needle(cls) -> "OrganInputData":
        """Return OrganInputData pre-loaded with default needle anatomy parameters."""
        return cls(params=[
            NeedlePlantTypeParams(),
            CentralCylinderParams(),
            TransfusionTissueParams(),
            XylemParams(),
            PhloemParams(),
            CambiumParams(),
            StrasburgerCellsParams(),
            ResinDuctParams(),
            NeedleInterCellularSpacesParams(),
            NeedleAerenchymaParams(),
            StomataParams(),
            NeedleEndodermisParams(),
            MesophyllParams(),
            HypodermisParams(),
            NeedleEpidermisParams(),
        ])

    @classmethod
    def for_monocot_leaf(cls) -> "OrganInputData":
        """Monocot leaf preset: spongy / palisade / spongy mesophyll, an even row of
        transverse 'face' veins (xylem adaxial), amphistomatous.  Built by
        ``MonocotLeafAnatomy`` (via ``LeafAnatomy``)."""
        return cls(params=default_monocot_leaf_params())

    @classmethod
    def for_dicot_leaf(cls) -> "OrganInputData":
        """Dicot leaf preset: dorsiventral palisade (adaxial) / spongy (abaxial), a
        central midrib + scattered minor collateral veins, stomata denser abaxial.
        Built by ``DicotLeafAnatomy`` (via ``LeafAnatomy``)."""
        return cls(params=default_dicot_leaf_params())

    @classmethod
    def for_layer(cls) -> "OrganInputData":
        """Return OrganInputData pre-loaded with default layer parameters."""
        return cls(params=[LayerDefaultParams()])

    # ------------------------------------------------------------------
    # Validation summary  (this gives a human-readable report for dict-based params)
    # ------------------------------------------------------------------

    def validate_params(self) -> List[str]:
        """
        For raw-dict params (e.g. from XML), there is no automatic range check.
        This method returns a list of warnings for any non-Pydantic entries.
        Pydantic-backed entries are always valid by construction.
        """
        warnings = []
        for p in self.params:
            if isinstance(p, dict):
                warnings.append(
                    f"[{p.get('name', '?')}] is a raw dict - no range validation applied."
                )
        return warnings


# ===========================================================================
# Completing plain-dict input
# ===========================================================================
# A preset holds full models.  Input given as plain dicts (``from_xml``,
# ``from_dict_list``, a list passed to an organ) may leave fields out; each
# organ fills them here from the same models, so every input gets the same
# defaults.  A block that is absent stays absent (that is how a tissue is left
# out); only the missing fields of a present block are filled.

# (organ, planttype) -> the presets whose blocks define that organ's models.
_ORGAN_PRESETS: Dict[Tuple[str, int], Tuple[str, ...]] = {
    ("root", 1): ("for_root",),
    ("root", 2): ("for_dicot_root", "for_woody_dicot", "for_dicot_secondary"),
    ("stem", 1): ("for_monocot_stem",),
    ("stem", 2): ("for_dicot_stem", "for_dicot_stem_continuous"),
    # the monocot leaf also takes the dicot leaf models for blocks it does not carry
    # (e.g. inter_cellular_spaces); its own models come first
    ("leaf", 1): ("for_monocot_leaf", "for_dicot_leaf"),
    ("leaf", 2): ("for_dicot_leaf",),
    ("needle", 3): ("for_needle",),
}

_BLOCK_MODELS_CACHE: Dict[Tuple[str, int], Dict[str, type]] = {}


def _unique_block_models() -> Dict[str, type]:
    """Block name -> model, for the names that only one model in this module uses."""
    by_name: Dict[str, List[type]] = {}
    for obj in list(globals().values()):
        if (isinstance(obj, type) and issubclass(obj, BaseParams) and obj is not BaseParams
                and "name" in obj.model_fields):
            by_name.setdefault(obj.model_fields["name"].default, []).append(obj)
    return {name: classes[0] for name, classes in by_name.items() if len(set(classes)) == 1}


def organ_block_models(organ: str, planttype: int) -> Dict[str, type]:
    """Block name -> parameter model for one organ: the models of its presets,
    then any model whose block name is unique in this module (optional tissues
    no preset carries, e.g. ``base_shape``)."""
    key = (organ, int(planttype))
    if key not in _BLOCK_MODELS_CACHE:
        models: Dict[str, type] = {}
        for preset in _ORGAN_PRESETS.get(key, ()):
            for p in getattr(OrganInputData, preset)().params:
                if isinstance(p, BaseModel):
                    models.setdefault(p.name, type(p))
        for name, cls in _unique_block_models().items():
            models.setdefault(name, cls)
        _BLOCK_MODELS_CACHE[key] = models
    return _BLOCK_MODELS_CACHE[key]


def complete_params(params: List[Dict[str, Any]], organ: str, planttype: int) -> List[Dict[str, Any]]:
    """Each block of ``params`` with its missing fields taken from the organ's model.

    A block that already has every field (anything built from a preset) is
    returned as is; a block with no known model is left untouched.
    """
    models = organ_block_models(organ, planttype)
    out = []
    for p in params:
        name = new_block_name(p.get("name"))
        if name != p.get("name"):
            p = {**p, "name": name}
        cls = models.get(name)
        if cls is not None:
            p = rename_old_fields(cls.__name__, p)
        if cls is not None and any(k not in p for k in cls.model_fields):
            p = {**cls().model_dump(), **p}
        out.append(p)
    return out


def planttype_of(params: List[Dict[str, Any]], default: int) -> int:
    """The ``value`` of the planttype block, or ``default``."""
    pt = next((p for p in params if p.get("name") == "planttype"), {})
    return int(pt.get("value", default))


# ===========================================================================
# Primary parameters per organ
# ===========================================================================
# The fields to look at first to describe an organ (``describe()`` shows only
# these by default).  A label only: every other field keeps its default and can
# still be set.  On top of these lists, every layer block (a block with an
# ``order``) has its ``cell_diameter`` primary.

PRIMARY_FIELDS: Dict[Tuple[str, int], Dict[str, Tuple[str, ...]]] = {
    ("root", 1): {
        "stele": ("thickness", "cell_diameter"),
        "xylem": ("n_metaxylem", "vessel_diameter", "n_protoxylem", "protoxylem_diameter"),
        "phloem": ("sieve_diameter",),
        "cortex": ("n_layers",),
        "aerenchyma": ("aerenchyma_proportion",),
        "inter_cellular_spaces": ("smoothness",),
    },
    ("root", 2): {
        "stele": ("thickness", "cell_diameter"),
        "xylem": ("n_xylem_poles", "radius_peak_side", "vessel_diameter"),
        "phloem": ("sieve_diameter",),
        "cambium": ("n_layers",),
        "secondary_growth": ("value",),
        "secondary_cambium": ("radius_valley_side",),
        "secondary_xylem": ("vessel_diameter",),
        "secondary_phloem": ("thickness",),
        "medullary_rays": ("n_rays",),
        "cortex": ("n_layers",),
        "aerenchyma": ("aerenchyma_proportion",),
        "inter_cellular_spaces": ("smoothness",),
    },
    ("stem", 1): {
        "pith": ("thickness", "cell_diameter", "cavity_radius"),
        "vascular_bundle": ("n_bundles", "width", "height", "placement", "n_metaxylem"),
        "xylem": ("vessel_diameter",),
        "phloem": ("sieve_diameter",),
        "sclerenchyma": ("n_layers",),
        "cortex": ("n_layers",),
        "aerenchyma": ("aerenchyma_proportion",),
        "inter_cellular_spaces": ("smoothness",),
    },
    ("stem", 2): {
        "pith": ("thickness", "cell_diameter"),
        "vascular_bundle": ("n_bundles", "width", "height", "bundle_type"),
        "xylem": ("vessel_diameter",),
        "phloem": ("sieve_diameter",),
        "cambium": ("n_layers",),
        "secondary_growth": ("value",),
        "secondary_cambium": ("radius_valley_side",),
        "secondary_xylem": ("vessel_diameter",),
        "secondary_phloem": ("thickness",),
        "medullary_rays": ("n_rays",),
        "cortex": ("n_layers",),
        "aerenchyma": ("aerenchyma_proportion",),
        "inter_cellular_spaces": ("smoothness",),
    },
    ("leaf", 1): {
        "planttype": ("width", "thickness"),
        "mesophyll": ("cell_diameter",),
        "vascular_bundle": ("n_bundles", "width", "height"),
        "xylem": ("vessel_diameter",),
        "phloem": ("sieve_diameter",),
        "inter_bundle_aerenchyma": ("width",),
        "inter_cellular_spaces": ("smoothness",),
        "stomata": ("n_adaxial", "n_abaxial"),
    },
    ("leaf", 2): {
        "planttype": ("width", "thickness"),
        "palisade": ("cell_diameter", "n_layers"),
        "spongy": ("cell_diameter",),
        "vascular_bundle": ("n_bundles", "width", "height"),
        "xylem": ("vessel_diameter",),
        "phloem": ("sieve_diameter",),
        "inter_cellular_spaces": ("smoothness",),
        "stomata": ("n_adaxial", "n_abaxial"),
    },
    ("needle", 3): {
        "planttype": ("width", "thickness"),
        "central_cylinder": ("layer_thickness", "layer_length", "vascular_width", "vascular_height"),
        "xylem": ("n_files", "cell_diameter"),
        "phloem": ("n_files",),
        "transfusion_tissue": ("n_layers",),
        "resin_duct": ("n_files", "diameter"),
        "mesophyll": ("n_layers",),
        "aerenchyma": ("aerenchyma_proportion",),
        "inter_cellular_spaces": ("smoothness",),
    },
}

# Blocks that only act under secondary growth (hidden by describe() when it is off).
SECONDARY_BLOCKS = ("secondary_cambium", "secondary_xylem", "secondary_phloem", "medullary_rays")


def organ_of(params: List[Dict[str, Any]]) -> Optional[Tuple[str, int]]:
    """``(organ, planttype)`` from the planttype block, or None when it does not say."""
    pt = next((p for p in params if p.get("name") == "planttype"), None)
    if pt is None:
        return None
    value = int(pt.get("value", 1))
    organ = pt.get("organ") or ("needle" if value == 3 else "root")
    return (organ, value) if (organ, value) in PRIMARY_FIELDS else None


def primary_fields(organ: Tuple[str, int], name: str, block: Any) -> set:
    """The primary fields of the block ``name`` of ``organ`` (see ``PRIMARY_FIELDS``)."""
    fields = set(PRIMARY_FIELDS[organ].get(name, ()))
    values = block.model_dump() if isinstance(block, BaseModel) else dict(block)
    if "order" in values:                   # a layer: its cell diameter is primary
        fields.add("cell_diameter")
    return fields


# ===========================================================================
# Parameter files
# ===========================================================================

# The organ templates a parameter file can start from: file name -> preset.
TEMPLATES: Dict[str, str] = {
    "root_monocot": "for_root",
    "root_dicot": "for_dicot_root",
    "root_woody": "for_woody_dicot",
    "root_dicot_secondary": "for_dicot_secondary",
    "stem_monocot": "for_monocot_stem",
    "stem_dicot": "for_dicot_stem",
    "stem_dicot_continuous": "for_dicot_stem_continuous",
    "leaf_monocot": "for_monocot_leaf",
    "leaf_dicot": "for_dicot_leaf",
    "needle": "for_needle",
}


def _block_key(key: str) -> Tuple[str, int]:
    """``"name"`` -> ("name", 0); ``"name[2]"`` -> ("name", 2)."""
    m = re.fullmatch(r"(.+?)\[(\d+)\]", key)
    return (m.group(1), int(m.group(2))) if m else (key, 0)


def _keyed_blocks(blocks: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Blocks by file key: the name, or ``name[i]`` from the second of a name on."""
    out: Dict[str, Dict[str, Any]] = {}
    seen: Dict[str, int] = {}
    for b in blocks:
        i = seen.get(b["name"], 0)
        seen[b["name"]] = i + 1
        out[b["name"] if i == 0 else f"{b['name']}[{i}]"] = b
    return out


def _plain(value: Any) -> Any:
    """A value as YAML can write it (tuples -> lists, models -> dicts)."""
    if isinstance(value, BaseModel):
        value = value.model_dump()
    return json.loads(json.dumps(value, default=lambda o: o.model_dump() if isinstance(o, BaseModel) else list(o)))
