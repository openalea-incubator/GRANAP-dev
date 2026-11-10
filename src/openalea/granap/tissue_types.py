"""What each tissue is: one table for the whole package.

A cell's ``type`` is a tag such as ``"sieve element"``. This module says what
the tag means: its role (conduit, lacuna, barrier, ...), its MECHA cell group, how
it extends along the axis in 3D, and its wall thickness. Code that has to
decide something from a cell type asks this table instead of comparing strings
or keeping its own list.

The values are the ones the package used before the table existed (step 1 of
``doc/TISSUE_REGISTRY_PLAN.md``):

- ``mecha_group``: the group the XML writer gives the type
  (``anatomy_writer.CELL_GROUPS``). ``None``: the XML gets group 0.
- ``wall_thickness`` (µm): the writer's wall thickness for the type
  (``anatomy_writer.DEFAULT_CELL_WALL_THICKNESS``). ``None``: the writer
  uses 1.
- ``axial``: ``"continuous"`` = one prism over the whole segment (the former
  ``generate_cell_3d.VESSEL_TYPES``), ``"stacked"`` = rows of cells. A
  default only: ``axial_heights`` in ``generate_cells_3d`` still gives any
  type an element length. Air is extruded according to ``aerenchyma_mode``.

The 3D extrusion and the XML writer read the table. Some values are known to
be wrong (section 3 of the plan); they are fixed in step 4, with their own
check of the MECHA results.
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Tuple

#: The roles a tissue can have. One per tissue.
ROLES: Tuple[str, ...] = (
    "dermal",            # epidermis, hypodermis, guard cells
    "barrier",           # hydraulic barrier layers: exodermis, endodermis
    "ground",            # parenchyma of any region
    "xylem_conduit",     # vessels and tracheids
    "phloem_conduit",    # sieve elements
    "phloem_companion",  # companion and Strasburger cells
    "meristem",          # cambium, phellogen
    "support",           # fibres, cork
    "secretory",         # ducts
    "lacuna",            # a space, not a living cell: air spaces, aerenchyma,
                         # stomatal pores. Says nothing of the content (air or
                         # water); MECHA sets that with kInterC.
)

#: How a tissue extends along the axis in a 3D segment.
AXIAL_RULES: Tuple[str, ...] = ("stacked", "continuous")


@dataclass(frozen=True)
class TissueType:
    """What a cell type is."""

    name: str
    role: str
    mecha_group: Optional[int] = None
    wall_thickness: Optional[float] = None
    axial: str = "stacked"
    aliases: Tuple[str, ...] = ()


def _t(name, role, group=None, wall=None, axial="stacked"):
    return TissueType(name=name, role=role, mecha_group=group,
                      wall_thickness=wall, axial=axial)


_BUILT_IN = (
    # dermal
    _t("epidermis", "dermal", 2, 2),
    _t("hypodermis", "dermal", None, 2),
    _t("guard cell", "dermal", None, 2),
    # barrier
    _t("exodermis", "barrier", 1, 2),
    _t("endodermis", "barrier", 3, 1.5),
    _t("passage_cell", "barrier", 3),
    # ground
    _t("cortex", "ground", 4, 1),
    _t("stele", "ground", 5, 1),
    _t("pericycle", "ground", 16, 1),
    _t("parenchyma", "ground", None, 1),
    _t("mesophyll", "ground", None, 1),
    _t("palisade", "ground"),
    _t("spongy", "ground"),
    _t("bundle sheath", "ground"),
    _t("medullar_ray", "ground"),
    _t("phelloderm", "ground"),
    # xylem
    _t("xylem", "xylem_conduit", 13, 1.5, "continuous"),
    _t("metaxylem", "xylem_conduit", 13, 2, "continuous"),
    _t("protoxylem", "xylem_conduit", 13, 1.5, "continuous"),
    _t("transfusion", "xylem_conduit"),
    # phloem
    _t("phloem", "phloem_conduit", 11, 1, "continuous"),
    _t("sieve element", "phloem_conduit", None, None, "continuous"),
    _t("sieve tube", "phloem_conduit", None, None, "continuous"),
    _t("companion cell", "phloem_companion", None, None, "continuous"),
    _t("companion_cell", "phloem_companion", 12, None, "continuous"),
    _t("Strasburger cell", "phloem_companion", None, 1),
    # meristem
    _t("cambium", "meristem", 11, 1),
    _t("phellogen", "meristem"),
    # support
    _t("sclerenchyma", "support", None, None, "continuous"),
    _t("phellem", "support"),
    # secretory
    _t("duct", "secretory", None, 5, "continuous"),
    _t("resin duct", "secretory", None, None, "continuous"),
    # lacuna
    _t("air space", "lacuna", 4, 0.001),
    _t("aerenchyma", "lacuna", 4, 0.001),
    _t("inter_cellular_space", "lacuna", 4),
    _t("pore", "lacuna", None, 0.001),
)

#: The built-in table, by canonical name.
TISSUES: Dict[str, TissueType] = {t.name: t for t in _BUILT_IN}

_ALIASES: Dict[str, str] = {a: t.name for t in _BUILT_IN for a in t.aliases}


def is_known(name: str) -> bool:
    """Is ``name`` a tissue of the table (or an alias of one)?"""
    return name in TISSUES or name in _ALIASES


def tissue(name: str) -> TissueType:
    """The tissue called ``name`` (an alias gives its canonical tissue).

    An unknown name is an error, so that a new tag cannot pass unnoticed.
    """
    try:
        return TISSUES[_ALIASES.get(name, name)]
    except KeyError:
        raise KeyError(
            f"unknown tissue {name!r}; add it to tissue_types.TISSUES"
        ) from None


def has_role(name: str, role: str) -> bool:
    """Does the tissue ``name`` have ``role``? Unknown names are an error."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    return tissue(name).role == role


def names_with_role(role: str) -> FrozenSet[str]:
    """Canonical names of every tissue with ``role``."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; one of {ROLES}")
    return frozenset(t.name for t in TISSUES.values() if t.role == role)
