"""The bundle builder keeps its defaults in one place.

``vascular_bundle.py`` reads its spec dicts (``bp``, ``xylem``, ``phloem``,
``cambium``) as ``spec["key"]`` after filling them from the ``BUNDLE_*_DEFAULTS``
tables.  A leaf vein spec declares only part of the bundle keys, so for a leaf
these tables are the real defaults of the bundle internals.
"""

import ast
import inspect

import numpy as np

from openalea.granap import vascular_bundle as vb
from openalea.granap.cell_manager import CellManager
from openalea.granap.input_data import LeafVascularBundleParams, VascularBundleParams

SPECS = ("bp", "xylem", "phloem", "cambium")


def _literal_fallbacks():
    """``spec.get("key", <literal>)`` calls left in the module."""
    found = []
    for node in ast.walk(ast.parse(inspect.getsource(vb))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
                and node.func.value.id in SPECS and len(node.args) == 2):
            try:
                ast.literal_eval(node.args[1])
            except ValueError:
                continue          # a computed default (depends on another value): allowed
            found.append(f"line {node.lineno}: {ast.unparse(node)}")
    return found


def test_no_literal_fallback_in_bundle_builder():
    assert _literal_fallbacks() == [], "write the default in a BUNDLE_*_DEFAULTS table instead"


def test_stem_spec_carries_every_table_key():
    """A stem bundle never uses the table: its model declares every key but the
    ``arc_*`` ones, which only the leaf arc vein (``build_arc_bundle``) reads."""
    missing = set(vb.BUNDLE_SPEC_DEFAULTS) - set(VascularBundleParams.model_fields)
    assert all(k.startswith("arc_") for k in missing)
    assert missing <= set(LeafVascularBundleParams.model_fields)


def test_leaf_spec_relies_on_the_table():
    """The keys a leaf vein does not declare are exactly the ones the table supplies."""
    leaf = set(LeafVascularBundleParams.model_fields)
    from_table = set(vb.BUNDLE_SPEC_DEFAULTS) - leaf
    assert {"parenchyma_diameter", "sheath_thickness", "prop_sieve", "xylem_fraction"} <= from_table


def test_build_bundle_from_a_minimal_spec():
    """A raw spec with only the envelope size builds (all other keys from the tables)."""
    res = vb.build_bundle(CellManager(), np.random.default_rng(0), 0.0, 0.0, np.pi / 2,
                          {"width": 0.12, "height": 0.16}, {}, {}, {})
    assert res.envelope is not None and res.envelope.area > 0


def test_fill_does_not_mutate_the_spec():
    spec = {"width": 0.12, "height": 0.16}
    vb.bundle_layout(spec)
    assert spec == {"width": 0.12, "height": 0.16}
