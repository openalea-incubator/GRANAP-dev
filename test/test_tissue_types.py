"""The tissue table (tissue_types.py) knows every tissue the package makes,
and holds the values of the tables it will replace (step 1 of
doc/TISSUE_REGISTRY_PLAN.md)."""

import ast
import glob
import logging
import os

import pytest

from openalea.granap import tissue_types as tt
from openalea.granap.anatomy_writer import DEFAULT_CELL_WALL_THICKNESS
from openalea.granap.input_data import OrganInputData
from openalea.granap.organ_class import Organ

SRC = os.path.join(os.path.dirname(tt.__file__))


def _writer_cell_groups():
    """The ``cellgroups`` dict local to ``AnatomyWriter.write_to_xml``."""
    tree = ast.parse(open(os.path.join(SRC, "anatomy_writer.py")).read())
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and getattr(node.targets[0], "id", None) == "cellgroups"):
            return ast.literal_eval(node.value)
    raise AssertionError("cellgroups not found in anatomy_writer.py")


def _recipe_tags():
    """Every string literal given as ``produces=`` in the package."""
    tags = set()
    for path in glob.glob(os.path.join(SRC, "*.py")):
        for node in ast.walk(ast.parse(open(path).read())):
            if isinstance(node, ast.keyword) and node.arg == "produces":
                tags.update(c.value for c in ast.walk(node.value)
                            if isinstance(c, ast.Constant) and isinstance(c.value, str))
    return tags


def test_table_is_well_formed():
    for name, t in tt.TISSUES.items():
        assert t.name == name
        assert t.role in tt.ROLES, name
        assert t.axial in tt.AXIAL_RULES, name
        assert t.mecha_group is None or isinstance(t.mecha_group, int), name
        assert t.wall_thickness is None or t.wall_thickness > 0, name
        for alias in t.aliases:
            assert alias not in tt.TISSUES, alias


def test_lookup():
    assert tt.tissue("sieve element").role == "phloem_conduit"
    assert tt.has_role("pore", "air")
    assert not tt.has_role("cortex", "air")
    assert "metaxylem" in tt.names_with_role("xylem_conduit")
    assert not tt.is_known("no such tissue")
    with pytest.raises(KeyError, match="no such tissue"):
        tt.tissue("no such tissue")
    with pytest.raises(ValueError):
        tt.has_role("cortex", "no such role")


def test_mecha_groups_are_the_xml_writer_groups():
    groups = _writer_cell_groups()
    for name, group in groups.items():
        assert tt.tissue(name).mecha_group == group, name
    for name, t in tt.TISSUES.items():
        if name not in groups:
            assert t.mecha_group is None, name


def test_wall_thickness_is_the_writer_table():
    for name, value in DEFAULT_CELL_WALL_THICKNESS.items():
        if name == "outerwall":        # a kind of wall, not a tissue
            continue
        assert tt.tissue(name).wall_thickness == value, name
    for name, t in tt.TISSUES.items():
        if name not in DEFAULT_CELL_WALL_THICKNESS:
            assert t.wall_thickness is None, name


def test_every_recipe_tag_is_known():
    unknown = sorted(t for t in _recipe_tags() if not tt.is_known(t))
    assert not unknown, unknown


PRESETS = ["for_root", "for_dicot_root", "for_woody_dicot", "for_monocot_stem",
           "for_dicot_stem", "for_dicot_stem_continuous", "for_needle",
           "for_monocot_leaf", "for_dicot_leaf"]


@pytest.mark.parametrize("preset", PRESETS)
def test_every_type_a_preset_makes_is_known(preset):
    logging.disable(logging.WARNING)
    try:
        organ = Organ.create_from_input(getattr(OrganInputData, preset)())
        types = set(organ.generate_cells()["type"])
    finally:
        logging.disable(logging.NOTSET)
    unknown = sorted(t for t in types if not tt.is_known(t))
    assert not unknown, unknown
