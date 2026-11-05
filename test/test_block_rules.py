"""What a missing parameter block means (doc/PARAMETER_AUDIT.md, step 1).

* tissue block absent   -> the tissue is not built;
* setting block absent  -> the model defaults (e.g. no ``base_shape`` = a circle);
* required block absent -> a clear error naming the block.
"""

import warnings

import pytest

from openalea.granap.input_data import OrganInputData
from builders import without_air_spaces
from openalea.granap.organ_class import Organ

warnings.filterwarnings("ignore")


def _types(data):
    organ = Organ.create_from_input(data)
    organ.generate_cells()
    return {c.type for c in organ.all_cells.cells if c.polygon is not None}


def test_monocot_root_without_phloem_has_no_phloem():
    types = _types(without_air_spaces(OrganInputData.for_root()).remove_param("phloem"))
    assert "phloem" not in types
    assert "protoxylem" in types


def test_monocot_root_without_xylem_has_no_vascular_tissue():
    types = _types(without_air_spaces(OrganInputData.for_root()).remove_param("xylem"))
    assert not types & {"xylem", "metaxylem", "protoxylem", "phloem"}


def test_dicot_root_without_cambium_has_no_cambium():
    types = _types(without_air_spaces(OrganInputData.for_dicot_root()).remove_param("cambium"))
    assert "cambium" not in types
    assert "xylem" in types


def test_stem_without_xylem_block_has_bundles_without_xylem():
    types = _types(OrganInputData.for_monocot_stem().remove_param("xylem"))
    assert "xylem" not in types
    assert "sieve element" in types


def test_no_secondary_growth_block_means_primary_growth():
    """The model default of the switch is True, but a missing block means off."""
    types = _types(without_air_spaces(OrganInputData.for_dicot_secondary()).remove_param("secondary_growth"))
    assert "companion_cell" not in types and "medullar_ray" not in types


def test_missing_required_block_is_a_clear_error():
    with pytest.raises(ValueError, match="'stele'"):
        _types(without_air_spaces(OrganInputData.for_root()).remove_param("stele"))


def test_secondary_growth_needs_its_cambium():
    data = without_air_spaces(OrganInputData.for_dicot_root()).set_value("secondary_growth", "value", True)
    with pytest.raises(ValueError, match="'secondary_cambium'"):
        Organ.create_from_input(data.remove_param("secondary_cambium"))


def test_missing_setting_block_takes_the_model_defaults():
    """No base_shape block = an explicit default base_shape block."""
    from openalea.granap.input_data import BaseShapeParams
    a = Organ.create_from_input(without_air_spaces(OrganInputData.for_root())).generate_base_shape()
    data = without_air_spaces(OrganInputData.for_root())
    data.params.append(BaseShapeParams())
    b = Organ.create_from_input(data).generate_base_shape()
    assert a.equals(b)
