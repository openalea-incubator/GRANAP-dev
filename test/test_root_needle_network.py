"""Tests for organ construction from XML / param-list input.

Visual network gallery lives in ``example/root_needle_network_gallery.py``.
"""

import os
import sys

sys.path.append(os.path.abspath('..'))

from openalea.granap.input_data import OrganInputData
from openalea.granap.organ_class import Organ


def test_root_from_xml_has_expected_vasculature():
    """A monocot root loaded from XML has 3 metaxylem cells and no air spaces."""
    input_data_root = OrganInputData.from_xml("inputs/root_monocot_simpl.xml")
    root_sim = Organ.create_from_input(input_data_root)
    root_sim.export_to_adjencymatrix()  # builds graph + ensures cells

    n_xylem = len([c for c in root_sim.all_cells.cells if c.type == "metaxylem"])
    n_airspace = len([c for c in root_sim.all_cells.cells if c.type == "air space"])
    assert n_xylem == 3
    assert n_airspace == 0


def test_xml_max_size_sets_the_metaxylem_diameter(tmp_path):
    """GRANAR's xylem max_size is the metaxylem diameter (it used to be dropped)."""
    with open("inputs/root_monocot_simpl.xml") as f:
        text = f.read().replace('max_size="0.06"', 'max_size="0.09"')
    path = tmp_path / "root.xml"
    path.write_text(text)
    blocks = {p["name"]: p for p in OrganInputData.from_xml(str(path)).to_dict_list()}
    assert blocks["xylem"]["vessel_diameter"] == 0.09
    assert blocks["xylem"]["protoxylem_diameter"] == 0.01
    assert "cell_diameter" not in blocks["xylem"]
    assert "xylem_diameter" not in blocks["stele"]


def test_needle_from_param_list_builds():
    """A needle built from a raw param list constructs and produces cells."""
    from inputs.param_pinus import params_pinaster

    input_data_needle = OrganInputData.from_dict_list(params_pinaster)
    needle_sim = Organ.create_from_input(input_data_needle)
    needle_sim.export_to_adjencymatrix()
    assert len(needle_sim.all_cells.cells) > 0
