"""Parameter files: a template plus the values that differ (OrganInputData.from_file / to_file)."""

import pytest

from openalea.granap.input_data import OrganInputData, TEMPLATES, _plain


def _same(a, b):
    return _plain(a.to_dict_list()) == _plain(b.to_dict_list())


def test_every_template_names_a_preset():
    for template, preset in TEMPLATES.items():
        assert callable(getattr(OrganInputData, preset)), template


def test_unchanged_template_writes_an_empty_file_and_reads_back(tmp_path):
    path = tmp_path / "root.yaml"
    OrganInputData.for_root().to_file(path, template="root_monocot", source="test")
    text = path.read_text()
    assert "set:" not in text and "add:" not in text and "remove:" not in text
    back = OrganInputData.from_file(path)
    assert back.source == "test"
    assert _same(back, OrganInputData.for_root())


def test_round_trip_with_set_add_remove(tmp_path):
    data = OrganInputData.for_root()
    data.set_values("stele", thickness=0.3, cell_diameter=0.006)
    data.set_value("cortex", "n_layers", 2)
    data.params.append({"name": "inner_cortex", "cell_diameter": 0.022, "cell_width": 0.026,
                        "n_layers": 1, "shift": 0.5, "order": 3.5})
    data.remove_param("aerenchyma")
    path = tmp_path / "sample.yaml"
    data.to_file(path, template="root_monocot")
    text = path.read_text()
    assert "thickness: 0.3" in text and "inner_cortex" in text and "aerenchyma" in text
    assert _same(OrganInputData.from_file(path), data)


def test_repeated_blocks_are_addressed_by_index(tmp_path):
    data = OrganInputData.for_dicot_leaf()          # two vascular_bundle (vein classes)
    data.set_value("vascular_bundle", "n_bundles", 9, index=1)
    path = tmp_path / "leaf.yaml"
    data.to_file(path, template="leaf_dicot")
    assert "vascular_bundle[1]" in path.read_text()
    assert _same(OrganInputData.from_file(path), data)


def test_changed_block_count_is_written_as_remove_and_add(tmp_path):
    data = OrganInputData.for_dicot_leaf()
    first = [p for p in data.params if p.name == "vascular_bundle"][0]
    data.params = [p for p in data.params if p.name != "vascular_bundle"] + [first]
    path = tmp_path / "leaf.yaml"
    data.to_file(path, template="leaf_dicot")
    back = OrganInputData.from_file(path)
    assert [p["name"] for p in back.to_dict_list()].count("vascular_bundle") == 1


def test_unknown_field_is_an_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("template: root_monocot\nset:\n  cortex: {n_layer: 3}\n")
    with pytest.raises(AttributeError, match="n_layer"):
        OrganInputData.from_file(path)


def test_unknown_template_or_key_is_an_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("template: root\n")
    with pytest.raises(ValueError, match="unknown template"):
        OrganInputData.from_file(path)
    path.write_text("template: root_monocot\nchange: {}\n")
    with pytest.raises(ValueError, match="unknown keys"):
        OrganInputData.from_file(path)
