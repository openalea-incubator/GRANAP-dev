# Parameter names: inventory (step 6, D)

Status: inventory only, 2026-11-04. Nothing is renamed yet. Each proposal below
needs a decision before any code changes.

Scope: the 60 parameter models of `input_data.py` (block name and fields), the
legacy GRANAR XML import (`from_xml`), and the internal names the organ code
uses after reading a block. Excluded on purpose: the `"Strasburger cells"` block
(a colleague's needle work, kept unchanged).

How a rename would work (for every item below): the new name becomes the field;
the old name stays accepted through one alias table read by the Pydantic model,
`set_value`, `from_file` and `from_xml`, with a deprecation warning. The organ
code reads only the new name. Old scripts, YAML files and GRANAR XML keep
working.

## 0. A bug found on the way

**The GRANAR XML metaxylem size is ignored.** `from_xml` renames the xylem
attributes in this order: `cell_diameter -> protoxylem_diameter`, then
`max_size -> cell_diameter`. But `RootXylemParams` has no `cell_diameter`; the
metaxylem size is `vessel_diameter`. The value also goes into the stele block as
`xylem_diameter` (`_XYLEM_TO_STELE`), which nothing reads.

Checked: `test/inputs/root_monocot_simpl.xml` with `max_size="0.09"` gives
`xylem.cell_diameter = 0.09`, `stele.xylem_diameter = 0.09`, and
`xylem.vessel_diameter = 0.06` (the default). The organ is built with 0.06. The
test file uses `max_size="0.06"`, equal to the default, so no test sees it.

Fix: map `max_size -> vessel_diameter`, and drop the stele merge (it writes 3
keys nobody reads). This changes results for any GRANAR XML whose `max_size` is
not 0.06, so it needs your approval. The same XML also carries `n_cells`, which
is kept as an unknown key and never read.

**Status (2026-11-04): fixed.** `max_size` now sets `xylem.vessel_diameter`
and the stele merge is gone. The only XML in the repository with `max_size`
uses 0.06, so every preset and input builds the same cells.
`test_xml_max_size_sets_the_metaxylem_diameter` covers it. `n_cells` is still
ignored.

## 1. Misleading names (the name says something else than the code does)

| Block / field | What it is | Proposal |
|---|---|---|
| root `xylem.n_vascular_bundles` | number of **metaxylem vessels** (default mode) | `n_metaxylem` (see 1a) |
| root `xylem.n_metaxylem` | metaxylem count, **arch mode only**; 0 = use `n_vascular_peak` | merge with the above (see 1a) |
| root/dicot `xylem.n_vascular_peak` | number of xylem **poles** (star arms) | `n_xylem_poles` |
| root `xylem.xylem_shape` | a layout mode (`default`, `arch`, `star`), not a shape | `xylem_layout` (the bundle and leaf blocks already use `xylem_layout`) |
| `secondary_xylem.prop_stele` | angular share of each valley taken by the vessel sector | `vessel_sector_fraction` |
| `secondary_xylem.prop_vessel_ring` | vessel area / sector area at which packing stops | `vessel_fraction` (same idea as `prop_vessel`, see 3) |
| `secondary_xylem.n_ring` | number of growth rings | `n_rings` |
| `medullar_rays.start_radius` (+ `_sd`) | a **fraction** of the annulus (0 to 1), not a radius | `start_fraction` (+ `_sd`) |
| `medullar_rays.n_medullar` | number of rays | `n_rays` |
| `medullar_rays.n_medullar_rate` | new rays per mm of radius (a rate, not a count) | `ray_rate` |
| `secondary_phloem.height` | radial thickness of a **band** | `thickness` (bands use `thickness` everywhere else) |
| dicot root `cambium.visible_distance` | max radius (mm) where the primary cambium is differentiated | `max_radius` |
| `secondary_phloem.alive_distance` | radial depth (mm) of living sieve elements from the cambium | `alive_thickness` |
| `transfusion_tissue.transfusion_type` | a **boolean** (differentiate tracheids or not) | `differentiate` |
| `transfusion_tissue.tracheids_diameter` | tracheid diameter | `tracheid_diameter` |
| `transfusion_tissue.transfusion_tracheids_ratio` | share of tracheids | `tracheid_fraction` |

**1a. The two metaxylem counts of the root.** In the default mode the count is
`n_vascular_bundles` (default 5); in the arch mode it is `n_metaxylem` (default
0, meaning "same as `n_vascular_peak`"). Merging them into one `n_metaxylem`
needs a rule for the arch default. Options: keep both with clear names
(`n_metaxylem` for the default mode, `n_arch_metaxylem` for the arch mode), or
one field where 0 keeps its arch meaning. To decide.

**1b. `n_files` means five different things:**

| Block | Meaning | Proposal |
|---|---|---|
| `aerenchyma` (root, needle) | number of radial lacuna files | keep `n_files` (it is a file) |
| `stomata` (needle) | number of stomata | `n_stomata` (the leaf uses `n_adaxial` / `n_abaxial`) |
| `resin_duct` (needle) | number of ducts | `n_ducts` |
| `phloem` (needle) | number of phloem bundles | `n_bundles` |
| `xylem` (needle) | number of vessels | `n_vessels` |

`n_files` comes from GRANAR, so the alias must stay for the XML.

## 2. One concept, two names

| Concept | Names in use | Proposal |
|---|---|---|
| metaxylem vessel diameter | `vessel_diameter` (root, dicot root, leaf bundle `xylem`), `metaxylem_diameter` (stem `vascular_bundle`) | `metaxylem_diameter` where a protoxylem size exists next to it (root `xylem`, stem bundle); keep `vessel_diameter` in `secondary_xylem` (there is no metaxylem there) |
| phloem cluster size | `cluster_width` / `cluster_height` (root and dicot `phloem`, leaf bundle phloem defaults), `phloem_width` / `phloem_height` (stem and leaf `vascular_bundle`) | inside a `phloem` block: `cluster_width` / `cluster_height`; inside a bundle block: `phloem_width` / `phloem_height`. Already consistent by block; **keep** |
| protoxylem cluster size | `protoxylem_cluster_width` / `_height` (root `xylem`), `protoxylem_width` / `_height` (bundle, leaf) | `protoxylem_width` / `protoxylem_height` |
| companion cell size | `companion_diameter` / `companion_width` (`secondary_phloem`), `companion_cell_diameter` / `companion_cell_width` (bundle, cylinder) | `companion_cell_diameter` / `companion_cell_width` |
| star arm count | `n_vascular_peak` (xylem), `n_peaks` (`base_shape`, `secondary_cambium`, bundle ring, cylinder) | `n_xylem_poles` for the xylem (biology), `n_peaks` for outlines (geometry) |
| superellipse exponent | `exponent` (`base_shape`, `secondary_cambium`), `focus_exponent` (bundle) | `exponent` (the bundle field sits next to `shape`, like the others) |
| ellipse aspect | `ellipse_ratio` (`secondary_cambium`), `ring_ellipse_ratio` (bundle, cylinder) | **keep**: the `ring_` prefix says which outline it is |
| radial position (0 to 1) | `relative_distance` (phloem, leaf vein), `protoxylem_relative_distance`, `phloem_relative_distance` (bundle) | **keep**: same suffix, the prefix says which element. The reference frame differs per block and must be said in each description |
| size gradient | `size_gradient_*` (stele, pith: cell size), `gradient_*` (xylem: vessel size) | **keep**: different subjects, the block says which. Rename `direction` to `gradient_direction` (it is the gradient's direction) |

## 3. Shares, fractions and ratios

Four words for a value between 0 and 1: `aerenchyma_proportion`, `prop_vessel`,
`prop_sieve`, `prop_stele`, `prop_vessel_ring`, `xylem_fraction`,
`phloem_fraction`, `cambium_fraction`, `inner_phloem_fraction`,
`span_fraction`, `transfusion_tracheids_ratio`.

Proposed rule: `*_fraction` for a share of an area or a length;
`*_ratio` only for an aspect ratio (`ellipse_ratio`, `ring_ellipse_ratio`);
`*_aspect` for the max aspect (`ellipse_max_aspect`, keep).

| Now | Proposal |
|---|---|
| `aerenchyma_proportion` | `aerenchyma_fraction` (primary field, GRANAR name `proportion`: alias kept) |
| `prop_vessel` | `vessel_fraction` |
| `prop_sieve` | `sieve_fraction` |
| `prop_stele`, `prop_vessel_ring` | see section 1 |
| `transfusion_tracheids_ratio` | see section 1 |

This is the largest change for the fewest gain; it can be skipped.

## 4. Radial and tangential extents

The rule mostly in use: `thickness` for a band or annulus (one radial value),
`width` (tangential) and `height` (radial) for a 2D region (ellipse, bundle,
cluster), `cell_diameter` (radial) and `cell_width` (tangential) for cells.

Exceptions: `secondary_phloem.height` (a band, see section 1). The needle
`central_cylinder` uses `layer_thickness`, `layer_length`, `vascular_width`,
`vascular_height`; they follow the rule with a prefix, keep.

For the organ outline, `width` / `height` are x / y extents (`base_shape`,
`planttype`), not tangential / radial. Keep, but say it in the descriptions.

## 5. Booleans

Mixed styles: `has_cambium`, `allow_ellipse`, `allow_non_vascular`,
`enforce_gradient_min`, `must_be_adjacent`, `align_to_arms`, `keep_primary`,
`phloem_outward`, `inner_cambium`, `lacuna`, `outer_sheath`, `girder_adaxial`,
`girder_abaxial`, `sub_chamber`. They read fine as switches; only
`transfusion_type` is wrong (section 1). Keep the rest.

## 6. Block names

| Now | Comment | Proposal |
|---|---|---|
| `medullar_rays` | English is "medullary rays"; the class is `DicotMedularRaysParams` (one l) | `medullary_rays`, class `DicotMedullaryRaysParams` |
| `inter_cellular_spaces` | English is "intercellular"; GRANAR name | `intercellular_spaces`, alias kept |
| `planttype` | GRANAR name | `plant_type`, alias kept; or keep (53 uses in `src`) |
| `default` | layer defaults, every field ends in `_default` | `layer_defaults`, fields without the suffix |
| `"Strasburger cells"` | space and capital | not touched (colleague's work) |

Switch blocks hold their value in a field named `value`: `planttype.value`,
`secondary_growth.value`. Keep; it is the GRANAR form.

**Same block name, different schema** (the organ decides which):

| Block | Models |
|---|---|
| `xylem` | `RootXylemParams`, `DicotXylemParams`, `LeafBundleXylemParams`, `XylemParams` (needle) |
| `phloem` | `RootPhloemParams`, `DicotPhloemParams`, `LeafBundlePhloemParams`, `PhloemParams` (needle) |
| `cambium` | `CambiumParams`, `DicotCambiumParams`, `BundleCambiumParams`, `LeafBundleCambiumParams` |
| `stele` | `SteleParams`, `SteleDicotParams`, `DicotSecondarySteleParams` |
| `epidermis` | `EpidermisParams`, `LeafEpidermisParams`, `NeedleEpidermisParams` |
| `mesophyll` | `MesophyllParams`, `LeafMesophyllParams`, `_LeafGroundParams` |
| `aerenchyma` | `AerenchymaParams`, `LeafAerenchymaParams`, `NeedleAerenchymaParams` |
| `planttype` | `PlantTypeParams`, `LeafPlantTypeParams`, `NeedlePlantTypeParams` |
| `endodermis` | `EndodermisParams`, `NeedleEndodermisParams` |
| `inter_cellular_spaces` | `InterCellularSpacesParams`, `NeedleInterCellularSpacesParams` |
| `vascular_bundle` | `VascularBundleParams`, `LeafVascularBundleParams` |

Since step 1, `organ_block_models` picks the model from the organ, so this no
longer causes wrong defaults. Proposal: keep the block names (a biologist
writes `xylem`, not `root_xylem`) and let this table, generated from the code,
be the reference.

## 7. Class names (code only, no user impact)

`Dicot` is a prefix in `DicotXylemParams` and a suffix in `SteleDicotParams`.
`XylemParams`, `PhloemParams` are the needle's but carry no prefix, while the
root's are `RootXylemParams`, `RootPhloemParams`. `CambiumParams`,
`BundleCambiumParams` and `LeafBundleCambiumParams` hold one field each
(`cell_diameter`). Proposal: one pattern `<Organ><Group?><Tissue>Params`
(`NeedleXylemParams`, `DicotRootSteleParams`...), with the old names kept as
module aliases. Low priority; it belongs with step 3 (merging identical
classes).

## 8. A second, internal vocabulary

After reading a block, the root organs copy it into a dict with other names:
about 60 keys in `root_monocot_class.py` and 80 in `root_dicot_class.py`.
Examples:

| Public field | Internal key |
|---|---|
| `xylem.vessel_diameter` | `xylem_diameter`, `xylem_diameter_max` |
| `xylem.radius_valley_side` / `radius_peak_side` | `inner_radius_xylem` / `outer_radius_xylem` |
| `xylem.arc_peak_side` / `arc_valley_side` | `arc_top_xylem` / `arc_bottom_xylem` |
| `xylem.protoxylem_cluster_width` | `protoxylem_width` |
| `phloem.sieve_diameter` | `phloem_diameter` |
| `phloem.relative_distance` | `relative_phloem` |
| `cambium.visible_distance` | `cambium_primary_visible_distance` |

Stems, leaves and the needle read the block fields directly (0 to 7 such
keys each). So a concept has two names inside the root code, and a reader has
to follow the copy to know which field a key comes from. This is where the
section 0 bug hides. Proposal: once the public names are fixed, let the root
code read the block fields directly, as the stem does. Behaviour-preserving,
proven with the snapshot.

## 9. What a rename touches

Uses of the main candidates (word matches in `.py`, `.xml`, `.yaml`):

| Name | src | test | example |
|---|---|---|---|
| `n_vascular_peak` | 28 | 8 | 14 |
| `n_files` | 51 | 18 | 4 |
| `vessel_diameter` | 40 | 5 | 23 |
| `prop_stele` | 25 | 0 | 6 |
| `n_medullar` | 24 | 9 | 8 |
| `n_ring` | 22 | 0 | 1 |
| `inter_cellular_spaces` | 18 | 1 | 21 |
| `planttype` | 53 | 7 | 9 |
| `n_vascular_bundles` | 12 | 6 | 8 |
| `cluster_width` | 12 | 1 | 12 |
| `companion_diameter` | 11 | 0 | 1 |
| `transfusion_type` | 8 | 0 | 0 |

Also: `PRIMARY_FIELDS`, `FIELD_META`, `RENDERING_KNOBS`, `CORE_KNOBS`, the
golden dicts (`test/golden/param_dicts.json`), the `example/data/*.yaml`
files, `root_series.py`, and `doc/TUTORIAL.md`. With aliases, none of the old
inputs breaks; the golden test would change (new keys) and is updated with
`--update`.

## 10. Suggested order

1. Section 0: the XML bug (changes results for some XML; needs approval).
2. Section 1: misleading names, with aliases.
3. Section 2: one name per concept, with aliases.
4. Section 8: root code reads block fields directly (no user-visible change).
5. Optional: sections 3, 6 and 7.

Each step: same cells in the preset snapshot, full test suite, old names still
accepted (one test per alias).
