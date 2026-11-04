# Parameter audit

Date: 2026-11-03. Branch: `feature/3d-network` (same `input_data.py` as `tissue`).
Scope: every Pydantic parameter model in `src/openalea/granap/input_data.py`, the
organ code that reads them, and the species examples. No code was changed.

How the numbers were made: the models were introspected (`model_fields`), the
organ code was parsed (AST) for `.get("field", default)` calls, and the examples
were parsed for `set_value` / `set_values` / `params.append` calls. Tiers come
from the existing `_field_tier` / `RENDERING_KNOBS` in `input_data.py`.

## 1. Verdict

The number of parameters is not the main problem. The parameter *surface* is:

- the same concepts are declared several times with different names;
- defaults live in two places (the models and the organ code), and 112 of them
  disagree;
- the "primary" tier that should tell a user what matters is computed, not
  curated, so it marks 31 to 63 fields per organ as primary;
- a species needs tens of overrides (maize 58, tomato 143) because there are no
  species presets.

A lot of the groundwork is already there (factories, metadata, `describe`,
`lint`, a golden equivalence test). The work below is mostly finishing it and
extending it beyond `VascularBundleParams`.

## 2. Size of the surface

55 parameter models (plus `BaseParams`, `OrganInputData`).

| Preset | Blocks | Values | Primary | Advanced | Rendering |
|---|---|---|---|---|---|
| `for_root` (monocot) | 11 | 87 | 31 | 41 | 15 |
| `for_dicot_root` | 16 | 131 | 58 | 50 | 23 |
| `for_woody_dicot` | 13 | 120 | 52 | 47 | 21 |
| `for_monocot_stem` | 10 | 147 | 35 | 94 | 18 |
| `for_dicot_stem` | 15 | 193 | 63 | 104 | 26 |
| `for_dicot_stem_continuous` | 12 | 155 | 36 | 100 | 19 |
| `for_needle` | 16 | 60 | 32 | 27 | 1 |
| `for_monocot_leaf` | 9 | 87 | 39 | 47 | 1 |
| `for_dicot_leaf` | 11 | 136 | 59 | 74 | 3 |

In the stems, 17 (monocot) and 32 (dicot) bundle fields are switched off by
their mode gate (for example `lacuna_*` when `xylem_layout != "face"`).

Largest models:

| Model | Fields | Mixes |
|---|---|---|
| `VascularBundleParams` | 72 | type, envelope, banded layout, concentric layout, xylem, sheath/caps, composition, ring shape, placement |
| `LeafVascularBundleParams` | 50 | bundle type, ribs, girders, placement, xylem, phloem, arc (dicot midrib), mesophyll region |
| `RootXylemParams` | 35 | metaxylem size, radial gradient, star shape, packing, protoxylem, counts |
| `DicotSecondaryXylemParams` | 24 | |
| `DicotXylemParams` | 21 | |
| `VascularCylinderParams` | 20 | |

## 3. What already exists

These are good and should be kept and extended, not replaced:

- **Factories**: `_layer_params` (12 layer models), `_ground_region_params`
  (stele, pith), `_size_gradient_fields`, `_xylem_star_fields`,
  `_distribution_field`. The field definitions of the layers are already shared;
  only their defaults differ.
- **`FIELD_META`**: group, tier and mode gate per field, but only for
  `VascularBundleParams`.
- **`BUNDLE_GROUP_MODELS`**: nested sub-models derived from the flat bundle, so a
  bundle can be written group by group while staying flat internally.
- **`describe(tier=..., active_only=..., hide_rendering=...)`** and **`lint()`**
  (dead knobs: a gated field set while its mode is off).
- **`RENDERING_KNOBS`** / **`CORE_KNOBS`**: algorithm tuning vs anatomy.
- **`test/test_param_schema_equivalence.py`**: golden `to_dict_list()` of every
  preset. Every refactor below must keep it green.

## 4. Findings

### F1. The same group is declared in several models

| Group | Fields | Models |
|---|---|---|
| Star / ring shape | `n_peaks` or `n_vascular_peak`, `radius_peak_side`, `radius_valley_side`, `arc_peak_side`, `arc_valley_side` (+ `ring_shape`, `ring_ellipse_ratio`) | `BaseShapeParams`, `RootXylemParams`, `DicotXylemParams`, `DicotCambiumParams`, `SecondaryCambiumParams`, `VascularBundleParams`, `VascularCylinderParams` (7) |
| Size distribution | `X_diameter`, `X_diameter_sd`, `X_diameter_min`, `X_diameter_distribution` | vessel (4 models), sieve (4), metaxylem, protoxylem (3) |
| Radial size gradient (xylem) | `gradient_function`, `_inflection`, `_steepness`, `_asymmetry`, `enforce_gradient_min` | `RootXylemParams`, `DicotXylemParams`, `DicotSecondaryXylemParams` |
| Radial size gradient (ground) | `size_gradient_function`, `_inflection`, `_steepness`, `_asymmetry` | 3 stele models, `PithParams` |
| Vessel packing | `allow_ellipse`, `ellipse_max_aspect`, `packing_strategy` | 3 xylem models |
| Bundle composition | `prop_vessel`, `prop_sieve`, `parenchyma_diameter`, `parenchyma_width`, `sieve_diameter_min` | `VascularBundleParams`, `VascularCylinderParams`, `DicotSecondaryPhloemParams`, leaf bundle |
| Box | `X_width`, `X_height` | protoxylem, phloem, lacuna, core, cluster, ribs |

`_xylem_star_fields` exists but is only used by the two root xylem models; the
bundle, the cylinder and the two cambia redeclare the star fields by hand. The two
gradient groups are the same concept with two prefixes (`gradient_*` and
`size_gradient_*`).

Models with identical field sets (same schema, different defaults):

- 12 layers: Cortex, Endodermis, Epidermis, Exodermis, LeafEpidermis,
  Mesophyll, NeedleEndodermis, Pericycle, Phellem, Phelloderm, Phellogen,
  Sclerenchyma (already one factory);
- 3 steles: `SteleParams`, `SteleDicotParams`, `DicotSecondarySteleParams`;
- `DicotPhloemParams` = `RootPhloemParams`;
- `AerenchymaParams` = `NeedleAerenchymaParams`;
- `BundleCambiumParams` = `CambiumParams` = `LeafBundleCambiumParams`;
- `HypodermisParams` = `NeedleEpidermisParams`;
- `DicotSecondaryGrowthParams` = `RandomnessParams` (`name`, `value`);
- `LeafMesophyllParams` = `LeafSpongyParams`.

### F2. Two sources of defaults, and they drift

The organ code reads plain dicts (`to_dict_list()`) with
`params.get("field", default)`. There are **522** such calls with a literal
default:

| | Count |
|---|---|
| default equals a model default | 380 |
| default matches no model default | 112 |
| key exists in no model | 30 |

Most calls are in `vascular_bundle.py` (117), `root_dicot_class.py` (103),
`root_monocot_class.py` (65), `leaf_class.py` (58), `stem_dicot_class.py` (49).

Examples of drift (code fallback vs model default):

- `lacuna`: `False` vs `True` (`vascular_bundle.py:672`);
- `sheath_thickness`: `0.012` vs `0.0055` (`vascular_bundle.py:840`);
- `sclerenchyma_cell_diameter`: `0.008` vs `0.005` (`vascular_bundle.py:219, 843, 927`);
- `prop_vessel`: `0.55` vs `0.5` / `0.6` (`vascular_bundle.py:485, 585, 693, 1298`);
- `protoxylem_width` / `protoxylem_height`: `0.03` vs `0.032` (`vascular_bundle.py:668`);
- `core_width` / `core_height`: `0.05` vs `0.08` (`vascular_bundle.py:1079`);
- `xylem_thickness`: `0.0` vs `0.13` (`stem_dicot_continuous_class.py:81`);
- `arc_degrees`: `70.0` vs `0.0` (`vascular_bundle.py:1197`).

A fallback is only used when the key is missing. The static count above
compares a code default with *any* model holding that key, so it overstates
the drift (the 30 "no model" keys are internal dicts: graph attributes, plot
options, the merged `vascular_params`, not parameters).

**Measured** (the 193 tests run with the preset dicts traced, every
`.get(key, default)` recorded with its block and whether the key was present):

- 517 call sites are reached; at **72 of them a fallback is actually used**.
- **58 of the 72 are the leaf bundle.** The leaf passes its
  `LeafVascularBundleParams`, `LeafBundleXylemParams` and
  `LeafBundlePhloemParams` blocks to the shared `build_bundle`
  (`vascular_bundle.py`), which reads about 30 stem-bundle keys those models
  do not declare: `parenchyma_diameter`/`_width` (0.012), `sheath_thickness`
  (0.012), `sclerenchyma_cell_diameter` (0.008), `prop_sieve` (0.45), the
  `xylem_fraction`/`phloem_fraction`/`cambium_fraction` split, the caps counts,
  `metaxylem_*`, `lacuna_width`/`_height`, `phloem_relative_distance`,
  `xylem_file_jitter`, and the xylem `gradient_*` group. The model docstring
  says so ("bundle-internal fields not listed here fall back to the
  build_bundle defaults").
- So the "drifted" code values are not mistakes: **they are the leaf's real
  bundle defaults, declared nowhere but in `vascular_bundle.py`**. Changing them
  to the stem model values would change every leaf.
- The other 14: `LeafPlantTypeParams.outline_smooth` and
  `LeafStomataParams.n_files` / `edge_margin` (read, not declared); the needle
  epidermis / hypodermis `cell_width` (falls back to `cell_diameter` on purpose,
  their model has no width); a few tests that pass raw dicts without some keys
  (`base_shape`, `shift`, `axial_height`, `inter_cellular_spaces.tissue`,
  `transfusion_type`).
- The remaining 445 sites never use their fallback with any preset or test;
  their literals only act for XML / raw dict input.

### F3. The "primary" tier is not a curated list

`_field_tier` marks a field primary if it is in `CORE_KNOBS` **or if any preset
sets it to a non-default value**. Presets tune many fields, so the primary set
grows with every preset: 31 (monocot root) to 63 (dicot stem). Only
`VascularBundleParams` has a hand-picked primary set (9 fields). `describe()` is
therefore not yet the short list it was meant to be.

### F4. Metadata, gating and lint only cover the bundle

`FIELD_META` has one entry (`VascularBundleParams`). `lint()` checks nothing
else. `RootXylemParams` (35), `LeafVascularBundleParams` (50) and the dicot
xylem models have the same mode-gated structure (`xylem_shape`, `bundle_type`,
`arc_*` only for the dicot midrib) but no gates, so dead knobs there pass silently.

### F5. Naming is not consistent

- Counts: `n_files`, `n_vascular_bundles`, `n_bundles`, `n_vascular_peak`,
  `n_peaks`, `n_metaxylem`, `n_xylem_files`.
- Position: `relative_distance`, `protoxylem_relative_distance`,
  `phloem_relative_distance`.
- Xylem size: `vessel_diameter`, `metaxylem_diameter`, and `xylem_diameter` (in
  the stele merge of `from_xml`).
- `StrasburgerCellsParams.layer_diameter` vs `cell_diameter` everywhere else.
- Block names do not identify a schema: `"xylem"` is 4 classes
  (`RootXylemParams`, `DicotXylemParams`, `LeafBundleXylemParams`,
  `XylemParams`), `"stele"` 3, `"phloem"` 4, `"cambium"` 4, `"epidermis"` 3,
  `"mesophyll"` 3, `"aerenchyma"` 3, `"planttype"` 3. Reading a dict you cannot
  know which defaults apply without knowing the organ.
- `StrasburgerCellsParams.name = "Strasburger cells"` is the only block name with
  a space and a capital.

### F6. Validation is lost after construction

Organs call `to_dict_list()` and then read plain dicts, so the typed model is
gone after `__init__`. `from_xml` fills defaults only for the 12 root tags
(`_DEFAULTS_BY_NAME`); a stem, leaf or needle XML is not validated, and
`set_value` on a raw dict only warns.

### F7. Unused fields

Declared but read nowhere in the organ code:

- `DicotSecondaryXylemParams.parenchyma_width_sd`
- `InterCellularSpacesParams.inter_cellular_space_proportion` (only listed in
  `RENDERING_KNOBS`)
- `StrasburgerCellsParams.layer_diameter`
- `VascularBundleParams.outer_sheath_clearance` (only in `FIELD_META`; its
  description explains a mask that no longer reads it)
- `XylemParams.n_per_cluster` (needle)

To confirm one by one before removing: a field can also be read through a
computed key.

**Status (2026-11-03).** The five fields are removed (no generated cell changes).
Two examples set them (`root/dicot_nettle.py`: `parenchyma_width_sd`;
`root/gallery_secondary_xylem.py`: `inter_cellular_space_proportion`); those
lines are removed. Old XML / dict input that still carries these keys is
unaffected (unknown keys of a plain dict are ignored).

The needle `randomness` block (`RandomnessParams`) and the `Organ.randomness`
attribute it was meant to set are removed too: nothing read them, cell
placement randomness comes from the seed only. The `Strasburger cells` block is
kept as it is (needle work of a colleague): no code reads it, the Strasburger
cells are sized from the xylem grid.

### F8. Species examples need many overrides

| Example | `set_value(s)` | Primary | Advanced | Rendering | New blocks | Most-touched blocks |
|---|---|---|---|---|---|---|
| `root/monocot_maize.py` | 58 | 41 | 15 | 2 | 7 | xylem 16, stele 6, phloem 6, cortex 6 |
| `root/monocot_wheat.py` | 54 | 38 | 14 | 2 | 7 | same as maize |
| `root/dicot_tomato.py` | 146 | 87 | 43 | 16 | 10 | xylem 33, cambium 20, secondary_xylem 19 |
| `root/dicot_oak.py` | 10 | 7 | 3 | 0 | 1 | secondary tissues |
| `stem/dicot_buttercup.py` | 19 | 12 | 2 | 5 | 1 | pith 8 |

13 of the tomato overrides (3 for maize) set a value equal to the preset
default. Maize and wheat share their whole override structure. The species
knowledge lives in example scripts instead of in data that can be loaded,
compared and cited.

## 5. Proposals

Ordered by value over risk. Each step is checked by the golden equivalence test
(`test_param_schema_equivalence.py`) plus the organ regression tests; the golden
is regenerated only when a default is changed on purpose, and that change is
written in the commit.

### A. One source of defaults (F2)

1. Declare the leaf bundle's hidden defaults (F2, measured) in one place, with
   their current values, so no leaf changes.
2. Make every organ fill its blocks from the models before building: presets
   already do; extend the `from_xml` default merge to every organ
   (`_DEFAULTS_BY_NAME` per organ, F6).
3. Replace `params.get("x", literal)` with `params["x"]` (or a small helper that
   raises a clear error naming the block and field). Keep "off" defaults by
   giving the model field that default.

Effort: medium (522 call sites, mechanical). Risk: low with the golden and the
regression tests. This is the step that makes the rest safe.

**Status (2026-11-03).** Items 1 and 2 are done (`BUNDLE_*_DEFAULTS`,
`complete_params`). Item 3 showed that most remaining literals are not field
defaults but the behaviour of a **missing block**: building every preset with one
block removed (118 cases), 106 still built, many from code values (removing the
monocot root `phloem` block gave 408 phloem cells instead of 10). The rule now is:

| Kind | A missing block means | Blocks |
|---|---|---|
| tissue | the tissue is not built | every layer, `xylem`, `phloem`, `cambium` (root; and in stem / leaf bundles, where the zone becomes bundle parenchyma), `vascular_bundle`, `vascular_cylinder`, `aerenchyma`, `inter_cellular_spaces`, `inter_bundle_aerenchyma`, `medullar_rays`, `phellem` / `phellogen` / `phelloderm`, `resin_duct`, `stomata`, `secondary_phloem`, root `secondary_xylem`; `secondary_growth` is a switch: no block = no secondary growth |
| setting | the model defaults | `planttype`, `base_shape`, `bundle_pattern` |
| required | a clear error naming the block | `stele`, `pith`; the needle `central_cylinder`, `transfusion_tissue`, `xylem`, `phloem`, `cambium`; `secondary_cambium` when secondary growth is on; stem `secondary_xylem` when secondary growth is on (the stem lays its secondary growth out from it) |

`Organ` reads blocks with `_block` (setting: block or model defaults),
`_tissue` / `_has_param` (tissue: None / False when absent) and
`_require_param`; a block it gets is complete, so fields are read as
`block["key"]`. `test/test_block_rules.py` pins the rule. Of the input files,
only `test/inputs/root_monocot_simpl_v2.xml` changes: it has no `xylem` and no
`phloem` tag, so it now has no vascular tissue.

The `randomness` and `Strasburger cells` blocks are read by no code (F7).

What is left of item 3 (about 190 `.get(key, literal)`): reads of internal dicts
(`vascular_params`, the per-vein specs of the leaf, the medullar-ray dict of
`secondary_growth.py`), computed defaults (a width that falls back to its
diameter), and `stem_monocot_class.py` / `leaf_class.py`, whose blocks reach the
code through lists rather than `_block`. These are handled with steps B and D.

### B. Shared sub-models (F1)

Add field groups as factories (like `_size_gradient_fields`), used everywhere the
group appears:

- `RingShape`: `ring_shape`, `ring_ellipse_ratio`, `n_peaks`,
  `radius_peak_side`, `radius_valley_side`, `arc_peak_side`, `arc_valley_side`;
- `SizeDistribution(prefix)`: `diameter`, `diameter_sd`, `diameter_min`,
  `diameter_distribution`;
- `RadialGradient(prefix)`: `function`, `inflection`, `steepness`, `asymmetry`;
  one name for both the xylem and the ground-region gradients;
- `VesselPacking`: `allow_ellipse`, `ellipse_max_aspect`, `packing_strategy`;
- `BundleComposition`: `prop_vessel`, `prop_sieve`, parenchyma and sieve sizes.

Two ways, to choose:

- **B1 flat**: the factories only remove the copied declarations; the dicts stay
  flat, organ code unchanged. Low risk.
- **B2 nested**: models hold sub-models (`xylem.gradient.steepness`), flattened
  for the organ code, as `BUNDLE_GROUP_MODELS` already does. Clearer for users,
  more work.

Recommendation: B1 first, B2 later if the nested view is wanted for the GUI or
for presets.

Merge the identical-schema classes where only the defaults differ (3 steles, 2
phloems, 2 aerenchymas, 3 cambia): one class, defaults given by the preset.

### C. A curated primary tier per organ (F3, F4)

1. Write by hand the 10 to 15 primary fields of each organ (root monocot, root
   dicot, stem monocot, stem dicot, leaf, needle). Stop deriving "primary" from
   presets.
2. Extend `FIELD_META` (groups and gates) to `RootXylemParams`,
   `LeafVascularBundleParams`, `DicotXylemParams`, `DicotSecondaryXylemParams`,
   `VascularCylinderParams`, so `describe` and `lint` cover them.
3. Check the list with a sensitivity analysis of kr (2D and 3D, MECHA) and of
   simple anatomy outputs (area, xylem area, cell counts) against each primary
   and advanced field. Fields with no effect are candidates for advanced or
   removal; fields with a large effect must be primary. This also answers a
   research question (which anatomical traits drive kr, in 2D and in 3D).

**Status (2026-11-04).** Item 1 is done: `PRIMARY_FIELDS` in `input_data.py`
holds the hand-picked list per organ (monocot / dicot root, monocot / dicot
stem, monocot / dicot leaf, needle), and every layer block has its
`cell_diameter` primary on top. Aerenchyma (`aerenchyma_proportion`) and
intercellular spaces (`smoothness`, no longer a rendering knob) are primary
wherever the block exists. `OrganInputData.describe()` shows these by default
and hides the secondary-growth blocks while secondary growth is off: 12 to 19
fields per preset instead of 57 to 190. It is a label only; no value or result
changes. The class-level `_field_tier` stays for `describe_params` on a single
block. Items 2 and 3 are open.

### D. Names (F5)

One name per concept (`n_*` for counts, `*_relative_distance`, `*_diameter`).
Old names stay accepted through aliases (Pydantic `validation_alias` /
`AliasChoices`, and the existing `_ATTR_RENAMES` table for XML), with a
deprecation warning. Block names should identify the schema per organ; a short
table in the doc is enough if renaming blocks is too disruptive.

### E. Species presets (F8)

Move the species overrides into data: `OrganInputData.for_root("maize")`, backed
by one file per species (YAML or JSON, with the reference of the measurement),
holding only the values that differ from the organ preset. The examples then
become a few lines. Remove the overrides that equal the default.

**Status (2026-11-04).** Done as parameter files rather than presets: a species
or sample is a measurement (one cultivar, root type, stage, condition), not a
template, so it lives in a file next to its data, not in the package code.

- `OrganInputData.from_file(path)` / `to_file(path, template, source)`, YAML:
  `template` (a key of `TEMPLATES`, e.g. `root_monocot`), `source`, `set`
  (fields that differ, per block; a repeated block is `name[i]`), `add` (blocks
  the template lacks), `remove` (tissues left out). Unknown keys, templates,
  blocks or fields are errors; a block's fields are validated together.
- `example/data/`: maize, maize_b73, wheat, wheat_watde, iris, tomato,
  tomato_secondary_1 / _2, oak, nettle, renoncule. Generated from the examples,
  with their comments; each builds the same cells as the example code did. The
  `source` lines say where the values come from and still need the measurement
  reference.
- The seven root examples load their file instead of about 800 lines of
  `set_value` calls.
- Kept as code: the buttercup stem (its values are derived from the
  measurements in the script) and the leaves (vein positions are drawn or
  computed).
- Layer `order` is a float (fractional orders put a layer between two others,
  as the maize and nettle examples do).

### F. Small cleanups (F7, F5)

Remove the 5 unused fields after checking each one; rename
`"Strasburger cells"` to `"strasburger_cells"` with an alias.

## 6. Suggested order

| Step | Content | Effort | Depends on |
|---|---|---|---|
| 1 | A: one source of defaults | medium | |
| 2 | F: unused fields and odd names | small | |
| 3 | B1: shared factories, merge identical classes | medium | 1 |
| 4 | C1, C2: curated primary list, metadata for the big models | small to medium | 3 |
| 5 | E: species presets | medium | 3 |
| 6 | D: name harmonisation with aliases | medium | 3 |
| 7 | C3: sensitivity analysis of kr | research | 4, MECHA 3D |
| 8 | B2: nested sub-models | large, optional | 3 |

Target after steps 1 to 5: about 10 to 15 primary fields per organ shown by
`describe()`, each default declared once, and a species built in a few lines.
