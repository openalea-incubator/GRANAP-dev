"""Build a maize-like monocot root from the ``for_root`` preset and plot it.

Parameters: the values of this sample live in ``example/data/maize.yaml``, ``example/data/maize_b73.yaml``: an organ
template plus only the values that differ from it, with comments (see
``OrganInputData.from_file``).  The organ is built once from the loaded data.

Maize (Zea mays) root anatomy
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))

from openalea.granap.root_class import RootAnatomy
from openalea.granap.input_data import OrganInputData

# Parameter files of the species (see doc/PARAMETER_AUDIT.md, step 5).
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

SEED = 0


def anatomy_metrics(root: RootAnatomy) -> dict:
    """Geometry summary of a generated root: root/stele diameters and total
    xylem (metaxylem + protoxylem) cross-sectional area.

    Diameters are area-equivalent (``2 * sqrt(area / pi)``), robust to
    non-circular outlines.

    Stele note: ``generate_layer_polygons`` stores each ring at its cell
    *centre-line*, and the stele is a stack of nested rings. So neither the first
    "stele" ring (inset by ``stele_cell/2``) nor the enclosing layer's centre-line
    (out by ``pericycle_cell/2``) is the true boundary. The stele<->pericycle
    interface is the enclosing layer's *inner* edge = its centre-line radius minus
    half its cell diameter, which recovers the nominal ``stele.thickness``.
    """
    root_area = root.generate_base_shape().area

    polys = root.generate_layer_polygons()
    i0 = next((i for i, p in enumerate(polys) if p["name"] == "stele"), None)
    if i0 is not None and i0 > 0:
        enclosing = polys[i0 - 1]
        stele_radius = np.sqrt(enclosing["polygon"].area / np.pi) - enclosing["cell_diameter"] / 2
    else:
        stele_radius = float("nan")

    xylem_area = sum(c.area for c in root.all_cells.cells if "xylem" in c.type)

    # Realized aerenchyma proportion, measured from the *generated* geometry
    # (i.e. after Voronoi + intercellular carving + aerenchyma merge). This is
    # the air-space fraction of the cortex band (air / (air + cortex)); compare
    # it against the requested ``aerenchyma_proportion`` input.
    air_area = sum(
        c.area for c in root.all_cells.cells
        if c.type in ("air space", "aerenchyma")
    )
    cortex_area = sum(c.area for c in root.all_cells.cells if c.type == "cortex")
    denom = air_area + cortex_area
    aerenchyma_proportion = air_area / denom if denom > 0 else 0.0

    return {
        "root_diameter":  np.sqrt(root_area / np.pi) * 2,
        "stele_diameter": stele_radius * 2,
        "xylem_area":   xylem_area,
        "aerenchyma_proportion": aerenchyma_proportion,
    }


def main(show=True):
    maize = OrganInputData.from_file(os.path.join(DATA, "maize.yaml"))

    # Build once, after all configuration is in place.
    maize_anatomy = RootAnatomy(maize, seed=SEED)
    maize_anatomy.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    maize_anatomy.retag_cells("inner_cortex", "cortex")
    maize_anatomy.retag_cells("outer_cortex", "cortex")

    # Other anatomy of maize
    maize_b73 = OrganInputData.from_file(os.path.join(DATA, "maize_b73.yaml"))

    # Build once, after all configuration is in place.
    maize_b73_anatomy = RootAnatomy(maize_b73, seed=SEED)
    maize_b73_anatomy.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    maize_b73_anatomy.retag_cells("inner_cortex", "cortex")
    maize_b73_anatomy.retag_cells("outer_cortex", "cortex")

    maize_roots = []
    maize_roots.append(maize_anatomy)
    maize_roots.append(maize_b73_anatomy)

    n_cols = 2
    n_rows = 1
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axs_flat = axs.flatten()

    labels = ["Maize", "Maize B73"]
    for i, root in enumerate(maize_roots):
        m = anatomy_metrics(root)
        title = (
            f"{labels[i]}\n"
            f"root d = {m['root_diameter']:.3f}   "
            f"stele d = {m['stele_diameter']:.3f}   "
            f"xylem area = {m['xylem_area']:.4f}\n"
            f"aerenchyma prop = {m['aerenchyma_proportion']:.3f}"
        )
        root.plot_cells(show=False, ax=axs_flat[i], title=title)
        legend = axs_flat[i].get_legend()
        if legend:
            legend.remove()

    for j in range(2, len(axs_flat)):
        axs_flat[j].set_visible(False)

    plt.suptitle("Maize anatomy - Cross section", fontsize=14)
    plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    main()
