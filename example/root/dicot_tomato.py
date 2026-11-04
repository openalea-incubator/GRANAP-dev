"""Build a tomato-like dicot root from the ``for_root`` preset and plot it.

Parameters: the values of this sample live in ``example/data/tomato.yaml``, ``example/data/tomato_secondary_1.yaml``, ``example/data/tomato_secondary_2.yaml``: an organ
template plus only the values that differ from it, with comments (see
``OrganInputData.from_file``).  The organ is built once from the loaded data.

Tomato (Solanum lycopersicum) root anatomy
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
    return {
        "root_diameter":  np.sqrt(root_area / np.pi) * 2,
        "stele_diameter": stele_radius * 2,
        "xylem_area":   xylem_area,
    }



def main(show=True):
    tomato = OrganInputData.from_file(os.path.join(DATA, "tomato.yaml"))

    # Build once, after all configuration is in place.
    tomato_anatomy = RootAnatomy(tomato, seed=SEED)
    tomato_anatomy.remove_layer("exodermis")  # remove the default exodermis layer
    tomato_anatomy.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    tomato_anatomy.retag_cells("inner_cortex", "cortex")
    tomato_anatomy.retag_cells("outer_cortex", "cortex")

    # Other anatomy of tomato
    tomato_secondary_1 = OrganInputData.from_file(os.path.join(DATA, "tomato_secondary_1.yaml"))

    # Build once, after all configuration is in place.
    tomato_secondary_1_anatomy = RootAnatomy(tomato_secondary_1, seed=SEED)
    tomato_secondary_1_anatomy.remove_layer("exodermis")  # remove the default exodermis layer

    tomato_secondary_1_anatomy.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    tomato_secondary_1_anatomy.retag_cells("inner_cortex", "cortex")
    tomato_secondary_1_anatomy.retag_cells("outer_cortex", "cortex")

    # Other anatomy of tomato (variant 2)
    tomato_secondary_2 = OrganInputData.from_file(os.path.join(DATA, "tomato_secondary_2.yaml"))

    # Build once, after all configuration is in place.
    tomato_secondary_2_anatomy = RootAnatomy(tomato_secondary_2, seed=SEED)
    tomato_secondary_2_anatomy.remove_layer("exodermis")  # remove the default exodermis layer

    tomato_secondary_2_anatomy.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    tomato_secondary_2_anatomy.retag_cells("inner_cortex", "cortex")
    tomato_secondary_2_anatomy.retag_cells("outer_cortex", "cortex")

    tomato_roots = []
    tomato_roots.append(tomato_anatomy)
    tomato_roots.append(tomato_secondary_1_anatomy)
    tomato_roots.append(tomato_secondary_2_anatomy)

    n_cols = 3
    n_rows = 1
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axs_flat = axs.flatten()

    labels = ["Tomato primary", "Tomato secondary (variant 1)", "Tomato secondary (variant 2)"]
    for i, root in enumerate(tomato_roots):
        m = anatomy_metrics(root)
        title = (
            f"{labels[i]}\n"
            f"root d = {m['root_diameter']:.3f}   "
            f"stele d = {m['stele_diameter']:.3f}   "
            f"xylem area = {m['xylem_area']:.4f}"
        )
        root.plot_cells(show=False, ax=axs_flat[i], title=title)
        legend = axs_flat[i].get_legend()
        if legend:
            legend.remove()

    for j in range(len(tomato_roots), len(axs_flat)):
        axs_flat[j].set_visible(False)

    plt.suptitle("Tomato anatomy - Cross section", fontsize=14)
    plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    main()
