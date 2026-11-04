"""Build a dicot root from the ``for_dicot_root`` preset, update to renoncule cytomine data and plot it

Parameters: the values of this sample live in ``example/data/renoncule.yaml``: an organ
template plus only the values that differ from it, with comments (see
``OrganInputData.from_file``).  The organ is built once from the loaded data.
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(".."))

from openalea.granap.root_class import RootAnatomy
from openalea.granap.input_data import OrganInputData

# Parameter files of the species (see doc/PARAMETER_AUDIT.md, step 5).
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

SEED = 0


def main(show=True):
    data = OrganInputData.from_file(os.path.join(DATA, "renoncule.yaml"))

    # Build once, after all configuration is in place.
    root = RootAnatomy(data, seed=SEED)
    root.generate_cells()

    # Merge the inner/outer cortex tags into a single "cortex" tag.
    root.retag_cells("inner_cortex", "cortex")
    root.retag_cells("outer_cortex", "cortex")

    fig, ax = plt.subplots(figsize=(9, 9))
    root.plot_cells(show=False, ax=ax, title="Renoncule root cross section")
    plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    main()
