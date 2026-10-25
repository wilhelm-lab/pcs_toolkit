"""Plotting helpers: saving figures & shared color / marker definitions

Author: Ayla Schröder
"""

from pathlib import Path

import matplotlib.pyplot as plt

# TUM corporate design colors based on https://portal.mytum.de/corporatedesign/index_print/vorlagen/index_farben
TUM_BLUES = ["#0065BD", "#003359", "#005293"]
TUM_GREYS = ["#333333", "#808080", "#CCCCCC"]
TUM_EMPHASIS_COLORS = ["#64A0C8", "#98C6EA", "#DAD7CB", "#A2AD00", "#E37222"]

# added based on primary TUM color & https://colorkit.co/color-palette-generator/bd00a4-8700bd-3800bd-0016bd-0065bd-00b4bd-00bd77-00bd29-26bd00/
TUM_HUE_COLORS = ["#0065BD", "#3800bd", "#8700bd", "#bd00a4", "#00b4bd", "#00bd77", "#00bd29"]
TUM_CONTRASTIVE_HUE_COLORS = ["#0065BD", "#bd00a4", "#00bd77"]

# markers sorted by 4 major categories a 4 sub-types each
MARKER_CATEGORIES = [
    ["v", "^", "<", ">"],
    ["1", "2", "3", "4"],
    ["X", "P", "d", "p"],
    ["x", "+", ".", "*"],
]


def save_fig(path_prefix, extensions=(".png",), dpi=300, bbox_inches="tight", kws_savefig=None):
    """
    Utility function to save current matplotlib figure in different
    file formats; will also necessary folder structure.

    Parameters
    ----------
        bbox_inches : `str`, passed to `savefig`

        path_prefix : str / Path
            File output prefix (will be extended by extensions)
        extensions : iterable(str, )
            List of image filetypes, defaults to pdf and png
        dpi : int
            dpi definition used for matplotlib export, defaults to 300
        kws_savefig : dict, optional (default: None)
            kwargs for forwarding to plt.savefig; defaults bbox_inches: "tight"

    """
    if kws_savefig is None:
        kws_savefig = {
            "bbox_inches": bbox_inches,
            "dpi": dpi,
            "transparent": False,
            "facecolor": "white",
        }

    # make sure folders exist
    full_path = Path(path_prefix)
    full_path.parent.mkdir(exist_ok=True, parents=True)

    for ext in extensions:
        # with_suffix leads to issues when . is used in filename
        # print(Path(f"{path_prefix}{ext}"))

        # more or less proper - will write utf-8 filenames - clashes with glob() encoding...
        # plt.savefig(fname=f"{path_prefix}{ext}".encode("utf-8"), **kws_savefig)

        # ignoring utf-8 completely and only writing ascii - the safe way
        plt.savefig(
            fname=f"{path_prefix}{ext}".encode("ascii", "ignore").decode("ascii"),
            **kws_savefig,
        )
