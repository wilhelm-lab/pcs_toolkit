"""Plotting helpers: saving figures, shared color / marker definitions, legend markers & densities for violins

Author: Ayla Schröder
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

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
    """Save the current matplotlib figure in 1 or several file formats, creating missing folders.

    Non-ASCII characters are dropped from the file names.

    Args:
        path_prefix (str | Path): output path w/o extension (the extensions are appended)
        extensions (Iterable[str], optional): file extensions, e.g. (".pdf", ".svg"). Defaults to (".png",).
        dpi (int, optional): resolution of raster formats. Defaults to 300.
        bbox_inches (str, optional): passed to plt.savefig. Defaults to "tight".
        kws_savefig (dict, optional): all kwargs for plt.savefig; replaces the defaults (bbox_inches, dpi, opaque
            white background), i.e. dpi & bbox_inches are then ignored. Defaults to None.

    Author: Ayla Schröder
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


def enlarge_legend_markers(legend, markersize: float = 6, scatter_size: float = 30):
    """Bigger legend markers, e.g. when the plotted points are small (marker legend handles: markersize, scatter
    handles: sizes).

    Author: Ayla Schröder
    """
    for handle in legend.legend_handles:
        if hasattr(handle, "set_markersize"):
            handle.set_markersize(markersize)
        elif hasattr(handle, "set_sizes"):
            handle.set_sizes([scatter_size])


def recolor_legend_markers(handles: list, color):
    """Recolor marker legend handles (face & edge), e.g. the size legend of a scatterplot in a neutral color.

    Author: Ayla Schröder
    """
    for handle in handles:
        handle.set_markerfacecolor(color)
        handle.set_markeredgecolor(color)


def kde_on_data_range(
    values: np.ndarray,
    n_points: int = 200,
    max_sample: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray | float, np.ndarray | None]:
    """Gaussian KDE of values on a grid over their range (no density beyond the data), e.g. for (half) violins.

    Args:
        values (np.ndarray): values w/o NaN
        n_points (int, optional): grid points. Defaults to 200.
        max_sample (int, optional): fit the KDE on a random subsample of at most this many values (speed). Defaults to
            None: all values.
        rng (np.random.Generator, optional): for the subsample. Defaults to None: np.random.default_rng().

    Returns:
        tuple[np.ndarray | float, np.ndarray | None]: (grid, density); for (nearly) constant values (KDE singular,
            e.g. many exact zeros): (most frequent value, None), i.e. draw a spike

    Author: Ayla Schröder
    """
    kde_values = values
    if max_sample is not None and len(values) > max_sample:
        kde_values = (rng or np.random.default_rng()).choice(values, max_sample, replace=False)
    lo, hi = values.min(), values.max()
    if hi - lo >= 1e-12:
        grid = np.linspace(lo, hi, n_points)
        # (nearly) constant subsample: the KDE is singular -> all values, else a spike
        for sample in (kde_values, values):
            try:
                return grid, gaussian_kde(sample)(grid)
            except np.linalg.LinAlgError:
                continue
    return pd.Series(values).round(6).mode().iloc[0], None
