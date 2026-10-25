"""plotting: shared plotting functions & helpers (figure saving, colors)

Author: Ayla Schröder
"""

from pcs_toolkit.plotting.charge_state_plots import kde_per_group, relative_stacked_barplot
from pcs_toolkit.plotting.common_plots import correlogram, density_2vars_plot, pca_plot_pairwise_til_variance
from pcs_toolkit.plotting.model_evaluation_plots import split_violinplot, swarmplot_per_model
from pcs_toolkit.plotting.utils import (
    MARKER_CATEGORIES,
    TUM_BLUES,
    TUM_CONTRASTIVE_HUE_COLORS,
    TUM_EMPHASIS_COLORS,
    TUM_GREYS,
    TUM_HUE_COLORS,
    save_fig,
)

__all__ = [
    "save_fig",
    "TUM_BLUES",
    "TUM_GREYS",
    "TUM_EMPHASIS_COLORS",
    "TUM_HUE_COLORS",
    "TUM_CONTRASTIVE_HUE_COLORS",
    "MARKER_CATEGORIES",
    "density_2vars_plot",
    "correlogram",
    "pca_plot_pairwise_til_variance",
    "relative_stacked_barplot",
    "kde_per_group",
    "swarmplot_per_model",
    "split_violinplot",
]
