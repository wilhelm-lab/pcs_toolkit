"""plotting: shared plotting functions & helpers (figure saving, colors, legend markers, violin densities)

Author: Ayla Schröder
"""

from pcs_toolkit.plotting.charge_state_plots import (
    kde_per_group,
    observed_cs_combinations_barplot,
    relative_stacked_barplot,
)
from pcs_toolkit.plotting.common_plots import (
    correlogram,
    density_2vars_plot,
    pca_plot_pairwise_til_variance,
    pca_plot_pc1_vs_pc2,
)
from pcs_toolkit.plotting.model_evaluation_plots import annotate_group_medians, split_violinplot, swarmplot_per_model
from pcs_toolkit.plotting.utils import (
    MARKER_CATEGORIES,
    TUM_BLUES,
    TUM_CONTRASTIVE_HUE_COLORS,
    TUM_EMPHASIS_COLORS,
    TUM_GREYS,
    TUM_HUE_COLORS,
    enlarge_legend_markers,
    kde_on_data_range,
    recolor_legend_markers,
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
    "annotate_group_medians",
    "observed_cs_combinations_barplot",
    "pca_plot_pc1_vs_pc2",
    "enlarge_legend_markers",
    "recolor_legend_markers",
    "kde_on_data_range",
]
