"""data processing: charge state statistics, additive models of within-group variation, metadata encoding, dataset
splitting & dataframe / interval helpers

`data_splitting` (heavier dependencies: pyarrow, IPython, multiprocessing) is imported explicitly:
`from pcs_toolkit.data_processing import data_splitting`.

Author: Ayla Schröder
"""

from pcs_toolkit.data_processing.additive_models import (
    apply_group_effects,
    explained_share,
    fit_group_effects,
    group_mean,
    within_group_deviation,
)
from pcs_toolkit.data_processing.charge_states import (
    count_observed_cs_combinations,
    dominant_cs_agreement,
    dominant_cs_counts_elsewhere,
    has_skipped_cs,
    label_categories_vs_reference,
    pct_w_other_dominant_cs,
)
from pcs_toolkit.data_processing.metadata_encoding import encode_metadata
from pcs_toolkit.data_processing.utils import explode_df, overlapping_interval_counts

__all__ = [
    "explode_df",
    "overlapping_interval_counts",
    "encode_metadata",
    "count_observed_cs_combinations",
    "has_skipped_cs",
    "label_categories_vs_reference",
    "dominant_cs_agreement",
    "dominant_cs_counts_elsewhere",
    "pct_w_other_dominant_cs",
    "group_mean",
    "within_group_deviation",
    "fit_group_effects",
    "apply_group_effects",
    "explained_share",
]
