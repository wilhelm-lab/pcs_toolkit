"""data processing: charge state statistics, metadata encoding, dataset splitting & dataframe helpers

`data_splitting` is not imported here on purpose: it pulls in heavy dependencies (pyarrow, IPython, multiprocessing).
Import it explicitly via `from pcs_toolkit.data_processing import data_splitting`.

Author: Ayla Schröder
"""

from pcs_toolkit.data_processing.charge_states import (
    count_observed_cs_combinations,
    dominant_cs_agreement,
    dominant_cs_counts_elsewhere,
    has_skipped_cs,
    label_categories_vs_reference,
    pct_w_other_dominant_cs,
)
from pcs_toolkit.data_processing.metadata_encoding import encode_metadata
from pcs_toolkit.data_processing.utils import explode_df

__all__ = [
    "explode_df",
    "encode_metadata",
    "count_observed_cs_combinations",
    "has_skipped_cs",
    "label_categories_vs_reference",
    "dominant_cs_agreement",
    "dominant_cs_counts_elsewhere",
    "pct_w_other_dominant_cs",
]
