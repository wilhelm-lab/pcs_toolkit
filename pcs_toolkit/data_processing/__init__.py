"""data processing: dataset splitting & dataframe helpers

`data_splitting` is not imported here on purpose: it pulls in heavy dependencies (pyarrow, IPython, multiprocessing).
Import it explicitly via `from pcs_toolkit.data_processing import data_splitting`.

Author: Ayla Schröder
"""

from pcs_toolkit.data_processing.charge_states import count_observed_cs_combinations
from pcs_toolkit.data_processing.metadata_encoding import encode_metadata
from pcs_toolkit.data_processing.utils import explode_df

__all__ = ["explode_df", "encode_metadata", "count_observed_cs_combinations"]
