"""pcs_toolkit

utility functions for handling precursor charge state data. Covering data handling, plotting & sota model handling

Author: Ayla Schröder
"""

from importlib.metadata import PackageNotFoundError, version

from pcs_toolkit.logging_utils import DataFrameFormatter, timestamp
from pcs_toolkit.utils import find_filepaths

try:
    __version__ = version("pcs_toolkit")
except PackageNotFoundError:  # package is not installed
    __version__ = "unknown"

__all__ = [
    "DataFrameFormatter",
    "__version__",
    "find_filepaths",
    "timestamp",
]
