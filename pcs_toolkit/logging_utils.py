"""utility functions

Author: Ayla Schröder
"""

import datetime
import logging
import re

import pandas as pd


class DataFrameFormatter(logging.Formatter):
    """Logging formatter that can log a pandas DataFrame directly as the log message.

    If `record.msg` is a DataFrame, its first rows are rendered as text and each line is formatted (and thus
    prefixed) like a regular log line. All other messages are formatted as by `logging.Formatter`.

    Usage:
        >>> handler.setFormatter(DataFrameFormatter("%(asctime)s %(levelname)s %(message)s"))
        >>> logger.info(df, extra={"header": "my table", "n_rows": 10})

    Source:
        https://stackoverflow.com/questions/77747229/log-a-dataframe-using-logging-and-pandas

    Author:
        Ayla Schröder
    """

    def __init__(self, fmt: str, n_rows: int = 4) -> None:
        """Initialize the formatter.

        Args:
            fmt (str): log format string, as for `logging.Formatter`
            n_rows (int, optional): default number of DataFrame rows to log. Defaults to 4.
        """
        self.n_rows = n_rows
        super().__init__(fmt)

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record, expanding DataFrame messages into one formatted line per table row.

        The optional `extra` keys `header` (str, logged as a line before the table) and `n_rows` (int,
        number of rows to show) are read from the record. Note that an `n_rows` passed via `extra` replaces
        the formatter's value for all following records, and that `record.msg` is overwritten for DataFrames.

        Args:
            record (logging.LogRecord): record to format

        Returns:
            str: formatted log text; multi-line for DataFrame messages
        """
        if isinstance(record.msg, pd.DataFrame):
            s = ""
            if hasattr(record, "n_rows"):
                self.n_rows = getattr(record, "n_rows", self.n_rows)
            lines = record.msg.head(self.n_rows).to_string().splitlines()
            if hasattr(record, "header"):
                record.msg = getattr(record, "header").strip()
                s += super().format(record) + "\n"
            for line in lines:
                record.msg = line
                s += super().format(record) + "\n"
            return s.strip()
        return super().format(record)


def timestamp():
    """Current local date and time as a string that is safe to use in file names.

    Colons are replaced by dashes and fractional seconds are dropped.

    Returns:
        str: date and time of execution in format <date>_<time>, e.g. "2024-09-05_07-24-54"

    Author:
        Ayla Schröder
    """
    dt = str(datetime.datetime.now()).split()
    dt[-1] = re.sub(":", "-", dt[-1]).split(".")[0]

    return "_".join(dt)
