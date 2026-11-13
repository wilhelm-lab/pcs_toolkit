"""utility functions: file-name-safe timestamps

Author: Ayla Schröder
"""

import datetime
import re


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
