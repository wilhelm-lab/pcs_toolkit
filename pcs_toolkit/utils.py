"""general utility functions

Author: Ayla Schröder
"""

import logging
from pathlib import Path


def find_filepaths(root_dir: Path, file_end: str, case_insensitive: bool = True) -> list:
    """from a root directory & all its subdirectories return all filepaths for files with a certain ending.

    This file end specification can be more than the file extension!

    Args:
        root_dir (Path): Root directory to start recursive search from,
        file_end (str): file extension to look for, e.g. `.raw` or `.mzML`
        case_insensitive (bool, optional): if search should be case sensitive. Defaults to True.

    Returns:
        list: List with all filepaths of type Path ending in `file_end`

    Author:
        Ayla Schröder
    """

    files = []

    if not root_dir.exists():
        logging.warning(f"{root_dir} is not a valid directory.")
        return files

    # per default walks top-down
    # dirpath is a Path to the directory currently being walked,
    # dirnames is a list of strings for the names of subdirectories in dirpath (excluding '.' and '..'), and
    # filenames is a list of strings for the names of the non-directory files in dirpath
    for dirpath, _, filenames in root_dir.walk(on_error=print):  # Path.walk is new in Python 3.12!
        for filename in filenames:
            if case_insensitive and filename.lower().endswith(file_end.lower()):
                files.append(dirpath / filename)
            elif filename.endswith(file_end):
                files.append(dirpath / filename)

    return files
