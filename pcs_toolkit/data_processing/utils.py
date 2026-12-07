"""utility functions for processing data: exploding list columns, overlapping intervals

Author: Ayla Schröder
"""

import numpy as np
import pandas as pd


def explode_df(df, lst_cols, fill_value=""):
    """
    Create stacked form of DataFrame from one or more columns that contain a list of values
    (each value/group of values will become a separate row).

    Source:
    https://stackoverflow.com/questions/12680754/split-explode-pandas-dataframe-string-entry-to-separate-rows/40449726#40449726

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame that should be "exploded"/unstacked
    lst_cols : list
        Columns to stack (all other columns will be
        left unchanged)
    fill_value : str, optional (default: "")
        Fill value for empty lists

    Returns
    -------
    pandas.DataFrame
        "Exploded" stacked version of df
    """
    # make sure `lst_cols` is a list
    if lst_cols and not isinstance(lst_cols, list):
        lst_cols = [lst_cols]
    # all columns except `lst_cols`
    idx_cols = df.columns.difference(lst_cols)

    # calculate lengths of lists
    lens = df[lst_cols[0]].str.len()

    if (lens > 0).all():
        # ALL lists in cells aren't empty
        out = (
            pd.DataFrame({col: np.repeat(df[col].values, df[lst_cols[0]].str.len()) for col in idx_cols})
            .assign(**{col: np.concatenate(df[col].values) for col in lst_cols})
            .loc[:, df.columns]
        )
    else:
        # at least one list in cells is empty
        out = (
            pd.concat(
                [
                    pd.DataFrame(
                        {col: np.repeat(df[col].values, df[lst_cols[0]].str.len()) for col in idx_cols}
                    ).assign(**{col: np.concatenate(df[col].values) for col in lst_cols}),
                    df.loc[lens == 0, idx_cols],
                ]
            )
            .fillna(fill_value)
            .loc[:, df.columns]
        )
    return out


def overlapping_interval_counts(groups: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Per interval: number of OTHER intervals of the same group whose [start, end] overlaps it, e.g. co-eluting
    peptides (elution windows) of the same raw file.

    Args:
        groups (np.ndarray): group (int code >= 0) of every interval, e.g. raw file
        start (np.ndarray): interval starts, e.g. min_rt_start
        end (np.ndarray): interval ends, e.g. max_rt_end

    Returns:
        np.ndarray: int64 counts

    Author: Ayla Schröder
    """
    counts = np.zeros(len(groups), dtype=np.int64)
    order = np.argsort(groups, kind="stable")
    bounds = np.searchsorted(groups[order], np.arange(groups.max() + 2))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        idx = order[lo:hi]
        # intervals starting <= own end minus those ending < own start (these also start before it) = overlapping
        # intervals; the own interval always overlaps itself
        overlapping = np.searchsorted(np.sort(start[idx]), end[idx], side="right") - np.searchsorted(
            np.sort(end[idx]), start[idx], side="left"
        )
        counts[idx] = overlapping - 1
    return counts
