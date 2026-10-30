"""Plots describing charge state (distribution) properties of peptide datasets

Author: Ayla Schröder
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import cm


def relative_stacked_barplot(
    df: pd.DataFrame,
    group_column: str,
    category_column: str,
    xlabel: str,
    legend_title: str,
    figsize: tuple[float, float] = (6, 3),
) -> pd.DataFrame:
    """Stacked barplot of the relative proportion of peptides per category (e.g. dominant CS or number of
    different CS), with 1 bar per group (e.g. MS setting or data split).

    Args:
        df (pd.DataFrame): 1 row per peptide (instance), containing group_column & category_column
        group_column (str): column defining the bars, e.g. "split"
        category_column (str): column defining the stacked segments, e.g. "dominant_cs"
        xlabel (str): x-axis label
        legend_title (str): title of the legend (placed right of the plot)
        figsize (tuple[float, float], optional): figure size. Defaults to (6, 3).

    Returns:
        pd.DataFrame: relative proportions, index: groups, columns: categories

    Author: Ayla Schröder
    """
    counts = df.groupby([group_column, category_column]).size().unstack(fill_value=0)

    # make relative values per group
    counts_rel = counts.div(counts.sum(axis=1), axis=0)

    counts_rel.plot(
        kind="bar",
        stacked=True,
        figsize=figsize,
        colormap=cm.get_cmap("Blues").reversed(),
    )
    plt.ylabel("Relative proportion of peptides")
    plt.xlabel(xlabel)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), title=legend_title)

    return counts_rel


def kde_per_group(dfs: dict[str, pd.DataFrame], column: str, bw_adjust: float = 3, cut: float = 0):
    """Overlay the distributions (KDE) of `column` for several groups, e.g. train, val & test split.

    Args:
        dfs (dict[str, pd.DataFrame]): {group name: df}; the legend shows "<group name> (n=<nr. of rows>)"
        column (str): column to plot the distribution of
        bw_adjust (float, optional): passed to seaborn.kdeplot. Defaults to 3.
        cut (float, optional): passed to seaborn.kdeplot. Defaults to 0.

    Author: Ayla Schröder
    """
    for name, df in dfs.items():
        sns.kdeplot(
            df,
            x=column,
            bw_adjust=bw_adjust,
            label=f"{name} (n={df.shape[0]:,})",
            cut=cut,
        )
    plt.legend()
