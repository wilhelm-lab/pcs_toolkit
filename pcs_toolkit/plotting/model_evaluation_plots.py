"""Plots comparing model performance, e.g. across models, calibration modes or inference datasets

Author: Ayla Schröder
"""

from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes  # for type hint


def swarmplot_per_model(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    xlabel: str,
    ylabel: str,
    legend_title: str,
    highlight_column: str | None = None,
    highlight_label: str = "train & val",
    order: Iterable | None = None,
    figsize: tuple[float, float] = (7, 4),
):
    """Swarmplot of a (global) metric per model / calibration mode (x), colored by inference dataset (hue).

    Optionally marks the points where `highlight_column` is True with a black cross, e.g. the inference
    on the dataset a model was trained & validated on.

    Args:
        data (pd.DataFrame): 1 row per model & inference dataset
        x (str): column w/ the model names
        y (str): column w/ the metric
        hue (str): column w/ the inference dataset names
        xlabel (str): x-axis label
        ylabel (str): y-axis label
        legend_title (str): title of the legend (placed right of the plot)
        highlight_column (str, optional): boolean column marking the points to highlight. Defaults to None.
        highlight_label (str, optional): legend label of the highlighted points. Defaults to "train & val".
        order (Iterable, optional): order of the x categories, passed to seaborn.swarmplot. Defaults to None.
        figsize (tuple[float, float], optional): figure size. Defaults to (7, 4).

    Author: Ayla Schröder
    """
    plt.figure(figsize=figsize)

    sns.swarmplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        order=order,
    )
    if highlight_column is not None:
        plt.scatter(
            data[data[highlight_column]][x],
            data[data[highlight_column]][y],
            marker="x",
            s=70,
            color="black",
            label=highlight_label,
        )
    plt.xticks(rotation=90)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5), title=legend_title)


def split_violinplot(
    data: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    legend_title: str,
    ax: Axes | None = None,
    **violinplot_kwargs,
):
    """Split violin plot (quartiles shown inside) w/ the legend placed right of the plot.

    Args:
        data (pd.DataFrame): long format data
        x (str): column defining the violins
        y (str): column w/ the values (e.g. an evaluation metric)
        hue (str): column defining the 2 (or more) violin halves, e.g. model or single / multi CS
        legend_title (str): title of the legend
        ax (Axes, optional): axis to plot on. Defaults to None, i.e. the current axis.
        **violinplot_kwargs: further kwargs passed to seaborn.violinplot, e.g. cut=0

    Author: Ayla Schröder
    """
    if ax is None:
        ax = plt.gca()

    sns.violinplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        split=True,
        inner="quart",
        ax=ax,
        **violinplot_kwargs,
    )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), title=legend_title)
