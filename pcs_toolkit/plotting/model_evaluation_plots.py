"""Plots comparing model performance, e.g. across models, calibration modes or inference datasets

Author: Ayla Schröder
"""

from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes  # for type hint
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory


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
    hue_order: Iterable | None = None,
    palette: dict | None = None,
    box_x: str | None = None,
    box_half_width: float = 0.45,
    x_groups: dict[str, list[str]] | None = None,
    size: float = 5,
    tick_labels: dict[str, str] | None = None,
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
        hue_order (Iterable, optional): order of the hue categories (legend order), passed to seaborn.swarmplot.
            Defaults to None.
        palette (dict, optional): {hue category: color}, e.g. to use the same colors for the same inference
            datasets across several plots. Defaults to None.
        box_x (str, optional): x category to frame w/ a box (from its tick label up to the top of the plot),
            e.g. the selected model. Defaults to None.
        box_half_width (float, optional): half width of the box in data units (1 = distance of 2 categories), e.g.
            larger for wide swarms. Defaults to 0.45.
        x_groups (dict[str, list[str]], optional): {group label: x categories} to mark w/ a bracket below the tick
            labels, e.g. the calibration modes of 1 model, instead of repeating the model name in every tick label.
            Defaults to None.
        size (float, optional): marker size of the swarm points, e.g. smaller for many points per x category.
            Defaults to 5 (seaborn default).
        tick_labels (dict[str, str], optional): {x category: shown tick label}, e.g. shorter labels within the
            x_groups brackets; the labels may repeat, box_x & x_groups still refer to the x categories.
            Defaults to None.

    Author: Ayla Schröder
    """
    plt.figure(figsize=figsize)

    sns.swarmplot(
        data=data,
        x=x,
        y=y,
        hue=hue,
        order=order,
        hue_order=hue_order,
        palette=palette,
        size=size,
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

    categories = [t.get_text() for t in plt.gca().get_xticklabels()]
    if tick_labels is not None:
        plt.gca().set_xticks(plt.gca().get_xticks(), [tick_labels.get(c, c) for c in categories], rotation=90)
    if box_x is not None:
        _box_x_category(plt.gca(), box_x, half_width=box_half_width, categories=categories)
    if x_groups is not None:
        _x_group_brackets(plt.gca(), x_groups, categories=categories)


def annotate_group_medians(
    ax: Axes,
    values: pd.Series,
    groups: pd.Series,
    order: Iterable,
    y: float | None = None,
    offset: float = 0,
    fmt: str = "{:.3f}",
    **text_kwargs,
) -> list:
    """Write the median of every group above its point cloud of a categorical plot (x position = position in order).

    Args:
        ax (Axes): axis of the categorical plot
        values (pd.Series): the plotted values
        groups (pd.Series): the x category of every value (same index)
        order (Iterable): the x categories in plot order
        y (float, optional): y position of all labels. Defaults to None: per group its max. value + offset.
        offset (float, optional): added to the y position (data units). Defaults to 0.
        fmt (str, optional): number format. Defaults to "{:.3f}".
        **text_kwargs: passed to ax.text, e.g. fontsize, rotation. Default alignment: centered, bottom.

    Returns:
        list: the text artists (e.g. to place further labels on top of them)

    Author: Ayla Schröder
    """
    text_kwargs = {"ha": "center", "va": "bottom", **text_kwargs}
    by_group = values.groupby(groups)
    medians, maxima = by_group.median(), by_group.max()
    return [
        ax.text(x_pos, (maxima[g] if y is None else y) + offset, fmt.format(medians[g]), **text_kwargs)
        for x_pos, g in enumerate(order)
    ]


def _box_x_category(ax: Axes, category: str, half_width: float = 0.45, categories: list[str] | None = None):
    """Frame 1 x category of a categorical plot w/ a box from its (rotated) tick label up to the top of the axes.

    Args:
        ax (Axes): axis of the categorical plot
        category (str): tick label of the x category to frame
        half_width (float, optional): half width of the box in data units (1 = distance of 2 categories).
            Defaults to 0.45.
        categories (list[str], optional): the x categories in tick order, if the shown tick labels differ from them.
            Defaults to None (the tick labels).

    Author: Ayla Schröder
    """
    tick_labels = ax.get_xticklabels()
    tick_texts = categories if categories is not None else [t.get_text() for t in tick_labels]
    if category not in tick_texts:
        raise ValueError(f"box_x '{category}' is not an x category: {tick_texts}")
    idx = tick_texts.index(category)

    # tick label extent is only known after drawing
    ax.figure.canvas.draw()
    label_bbox = tick_labels[idx].get_window_extent().transformed(ax.transAxes.inverted())

    bottom, top = label_bbox.y0 - 0.02, 1.01  # axes coordinates
    ax.add_patch(
        Rectangle(
            (ax.get_xticks()[idx] - half_width, bottom),
            2 * half_width,
            top - bottom,
            transform=blended_transform_factory(ax.transData, ax.transAxes),
            fill=False,
            edgecolor="#313131",
            linewidth=1.2,
            clip_on=False,
            zorder=5,
        )
    )


def _x_group_brackets(
    ax: Axes,
    groups: dict[str, list[str]],
    half_width: float = 0.4,
    categories: list[str] | None = None,
    label_gap: float = 3,
):
    """Mark groups of x categories of a categorical plot w/ a labeled bracket below the (rotated) tick labels & move
    the x-axis label below the brackets.

    Args:
        ax (Axes): axis of the categorical plot
        groups (dict[str, list[str]]): {group label: x categories in the group}
        half_width (float, optional): overhang of the bracket beyond the outer categories in data units
            (1 = distance of 2 categories). Defaults to 0.4.
        categories (list[str], optional): the x categories in tick order, if the shown tick labels differ from them
            (groups refer to the categories). Defaults to None (the tick labels).
        label_gap (float, optional): gap between the group labels & the x-axis label in points (fixed, i.e.
            independent of the axes height). Defaults to 3.

    Author: Ayla Schröder
    """
    tick_texts = categories if categories is not None else [t.get_text() for t in ax.get_xticklabels()]
    ticks = ax.get_xticks()

    # tick label extent is only known after drawing
    ax.figure.canvas.draw()
    labels_y0 = min(t.get_window_extent().transformed(ax.transAxes.inverted()).y0 for t in ax.get_xticklabels())

    bracket_y, tip = labels_y0 - 0.03, 0.025  # axes coordinates
    # the bracket lines would trigger autoscaling w/ margins --> keep the categorical x limits
    xlim = ax.get_xlim()
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    group_texts = []
    for label, categories in groups.items():
        missing = set(categories) - set(tick_texts)
        if missing:
            raise ValueError(f"x_groups '{label}': {missing} are no x categories: {tick_texts}")
        positions = [ticks[tick_texts.index(c)] for c in categories]
        x0, x1 = min(positions) - half_width, max(positions) + half_width
        ax.plot(
            [x0, x0, x1, x1],
            [bracket_y + tip, bracket_y, bracket_y, bracket_y + tip],
            color="black",
            linewidth=0.8,
            transform=transform,
            clip_on=False,
        )
        group_texts.append(ax.text((x0 + x1) / 2, bracket_y - 0.015, label, ha="center", va="top", transform=transform))

    ax.set_xlim(xlim)

    ax.figure.canvas.draw()
    texts_y0 = min(t.get_window_extent().transformed(ax.transAxes.inverted()).y0 for t in group_texts)
    ax.xaxis.set_label_coords(0.5, texts_y0 - label_gap / 72 * ax.figure.dpi / ax.bbox.height)
    ax.xaxis.label.set_va("top")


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
