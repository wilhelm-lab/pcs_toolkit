"""Broadly reusable plotting functions

Author: Ayla Schröder
"""

import math
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes  # for type hint
from matplotlib.colors import Colormap, ListedColormap  # for type hint
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import gaussian_kde

from pcs_toolkit.plotting.utils import TUM_GREYS


def density_2vars_plot(
    x: Iterable,
    y: Iterable,
    colormap: Colormap | str = "viridis",
    ax: Axes | None = None,
    marker_size=50,
):
    """Scatter plot colored by the point density (Gaussian KDE), densest points on top.

    Based on:
    http://stackoverflow.com/questions/20105364/how-can-i-make-a-scatter-plot-colored-by-density-in-matplotlib
    by user http://stackoverflow.com/users/325565/joe-kington

    Args:
        x (Iterable): a list or np.array with values for x axis
        y (Iterable): a list or np.array with values for y axis
        colormap (Colormap | str, optional): colormap for the density. Defaults to "viridis".
        ax (plt.Axes, optional): plot axis, to allow using this plot as a subplot of a larger figure. Defaults to None.
        marker_size (int, optional): scatter marker size. Defaults to 50.

    """
    x = np.array(x)
    y = np.array(y)
    finite = np.logical_and(np.isfinite(x), np.isfinite(y))
    x = x[finite]
    y = y[finite]

    # Calculate the point density
    xy = np.vstack([x, y])

    density_worked = True
    z = None  # to avoid pylance unbound variable warning
    try:
        z = gaussian_kde(xy)(xy)
        # Sort the points by density, so that the densest points are plotted last
        idx = z.argsort()
        x, y, z = x[idx], y[idx], z[idx]
    except np.linalg.LinAlgError:
        # the covariance matrix (used in the kernel density estimation) is not invertible — it is singular.
        # reasons (in our use-case):
        # 1. All x or y values identical or multiples of each other
        # 2. Too few data points for the number of dimensions
        # 3. Zero variance in a dimension
        # 4. Numerical precision issues (Very small variance or near-identical values)
        print("LinAlgError, due to singular matrix. Skipping density.")
        density_worked = False

    if ax is None:
        ax = plt.gca()
    dens = ax.scatter(x, y, c=z if density_worked else "b", s=marker_size, cmap=colormap)
    cbar = plt.colorbar(dens)
    cbar.set_label("density")


def correlogram(
    df: pd.DataFrame,
    x_rotation: int = 90,
    y_rotation: int = 0,
    cmap: Colormap = plt.cm.Blues,  # type: ignore
    linkage_method: str = "average",
    x_label: str | None = None,
    y_label: str | None = None,
    upper_triangle_only: bool = False,
    metric_to_use: str = "pcc",
    correlate_only_not_shared_points: bool = False,
    nan_fill_value: float = 0,
    clustermap_kwargs: dict | None = None,
    cbar_in_corner: bool = False,
    cbar_label: str | None = None,
    nan_legend_label: str | None = None,
):
    """
    Compute pairwise sample correlation matrix and plot as clustermap.

    Note: does not handle anti-correlation, negative correlations will be set
    to 0.

    The clustering linkage is computed on 1 - correlation (resp. on the distance matrix for "mae" / "me").

    Parameters
    ----------
    df : pandas DataFrame
        Dataframe with sample data, columns correspond to
        samples, rows to individual data points
    x_rotation: float, optional (default: 90)
        Rotation of x-axis labels
    y_rotation: float, optional (default: 0)
        Rotation of y-axis labels
    cmap : matplotlib.colors.Colormap, optional (default: plt.cm.Blues)
        Colormap for heatmap visualization
    linkage_method : str, optional (default: 'average')
        Linkage method passed on to scipy.cluster.hierarchy.linkage()
        function, see its documentation for possible values
    x_label : str, optional (default: None)
        x-axis label, if None, no label is set
    y_label : str, optional (default: None)
        y-axis label, if None, no label is set
    upper_triangle_only : bool, optional (default: False)
        If True, only show upper triangle of correlation matrix,
        hide lower triangle and dendrograms
    metric_to_use: str, optional (default: "pcc")
        alternatives: "mae", "me"
    correlate_only_not_shared_points : bool, optional (default: False)
        If True, for each pair of columns, all rows where both columns have the same value
        will be excluded from correlation computation. This is useful when wanting to compute correlations
        based only on off-diagonal points, e.g. for calibration, where many points are
        identical across samples. This feature is only available for metric_to_use="pcc"
    nan_fill_value : float, optional (default: 0)
        Value replacing NaNs in the correlation / distance matrix (e.g. no shared data points between 2 samples)
        before clustering; these cells are still masked (grey) in the heatmap. Influences the clustering order and,
        if upper_triangle_only=True and no vmax is given, also the colorbar limit (2nd biggest value).
        E.g. 1 treats missing pairs as maximally distant for metric_to_use="mae" / "me".
    clustermap_kwargs: dict, optional (default: None)
        Further kwargs passed on to seaborn.clustermap()
    cbar_in_corner : bool, optional (default: False)
        Only for upper_triangle_only=True: place a slim colorbar into the free corner between the column labels
        (top) & the row labels (right). Position & size are derived from the drawn tick labels, thus adapt to the
        correlogram size. Overrides clustermap_kwargs["cbar_pos"].
    cbar_label : str, optional (default: None)
        Label along the long side of the colorbar. If None, the colorbar gets the title "Pearson r".
    nan_legend_label : str, optional (default: None)
        If given & the matrix contains masked (NaN) cells, adds a grey legend square w/ this label (e.g. "no shared
        peptides") below the colorbar. Only together w/ cbar_in_corner=True.

    Returns
    -------
    corrmat : pandas.DataFrame
        Correlation matrix as returned by df.corr()
    cg : seaborn.matrix.ClusterGrid
        ClusterGrid as returned by seaborn.clustermap() function,
        provides access to clustered heatmap

    Author:
        Ayla Schröder
    """
    if clustermap_kwargs is None:
        clustermap_kwargs = {}
    if cbar_in_corner and not upper_triangle_only:
        raise ValueError("cbar_in_corner=True requires upper_triangle_only=True")
    if nan_legend_label is not None and not cbar_in_corner:
        raise ValueError("nan_legend_label requires cbar_in_corner=True")

    if metric_to_use == "pcc":
        # compute correlations; make sure no floating point accuracy problems survive by clipping the matrix,
        # s.t. later linkage computation does not blow up
        if correlate_only_not_shared_points:
            # for each pair of columns, all rows where both columns have the same value should be excluded from
            # correlation computation

            def _corr_ignoring_shared_points(df):
                """Pearson r per column pair, only on the rows where the 2 columns differ (>= 4 rows, else NaN)"""
                data = df.to_numpy(dtype=np.float64)
                n_cols = data.shape[1]
                corr_matrix = np.full((n_cols, n_cols), np.nan)

                for i in range(n_cols):
                    # fill in the diagonal of the correlation matrix, so the rest of the code works
                    corr_matrix[i, i] = 1
                    for j in range(i + 1, n_cols):
                        x = data[:, i]
                        y = data[:, j]
                        mask = (
                            (x != y) & ~np.isnan(x) & ~np.isnan(y)
                        )  # cause np.corrcoef() does not handle NaNs --> 1 NaN makes result a NaN
                        if np.sum(mask) > 3:  # At least 3 points needed for a meaningful correlation
                            corr = np.corrcoef(x[mask], y[mask])[0, 1]  # Pearson correlation coefficient
                            # check if corr is nan (can happen if stddev of x or y is 0)
                            if np.isnan(corr):
                                corr = np.nan
                        else:
                            corr = np.nan
                        corr_matrix[i, j] = corr
                        corr_matrix[j, i] = corr  # symmetry

                return pd.DataFrame(corr_matrix, index=df.columns, columns=df.columns)

            corrmat = _corr_ignoring_shared_points(df).clip(0, 1)

        else:
            corrmat = df.corr().clip(0, 1)

    # pandas’ .mean() automatically ignores NaNs
    elif metric_to_use == "mae":
        corrmat = df.apply(lambda x: df.apply(lambda y: (x - y).abs().mean()))
    elif metric_to_use == "me":
        corrmat = df.apply(lambda x: df.apply(lambda y: (x - y).mean()))
    else:
        raise ValueError(f"{metric_to_use} is not a valid input for metric_to_use.")

    # can contain NaN (due to (a) no shared entries (sparse data) or (b) one column containing all-same values
    # (c) mixed dtypes)
    # -> replace these cases w/ nan_fill_value, but save in mask, thus colored differently
    if corrmat.isna().any().any():
        clustermap_kwargs["mask"] = corrmat.isnull()
        corrmat = corrmat.fillna(nan_fill_value)

    # print("correlation matrix", corrmat.shape)
    # print(corrmat)

    # for relative intensity matrices, remove all-NA rows/columns that arise when trying to compute correlation
    # between all-1 vector
    # TODO: make behavior switchable via nan_policy parameter
    na_idx = corrmat.isna().all(axis=0)
    if any(na_idx):
        corrmat = corrmat.loc[~na_idx, ~na_idx]
        print(
            "WARNING! all-NaN rows/columns detected and removed from correlation matrix. "
            f"Shape afterwards: {corrmat.shape}"
        )

    # Important: we want to use the correlations as distances, rather than clustering the entire vectors!
    # turn into square form distance matrix
    if metric_to_use == "pcc":
        # for pcc 1 is best
        dist_matrix = squareform(1 - corrmat, force="tovector")
    else:
        # mae & me already have 0 as best
        dist_matrix = corrmat.copy()
    # print(dist_matrix.shape)
    # print(dist_matrix)

    # compute linkage
    links = linkage(dist_matrix, method=linkage_method)

    # debug statement
    # print(np.any(np.isnan(links)))
    # visualize as clustered heatmap
    # xticklabels=1 / yticklabels=1 forces to print EVERY yticklabel (may overlap if size of plot is too small)

    if upper_triangle_only:
        if "vmax" not in clustermap_kwargs.keys():
            clustermap_kwargs["vmax"] = np.unique(corrmat.to_numpy().ravel())[
                -2
            ]  # set color limit to max value outside of diagonale (== 1) (second biggest)
        if "cbar_pos" not in clustermap_kwargs.keys():
            clustermap_kwargs["cbar_pos"] = (
                0.85,
                0.9,
                0.05,
                0.2,
            )  # top right corner | horizontal position, vertical position, width, height

    cg = sns.clustermap(
        corrmat,
        cmap=cmap,
        row_linkage=links,
        col_linkage=links,
        xticklabels=1,
        yticklabels=1,
        **clustermap_kwargs,
    )
    # mask NaNs in grey
    if "mask" in clustermap_kwargs.keys():
        cg.ax_heatmap.set_facecolor(TUM_GREYS[1])

    # manually change tick label rotation
    cg.ax_heatmap.set_xticklabels(cg.ax_heatmap.get_xticklabels(), rotation=x_rotation)
    cg.ax_heatmap.set_yticklabels(cg.ax_heatmap.get_yticklabels(), rotation=y_rotation)

    if upper_triangle_only:
        # this hides the lower triangle using a mask - needs to happen AFTER clustermap
        # (& conflicts w/ masking the NaNs)
        # mask = np.tril(np.ones_like(corrmat))
        # values = cg.ax_heatmap.collections[0].get_array().reshape(corrmat.shape)  # type: ignore
        # new_values = np.ma.array(values, mask=mask)
        # cg.ax_heatmap.collections[0].set_array(new_values)

        # hide lower triangle using a polygon
        x0, x1 = cg.ax_heatmap.get_xlim()
        y0, y1 = cg.ax_heatmap.get_ylim()

        # Create coordinates for the lower triangle polygon
        # (bottom-left → bottom-right → top-left)
        lower_triangle = plt.Polygon(
            [[x0, y0], [x1, y0], [x0, y1]],
            closed=True,
            facecolor="white",  # or any color you prefer
            edgecolor="none",
            zorder=10,
        )
        cg.ax_heatmap.add_patch(lower_triangle)

        # Hide dendrograms
        cg.ax_row_dendrogram.set_visible(False)
        cg.ax_col_dendrogram.set_visible(False)
        # Hide bottom/left ticks, show top/right only
        cg.ax_heatmap.tick_params(
            left=False,
            bottom=False,
            right=True,
            top=True,
            labelleft=False,
            labelbottom=False,
            labelright=True,
            labeltop=True,
        )
        cg.ax_heatmap.xaxis.set_label_position("top")

    if x_label is not None:
        cg.ax_heatmap.set_xlabel(x_label)
    if y_label is not None:
        cg.ax_heatmap.set_ylabel(y_label)

    if cbar_label is None:
        cg.cax.set_title("Pearson r\n")  # type: ignore
    else:
        cg.ax_heatmap.collections[0].colorbar.set_label(cbar_label, rotation=90)  # type: ignore

    if cbar_in_corner:
        _place_cbar_in_corner(cg, nan_legend_label if "mask" in clustermap_kwargs.keys() else None)

    return corrmat, cg


def _place_cbar_in_corner(
    cg: sns.matrix.ClusterGrid,
    nan_legend_label: str | None = None,
    cbar_width_inch: float = 0.15,
    pad_inch: float = 0.1,
):
    """Move the colorbar of an upper-triangle correlogram into the free corner right of the column labels & above the
    row labels, optionally w/ a grey square + nan_legend_label below it (legend for the masked cells).

    The corner is measured from the drawn tick labels, sizes are in inches -> works for any correlogram size.
    """
    fig = cg.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore
    to_fig = fig.transFigure.inverted()
    fig_w, fig_h = fig.get_size_inches()

    hm = cg.ax_heatmap.get_position()
    col_label_top = max(
        to_fig.transform(lab.get_window_extent(renderer))[1, 1]
        for lab in cg.ax_heatmap.get_xticklabels()
        if lab.get_text()
    )
    row_label_left = min(
        to_fig.transform(lab.get_window_extent(renderer))[0, 0]
        for lab in cg.ax_heatmap.get_yticklabels()
        if lab.get_text()
    )

    pad_x, pad_y = pad_inch / fig_w, pad_inch / fig_h
    width = cbar_width_inch / fig_w
    bottom = hm.y1 + pad_y
    if nan_legend_label is not None:
        # square of the colorbar's width, below the colorbar
        nan_ax = fig.add_axes((row_label_left + pad_x, bottom, width, cbar_width_inch / fig_h))
        nan_ax.set_facecolor(TUM_GREYS[1])
        nan_ax.set_xticks([])
        nan_ax.set_yticks([])
        nan_ax.text(1.5, 0.5, nan_legend_label, transform=nan_ax.transAxes, va="center", ha="left")
        bottom += (cbar_width_inch + 2 * pad_inch) / fig_h

    cg.cax.set_position((row_label_left + pad_x, bottom, width, col_label_top - pad_y - bottom))  # type: ignore


def _pca_colormap(color_table: pd.DataFrame, color_column: str) -> Colormap | str:
    """Colormap of the PCA plots: categorical columns (name containing "_int_categ" or one of
    number_of_unique_peptides, number_of_raw_files, total_peptides_across_raw_files, year) get a discrete gist_rainbow
    colormap (1 color per value), all others viridis."""
    if "_int_categ" in color_column or color_column in [
        "number_of_unique_peptides",
        "number_of_raw_files",
        "total_peptides_across_raw_files",
        "year",
    ]:
        colors = plt.get_cmap("gist_rainbow")(np.linspace(0, 1, color_table[color_column].nunique()))
        return ListedColormap(colors)
    return "viridis"


def pca_plot_pc1_vs_pc2(
    data: np.ndarray,
    color_table: pd.DataFrame,
    color_column: str,
    alpha: float = 1,
    color_label: str | None = None,
):
    """Single-panel version of pca_plot_pairwise_til_variance(): only PC1 vs PC2 (same PCA, coloring & labels).

    Args:
        data (np.ndarray): shape (n_samples, n_features), e.g. embedding weights, 1 row per category
        color_table (pd.DataFrame): 1 row per row in data (same order), containing color_column
        color_column (str): column of color_table used to color the points
        alpha (float, optional): scatter point transparency. Defaults to 1.
        color_label (str, optional): colorbar label. Defaults to None: color_column.

    Returns:
        tuple: figure & axis

    Author: Ayla Schröder
    """
    # imported here, so the plotting package can be used in environments w/o scikit-learn
    from sklearn.decomposition import PCA

    pca = PCA()
    emb_pca = pca.fit_transform(data)
    var_1, var_2 = pca.explained_variance_ratio_[:2]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(
        emb_pca[:, 0],
        emb_pca[:, 1],
        c=color_table[color_column],
        s=20,
        cmap=_pca_colormap(color_table, color_column),
        alpha=alpha,
    )
    ax.set_xlabel(f"PC1 ({var_1 * 100:.2f}%)")
    ax.set_ylabel(f"PC2 ({var_2 * 100:.2f}%)")
    ax.set_title(f"variance explained: {(var_1 + var_2) * 100:.2f}%")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(color_label if color_label is not None else color_column)
    fig.tight_layout()
    return fig, ax


def pca_plot_pairwise_til_variance(
    data: np.ndarray,
    color_table: pd.DataFrame,
    color_column: str,
    variance_threshold: float = 0.90,
    alpha: float = 1,
    color_label: str | None = None,
):
    """PCA of `data` & scatter plots of all pairs of PCs needed to explain `variance_threshold` of the variance.

    All subplots share 1 colorbar, coloring the points by `color_table[color_column]`. Categorical columns
    (name containing "_int_categ" or one of number_of_unique_peptides, number_of_raw_files,
    total_peptides_across_raw_files, year) get a discrete gist_rainbow colormap, all others viridis.

    Used e.g. for the PID / RID metadata embeddings of a trained pcs_transformer model.

    Args:
        data (np.ndarray): shape (n_samples, n_features), e.g. embedding weights, 1 row per category
        color_table (pd.DataFrame): 1 row per row in data (same order), containing color_column
        color_column (str): column of color_table used to color the points
        color_label (str, optional): colorbar label. Defaults to None: color_column.
        variance_threshold (float, optional): cumulative explained variance up to which PCs are used. Defaults to 0.90.
        alpha (float, optional): scatter point transparency. Defaults to 1.

    Author: Ayla Schröder
    """
    # imported here, so the plotting package can be used in environments w/o scikit-learn
    from sklearn.decomposition import PCA

    # calculate PCA
    pca = PCA()
    emb_pca = pca.fit_transform(data)

    num_components_total = emb_pca.shape[1]
    print(f"Number of PCs available: {num_components_total}")

    # === Determine how many PCs to use based on variance threshold ===
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    num_components = np.searchsorted(cumulative_variance, variance_threshold) + 1

    print(f"Number of PCs needed to reach {variance_threshold * 100:.1f}% variance: {num_components}")

    # === Generate all unique (i, j) pairs where i < j ===
    pc_pairs = [(i, j) for i in range(num_components) for j in range(i + 1, num_components)]
    num_plots = len(pc_pairs)

    # === Create subplot grid ===
    ncols = 3
    nrows = math.ceil(num_plots / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 5, nrows * 4))
    axes = axes.flatten()

    # === Plot each PC pair ===
    # Use a single scatter handle to later create shared colorbar
    scatter_handle = None
    c_values = color_table[color_column]
    cmap = _pca_colormap(color_table, color_column)

    for idx, (i, j) in enumerate(pc_pairs):
        ax = axes[idx]
        scatter_handle = ax.scatter(
            emb_pca[:, i],
            emb_pca[:, j],
            c=c_values,
            s=20,
            cmap=cmap,
            alpha=alpha,
        )
        var_i = pca.explained_variance_ratio_[i]
        var_j = pca.explained_variance_ratio_[j]
        ax.set_xlabel(f"PC{i + 1} ({var_i * 100:.2f}%)")
        ax.set_ylabel(f"PC{j + 1} ({var_j * 100:.2f}%)")
        ax.set_title(f"PC{i + 1} vs PC{j + 1} ({(var_i + var_j) * 100:.2f}%)")

    # Remove unused axes
    for k in range(len(pc_pairs), len(axes)):
        fig.delaxes(axes[k])

    plt.suptitle(
        f"All PC pairs up to {variance_threshold * 100:.1f}% variance ({num_components} PCs)",
        fontsize=16,
        y=1.02,
    )

    # === Reserve space on the right for the colorbar, then place it (must come after tight_layout,
    # which would otherwise reclaim the margin) ===
    fig.tight_layout(rect=(0, 0, 0.87, 1))
    cbar_ax = fig.add_axes((0.89, 0.15, 0.015, 0.7))  # [left, bottom, width, height]
    cbar = fig.colorbar(scatter_handle, cax=cbar_ax)  # type: ignore
    cbar.set_label(color_label if color_label is not None else color_column)
