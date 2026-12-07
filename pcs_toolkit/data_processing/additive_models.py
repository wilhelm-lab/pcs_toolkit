"""Additive models of the variation within groups, e.g. of the CSD of the same peptide across raw files:
y = alpha_peptide + f(covariates), w/ f = covariate effects per group (e.g. per raw file or project), fitted by exact
least squares w/ the peptide effects eliminated analytically. Comparing nested designs (e.g. project shift,
+ raw-file shift, + raw-file shift x peptide properties) shows how much of the within-peptide variation each term
explains.

All groupings are int codes 0..n-1 (e.g. from np.unique(..., return_inverse=True)).

Author: Ayla Schröder
"""

import numpy as np
import scipy.sparse as sp


def group_mean(values: np.ndarray, groups: np.ndarray, n_groups: int | None = None) -> np.ndarray:
    """Means of the columns of values per group.

    Args:
        values (np.ndarray): shape (n, k)
        groups (np.ndarray): group (int code) of every row
        n_groups (int, optional): number of groups. Defaults to None: groups.max() + 1.

    Returns:
        np.ndarray: shape (n_groups, k); 0 for groups w/o rows

    Author: Ayla Schröder
    """
    n_groups = groups.max() + 1 if n_groups is None else n_groups
    counts = np.bincount(groups, minlength=n_groups).astype(np.float64)
    sums = np.column_stack(
        [np.bincount(groups, weights=values[:, j], minlength=n_groups) for j in range(values.shape[1])]
    )
    return sums / np.maximum(counts, 1)[:, None]


def within_group_deviation(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Deviation of every row from the mean of its group (e.g. of the CSD from the peptide's mean CSD).

    Args:
        values (np.ndarray): shape (n, k)
        groups (np.ndarray): group (int code) of every row

    Returns:
        np.ndarray: shape (n, k)

    Author: Ayla Schröder
    """
    return values - group_mean(values, groups)[groups]


def fit_group_effects(
    Y: np.ndarray,
    pep: np.ndarray,
    groups: np.ndarray,
    design: np.ndarray,
    n_groups: int,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Exact least squares of Y = alpha[pep] + Z B, w/ the interaction design Z (columns design_j * 1[group = g]).

    The peptide effects alpha are eliminated analytically: (Z'Z - S' diag(1/n) S) B = Z'Y - S' diag(1/n) A'Y,
    S = A'Z, A = peptide indicator. A tiny ridge (relative to the mean diagonal) keeps the system solvable, e.g. for
    groups whose effect is not identifiable.

    Args:
        Y (np.ndarray): targets, shape (n, k)
        pep (np.ndarray): peptide (int code) of every row; its effect is absorbed by alpha
        groups (np.ndarray): group (int code) of every row, e.g. raw file or project
        design (np.ndarray): covariates per row, shape (n, d), e.g. a column of ones (group shift) & standardized
            peptide properties (group shift varying w/ the properties)
        n_groups (int): number of groups (also groups w/o rows in Y, e.g. in a train / test split)
        ridge (float, optional): relative ridge on the diagonal. Defaults to 1e-6.

    Returns:
        np.ndarray: B, shape (n_groups, d, k)

    Author: Ayla Schröder
    """
    n, d = design.shape
    n_pep = pep.max() + 1
    Z = sp.csr_matrix(
        (
            design.ravel(),
            (np.repeat(np.arange(n), d), (groups[:, None] * d + np.arange(d)[None, :]).ravel()),
        ),
        shape=(n, n_groups * d),
    )
    A = sp.csr_matrix((np.ones(n), (np.arange(n), pep)), shape=(n, n_pep))
    inv_n = sp.diags(1.0 / np.bincount(pep, minlength=n_pep))
    S = (A.T @ Z).tocsr()
    M = (Z.T @ Z).toarray() - (S.T @ inv_n @ S).toarray()
    M[np.diag_indices_from(M)] += ridge * max(1.0, np.abs(np.diag(M)).mean())
    B = np.linalg.solve(M, Z.T @ Y - S.T @ (inv_n @ (A.T @ Y)))
    return B.reshape(n_groups, d, -1)


def apply_group_effects(B: np.ndarray, groups: np.ndarray, design: np.ndarray) -> np.ndarray:
    """The fitted covariate effects f = sum_j design_j * B[group, j] (w/o the peptide effects).

    Args:
        B (np.ndarray): shape (n_groups, d, k), see fit_group_effects()
        groups (np.ndarray): group (int code) of every row
        design (np.ndarray): covariates per row, shape (n, d), as in the fit

    Returns:
        np.ndarray: shape (n, k)

    Author: Ayla Schröder
    """
    f = np.zeros((len(groups), B.shape[2]))
    for j in range(design.shape[1]):
        f += design[:, [j]] * B[groups, j, :]
    return f


def explained_share(deviation: np.ndarray, predicted_deviation: np.ndarray) -> float:
    """R2 of the within-group deviations: 1 - SS(d - d_hat) / SS(d), summed over all columns.

    Args:
        deviation (np.ndarray): observed deviations d from the group means, see within_group_deviation()
        predicted_deviation (np.ndarray): the same for the model, d_hat (deviation of the fitted effects from their
            group means)

    Returns:
        float: explained share (1: all of the within-group variation, can be < 0 out of sample)

    Author: Ayla Schröder
    """
    return 1 - ((deviation - predicted_deviation) ** 2).sum() / (deviation**2).sum()
