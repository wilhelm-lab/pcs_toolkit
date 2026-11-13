"""statistics on charge state distribution (CSD) data

Author: Ayla Schröder
"""

import numpy as np
import pandas as pd


def count_observed_cs_combinations(csd_vectors: dict[str, pd.Series]) -> pd.DataFrame:
    """Count the peptides per combination of observed charge states, e.g. "2, 3", for 1 or several datasets.

    A charge state counts as observed, if its entry in the CSD vector is > 0. The combinations are sorted by
    the number of observed charge states first, then by the charge states themselves
    ("1", "2", ..., "1, 2", "1, 3", ..., "1, 2, 3", ...).

    Args:
        csd_vectors (dict[str, pd.Series]): {dataset name: series w/ 1 CSD vector (list / array, index i
            corresponds to charge state i + 1) per peptide}

    Returns:
        pd.DataFrame: 1 column per dataset (same order as csd_vectors), index "Observed charge states" holding
            the combinations of all datasets, 0 for combinations not observed in a dataset

    Author: Ayla Schröder
    """
    counts = {}
    for name, ser in csd_vectors.items():
        observed_cs = ser.apply(lambda vec: tuple(i + 1 for i, val in enumerate(vec) if val > 0))
        counts[name] = observed_cs.value_counts()

    cs_combis = pd.DataFrame(counts).fillna(0)

    # sort by number of observed CS, then by the CS themselves
    cs_combis = cs_combis.loc[sorted(cs_combis.index, key=lambda cs: (len(cs), cs))]
    cs_combis.index = [", ".join(str(cs) for cs in combi) for combi in cs_combis.index]
    cs_combis.index.name = "Observed charge states"

    return cs_combis


def has_skipped_cs(cs_combinations: pd.Index) -> pd.Series:
    """Whether a combination of observed charge states (e.g. "2, 4", see count_observed_cs_combinations()) skips a
    charge state between its lowest & highest one.

    Author: Ayla Schröder
    """
    observed = [[int(cs) for cs in combi.split(", ")] for combi in cs_combinations]
    return pd.Series([cs[-1] - cs[0] + 1 > len(cs) for cs in observed], index=cs_combinations)


def label_categories_vs_reference(
    df: pd.DataFrame,
    reference: pd.DataFrame,
    min_votes: int = 3,
    few_votes_category: str | None = None,
    sequence_column: str = "proforma",
    label_column: str = "dominant_cs",
) -> pd.Series:
    """Categorize every peptide of df by whether it is in the reference data (e.g. the training data of a model) &
    whether its label matches the majority label of the reference.

    Every row of the reference is 1 vote for its label, e.g. 1 vote per raw file (1 row per peptide & raw file) or
    per project (1 row per peptide & project). Majority label: the most frequent label (ties: the lowest).

    Args:
        df (pd.DataFrame): peptides to categorize, w/ sequence_column & label_column
        reference (pd.DataFrame): reference peptides, w/ sequence_column & label_column
        min_votes (int, optional): min. nr. of votes for a meaningful majority label. Defaults to 3.
        few_votes_category (str, optional): name of the category of peptides w/ < min_votes votes. Defaults to None:
            "seen in < {min_votes} reference rows".
        sequence_column (str, optional): Defaults to "proforma".
        label_column (str, optional): Defaults to "dominant_cs".

    Returns:
        pd.Series: per row of df (same index): "unseen" | few_votes_category | "seen, majority label" |
            "seen, minority label"

    Author: Ayla Schröder
    """
    if few_votes_category is None:
        few_votes_category = f"seen in < {min_votes} reference rows"
    counts = reference.groupby([sequence_column, label_column]).size().unstack(fill_value=0)
    n_votes = counts.sum(axis=1).reindex(df[sequence_column]).values
    is_majority = counts.idxmax(axis=1).reindex(df[sequence_column]).values == df[label_column].values
    return pd.Series(
        np.select(
            [np.isnan(n_votes), n_votes < min_votes, is_majority],
            ["unseen", few_votes_category, "seen, majority label"],
            "seen, minority label",
        ),
        index=df.index,
    )


def dominant_cs_agreement(query: pd.Series, references: dict[str, pd.Series]) -> pd.DataFrame:
    """Per reference dataset: nr. of peptides shared w/ the query dataset & the fraction of them w/ the same dom. CS.

    Args:
        query (pd.Series): dominant CS per peptide (index: peptide, unique)
        references (dict[str, pd.Series]): {dataset name: dominant CS per peptide (index: peptide, unique)}

    Returns:
        pd.DataFrame: 1 row per reference: name, n_shared, dom_cs_agreement

    Author: Ayla Schröder
    """
    rows = []
    for name, ref in references.items():
        shared_query, shared_ref = query.align(ref, join="inner")
        rows.append(
            {
                "name": name,
                "n_shared": len(shared_query),
                "dom_cs_agreement": (shared_query == shared_ref).mean(),
            }
        )
    return pd.DataFrame(rows)


def dominant_cs_counts_elsewhere(
    peptides: pd.Series,
    dominant_cs: pd.Series,
    charges: np.ndarray,
    within: pd.Series | None = None,
    exclude: pd.Series | None = None,
) -> np.ndarray:
    """Per peptide observation (row, e.g. peptide in 1 raw file): how often each charge state is the dominant CS of
    the same peptide in the OTHER observations.

    Args:
        peptides (pd.Series): peptide of every observation
        dominant_cs (pd.Series): dominant CS of every observation (same index)
        charges (np.ndarray): the charge states, i.e. the columns of the result
        within (pd.Series, optional): only count observations of the same group, e.g. the dataset of every observation
            (--> other raw files of the same dataset). Defaults to None: all observations of the peptide.
        exclude (pd.Series, optional): leave out all observations of the own group, e.g. the dataset of every
            observation (--> other datasets). Defaults to None: leave out only the observation itself.

    Returns:
        np.ndarray: shape (n observations, len(charges))

    Author: Ayla Schröder
    """
    onehot = pd.get_dummies(dominant_cs).reindex(columns=charges, fill_value=0).astype(int)
    keys = [peptides] if within is None else [peptides, within]
    counts = onehot.groupby(keys).transform("sum")
    own = onehot if exclude is None else onehot.groupby([peptides, exclude]).transform("sum")
    return (counts - own).to_numpy()


def pct_w_other_dominant_cs(
    dominant_cs: pd.Series, groups: pd.Series, counts_other: np.ndarray, n_charges: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Per group (e.g. raw file): % of its peptides w/ >= 1 other observation w/ the dominant CS = own + delta.

    Args:
        dominant_cs (pd.Series): dominant CS of every peptide observation (1-based)
        groups (pd.Series): group of every observation (same order)
        counts_other (np.ndarray): dominant CS counts in the other observations, see dominant_cs_counts_elsewhere()
        n_charges (int): number of charge states (columns of counts_other)

    Returns:
        tuple[pd.DataFrame, np.ndarray]:
            per group: 1 column per occurring delta (not exclusive: 1 peptide can count for several deltas) & "any"
                (>= 1 other observation w/ any other dominant CS), in %; denominator: the observations of the group
                w/ >= 1 other observation
            mask of the observations w/ >= 1 other observation (= denominator)

    Author: Ayla Schröder
    """
    has_other = counts_other.sum(axis=1) >= 1
    own_idx = dominant_cs.to_numpy() - 1
    other_cs_present = counts_other > 0
    other_cs_present[np.arange(len(own_idx)), own_idx] = False  # only OTHER dominant CS
    per_delta = {"any": other_cs_present.any(axis=1)}
    for d in range(-(n_charges - 1), n_charges):
        if d == 0:
            continue
        target = own_idx + d
        valid = (target >= 0) & (target < n_charges)
        hit = np.zeros(len(own_idx), dtype=bool)
        hit[valid] = other_cs_present[np.flatnonzero(valid), target[valid]]
        if hit[has_other].any():
            per_delta[d] = hit
    pct = pd.DataFrame(per_delta).assign(group=groups.to_numpy())[has_other].groupby("group").mean().mul(100)
    pct.index.name = groups.name
    return pct, has_other
