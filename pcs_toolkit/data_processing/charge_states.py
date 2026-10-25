"""statistics on charge state distribution (CSD) data

Author: Ayla Schröder
"""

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
