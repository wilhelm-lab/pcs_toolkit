"""encoding of categorical & scalar metadata for model training & inference

* for real experimental metadata, as well as project ID (PID) & raw file ID (RID)
* creates different encodings as separate columns, also creates all-zero dummy equivalents for controls

Author: Ayla Schröder
"""

from typing import Iterable

import numpy as np
import pandas as pd


def encode_metadata(
    df: pd.DataFrame, categorical_metadata_cols: Iterable = None, scalar_metadata_cols: Iterable = None
) -> pd.DataFrame:
    """Encode categorical and scalar metadata columns for model training & inference.

    For each categorical column `col`, adds:
        * `{col}_vector`: 1-hot list (all-zero = absent, for use with a dense layer)
        * `{col}_int_categ`: integer category, starting at 1 with 0 as the "absent" token (for use with embedding layer)
    For each scalar column `col`, adds:
        * `{col}_scaled`: min-max scaled value, with -1 as the "absent" token
    Each new column also gets a `dummy_` equivalent (all-zero / all-absent), used for controls.

    Categorical columns with fewer than 2 distinct non-NaN values are skipped.
    Zeros in scalar columns are treated as missing: they are replaced by NaN in the original column.

    Args:
        df: DataFrame containing the metadata columns. Modified in place.
        categorical_metadata_cols: Names of categorical columns to encode, e.g. "instrument", "raw_file", "PXD_id".
        scalar_metadata_cols: Names of numerical columns to scale, e.g. "flow_rate", "voltage", "gradient_length".

    Returns:
        The same DataFrame, with the encoded columns added.

    Author:
        Ayla Schröder
    """

    # encode categorical values, e.g. "instrument", "raw_file", "PXD_id"
    if categorical_metadata_cols is not None:
        for col in categorical_metadata_cols:
            # get the categories
            all_values = list(df[col].unique())
            if np.nan in all_values:
                all_values.remove(np.nan)
            print(all_values)

            if len(all_values) < 2:
                print("only 1 value left")

            # 1-hot encoding - used together with dense layer - "absence" implicitly encoded by all-zero vector
            df[f"{col}_vector"] = df[col].apply(lambda x: [1 if x == val else 0 for val in all_values])
            df[f"dummy_{col}_vector"] = df[f"{col}_vector"].apply(lambda x: [0 if i == 1 else i for i in x])

            # encode categories as int, including a dedicated "absent" token (0) - used together with embedding layer
            categ_lookup = {
                categ_str: numb for numb, categ_str in enumerate(all_values, start=1)
            }  # start at 1, so zero can be the "absent" token
            categ_lookup[np.nan] = 0  # absent token added, cause removed from all_values above
            df[f"{col}_int_categ"] = df[col].apply(lambda x: categ_lookup[x])
            df[f"dummy_{col}_int_categ"] = 0  # dummy is all absent token

    # min-max normalize/scale numerical values, e.g. flow_rate, voltage, gradient_length, temperature
    if scalar_metadata_cols is not None:
        for col in scalar_metadata_cols:
            df[col] = df[col].replace(0, np.nan)  # missing values need to be NaN
            df[f"{col}_scaled"] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())
            df[f"{col}_scaled"] = df[f"{col}_scaled"].fillna(-1)  # absent token
            df[f"dummy_{col}_scaled"] = -1  # dummy is all absent token

    return df
