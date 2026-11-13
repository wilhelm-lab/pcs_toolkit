"""Inference using the pretrained CSD model of CPred (Vilenne et al.)

The pretrained model is available as h5 file in the CPred repository:
https://github.com/VilenneFrederique/CPred/blob/master/CPred/Data/Models/CPred_model_v1.h5; cloned locally

The code here is based on the model usage in CPred:
https://github.com/VilenneFrederique/CPred/blob/master/CPred/CPred_main.py

use env: `cpred_py39_mini_AyS`

Author: Ayla Schröder
"""

import argparse
import re
import warnings
from importlib.resources import files
from pathlib import Path
from typing import List

import pandas as pd
from CPred import CPred_NN, FeatureEngineering

try:
    from pcs_toolkit.sota_model_inference.sequence_encoding import unmodified_sequence
except ModuleNotFoundError:  # run as a script in a sota env w/o pcs_toolkit installed (e.g. python 3.9)
    from sequence_encoding import unmodified_sequence  # type: ignore[no-redef]

# CPred's FeatureEngineering triggers these on internal DataFrame slicing;
# harmless for our usage, but noisy on stdout. Suppress without touching the CPred repo.
warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

unimod_to_name_cpred = {
    "[UNIMOD:1]": "Acetylation",
    "[UNIMOD:4]": "Carbamidomethyl",
    "[UNIMOD:6]": "Carboxymethyl",
    "[UNIMOD:7]": "Deamidated",
    "[UNIMOD:21]": "Phospho",
    "[UNIMOD:27]": "Glu->pyro-Glu",
    "[UNIMOD:28]": "Gln->pyro-Glu",
    "[UNIMOD:34]": "Methyl",
    "[UNIMOD:35]": "Oxidation",
    "[UNIMOD:36]": "Dimethyl",
    "[UNIMOD:43]": "HexNAc",
    "[UNIMOD:121]": "GG",
}


def split_seq(sequence: str) -> List[str]:
    """
    Split the given sequence after each amino acid or after each amino acid
    with its modification. N- and C-terminus are separated from the remaining
    sequence. E.g. []-RT[UNIMOD:21]HK-[] ->
    ['[]-', 'R', 'T[UNIMOD:21]', 'H', 'K', '-[]'].

    :param str sequence: The sequence that is split.

    :return: A list containing the N- and the C-terminus, and the amino acids
            or the amino acids with its corresponding modification.
    """
    pattern = re.compile(r"(^(\[UNIMOD:\d+\]){1,2}-|[A-Z](\[UNIMOD:\d+\]){1,2}|\[\]-|-\[]|[A-Z])")
    parts = pattern.findall(sequence)
    parts = [part[0] for part in parts]
    return parts


def parse_data(data: pd.DataFrame) -> pd.DataFrame:
    """Translate the ProForma sequences of data into the CPred input format.

    Args:
        data (pd.DataFrame): w/ a "proforma" column

    Returns:
        pd.DataFrame: proforma, Peptide_sequence (unmodified) & Modifications ("<position>|<CPred name>", ";"-separated;
            N-term: position 1)

    Raises:
        KeyError: for a modification w/o CPred name (unimod_to_name_cpred)

    Author: Ayla Schröder
    """

    mods = []
    for seq in data["proforma"]:
        mod_list = []
        # get single tokens (terminus, amino acid, or amino acid with its modification)
        splits = split_seq(seq)
        # N-terminal modification
        if "UNIMOD:" in splits[0]:
            mod_list.append(f"1|{unimod_to_name_cpred[splits[0][:-1]]}")
        # modification of amino acid within sequence
        for index, part in enumerate(splits, start=0):
            if index == 0 or index == len(splits) - 1 or len(part) == 1:
                continue
            else:
                # try to encode modification but maybe need to extend dictionary
                try:
                    mod_list.append(f"{str(index)}|{unimod_to_name_cpred[part[1:]]}")
                except KeyError:
                    print(f"KeyError at index {index}: {part[1:]} in {splits} not defined in UNIMOD encoding.")
                    raise KeyError
        # correctly format modifications
        if len(mod_list) == 0:
            mods.append("")
        else:
            mods.append(";".join(mod_list))

    encoded_data = data[["proforma"]]
    # add column for unmodified sequence
    encoded_data["Peptide_sequence"] = encoded_data["proforma"].apply(unmodified_sequence)
    encoded_data["Modifications"] = mods

    return encoded_data


model_path = files("CPred").joinpath("Data").joinpath("Models").joinpath("CPred_model_v1.h5")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input parquet file with peptide sequences in proforma notation",
    )
    parser.add_argument("--outdir", type=str, required=True, help="Path to output dir for predictions")

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(
        f"""Input file: {args.input} with {df.shape[0]} entries loaded,
        {df["proforma"].nunique()} unique peptide sequences"""
    )
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    # reduce to unique sequences for prediction
    df_unique = df.drop_duplicates(subset="proforma").reset_index(drop=True)
    print(f"{df_unique.shape[0]} unique peptide sequence detected")

    # feature engineering needs sequence & modifications separate -> parse proforma
    parsed_cols_oi = parse_data(df_unique)

    # feature engineering -> calculation of sequence-inherent features for input, need to be saved as file
    data_features = FeatureEngineering.feature_engineering(parsed_cols_oi)
    features_path = outdir / "data_features.parquet"
    data_features.to_parquet(features_path, index=True)

    # inference, predictions are automatically saved in the output directory
    CPred_NN.prediction_model(features_path, model_path, outdir)

    # load predictions table (contains only the 7 CS columns)
    predictions = pd.read_csv(outdir / "Model_predictions.csv")
    print(f"Predictions done: {predictions.shape[0]}")

    # create a charge state distribution vector from the 7 columns
    predictions["csd_prediction"] = predictions[
        [
            "Probability_CS+1",
            "Probability_CS+2",
            "Probability_CS+3",
            "Probability_CS+4",
            "Probability_CS+5",
            "Probability_CS+6",
            "Probability_CS+7",
        ]
    ].apply(lambda x: x.tolist(), axis=1)

    # merge predictions back to unique sequences
    predictions_plus_seq = pd.merge(parsed_cols_oi, predictions, left_index=True, right_index=True)
    print(f"Predictions combined w/ unique sequences: {predictions_plus_seq.shape[0]}")

    # merge predictions back to original table
    predicted_charges = df.merge(predictions_plus_seq, on="proforma", how="left")
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / "predicted_charges.parquet", index=False)
