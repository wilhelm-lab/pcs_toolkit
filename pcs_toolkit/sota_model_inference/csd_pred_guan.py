"""Inference using the pretrained CSD Model of Guan et al. 2019.

Model is provided by the authors as an h5 file via zenodo: https://zenodo.org/records/2652602#.XP67VlxKi70
In contrast to the other sota model scripts, the model path must thus be provided as an argument to this script.

one_hot_encode_peptide & get_single_ptm_code follow the code downloaded from above zenodo (the encoding itself is
shared w/ the Gorshkov model, sequence_encoding.py).

use env: `ms1searchpy_gorshkov_csd_py310_mini_AyS`    # can use the one for Gorshkov model here, too

Author: Ayla Schröder
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

try:
    from pcs_toolkit.sota_model_inference.sequence_encoding import (
        one_hot_encode_padded,
        single_letter_ptm_code,
    )
except ModuleNotFoundError:  # run as a script in a sota env w/o pcs_toolkit installed (e.g. python 3.9)
    from sequence_encoding import (
        one_hot_encode_padded,
        single_letter_ptm_code,
    )  # type: ignore[no-redef]


psi_to_single_ptm = {
    "[UNIMOD:1]-": "B",  # Acetylation
    "[UNIMOD:28]-Q": "X",  # (Gln->pyro-Glu), N-terminal ProForma notation
    "Q[UNIMOD:28]": "X",  # (Gln->pyro-Glu)
    "[UNIMOD:5]": "O",  # Carbamylation; O is not in the vocabulary of the published model -> not encodable
    "[UNIMOD:4]": "",  # carbamidomethyl
    "M[UNIMOD:35]": "J",  # oxidation
    "N[UNIMOD:7]": "D",  # Deamidation
    "Q[UNIMOD:7]": "E",  # Deamidation
    "[]-": "",  # empty N-term
    "-[]": "",  # empty C-term
}

# vocabulary of the published model (input dim 23; the longer commented-out vocabulary of the original code isn't used)
AA_VOCABULARY = "KRPTNAQVSGILCMJHFYWEDBX"  # B: acetyl; J: oxidized Met; X: pyro_glu
MAX_LENGTH = 30


def is_encodable(psi_sequence: str, max_length: int = MAX_LENGTH) -> bool:
    """the sequence can be handled by the Guan model: every modification has a single-letter code in the model's
    vocabulary (psi_to_single_ptm, AA_VOCABULARY) & the encoded peptide (incl. the N-terminal acetylation token B)
    has <= max_length tokens"""
    encoded = get_single_ptm_code(psi_sequence)
    return "[" not in encoded and all(aa in AA_VOCABULARY for aa in encoded) and len(encoded) <= max_length


def filter_for_guan(df: pd.DataFrame, sequence_column: str) -> pd.DataFrame:
    """
    Filter df so that only data points are retained that the Guan model can handle (is_encodable()): <= 30 tokens
    and only modifications w/ a single-letter code in the model's vocabulary (N-terminal acetylation,
    carbamidomethylation, M oxidation, Gln->pyro-Glu, N/Q deamidation).

    :param pd.DataFrame df: The pd.DataFrame that is filtered.
    :param str sequence_column: The column in df that contains the modified sequences.

    :return: A pd.DataFrame that only contains the data points the Guan model can handle.
    """
    df = df.reset_index(drop=True)
    return df[df[sequence_column].map(is_encodable)]


def get_single_ptm_code(psi_sequence):
    """single-letter code of a ProForma sequence (psi_to_single_ptm)"""
    return single_letter_ptm_code(psi_sequence, psi_to_single_ptm)


def one_hot_encode_peptide(psi_sequence, max_length=MAX_LENGTH):
    """(single-letter peptide, one-hot encoding (max_length, vocabulary)); None for peptides longer than max_length"""
    peptide = get_single_ptm_code(psi_sequence)
    if len(peptide) > max_length:
        print("Peptide length is larger than maximal length of ", str(max_length))
        print(peptide)
        return None
    # AA_vocabulary = 'KRPTNAQVSGILCMJHFYWEDBXOUZÖÄÜ&%?0$'#B: acetyl; O: Carbamyl; J: oxidized Met; X:pyro_glu
    return peptide, one_hot_encode_padded(peptide, max_length, AA_VOCABULARY)  # BASE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input parquet file with peptide sequences in proforma notation",
    )
    parser.add_argument("--model", type=str, required=True, help="Path to pretrained Guan CSD model h5 file")
    parser.add_argument("--outdir", type=str, required=True, help="Path to output dir for predictions")

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(
        f"""Input file: {args.input} with {df.shape[0]} entries loaded,
        {df["proforma"].nunique()} unique peptide sequences"""
    )
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    model = keras.models.load_model(args.model)

    # reduce to unique sequences for prediction
    df_unique = df.drop_duplicates(subset="proforma").reset_index(drop=True)
    print(f"{df_unique.shape[0]} unique peptide sequence detected")

    # filter for Guan model requirements
    df_filtered = filter_for_guan(df_unique, "proforma")
    print(
        f"""Filtered table with only encodable modifications and <= 30 tokens: {df_filtered.shape[0]},
        {df_filtered["proforma"].nunique()} unique peptide sequences"""
    )

    # apply one-hot encoding & predict
    oh_peptides = np.array([oh for _peptide, oh in df_filtered["proforma"].apply(one_hot_encode_peptide)])

    predictions = model.predict(oh_peptides)

    df_filtered["csd_prediction"] = list(predictions)

    # merge predictions back to original table
    predicted_charges = df.merge(df_filtered[["csd_prediction", "proforma"]], on="proforma", how="left")
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / "predicted_charges.parquet", index=False)
