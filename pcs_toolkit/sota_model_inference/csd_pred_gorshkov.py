"""Inference using the pretrained CSD Model of Gorshkov et al. 2024

The pretrained model is available as hdf5 file in the ms1searchpy repository:
https://github.com/markmipt/ms1searchpy/blob/master/ms1searchpy/models/CSD_model_LCMSMS.hdf5; cloned locally

The code here is adjusted from the model usage in ms1searchpy:
https://github.com/markmipt/ms1searchpy/blob/9df4a941a901aac657b1c9ab5229cb49671e3c7d/ms1searchpy/main.py#L1652-L1845

use env: `ms1searchpy_gorshkov_csd_py310_mini_AyS`

Author: Ayla Schröder
"""

import argparse
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from keras import models

try:
    from pcs_toolkit.sota_model_inference.sequence_encoding import one_hot_encode_padded, single_letter_ptm_code
except ModuleNotFoundError:  # run as a script in a sota env w/o pcs_toolkit installed (e.g. python 3.9)
    from sequence_encoding import one_hot_encode_padded, single_letter_ptm_code  # type: ignore[no-redef]

# change compared to ms1searchpy: instead of translating from psi, translate from unimod notation
psi_to_single_ptm = {
    "[UNIMOD:1]-": "B",  # acetylation
    "[UNIMOD:4]": "",  # carbamidomethyl
    "M[UNIMOD:35]": "J",  # oxidation
    "S[UNIMOD:21]": "X",  # phosphorylation
    "T[UNIMOD:21]": "O",  # phosphorylation
    "Y[UNIMOD:21]": "U",  # phosphorylation
    "[]-": "",  # empty N-term
    "-[]": "",  # empty C-term
}

model_path = files("ms1searchpy").joinpath("models").joinpath("CSD_model_LCMSMS.hdf5")


# The following helpers follow ms1searchpy.main, where they are nested inside a function and are therefore not
# importable; the encoding itself is shared w/ the Guan model (sequence_encoding.py)
def reshapeOneHot(X):
    """stack the per-peptide one-hot encodings (max length, vocabulary) into the model input (n, max length,
    vocabulary)"""
    X = np.dstack(X)
    X = np.swapaxes(X, 1, 2)
    X = np.swapaxes(X, 0, 1)
    return X


def get_single_ptm_code(proforma_sequence):
    """single-letter code of a ProForma sequence (psi_to_single_ptm)"""
    return single_letter_ptm_code(proforma_sequence, psi_to_single_ptm)


def is_encodable(proforma_sequence):
    """all modifications of the sequence have a single-letter code (psi_to_single_ptm), e.g. not N[UNIMOD:7] or an
    internal K[UNIMOD:1] (their remaining "[UNIMOD:...]" text would otherwise be encoded as amino acids)"""
    return "[" not in get_single_ptm_code(proforma_sequence)


def one_hot_encode_peptide(proforma_sequence, MAX_LENGTH=40):
    """[single-letter peptide, one-hot encoding (MAX_LENGTH, vocabulary)]; ["", None] for peptides longer than
    MAX_LENGTH or w/ a modification w/o single-letter code"""
    peptide = get_single_ptm_code(proforma_sequence)
    if "[" in peptide:
        print("Peptide has a modification w/o single-letter code: ", proforma_sequence)
        return ["", None]
    if len(peptide) > MAX_LENGTH:
        print("Peptide length is larger than maximal length of ", str(MAX_LENGTH))
        return ["", None]
    # B: acetyl; J: oxidized Met; O: PhosphoT; X: PhosphoS; U: PhosphoY
    return peptide, one_hot_encode_padded(peptide, MAX_LENGTH, "KRPTNAQVSGILCMJHFYWEDBXOU", warn_unknown=True)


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

    # keep only peptides w/ modifications the model knows (psi_to_single_ptm: carbamidomethylation, M oxidation,
    # S/T/Y phosphorylation & N-terminal acetylation)
    encodable = df["proforma"].drop_duplicates()
    encodable = set(encodable[encodable.map(is_encodable)])
    df_allowed_mods = df[df["proforma"].isin(encodable)]
    print(
        f"""Filtered table with only allowed modifications: {df_allowed_mods.shape[0]},
        {df_allowed_mods["proforma"].nunique()} unique peptide sequences"""
    )

    # remove peptides > 40 tokens (amino acids + the N-terminal acetylation token B, as in one_hot_encode_peptide())
    df_allowed_mods_no_long = df_allowed_mods[
        df_allowed_mods["proforma"].map(lambda s: len(get_single_ptm_code(s))) <= 40
    ]
    print(
        f"""Filtered table with peptides <= 40 tokens: {df_allowed_mods_no_long.shape[0]},
        {df_allowed_mods_no_long["proforma"].nunique()} unique peptide sequences"""
    )

    # using only unique sequences for prediction
    unique_sequences = pd.DataFrame(df_allowed_mods_no_long.drop_duplicates("proforma")["proforma"])
    print(f"{unique_sequences.shape[0]} unique peptide sequence detected")

    # parse the sequences to one-hot encoding for the CSD model
    CSD_X = reshapeOneHot(unique_sequences["proforma"].apply(lambda s: one_hot_encode_peptide(s)[1]).values)

    # load pretrained model
    CSD_model = models.load_model(model_path, compile=False)
    CSD_model.compile()

    # prediction
    CSD_pred = CSD_model.predict(CSD_X, batch_size=2048)
    # all 6 CSs of the softmax output, as they are (ms1searchpy itself only uses CS 1-4 & renormalizes these)
    pred_cols = [f"pred_charge_{z}" for z in range(1, CSD_pred.shape[1] + 1)]
    unique_sequences[pred_cols] = CSD_pred
    print(f"Predictions ({len(pred_cols)} CSs) for {unique_sequences.shape[0]} unique peptide sequences done")

    # create a charge state distribution vector from the CS columns
    unique_sequences["csd_prediction"] = unique_sequences[pred_cols].apply(lambda x: x.tolist(), axis=1)

    # merge predictions back to original table
    predicted_charges = df.merge(unique_sequences, on="proforma", how="left")
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / "predicted_charges.parquet", index=False)
