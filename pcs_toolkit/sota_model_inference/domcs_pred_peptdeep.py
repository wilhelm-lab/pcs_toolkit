"""Inference using the pretrained dom. CS Model in AlphaPeptDeep

The pretrained model is available in this branch of AlphaPeptDeep:
git+https://github.com/MannLabs/alphapeptdeep.git@0d1c7fc5d8445a17fe4aa0163def16ee82f3ff2e

Code here builds upon a Jupyter notebook shared by Mohamed Sameh & Georg Wallmann 04.11.2025

use env: `peptdeep_cuda121_env_mini_AyS`

Author: Ayla Schröder
"""

import argparse
from pathlib import Path

import pandas as pd
from peptdeep.pretrained_models import ModelManager

try:
    from pcs_toolkit.sota_model_inference.sequence_encoding import translate_mods_to_peptdeep, unmodified_sequence
except ModuleNotFoundError:  # run as a script in a sota env w/o pcs_toolkit installed (e.g. python 3.9)
    from sequence_encoding import translate_mods_to_peptdeep, unmodified_sequence  # type: ignore[no-redef]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input parquet file with peptide sequences in proforma notation",
    )
    parser.add_argument("--outdir", type=str, required=True, help="Path to output dir for predictions")
    parser.add_argument(
        "--probability_cutoff", type=float, default=0.3, help="Probability cutoff for charge prediction (default: 0.3)"
    )

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(
        f"""Input file: {args.input} with {df.shape[0]} entries loaded,
        {df["proforma"].nunique()} unique peptide sequences"""
    )
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    # first intialization it automatically downloads all pretrained models
    model_manager = ModelManager()

    # parse proforma sequence to peptdeep notation, generate 3 columns from proforma column
    # sequence column: remove all modifications from proforma
    # mods column: list of modifications present in proforma, but translated to alphabase format (use info from MOD_DF),
    #   modifications of the same sequence combined in 1 string, internally separated by ';'
    # mod_sites column: list of modification sites (1-based) present in proforma, modification sites of the same
    #   sequence combined in 1 string, internally separated by ';'

    # peptides w/ a modification AlphaPeptDeep has no translation for (see PEPTDEEP_RESIDUE_MODS) are left out
    def _translate_or_none(proforma):
        """translate_mods_to_peptdeep(), None for unknown modifications"""
        try:
            return translate_mods_to_peptdeep(proforma)
        except ValueError:
            return None

    translated = df["proforma"].map(_translate_or_none)
    if translated.isna().any():
        print(f"{translated.isna().sum()} entries w/ modifications unknown to AlphaPeptDeep are left out")
        df, translated = df[translated.notna()].copy(), translated[translated.notna()]
    df["sequence"] = df["proforma"].apply(unmodified_sequence)
    df["mods"] = [mods for mods, _ in translated]
    df["mod_sites"] = [sites for _, sites in translated]

    # predict per sequence & mod (unique)
    pept_deep_input = df[["sequence", "mods", "mod_sites"]].drop_duplicates()
    print(pept_deep_input.shape, "peptdeep input shape")

    pc = model_manager.predict_charge(
        psm_df=pept_deep_input,
        min_precursor_charge=1,
        max_precursor_charge=6,
        charge_prob_cutoff=args.probability_cutoff,
    )
    print(
        pc.shape,
        "predicted output. May contain several predictions per sequence/mod combo, depending on charge_prob_cutoff",
    )

    # reduce to one prediction per sequence/mod combination, keep the one with highest charge_prob
    pc_filt = pc.sort_values("charge_prob", ascending=False).drop_duplicates(
        subset=["sequence", "mods", "mod_sites"],
        keep="first",  # keep the one with highest charge_prob
    )
    print(pc_filt.shape, "filtered predicted output shape, one prediction per sequence/mod combination")

    # merge predictions back to precursor_df
    predicted_charges = df.merge(pc_filt, on=["sequence", "mods", "mod_sites"], how="left")
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / "predicted_charges.parquet", index=False)
