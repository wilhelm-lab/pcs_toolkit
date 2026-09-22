"""Inference using the pretrained dom. CS Model in AlphaPeptDeep

The pretrained model is available in this branch of AlphaPeptDeep: git+https://github.com/MannLabs/alphapeptdeep.git@0d1c7fc5d8445a17fe4aa0163def16ee82f3ff2e

Code here builds upon a Jupyter notebook shared by Mohamed Sameh & Georg Wallmann 04.11.2025

use env: `peptdeep_cuda121_env_mini_AyS`

Author: Ayla Schröder
"""

import torch, torchvision
from peptdeep.pretrained_models import ModelManager

import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re
import argparse

from alphabase.constants.modification import MOD_DF


def extract_sequence(proforma):
    # Remove everything between [] including the brackets
    sequence = re.sub(r'\[.*?\]', '', proforma)
    # Remove leading/trailing -
    sequence = sequence.strip('-')
    return sequence


def translate_mods(proforma):
    mods = []
    mod_sites = []
    
    # First, extract the sequence without modifications
    sequence = extract_sequence(proforma)
    
    # Handle N-terminal modifications first (special cases)
    if proforma.startswith('[UNIMOD:1]-'):
        mods.append('Acetyl@Any_N-term')
        mod_sites.append('1')
    elif proforma.startswith('[UNIMOD:27]-'):
        mods.append('Glu->pyro-Glu@E^Any_N-term')
        mod_sites.append('1')
    
    # Handle residue-specific modifications
    # Process modifications in order of appearance    
    for match in re.finditer(r'([A-Z])\[UNIMOD:(\d+)\]', proforma):
        proforma_start = match.start()
        aa, unimod_id = match.groups()
        unimod_id = int(unimod_id)
        
        # Map specific modifications based on amino acid and UNIMOD ID
        if unimod_id == 4 and aa == 'C':
            mods.append('Carbamidomethyl@C')
        elif unimod_id == 35 and aa == 'M':
            mods.append('Oxidation@M')
        elif unimod_id == 7:
            if aa == 'N':
                mods.append('Deamidated@N')
            elif aa == 'Q':
                mods.append('Deamidated@Q')
        elif unimod_id == 21:
            if aa == 'S':
                mods.append('Phospho@S')
            elif aa == 'T':
                mods.append('Phospho@T')
        
        # Calculate modification site (1-based)
        # Count amino acids up to this point (excluding modifications)
        clean_seq = extract_sequence(proforma[:proforma_start])
        mod_sites.append(str(len(clean_seq) + 1))
    
    return (';'.join(mods) if mods else '', 
            ';'.join(mod_sites) if mod_sites else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument('--input', type=str, required=True, help='Path to input parquet file with peptide sequences in proforma notation')
    parser.add_argument('--outdir', type=str, required=True, help='Path to output dir for predictions')
    parser.add_argument('--probability_cutoff', type=float, default=0.3, help='Probability cutoff for charge prediction (default: 0.3)')

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(f'Input file: {args.input} with {df.shape[0]} entries loaded, {df["proforma"].nunique()} unique peptide sequences')
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    # first intialization it automatically downloads all pretrained models
    model_manager = ModelManager()

    # parse proforma sequence to peptdeep notation, generate 3 columns from proforma column
    # sequence column: remove all modifications from proforma
    # mods column: list of modifications present in proforma, but translated to alphabase format (use info from MOD_DF), modifications of the same sequence combined in 1 string, internally separated by ';'
    # mod_sites column: list of modification sites (1-based) present in proforma, modification sites of the same sequence combined in 1 string, internally separated by ';'

    df['sequence'] = df['proforma'].apply(extract_sequence)
    df[['mods', 'mod_sites']] = df['proforma'].apply(lambda x: pd.Series(translate_mods(x)))

    # predict per sequence & mod (unique)
    pept_deep_input = df[['sequence', 'mods', 'mod_sites']].drop_duplicates()
    print(pept_deep_input.shape, "peptdeep input shape")

    pc = model_manager.predict_charge(
        psm_df=pept_deep_input,
        min_precursor_charge=1,
        max_precursor_charge=6,
        charge_prob_cutoff=args.probability_cutoff
    )
    print(pc.shape, "predicted output shape, may contain several predictions per sequence/mod combination, depending on charge_prob_cutoff")

    # reduce to one prediction per sequence/mod combination, keep the one with highest charge_prob
    pc_filt = pc.sort_values('charge_prob', ascending=False).drop_duplicates(
        subset=['sequence', 'mods', 'mod_sites'],
        keep='first'   # keep the one with highest charge_prob
    )
    print(pc_filt.shape, "filtered predicted output shape, one prediction per sequence/mod combination")

    # merge predictions back to precursor_df
    predicted_charges = df.merge(
        pc_filt,
        on=['sequence', 'mods', 'mod_sites'],
        how='left'
    )
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / 'predicted_charges.parquet', index=False)
    