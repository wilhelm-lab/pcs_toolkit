"""Inference using the pretrained CSD Model of Gorshkov et al. 2024

The pretrained model is available as h5 file in the CPred repository: https://github.com/VilenneFrederique/CPred/blob/master/CPred/Data/Models/CPred_model_v1.h5; cloned locally

The code here is based on the model usage in CPred: https://github.com/VilenneFrederique/CPred/blob/master/CPred/CPred_main.py
use env: `cpred_py39_mini_AyS`

Author: Ayla Schröder
"""

from CPred import FeatureEngineering
from CPred import CPred_NN
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
from importlib.resources import files
import re
from typing import List


unimod_to_name_cpred = {
    '[UNIMOD:1]': 'Acetylation',
    '[UNIMOD:4]': 'Carbamidomethyl',
    '[UNIMOD:6]': 'Carboxymethyl',
    '[UNIMOD:7]': 'Deamidated',
    '[UNIMOD:21]': 'Phospho',
    '[UNIMOD:27]': 'Glu->pyro-Glu',
    '[UNIMOD:28]': 'Gln->pyro-Glu',
    '[UNIMOD:34]': 'Methyl',
    '[UNIMOD:35]': 'Oxidation',
    '[UNIMOD:36]': 'Dimethyl',
    '[UNIMOD:43]': 'HexNAc',
    '[UNIMOD:121]': 'GG',
}

def extract_unmod_sequence(proforma):
    # Remove everything between [] including the brackets
    sequence = re.sub(r'\[.*?\]', '', proforma)
    # Remove leading/trailing -
    sequence = sequence.strip('-')
    return sequence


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

    mods = []
    for seq in data['proforma']:
        mod_list = []
        # get single tokens (terminus, amino acid, or amino acid with its modification)
        splits = split_seq(seq)
        # N-terminal modification
        if 'UNIMOD:' in splits[0]:
            mod_list.append(f'1|{unimod_to_name_cpred[splits[0][:-1]]}')
        # modification of amino acid within sequence
        for index, part in enumerate(splits, start=0):
            if index == 0 or index == len(splits) - 1 or len(part) == 1:
                continue
            else:
                # try to encode modification but maybe need to extend dictionary
                try:
                    mod_list.append(f'{str(index)}|{unimod_to_name_cpred[part[1:]]}')
                except KeyError:
                    print(f'KeyError at index {index}: {part[1:]} in {splits} not defined in UNIMOD encoding.')
                    raise KeyError
        # correctly format modifications
        if len(mod_list) == 0:
            mods.append('')
        else:
            mods.append(';'.join(mod_list))

    encoded_data = data[['proforma']]
    # add column for unmodified sequence
    encoded_data['Peptide_sequence'] = encoded_data['proforma'].apply(extract_unmod_sequence)
    encoded_data['Modifications'] = mods

    return encoded_data


model_path = files('CPred').joinpath('Data', 'Models', 'CPred_model_v1.h5')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument('--input', type=str, required=True, help='Path to input parquet file with peptide sequences in proforma notation')
    parser.add_argument('--outdir', type=str, required=True, help='Path to output dir for predictions')

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(f'Input file: {args.input} with {df.shape[0]} entries loaded, {df["proforma"].nunique()} unique peptide sequences')
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    # reduce to unique sequences for prediction
    df_unique = df.drop_duplicates(subset='proforma')

    # feature engineering needs sequence & modifications separate
    parsed_cols_oi = parse_data(df_unique)

    # feature engineering -> calculation of sequence-inherent features for input, need to be saved as file
    data_features = FeatureEngineering.feature_engineering(parsed_cols_oi)
    features_path = outdir / 'data_features.parquet'
    data_features.to_parquet(features_path, index=False)

    # inference, predictions are automatically saved in the output directory
    CPred_NN.prediction_model(features_path, model_path, outdir)

    # load predictions, join to original dataframe & format
    # TODO