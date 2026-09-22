"""Inference using the pretrained CSD Model of Gorshkov et al. 2024

The pretrained model is available as hdf5 file in the ms1searchpy repository: https://github.com/markmipt/ms1searchpy/blob/master/ms1searchpy/models/CSD_model_LCMSMS.hdf5; cloned locally

The code here is adjusted from the model usage in ms1searchpy: https://github.com/markmipt/ms1searchpy/blob/9df4a941a901aac657b1c9ab5229cb49671e3c7d/ms1searchpy/main.py#L1652-L1845

use env: `ms1searchpy_gorshkov_csd_py310_mini_AyS`

Author: Ayla Schröder
"""

from keras import models
import numpy as np
import pandas as pd
from pathlib import Path
import argparse

from importlib.resources import files
import ms1searchpy


# change compared to ms1searchpy: instead of translating from psi, translate from unimod notation
psi_to_single_ptm = {'[UNIMOD:1]-': 'B',   # acetylation
                    '[UNIMOD:4]': '',   # carbamidomethyl
                    'M[UNIMOD:35]': 'J',   # oxidation
                    'S[UNIMOD:35]': 'X',   # phosphorylation
                    'T[UNIMOD:35]': 'O',   # phosphorylation
                    'Y[UNIMOD:35]': 'U',   # phosphorylation
                    '[]-': '', # empty N-term
                    '-[]': '', # empty C-term
                    }

model_path = files('ms1searchpy').joinpath('models', 'CSD_model_LCMSMS.hdf5')


# The following helpers are copied from ms1searchpy.main, where they are nested inside a function and are therefore not importable
def reshapeOneHot(X):
    X = np.dstack(X)
    X = np.swapaxes(X, 1, 2)
    X = np.swapaxes(X, 0, 1)
    return X


def get_single_ptm_code(proforma_sequence):
    sequence = proforma_sequence
    for ptm in psi_to_single_ptm:
        sequence = sequence.replace(ptm, psi_to_single_ptm[ptm])
    return sequence


def one_hot_encode_peptide(proforma_sequence, MAX_LENGTH=40):
    peptide = get_single_ptm_code(proforma_sequence)
    if len(peptide) > MAX_LENGTH:
        print('Peptide length is larger than maximal length of ', str(MAX_LENGTH))
        return ['', None]
    else:
        AA_vocabulary = 'KRPTNAQVSGILCMJHFYWEDBXOU'  # B: acetyl; J: oxidized Met; O: PhosphoT; X: PhosphoS; U: PhosphoY

        one_hot_peptide = np.zeros((len(peptide), len(AA_vocabulary)))

        for j in range(0, len(peptide)):
            try:
                aa = peptide[j]
                one_hot_peptide[j, AA_vocabulary.index(aa)] = 1
            except:
                print(f'WARN: "{aa}" is not in vocabulary; it will be skipped')

        no_front_paddings = int((MAX_LENGTH - len(peptide)) / 2)
        peptide_front_paddings = np.zeros((no_front_paddings, one_hot_peptide.shape[1]))

        no_back_paddings = MAX_LENGTH - len(peptide) - no_front_paddings
        peptide_back_paddings = np.zeros((no_back_paddings, one_hot_peptide.shape[1]))

        full_one_hot_peptide = np.vstack((peptide_front_paddings, one_hot_peptide, peptide_back_paddings))

        return peptide, full_one_hot_peptide

if __name__ == '__main__':
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)

    parser.add_argument('--input', type=str, required=True, help='Path to input parquet file with peptide sequences in proforma notation')
    parser.add_argument('--outdir', type=str, required=True, help='Path to output dir for predictions')

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    print(f'Input file: {args.input} with {df.shape[0]} entries loaded, {df["proforma"].nunique()} unique peptide sequences')
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    # remove all modifications except for carbamidomethylation, oxidation, phosphorylation & acetylation
    unimod_pattern = r'\[UNIMOD:\d+\]'
    unique_unimods = sorted(
        set(df['proforma'].drop_duplicates().str.findall(unimod_pattern).explode().dropna()),
        key=lambda s: int(s.split(':')[1].rstrip(']')),
    )
    allowed_unimods = ['[UNIMOD:1]', '[UNIMOD:4]', '[UNIMOD:35]']

    df_allowed_mods = df[~df['proforma'].str.findall(unimod_pattern).apply(lambda mods: any(mod not in allowed_unimods for mod in mods))]   
    print(f'Filtered table with only allowed modifications: {df_allowed_mods.shape[0]}, {df_allowed_mods["proforma"].nunique()} unique peptide sequences')

    # remove peptides > 40 aa
    df_allowed_mods_no_long = df_allowed_mods[df_allowed_mods['peptide_length'] <= 40]
    print(f'Filtered table with peptides <= 40 aa: {df_allowed_mods_no_long.shape[0]}, {df_allowed_mods_no_long["proforma"].nunique()} unique peptide sequences')

    # using only unique sequences for prediction
    unique_sequences = pd.DataFrame(df_allowed_mods_no_long.drop_duplicates('proforma')['proforma'])
    print(f'{unique_sequences.shape[0]} unique peptide sequence detected')

    # parse the sequences to one-hot encoding for the CSD model
    CSD_X = reshapeOneHot(unique_sequences['proforma'].apply(lambda s: one_hot_encode_peptide(s)[1]).values)

    # load pretrained model
    CSD_model = models.load_model(
        model_path,
        compile=False)
    CSD_model.compile()

    # prediction
    CSD_pred = CSD_model.predict(CSD_X, batch_size=2048)
    unique_sequences[['pred_charge_1', 'pred_charge_2', 'pred_charge_3', 'pred_charge_4']] = CSD_pred[:, :4]
    print(f'Predictions for {unique_sequences.shape[0]} unique peptide sequences done')

    # create a charge state distribution vector from the 4 columns
    unique_sequences['prediction_gorshkov'] = unique_sequences[['pred_charge_1', 'pred_charge_2', 'pred_charge_3', 'pred_charge_4']].apply(lambda x: x.tolist(), axis=1)

    # merge predictions back to original table
    predicted_charges = df.merge(
        unique_sequences,
        on='proforma',
        how='left'
    )
    print(df.shape, predicted_charges.shape)

    predicted_charges.to_parquet(outdir / 'predicted_charges.parquet', index=False)
