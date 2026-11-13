"""Sequence helpers shared by the sota model inference modules (CPred, Gorshkov, Guan, AlphaPeptDeep).

Only depends on re & numpy (the modules run in different envs, partly python 3.9).

Author: Ayla Schröder
"""

from __future__ import annotations

import re

import numpy as np

# (amino acid, UNIMOD id) --> AlphaPeptDeep modification name
PEPTDEEP_RESIDUE_MODS = {
    ("C", 4): "Carbamidomethyl@C",
    ("M", 35): "Oxidation@M",
    ("N", 7): "Deamidated@N",
    ("Q", 7): "Deamidated@Q",
    ("S", 21): "Phospho@S",
    ("T", 21): "Phospho@T",
}
# N-terminal ProForma modification --> AlphaPeptDeep modification name
PEPTDEEP_N_TERM_MODS = {
    "[UNIMOD:1]-": "Acetyl@Any_N-term",
    "[UNIMOD:27]-": "Glu->pyro-Glu@E^Any_N-term",
}


def unmodified_sequence(proforma: str) -> str:
    """Amino acid sequence of a ProForma sequence, w/o modifications & termini, e.g. "[]-AC[UNIMOD:4]K-[]" -> "ACK".

    Author: Ayla Schröder
    """
    return re.sub(r"\[.*?\]", "", proforma).strip("-")


def translate_mods_to_peptdeep(proforma: str) -> tuple[str, str]:
    """Modifications & their sites of a ProForma sequence in AlphaPeptDeep format.

    Args:
        proforma (str): ProForma sequence, e.g. "[UNIMOD:1]-AM[UNIMOD:35]K-[]"

    Returns:
        tuple[str, str]: mods & mod_sites (1-based, N-term: 1), each ";"-separated, e.g.
            ("Acetyl@Any_N-term;Oxidation@M", "1;2"); empty strings w/o modifications

    Raises:
        ValueError: for a modification w/o AlphaPeptDeep translation (PEPTDEEP_RESIDUE_MODS), instead of silently
            leaving it out (mods & mod_sites would no longer match)

    Author: Ayla Schröder
    """
    mods, mod_sites = [], []
    for prefix, name in PEPTDEEP_N_TERM_MODS.items():
        if proforma.startswith(prefix):
            mods.append(name)
            mod_sites.append("1")
    for match in re.finditer(r"([A-Z])\[UNIMOD:(\d+)\]", proforma):
        aa, unimod_id = match.group(1), int(match.group(2))
        if (aa, unimod_id) not in PEPTDEEP_RESIDUE_MODS:
            raise ValueError(f"unknown modification {match.group(0)} in {proforma}")
        mods.append(PEPTDEEP_RESIDUE_MODS[(aa, unimod_id)])
        mod_sites.append(str(len(unmodified_sequence(proforma[: match.start()])) + 1))
    return ";".join(mods), ";".join(mod_sites)


def single_letter_ptm_code(sequence: str, ptm_to_letter: dict[str, str]) -> str:
    """Replace the (modified) residues & termini of a sequence by single letters, e.g. "M[UNIMOD:35]" -> "J".

    Args:
        sequence (str): ProForma sequence
        ptm_to_letter (dict[str, str]): {substring: replacement}, applied in dict order

    Author: Ayla Schröder
    """
    for ptm, letter in ptm_to_letter.items():
        sequence = sequence.replace(ptm, letter)
    return sequence


def one_hot_encode_padded(peptide: str, max_length: int, vocabulary: str, warn_unknown: bool = False) -> np.ndarray:
    """One-hot encoding of a single-letter peptide, centered by zero padding to max_length rows.

    As in the encodings of ms1searchpy (Gorshkov et al.) & Guan et al.: letters not in the vocabulary get an all-zero
    row; the front gets floor((max_length - len) / 2) padding rows, the back the rest.

    Args:
        peptide (str): single-letter peptide (see single_letter_ptm_code()), len <= max_length
        max_length (int): number of rows of the encoding
        vocabulary (str): 1 column per letter
        warn_unknown (bool, optional): print a warning for letters not in the vocabulary. Defaults to False.

    Returns:
        np.ndarray: shape (max_length, len(vocabulary))

    Author: Ayla Schröder
    """
    one_hot_peptide = np.zeros((len(peptide), len(vocabulary)))
    for j, aa in enumerate(peptide):
        if aa in vocabulary:
            one_hot_peptide[j, vocabulary.index(aa)] = 1
        elif warn_unknown:
            print(f'WARN: "{aa}" is not in vocabulary; it will be skipped')

    no_front_paddings = int((max_length - len(peptide)) / 2)
    no_back_paddings = max_length - len(peptide) - no_front_paddings
    return np.vstack(
        (
            np.zeros((no_front_paddings, len(vocabulary))),
            one_hot_peptide,
            np.zeros((no_back_paddings, len(vocabulary))),
        )
    )
