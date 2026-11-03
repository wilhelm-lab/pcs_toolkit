"""MS2-level charge state distribution (CSD) extraction from MaxQuant evidence.txt files

Counterpart of the MS1-level extraction of biosaur2_CSD_extraction: instead of extracting additional precursor features
from the raw MS1 data, only the MS2-identified precursors listed in evidence.txt (incl. their MaxQuant MS1 intensity)
are used. Filtering, grouping & aggregation follow the MS1 pipeline as closely as possible:
    - decoy removal & score >= 70 (as in biosaur2_CSD_extraction.processing.psm.read_MQ)
    - ProForma translation via psm_utils, incl. fixed modifications from summary.txt (as in read_MQ)
    - grouping of co-eluting charge states per raw file & modified sequence by overlapping RT windows
      (as in biosaur2_CSD_extraction.processing.feature_matching.groupPFMs)
    - one wide CSD row per feature group (as in extract_csd_of_1mq_file_per_raw), reduced to the best CSD per
      raw file & modified sequence via select_best_csd_per_sequence

Not imported in `pcs_toolkit.data_processing` on purpose: it depends on biosaur2_CSD_extraction & psm_utils.
Run as script:
`conda activate pcsTr_dlomix_torch_Nov26_mini_AyS`
`python -m pcs_toolkit.data_processing.ms2_csd_extraction --help`

Author: Ayla Schröder
"""

import argparse
import logging
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from biosaur2_CSD_extraction.common import modification_mapping
from biosaur2_CSD_extraction.processing.annotation import (
    number_of_basic_sites,
    peptide_length_unimod,
    select_best_csd_per_sequence,
)
from biosaur2_CSD_extraction.processing.psm import handle_old_mq_mods
from psm_utils.io.maxquant import MSMSReader

logger = logging.getLogger(__name__)

SEITZ_DIR = Path("/cmnfs/proj/CSD_pred/seitz_datasets")
MAPPING_TABLE = SEITZ_DIR / "biosaur_MS1_extraction" / "known_pid_rid_mapping_table.csv"
OUT_DIR = SEITZ_DIR / "MS2_extraction"

EVIDENCE_COLS = [
    "id",
    "Raw file",
    "Modified sequence",
    "Charge",
    "Mass",
    "Intensity",
    "Score",
    "Reverse",
    "Retention time",
    "Calibrated retention time",
    "Calibrated retention time start",
    "Calibrated retention time finish",
]


def find_evidence_file(project_id: str, data_dir: Path = SEITZ_DIR) -> Path:
    """Locate the evidence.txt of a project, saved somewhere below <data_dir>/<year>/<month>/<project_id>/.

    Args:
        project_id (str): project ID, e.g. "PXD029512"
        data_dir (Path, optional): root dir w/ the year dirs. Defaults to SEITZ_DIR.

    Returns:
        Path: path of the (single) evidence.txt

    Author: Ayla Schröder
    """
    hits = sorted(data_dir.glob(f"[0-9][0-9][0-9][0-9]/*/{project_id}/**/evidence.txt"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected 1 evidence.txt for {project_id}, found {len(hits)}: {hits}")
    return hits[0]


def read_fixed_mods(evidence_path: Path) -> list[str]:
    """Fixed modifications (MaxQuant notation) from the summary.txt next to evidence.txt, as in the MS1 pipeline.

    Args:
        evidence_path (Path): path of the evidence.txt

    Returns:
        list[str]: fixed modifications, e.g. ["Carbamidomethyl (C)"]; empty if there's no summary.txt

    Author: Ayla Schröder
    """
    summary_path = evidence_path.parent / "summary.txt"
    if not summary_path.exists():
        logger.warning(f"no summary.txt next to {evidence_path}, only Carbamidomethyl (C) is set as fixed mod.")
        return []
    summary = pd.read_csv(summary_path, sep="\t", low_memory=False)
    fixed_mod_cols = [
        col for col in ["Fixed modifications", "Multi modifications"] if col in summary.columns and summary[col].any()
    ]
    fixed_mods = []
    for col in fixed_mod_cols:
        fixed_mods.extend(list(set(summary[col].dropna().values)))
    return fixed_mods


def mq_to_proforma(modified_sequence: str, fixed_mod_tuples: list[tuple[str, list[str]]]) -> str:
    """Translate a MaxQuant modified sequence into the ProForma-like notation of the MS1 pipeline.

    Same steps as in biosaur2_CSD_extraction.processing.psm.read_MQ: psm_utils parsing, renaming to UNIMOD,
    applying fixed modifications, C-term mods as mods of the last AA & explicit (empty) termini. Legacy phospho
    notation (e.g. "pS") is converted before parsing, cause psm_utils can't parse it.

    Args:
        modified_sequence (str): MaxQuant modified sequence, e.g. "_(Acetyl (Protein N-term))AM(Oxidation (M))CK_"
        fixed_mod_tuples (list[tuple[str, list[str]]]): fixed modifications in psm_utils format,
            e.g. [("UNIMOD:4", ["C"])]

    Returns:
        str: e.g. "[UNIMOD:1]-AM[UNIMOD:35]C[UNIMOD:4]K-[]"

    Author: Ayla Schröder
    """
    peptidoform = MSMSReader._parse_peptidoform(
        handle_old_mq_mods(modified_sequence), 1
    )  # charge is stripped below again
    peptidoform.rename_modifications(modification_mapping)
    peptidoform.add_fixed_modifications(fixed_mod_tuples)
    peptidoform.apply_fixed_modifications()

    proforma = re.sub(r"/\d+$", "", peptidoform.proforma)
    proforma = proforma.replace("-[", "[")  # c-term modifications to modifications of the last AA
    if not proforma.endswith("-[]"):
        proforma += "-[]"
    if not proforma.startswith("["):
        proforma = "[]-" + proforma
    return proforma


def assign_feature_groups(df: pd.DataFrame) -> np.ndarray:
    """Group co-eluting entries of the same raw file & modified sequence, analog to groupPFMs of the MS1 pipeline.

    Starting from each not yet grouped entry (in order of RT start), all entries w/ an overlapping RT window
    (rt_start <= end & rt_end >= start) join its group. If some of them already belong to a group, the ungrouped ones
    are added to that (the first, in case of several) group. The mass criterion of groupPFMs is always met, cause all
    entries share the same sequence.

    Args:
        df (pd.DataFrame): entries w/ columns raw_file, modified_sequence, rt_start & rt_end, sorted by these columns

    Returns:
        np.ndarray: feature group ID per entry (unique per raw file), in row order of df

    Author: Ayla Schröder
    """
    starts = df["rt_start"].to_numpy()
    ends = df["rt_end"].to_numpy()
    keys = df["raw_file"].astype(str) + "|" + df["modified_sequence"]
    bounds = np.flatnonzero(keys.to_numpy()[1:] != keys.to_numpy()[:-1]) + 1
    bounds = np.concatenate([[0], bounds, [len(df)]])

    group_ids = np.full(len(df), -1, dtype=np.int64)
    next_id = 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi - lo == 1:  # most common case, nothing to group
            group_ids[lo] = next_id
            next_id += 1
            continue
        s, e, ids = starts[lo:hi], ends[lo:hi], group_ids[lo:hi]  # ids is a view, modified in-place
        for i in range(hi - lo):
            if ids[i] != -1:
                continue
            candidates = (s <= e[i]) & (e >= s[i])
            occupied = candidates & (ids != -1)
            if occupied.any():
                ids[candidates & ~occupied] = ids[occupied].min()
            else:
                ids[candidates] = next_id
                next_id += 1
    return group_ids


def load_filtered_evidence(
    evidence_path: Path,
    raw_files: set[str],
    min_charge: int,
    max_charge: int,
    min_score: float,
) -> pd.DataFrame:
    """Read evidence.txt, filter it & translate the modified sequences to ProForma.

    Removes decoys, entries w/ score < min_score (incl. match-between-runs entries w/o score), charge states outside
    [min_charge, max_charge], entries w/o intensity, raw files not in raw_files & sequences w/ modifications without
    UNIMOD mapping (e.g. Acetyl (K), which in the MS1 pipeline never matches a biosaur2 feature due to a wrong mass).

    Args:
        evidence_path (Path): path of the evidence.txt
        raw_files (set[str]): raw files to keep
        min_charge (int): minimum charge state
        max_charge (int): maximum charge state
        min_score (float): minimum Andromeda score

    Returns:
        pd.DataFrame: 1 row per evidence entry w/ the columns of EVIDENCE_COLS, plus raw_file, modified_sequence,
            rt_start & rt_end (uncalibrated RT window, like the RTs of biosaur2 features)

    Author: Ayla Schröder
    """
    header = pd.read_csv(evidence_path, sep="\t", nrows=0).columns
    df = pd.read_csv(
        evidence_path, sep="\t", usecols=[c for c in EVIDENCE_COLS if c in header], low_memory=False
    ).reindex(columns=EVIDENCE_COLS)
    n_total = len(df)
    df["raw_file"] = df["Raw file"].astype(str)

    keep = (
        df["raw_file"].isin(raw_files)
        & (df["Reverse"].fillna("").astype(str).str.strip() != "+")
        & (df["Score"] >= min_score)
        & df["Charge"].between(min_charge, max_charge)
        & (df["Intensity"] > 0)
    )
    logger.info(
        f"{evidence_path}: {keep.sum()} of {n_total} entries pass the filters (raw file, decoy, score, charge, "
        f"intensity); {(~df['raw_file'].isin(raw_files)).sum()} entries are from not listed raw files"
    )
    df = df[keep].copy()

    fixed_mods = read_fixed_mods(evidence_path)
    fixed_mod_tuples = [(modification_mapping[p], [p.split()[-1].strip("()")]) for p in fixed_mods]
    if ("UNIMOD:4", ["C"]) not in fixed_mod_tuples:
        fixed_mod_tuples.append(("UNIMOD:4", ["C"]))
    logger.debug(f"fixed modifications: {fixed_mod_tuples}")

    proforma = {s: mq_to_proforma(s, fixed_mod_tuples) for s in df["Modified sequence"].unique()}
    df["modified_sequence"] = df["Modified sequence"].map(proforma)

    unmapped = df["modified_sequence"].str.contains(r"\[(?!UNIMOD:\d+\])[^\]]+\]")
    if unmapped.any():
        mods = df.loc[unmapped, "modified_sequence"].str.findall(r"\[(?!UNIMOD:\d+\])([^\]]+)\]").explode()
        logger.info(
            f"dropping {unmapped.sum()} entries w/ unmapped modifications (# occurrences): "
            f"{mods.value_counts().to_dict()}"
        )
        df = df[~unmapped]

    # uncalibrated RT window: shift calibrated start & finish by the calibration offset of the entry
    calib_offset = df["Calibrated retention time"] - df["Retention time"]
    df["rt_start"] = df["Calibrated retention time start"] - calib_offset
    df["rt_end"] = df["Calibrated retention time finish"] - calib_offset
    no_rt = df[["rt_start", "rt_end"]].isna().any(axis=1)
    if no_rt.any():
        logger.warning(f"dropping {no_rt.sum()} entries w/o RT window")
        df = df[~no_rt]

    return df


def aggregate_csds(df: pd.DataFrame) -> pd.DataFrame:
    """Group co-eluting charge states & pivot them into 1 wide CSD row per feature group, analog to aggregate_csd.

    In case a charge state occurs several times within a feature group, the entry w/ the highest intensity is kept
    (in the MS1 pipeline, the feature w/ the highest apex intensity is kept for consecutive duplicates).

    Args:
        df (pd.DataFrame): filtered evidence, as returned by load_filtered_evidence()

    Returns:
        pd.DataFrame: 1 row per feature group, w/ 1 column per observed charge state (str) holding the intensity,
            plus raw_file, modified_sequence, feature_source, evidence_ids, feature_group_id, andromeda_scores,
            min_andromeda_score, mean_calib_mass, mean_rt_apex, min_rt_start & max_rt_end; sorted column names

    Author: Ayla Schröder
    """
    df = df.sort_values(["raw_file", "modified_sequence", "rt_start", "rt_end"], kind="mergesort")
    df["feature_group_id"] = assign_feature_groups(df)
    df["charge"] = df["Charge"].astype(int).astype(str)

    n_before = len(df)
    df = df.sort_values("Intensity", ascending=False, kind="mergesort").drop_duplicates(["feature_group_id", "charge"])
    logger.debug(f"removed {n_before - len(df)} duplicate charge states within feature groups")

    group_cols = ["raw_file", "feature_group_id"]
    intensities = df.pivot(index=group_cols, columns="charge", values="Intensity")
    meta = df.groupby(group_cols).agg(
        modified_sequence=("modified_sequence", "first"),
        evidence_ids=("id", list),
        andromeda_scores=("Score", list),
        min_andromeda_score=("Score", "min"),
        mean_calib_mass=("Mass", "mean"),
        mean_rt_apex=("Retention time", "mean"),
        min_rt_start=("rt_start", "min"),
        max_rt_end=("rt_end", "max"),
    )
    csd_table = intensities.join(meta).reset_index()
    csd_table.columns.name = None
    csd_table["feature_source"] = "maxquant_evidence"
    csd_table["feature_group_id"] = csd_table["feature_group_id"].astype(str)
    return csd_table.reindex(columns=sorted(csd_table.columns))


def extract_ms2_csds_of_project(
    project_id: str,
    mapping: pd.DataFrame,
    out_dir: Path = OUT_DIR,
    data_dir: Path = SEITZ_DIR,
    min_charge: int = 1,
    max_charge: int = 6,
    min_score: float = 70,
    overwrite: bool = False,
) -> Path | None:
    """Full MS2-level CSD extraction of 1 project, saved as <out_dir>/<project_id>_ms2_csd_per_raw.parquet.

    Args:
        project_id (str): project ID, e.g. "PXD029512"
        mapping (pd.DataFrame): known_pid_rid_mapping_table, w/ columns PXD_id, raw_file, PXD_id_int_categ &
            raw_file_int_categ; only the raw files listed there are used
        out_dir (Path, optional): output dir. Defaults to OUT_DIR.
        data_dir (Path, optional): root dir of the project dirs. Defaults to SEITZ_DIR.
        min_charge (int, optional): minimum charge state. Defaults to 1.
        max_charge (int, optional): maximum charge state. Defaults to 6.
        min_score (float, optional): minimum Andromeda score. Defaults to 70.
        overwrite (bool, optional): re-process, if the output exists already. Defaults to False.

    Returns:
        Path | None: path of the output file; None if no CSDs are left

    Author: Ayla Schröder
    """
    out_path = out_dir / f"{project_id}_ms2_csd_per_raw.parquet"
    if out_path.exists() and not overwrite:
        logger.info(f"{out_path} exists already, skipping {project_id}")
        return out_path

    project_mapping = mapping[mapping["PXD_id"] == project_id].copy()
    project_mapping["raw_file"] = project_mapping["raw_file"].astype(str)

    evidence_path = find_evidence_file(project_id, data_dir)
    evidence = load_filtered_evidence(
        evidence_path, set(project_mapping["raw_file"]), min_charge, max_charge, min_score
    )
    if evidence.empty:
        logger.warning(f"{project_id}: no evidence entries left after filtering, nothing written")
        return None

    csd_table = aggregate_csds(evidence)
    logger.info(f"{project_id}: {len(csd_table)} feature groups from {len(evidence)} evidence entries")

    # reduce to 1 CSD per seq. & raw file based on max. nr. of CS & andromeda score
    charge_cols = [str(z) for z in range(min_charge, max_charge + 1)]
    combined = pd.concat(
        [select_best_csd_per_sequence(raw_df, charge_cols) for _, raw_df in csd_table.groupby("raw_file")], axis=0
    )

    # further annotation, as in the MS1 pipeline
    combined["proforma"] = combined["modified_sequence"]
    combined["peptide_length"] = combined["proforma"].apply(peptide_length_unimod)
    combined["number_of_basic_sites"] = combined["proforma"].apply(number_of_basic_sites)
    combined = combined.merge(
        project_mapping[["PXD_id", "raw_file", "PXD_id_int_categ", "raw_file_int_categ"]], on="raw_file", how="left"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False)
    logger.info(f"{project_id}: wrote {len(combined)} CSDs ({combined['raw_file'].nunique()} raw files) to {out_path}")
    return out_path


def _run_project(kwargs: dict) -> Path | None:
    """Wrapper for multiprocessing, logs errors instead of stopping the other projects."""
    try:
        return extract_ms2_csds_of_project(**kwargs)
    except Exception:
        logger.exception(f"{kwargs['project_id']}: MS2-level CSD extraction failed")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mapping_table", type=Path, default=MAPPING_TABLE, help="known PID-RID mapping table")
    parser.add_argument("--data_dir", type=Path, default=SEITZ_DIR, help="root dir w/ the <year>/<month>/<project>")
    parser.add_argument("--out_dir", type=Path, default=OUT_DIR, help="output dir")
    parser.add_argument("--projects", nargs="+", help="subset of project IDs. Defaults to all in the mapping table")
    parser.add_argument("--min_charge", type=int, default=1, help="minimum charge state. Defaults to 1")
    parser.add_argument("--max_charge", type=int, default=6, help="maximum charge state. Defaults to 6")
    parser.add_argument("--min_score", type=float, default=70, help="minimum Andromeda score. Defaults to 70")
    parser.add_argument("--n_jobs", type=int, default=8, help="projects processed in parallel. Defaults to 8")
    parser.add_argument("--overwrite", action="store_true", help="re-process existing outputs")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(processName)s %(levelname)s %(message)s",
    )

    mapping = pd.read_csv(args.mapping_table)
    projects = args.projects or sorted(mapping["PXD_id"].unique())
    jobs = [
        dict(
            project_id=p,
            mapping=mapping,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            min_charge=args.min_charge,
            max_charge=args.max_charge,
            min_score=args.min_score,
            overwrite=args.overwrite,
        )
        for p in projects
    ]
    with Pool(min(args.n_jobs, len(jobs))) as pool:
        results = pool.map(_run_project, jobs, chunksize=1)

    failed = [p for p, r in zip(projects, results) if r is None]
    logger.info(f"done: {len(projects) - len(failed)} of {len(projects)} projects written; failed/empty: {failed}")


if __name__ == "__main__":
    main()
