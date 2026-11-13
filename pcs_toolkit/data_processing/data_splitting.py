"""venn-diagram venn field-like data splitting

Author: Ayla Schröder
"""

import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from IPython.display import display


def process_category(args):
    """Resolve one venn field: which sets it spans and which elements it contains.

    Takes a single tuple so it can be used with `multiprocessing.Pool.map`.

    Args:
        args (tuple): `(cat, peptide_matrix)`, with
            cat: value of the `unique_category` column identifying the venn field
            peptide_matrix: boolean matrix from `get_venn_field_dfs` (rows: elements, columns: sets)
                plus the `unique_category` column

    Returns:
        tuple: `(set_names, elements)`; names of all sets (columns) the field belongs to as a tuple,
            and the list of matrix index values (e.g. peptides) in this field

    Author:
        Ayla Schröder
    """
    cat, peptide_matrix = args
    cat_peps = peptide_matrix[peptide_matrix.unique_category == cat]
    cat_peps = cat_peps.drop("unique_category", axis=1)
    cat_sets = cat_peps.columns[cat_peps.drop_duplicates().isin([True]).any()].tolist()
    return (tuple(cat_sets), cat_peps.index.tolist())


def get_venn_field_dfs(
    major_df: pd.DataFrame,
    index_category: str = "proforma",
    field_defining_category: str = "PXD_id",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Equivalent to what happens in a venn diagram, but with numbers.

    For a dataframe major_df one column (field_defining_category) defines the sets to be compared, e.g. datasets.
    The other column (index_category) defines the elements of these sets, e.g. peptides.
    A matrix with boolean values is created where each row represents a unique value of index_category and each column
    a unique value of field_defining_category.

    The matrix is then used to define all unique combinations of field_defining_category values - corresponding to
    fields of a venn diagram.
    The function returns the matrix, as well as a dictionary mapping each of these fields to the index_category values
    it contains.
    Fields are resolved in parallel with `multiprocessing.Pool`. Also prints matrix info & displays its head (IPython).

    Args:
        major_df (pd.DataFrame): dataframe with columns index_category and field_defining_category
        index_category (str, optional): column that defines the elements of the sets, e.g. peptides.
            Defaults to "proforma".
        field_defining_category (str, optional): column that defines the sets to be compared, e.g. datasets.
            Defaults to "PXD_id".
        verbose (bool, optional): whether to print the number of elements per field. Defaults to True.

    Returns:
        Tuple[pd.DataFrame, dict]:
            peptide_dataset_matrix: boolean matrix of unique combinations of field_defining_category values across the
                index_category values
            venn_field_def: dictionary of combis of set (field_defining_category) names as keys, each mapped to a list
                with index_category values. Corresponding to one of the venn-equivalent fields.

    Author:
        Ayla Schröder
    """

    # use gt(0) in case any value is greater than 1 (crosstab returns counts) - not expecting it, but be on save side!
    peptide_dataset_matrix = pd.crosstab(major_df[index_category], major_df[field_defining_category]).gt(
        0
    )  # greater 0 turns to boolean

    # create unique ID per dataset combi
    peptide_dataset_matrix["unique_category"] = pd.factorize(peptide_dataset_matrix.apply(tuple, axis=1))[0]

    print(
        "matrix shape (incl. category column):",
        peptide_dataset_matrix.shape,
        f"# unique combis of {field_defining_category}s (== 'fields'):",
        peptide_dataset_matrix.unique_category.nunique(),
    )
    display(peptide_dataset_matrix.head(10))

    venn_field_def = {}
    if verbose:
        print(f"# of {index_category} per category/field:")

    # Create arguments for parallel processing
    categories = peptide_dataset_matrix.unique_category.unique()
    args = [(cat, peptide_dataset_matrix) for cat in categories]

    # Process in parallel
    with Pool() as pool:
        results = pool.map(process_category, args)

    # Combine results
    venn_field_def = dict(results)

    if verbose:
        for cat_sets, peptides in venn_field_def.items():
            print(
                f"\tfield #{categories[list(venn_field_def.keys()).index(cat_sets)]}", cat_sets, ": len=", len(peptides)
            )

    return peptide_dataset_matrix, venn_field_def


def split_venn_field_seq_list(seq_list: list, train_ratio: float, val_ratio: float, shuffle=True):
    """Split the elements of one venn field into train, validation and test.

    The test share is whatever remains after train_ratio and val_ratio. Lists with fewer than 3 elements
    are not split but assigned completely to train.

    Args:
        seq_list (list): elements (e.g. peptides) of one venn field
        train_ratio (float): fraction of elements for training
        val_ratio (float): fraction of elements for validation
        shuffle (bool, optional): whether to randomly permute seq_list before splitting (unseeded). Defaults to True.

    Returns:
        tuple[list, list, list]: train, validation and test elements

    Author:
        Ayla Schröder
    """
    # For very small lists, assign all to training
    if len(seq_list) < 3:
        return seq_list, [], []

    if shuffle:
        # Using numpy for faster shuffling
        seq_list = np.random.permutation(seq_list).tolist()

    total = len(seq_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    return seq_list[:train_end], seq_list[train_end:val_end], seq_list[val_end:]


def venn_field_splitting(
    df: pd.DataFrame,
    venn_field_seq_def: dict,
    outdir: Path,
    index_category: str = "proforma",
    field_defining_category: str = "PXD_id",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    n_processes: int = 16,
) -> None:
    """Split data into train/val/test per venn field and write it to parquet chunk files.

    Parallelized streaming implementation:
    - Precomputes groups (field_defining_category -> dataframe).
    - For each venn field, splits its elements via `split_venn_field_seq_list` and, for every set the field
      belongs to, writes the matching rows as a small parquet chunk file
      `repo_csd_<fieldid>_<split>_chunk<n>.parquet` to outdir (threaded).
    - The chunks are afterwards merged with `concat_chunks_on_disk`.

    Notes:
    - Threading is used because work is I/O-bound (parquet reading/writing) and to avoid
      repeated heavy pickling that would happen with multiprocessing.
    - Memory usage is reduced by writing chunks to disk immediately.
    - Chunks that fail to be written are skipped silently.

    Args:
        df (pd.DataFrame): data to split, with columns index_category and field_defining_category
        venn_field_seq_def (dict): venn field definition as returned by `get_venn_field_dfs`;
            tuples of set names mapped to lists of index_category values
        outdir (Path): directory for the chunk files, created if missing
        index_category (str, optional): column holding the elements that are split. Defaults to "proforma".
        field_defining_category (str, optional): column defining the sets, e.g. datasets. Defaults to "PXD_id".
        train_ratio (float, optional): fraction of elements per field for training. Defaults to 0.7.
        val_ratio (float, optional): fraction of elements per field for validation; the rest is test. Defaults to 0.15.
        n_processes (int, optional): number of worker threads. Defaults to 16.

    Returns:
        None

    Author:
        Ayla Schröder
    """

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Prepare group lookup once (avoids scanning full df for every fieldid)
    groups = {k: g.reset_index(drop=True) for k, g in df.groupby(field_defining_category)}

    # Thread-safe trackers
    chunk_counters = defaultdict(lambda: defaultdict(int))
    temp_files = defaultdict(lambda: defaultdict(list))
    chunk_lock = threading.Lock()

    metrics = []

    # Worker that handles a single venn field tuple
    def _process_one_field(item):
        """split 1 venn field & write its rows per set & split as chunk files; returns the chunk metrics"""
        (field_id_tuple, seq_list, tuple_idx) = item
        local_metrics = []
        try:
            train_seq, val_seq, test_seq = split_venn_field_seq_list(seq_list, train_ratio, val_ratio)
            train_set = set(train_seq) if train_seq else set()
            val_set = set(val_seq) if val_seq else set()
            test_set = set(test_seq) if test_seq else set()

            for fieldid in field_id_tuple:
                group = groups.get(fieldid)
                if group is None or group.empty:
                    continue

                # Train split (all rows when train_set empty)
                if train_set:
                    sel_train = group[group[index_category].isin(train_set)]
                else:
                    sel_train = group.copy()

                if not sel_train.empty:
                    with chunk_lock:
                        idx = chunk_counters[fieldid]["train"]
                        chunk_counters[fieldid]["train"] += 1
                    fname = outdir / f"repo_csd_{fieldid}_train_chunk{idx}.parquet"
                    try:
                        sel_train.to_parquet(fname)
                        temp_files[fieldid]["train"].append(fname)
                        local_metrics.append(
                            {field_defining_category: fieldid, "split": "train", "size": len(sel_train)}
                        )
                    except Exception:
                        # If writing fails, skip this chunk but continue processing others
                        pass

                # Val split
                if val_set:
                    sel_val = group[group[index_category].isin(val_set)]
                    if not sel_val.empty:
                        with chunk_lock:
                            idx = chunk_counters[fieldid]["val"]
                            chunk_counters[fieldid]["val"] += 1
                        fname = outdir / f"repo_csd_{fieldid}_val_chunk{idx}.parquet"
                        try:
                            sel_val.to_parquet(fname)
                            temp_files[fieldid]["val"].append(fname)
                            local_metrics.append(
                                {field_defining_category: fieldid, "split": "val", "size": len(sel_val)}
                            )
                        except Exception:
                            pass

                # Test split
                if test_set:
                    sel_test = group[group[index_category].isin(test_set)]
                    if not sel_test.empty:
                        with chunk_lock:
                            idx = chunk_counters[fieldid]["test"]
                            chunk_counters[fieldid]["test"] += 1
                        fname = outdir / f"repo_csd_{fieldid}_test_chunk{idx}.parquet"
                        try:
                            sel_test.to_parquet(fname)
                            temp_files[fieldid]["test"].append(fname)
                            local_metrics.append(
                                {field_defining_category: fieldid, "split": "test", "size": len(sel_test)}
                            )
                        except Exception:
                            pass

        except Exception:
            # Protect worker from crashing the pool; return any metrics collected so far
            return local_metrics

        return local_metrics

    # Build iterable of tasks
    tasks = []
    for tuple_idx, (field_id_tuple, seq_list) in enumerate(venn_field_seq_def.items()):
        tasks.append((field_id_tuple, seq_list, tuple_idx))

    # Use ThreadPoolExecutor for I/O bound parallelism
    with ThreadPoolExecutor(max_workers=n_processes) as exe:
        futures = {exe.submit(_process_one_field, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futures)):
            res = fut.result()
            if res:
                metrics.extend(res)
            if (i + 1) % 1000 == 0:
                print(f"Processed {i + 1} / {len(tasks)} venn fields...")

    print("done writing chunk parquet files for all venn fields")


def concat_chunks_on_disk(
    indir: Path,
    outdir: Path,
    splits=("train", "val", "test"),
    max_workers: int = 4,
    remove_chunks: bool = True,
):
    """Merge the chunk files from `venn_field_splitting` into one parquet file per (fieldid, split).

    Scan indir for `repo_csd_<fieldid>_<split>_chunk<n>.parquet` files and stream-concatenate them per
    (fieldid, split) in a memory-safe manner & save as `repo_csd_<fieldid>_<split>.parquet` to outdir.
    (fieldid, split) combinations that already have a readable final file in outdir are skipped, so an
    interrupted run can be resumed. Unreadable chunks are skipped with a warning.

    Args:
        indir (Path): directory where chunk files live
        outdir (Path): directory where concatenated files should be saved, created if missing
        splits (tuple, optional): split names to consider. Currently unused, the split names are fixed to
            train, val & test. Defaults to ("train", "val", "test").
        max_workers (int, optional): number of threads to use for concatenation. Defaults to 4.
        remove_chunks (bool, optional): whether to remove the chunk files after concatenation. Defaults to True.

    Raises:
        FileNotFoundError: if indir does not exist

    Returns:
        None

    Author:
        Ayla Schröder
    """
    if not indir.exists():
        raise FileNotFoundError(f"{indir} does not exist")
    if not outdir.exists():
        outdir.mkdir(parents=True, exist_ok=True)

    # find candidate chunk files and extract fieldids -
    # but only those, where the fieldid, split combi not yet exists in outdir
    chunk_files = list(indir.glob("repo_csd_*_chunk*.parquet"))
    chunk_re = re.compile(r"repo_csd_(?P<fieldid>.+?)_(?P<split>train|val|test)_chunk\d+\.parquet$")
    print("done finding chunk parquet files:", len(chunk_files))

    # Get list of completed parquet files and check for corruption in parallel
    def check_parquet(f):
        """f, if it's a readable (finished) parquet file, else None"""
        try:
            # Try to read the parquet file to verify it's not corrupted
            pq.read_table(f, columns=["proforma"]).to_pandas()  # Only read one column to be efficient
            return f
        except Exception:
            print(f"Warning: Corrupted parquet file found and skipped: {f}")
            return None

    candidate_files = [f for f in outdir.glob("repo_csd_*.parquet") if "chunk" not in f.name]
    finished_files = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(check_parquet, f) for f in candidate_files]
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                finished_files.append(result)

    finished_files_name_tuples = []
    if finished_files:
        finished_re = re.compile(r"repo_csd_(?P<fieldid>.+?)_(?P<split>train|val|test)\.parquet$")
        for fi in finished_files:
            mi = finished_re.search(fi.name)
            finished_files_name_tuples.append((mi.group("fieldid"), mi.group("split")))
        print("done finding finished parquet files:", len(finished_files_name_tuples))

    files_by_field_split = defaultdict(lambda: defaultdict(list))
    for p in chunk_files:
        m = chunk_re.search(p.name)
        if not m:
            continue
        fid = m.group("fieldid")
        split = m.group("split")

        if finished_files_name_tuples:
            if (fid, split) in finished_files_name_tuples:
                continue

        files_by_field_split[fid][split].append(p)

    print(f"found {len(files_by_field_split)} so far unprocessed fieldids to process, each with up to 3 splits.")

    def _concat_one(fieldid, split_name, files):
        """stream-concatenate the chunk files of 1 (fieldid, split) into its final parquet file"""
        files = [Path(p) for p in files]
        if not files:
            return fieldid, split_name, pd.DataFrame(), None

        final_path = outdir / f"repo_csd_{fieldid}_{split_name}.parquet"

        # pyarrow streaming write (most memory efficient)
        total_rows = 0
        first_table = None
        writer = None
        for idx, p in enumerate(files):
            try:
                table = pq.read_table(p)
            except Exception:
                # skip bad chunk
                print(f"Warning: skipping unreadable chunk {p}")
                continue
            if first_table is None:
                first_table = table
                writer = pq.ParquetWriter(str(final_path), first_table.schema)
                writer.write_table(first_table)
                total_rows += first_table.num_rows
            else:
                writer.write_table(table)
                total_rows += table.num_rows
        if writer:
            writer.close()

        if remove_chunks:
            for p in files:
                try:
                    p.unlink()
                except Exception:
                    pass

    # build tasks
    tasks = []
    for fid, fid_dict in files_by_field_split.items():
        for split_name, chunkfilepath_list in fid_dict.items():
            tasks.append((fid, split_name, chunkfilepath_list))

    with ThreadPoolExecutor(max_workers=max_workers) as exe:
        futures = {exe.submit(_concat_one, fid, s, files): (fid, s) for (fid, s, files) in tasks}

        for i, fut in enumerate(as_completed(futures)):
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1} / {len(tasks)} concatenated files (combi of fieldid & split).")

    print("done creating parquet files for all splitted files.")
