# pcs_toolkit

Utility functions for handling **precursor charge state (PCS)** data in proteomics: data processing, plotting &
inference with state-of-the-art (SOTA) charge state prediction models.

## Table of contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
- [Repository structure](#repository-structure)
- [Related repositories](#related-repositories)
- [Author & lab](#author--lab)
- [Acknowledgements](#acknowledgements)
- [License](#license)
- [How to cite](#how-to-cite)

## Overview

`pcs_toolkit` bundles the shared code used around precursor charge state (distribution) prediction, from preparing
the ground-truth data to comparing models:

| Subpackage | Content |
| --- | --- |
| `data_processing.additive_models` | additive models of the variation within groups (e.g. of the CSD of 1 peptide across raw files): fitted project / raw-file effects w/ the peptide effects eliminated & the explained share of the within-group variation |
| `data_processing.charge_states` | statistics on charge state distribution (CSD) data, e.g. observed charge state combinations, skipped charge states, dominant charge state agreement |
| `data_processing.metadata_encoding` | encoding of categorical & scalar metadata (experimental metadata, project ID (PID) & raw file ID (RID)) for model training & inference, incl. all-zero dummy controls |
| `data_processing.data_splitting` | Venn-field-like train / validation / test splitting of peptides across projects |
| `data_processing.utils` | dataframe helpers & overlapping intervals (e.g. co-eluting peptides) |
| `plotting` | charge state plots (stacked bar plots, KDEs, CS combinations), general plots (density, correlogram, PCA) & model evaluation plots (swarm & split violin plots across models, calibration modes or datasets), KDE for (half) violins |
| `sota_model_inference` | inference scripts for published, pretrained charge state models: [CPred](https://github.com/VilenneFrederique/CPred) (CSD), [Gorshkov et al. 2024](https://github.com/markmipt/ms1searchpy) (CSD), [Guan et al. 2019](https://zenodo.org/records/2652602) (CSD) & [AlphaPeptDeep](https://github.com/MannLabs/alphapeptdeep) (dominant CS) |

Typical use cases:

- exploring & describing CSD datasets
- encoding metadata & splitting data for training of e.g. the
  [PCS Transformer](https://github.com/wilhelm-lab/pcs_transformer)
- benchmarking new models against SOTA charge state predictors on the same data

## Installation

Requires Python ≥ 3.10.

```bash
git clone https://github.com/wilhelm-lab/pcs_toolkit.git
cd pcs_toolkit
pip install -e .            # add ".[dev]" for ruff & pre-commit
```

This installs the dependencies of the core package (data processing & plotting). The SOTA models need separate
environments, see below.

### Environments for the SOTA models

The SOTA models have conflicting dependencies (TensorFlow / Keras versions, partly Python 3.9), so each one runs in
its own environment. Pinned requirements are provided in `pcs_toolkit/sota_model_inference/`:

| Model | Requirements file | Notes |
| --- | --- | --- |
| CPred | `requirements_cpred.txt` | Python 3.9; pretrained model from the CPred repository |
| Gorshkov et al. | `requirements_gorshkov.txt` | pretrained model from the ms1searchpy repository |
| Guan et al. | `requirements_gorshkov.txt` (shared) | model `.h5` from Zenodo, path passed via `--model` |
| AlphaPeptDeep | `requirements_peptdeep.txt` | dominant CS model from a specific AlphaPeptDeep commit (see module docstring) |

```bash
conda create -n pcs_cpred python=3.9
conda activate pcs_cpred
pip install -r pcs_toolkit/sota_model_inference/requirements_cpred.txt
```

The scripts also run without `pcs_toolkit` being installed in these environments (they then fall back to the local
`sequence_encoding.py`).

## Usage

### As a library

```python
from pcs_toolkit.data_processing import charge_states, metadata_encoding
from pcs_toolkit.data_processing import data_splitting  # not imported by default (heavier dependencies)
from pcs_toolkit.plotting import charge_state_plots, model_evaluation_plots
```

See the docstrings of the individual functions for their parameters.

### SOTA model inference

Each script reads an input table of peptides & writes the predictions to `--outdir`:

```bash
python pcs_toolkit/sota_model_inference/csd_pred_cpred.py      --input <table> --outdir <dir>
python pcs_toolkit/sota_model_inference/csd_pred_gorshkov.py   --input <table> --outdir <dir>
python pcs_toolkit/sota_model_inference/csd_pred_guan.py       --input <table> --outdir <dir> --model <Guan_model.h5>
python pcs_toolkit/sota_model_inference/domcs_pred_peptdeep.py --input <table> --outdir <dir> [--probability_cutoff 0.3]
```

Run a script with `--help` for the expected input format & all options.

## Repository structure

```
pcs_toolkit/
├── data_processing/        # CSD statistics, additive models, metadata encoding, data splitting, helpers
├── plotting/               # charge state, general & model evaluation plots; figure saving & colors
├── sota_model_inference/   # CPred, Gorshkov, Guan & AlphaPeptDeep inference + per-model requirements
└── logging_utils.py        # file-name-safe timestamps
```

## Related repositories

- [biosaur2_CSD_extraction](https://github.com/wilhelm-lab/biosaur2_CSD_extraction): extraction of MS1-level
  charge state distributions from raw files
- [pcs_transformer](https://github.com/wilhelm-lab/pcs_transformer): Transformer model for precursor charge state
  (distribution) prediction

## Author & lab

**Ayla Schröder** ([ayla.schroeder@tum.de](mailto:ayla.schroeder@tum.de))

[Computational Mass Spectrometry](https://www.mls.ls.tum.de/compms/) (Wilhelm lab), TUM School of Life Sciences,
Technical University of Munich, Freising, Germany · [github.com/wilhelm-lab](https://github.com/wilhelm-lab)

Questions & bug reports: please open an [issue](https://github.com/wilhelm-lab/pcs_toolkit/issues).

## Acknowledgements

Many thanks to the contributors:

- **Annette Seitz**
- **Noah Nußbaumer**

The SOTA inference scripts build on the code & pretrained models of CPred (Vilenne et al.), Gorshkov & Kjeldsen
(2024, ms1searchpy), Guan et al. (2019) & AlphaPeptDeep (MannLabs).

## License

This project is licensed under the MIT License, see [LICENSE](LICENSE). The pretrained SOTA models are not part of
this repository & are subject to the licenses of their respective sources.

## How to cite

> *Placeholder: citation of the upcoming publication will be added here.*

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {Schr{\"o}der, Ayla and TODO},
  journal = {TODO},
  year    = {TODO},
  doi     = {TODO}
}
```

If you use the SOTA model inference, please also cite the publications of the respective models.
