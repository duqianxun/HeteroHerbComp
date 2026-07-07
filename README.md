# GNN-based Prediction of Herbal Compatibility for Atopic Dermatitis

This repository provides the experiment scripts for a heterogeneous graph neural network framework that predicts herb-pair compatibility in traditional Chinese medicine formulas for atopic dermatitis. The input data are hosted in the associated Zenodo record under restricted access.

Two graph encoders are included:

- **HeteroSAGE**, implemented with relation-specific SAGEConv layers.
- **HGT**, implemented with HGTConv for heterogeneous graph attention.

The graph contains herbs, ingredients, and protein targets. Herb-pair compatibility scores are predicted from learned herb embeddings.

## Repository Structure

```text
data/
  Place the downloaded Zenodo data files here.
docs/
  Data and experiment documentation.
experiments/
  random_split/
    heterosage/
    hgt/
  semi_cold_start/
    heterosage/
    hgt/
  ablation/
    heterosage/
    hgt/
  baselines/
    onehot_gnn_random_split/
```

## Data

The input data files are available from the associated Zenodo record:

```text
Zenodo record: 10.5281/zenodo.21123347
```

After obtaining access and downloading the files, place them directly under the repository `data/` directory. The expected layout is:

```text
data/
  com_shuru.xlsx
  ingredient_shuru.xlsx
  ingredient_target_known_final.xlsx
  ingredients_target_predict_final.xlsx
  herb_features.csv
  ingredient_features_maccs.csv
  ingredient_features_morgan.csv
  ingredient_features_rdkit.csv
  target_features_esm.csv
  target_features_probert.csv
```

The required files are:

- `com_shuru.xlsx`: herb-pair compatibility labels.
- `ingredient_shuru.xlsx`: herb-ingredient relationships.
- `ingredient_target_known_final.xlsx`: known ingredient-target relationships.
- `ingredients_target_predict_final.xlsx`: predicted ingredient-target relationships.
- `herb_features.csv`: herb attribute features.
- `ingredient_features_maccs.csv`, `ingredient_features_morgan.csv`, `ingredient_features_rdkit.csv`: ingredient fingerprints.
- `target_features_esm.csv`, `target_features_probert.csv`: protein target embeddings.

See `docs/DATA_FILES.md` for details.

## Installation

The experiments were designed for Linux/WSL with CUDA support when available.

```bash
pip install -r requirements.txt
```

PyTorch and PyTorch Geometric installation may depend on the local CUDA version. If needed, install them following the official version-specific instructions before installing the remaining packages.

## Running Experiments

Scripts can be launched from the repository root. They automatically locate the `data/` directory.

Random split HeteroSAGE:

```bash
python experiments/random_split/heterosage/01_convergence_probe.py --ingredient_feats maccs --target_feats esm
python experiments/random_split/heterosage/02_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert
python experiments/random_split/heterosage/03_early_stopping_epoch_search.py --ingredient_feats rdkit --target_feats probert
python experiments/random_split/heterosage/04_final_test.py --ingredient_feats rdkit --target_feats probert
```

Random split HGT:

```bash
python experiments/random_split/hgt/01_convergence_probe.py --ingredient_feats maccs --target_feats esm
python experiments/random_split/hgt/02_hyperparameter_search.py --ingredient_feats rdkit --target_feats esm
python experiments/random_split/hgt/03_early_stopping_epoch_search.py --ingredient_feats rdkit --target_feats esm
python experiments/random_split/hgt/04_final_test.py --ingredient_feats rdkit --target_feats esm
```

Semi-cold-start HeteroSAGE:

```bash
python experiments/semi_cold_start/heterosage/00_convergence_probe.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --val_size 0.05 --random_state 66
python experiments/semi_cold_start/heterosage/01_grouped_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05
python experiments/semi_cold_start/heterosage/02_epoch_grid_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --split_random_state 66 --cv_random_state 66
python experiments/semi_cold_start/heterosage/03_final_grouped_test.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --random_state 66 --train_seed 1 --save_plot
```

Semi-cold-start HGT:

```bash
python experiments/semi_cold_start/hgt/00_convergence_probe.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --val_size 0.05 --random_state 66
python experiments/semi_cold_start/hgt/01_grouped_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05
python experiments/semi_cold_start/hgt/02_epoch_grid_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --split_random_state 66 --cv_random_state 66
python experiments/semi_cold_start/hgt/03_final_grouped_test.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --random_state 66 --train_seed 1 --save_plot
```

One-hot GNN baseline:

```bash
python experiments/baselines/onehot_gnn_random_split/01_hyperparameter_search.py
python experiments/baselines/onehot_gnn_random_split/02_early_stopping_epoch_search.py
python experiments/baselines/onehot_gnn_random_split/03_final_test.py
```

Additional command sequences are listed in `docs/RUN_COMMANDS.md`.

## Outputs

Result files are not included in this repository. Running the experiment scripts will
generate metrics, predictions, plots, or intermediate tables under `results/`.
Outputs are separated by experiment type, model, and feature combination, for example:

- `results/random_split/heterosage/rdkit_probert/`
- `results/random_split/hgt/rdkit_esm/`
- `results/semi_cold_start/heterosage/rdkit_probert/`
- `results/semi_cold_start/hgt/rdkit_probert/`
- `results/ablation/heterosage/rdkit_esm/`
- `results/ablation/hgt/maccs_esm/`
