# Experiment Map

This file maps each experiment folder to its role in the study.

## Random Split

In the random split setting, herb pairs are split at the pair level. The same herb may appear in both training and test sets, but paired with different partners.
Outputs are written under `results/random_split/<model>/<ingredient_features>_<target_features>/`.

HeteroSAGE:

- `experiments/random_split/heterosage/01_convergence_probe.py`: convergence probe.
- `experiments/random_split/heterosage/02_hyperparameter_search.py`: five-fold cross-validation grid search.
- `experiments/random_split/heterosage/03_early_stopping_epoch_search.py`: early-stopping epoch selection.
- `experiments/random_split/heterosage/04_final_test.py`: final random-split test.
- `experiments/random_split/heterosage/run_repeated_tests.py`: repeated final tests.

HGT:

- `experiments/random_split/hgt/01_convergence_probe.py`: convergence probe.
- `experiments/random_split/hgt/02_hyperparameter_search.py`: five-fold cross-validation grid search.
- `experiments/random_split/hgt/03_early_stopping_epoch_search.py`: early-stopping epoch selection; loads hidden size, learning rate, and heads from `best_params.json`.
- `experiments/random_split/hgt/04_final_test.py`: final random-split test.
- `experiments/random_split/hgt/run_repeated_tests.py`: repeated final tests.

## Semi-Cold Start

In the semi-cold-start setting, test herbs are selected as anchor herbs. Every pair involving a test anchor herb is assigned to the test set.
Outputs are written under `results/semi_cold_start/<model>/<ingredient_features>_<target_features>/`.

HeteroSAGE:

- `experiments/semi_cold_start/heterosage/00_convergence_probe.py`: 1000-epoch training/validation loss probe for the grouped semi-cold-start split.
- `experiments/semi_cold_start/heterosage/01_grouped_hyperparameter_search.py`: grouped validation hyperparameter search.
- `experiments/semi_cold_start/heterosage/02_epoch_grid_search.py`: epoch grid search.
- `experiments/semi_cold_start/heterosage/03_final_grouped_test.py`: final grouped test.
- `experiments/semi_cold_start/heterosage/run_epoch_grid_all_features.py`: batch epoch-grid runner.
- `experiments/semi_cold_start/heterosage/run_final_tests_all_features.py`: batch final-test runner.

HGT:

- `experiments/semi_cold_start/hgt/00_convergence_probe.py`: 1000-epoch training/validation loss probe for the grouped semi-cold-start split.
- `experiments/semi_cold_start/hgt/01_grouped_hyperparameter_search.py`: grouped validation hyperparameter search.
- `experiments/semi_cold_start/hgt/02_epoch_grid_search.py`: epoch grid search.
- `experiments/semi_cold_start/hgt/03_final_grouped_test.py`: final grouped test.
- `experiments/semi_cold_start/hgt/run_epoch_grid_all_features.py`: batch epoch-grid runner.
- `experiments/semi_cold_start/hgt/run_final_tests_all_features.py`: batch final-test runner.

## Ablation

Zero-feature ablation outputs are written under `results/ablation/<model>/<ingredient_features>_<target_features>/`.

- `experiments/ablation/heterosage/no_graph_ablation.py`: feature-only/no-graph ablation.
- `experiments/ablation/heterosage/zero_feature_ablation_final_test.py`: HeteroSAGE zero-feature ablation final test.
- `experiments/ablation/heterosage/run_zero_feature_ablation.py`: repeated HeteroSAGE zero-feature ablation runner.
- `experiments/ablation/hgt/zero_feature_ablation_final_test.py`: HGT zero-feature ablation final test.
- `experiments/ablation/hgt/run_zero_feature_ablation.py`: repeated HGT zero-feature ablation runner for seven non-empty node-type combinations.

## Baselines

- `experiments/baselines/onehot_gnn_random_split/00_convergence_probe.py`: one-hot GNN baseline convergence probe.
- `experiments/baselines/onehot_gnn_random_split/01_hyperparameter_search.py`: five-fold hyperparameter search on the random-split training set.
- `experiments/baselines/onehot_gnn_random_split/02_early_stopping_epoch_search.py`: five-fold epoch selection with early stopping.
- `experiments/baselines/onehot_gnn_random_split/03_final_test.py`: final one-hot GNN baseline random-split test.
- `experiments/baselines/onehot_gnn_random_split/run_repeated_tests.py`: repeated final baseline tests.
