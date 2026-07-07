# Run Commands

The following commands reproduce the main execution order used in the study. Run them from the repository root.

## Random Split: HeteroSAGE

```bash
python experiments/random_split/heterosage/01_convergence_probe.py --ingredient_feats maccs --target_feats esm
python experiments/random_split/heterosage/02_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert
python experiments/random_split/heterosage/03_early_stopping_epoch_search.py --ingredient_feats rdkit --target_feats probert
python experiments/random_split/heterosage/04_final_test.py --ingredient_feats rdkit --target_feats probert
```

## Random Split: HGT

```bash
python experiments/random_split/hgt/01_convergence_probe.py --ingredient_feats maccs --target_feats esm
python experiments/random_split/hgt/02_hyperparameter_search.py --ingredient_feats rdkit --target_feats esm
python experiments/random_split/hgt/03_early_stopping_epoch_search.py --ingredient_feats rdkit --target_feats esm
python experiments/random_split/hgt/04_final_test.py --ingredient_feats rdkit --target_feats esm
```

The HGT epoch-search script loads the selected number of heads from
`best_params.json`.

Random-split outputs are written under model-specific directories:
`results/random_split/heterosage/<ingredient_features>_<target_features>/` and
`results/random_split/hgt/<ingredient_features>_<target_features>/`.

## Semi-Cold Start: HeteroSAGE

```bash
python experiments/semi_cold_start/heterosage/00_convergence_probe.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --val_size 0.05 --random_state 66
python experiments/semi_cold_start/heterosage/01_grouped_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05
python experiments/semi_cold_start/heterosage/02_epoch_grid_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --split_random_state 66 --cv_random_state 66
python experiments/semi_cold_start/heterosage/03_final_grouped_test.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --random_state 66 --save_plot
```

For repeated final tests:

```bash
python experiments/semi_cold_start/heterosage/run_final_tests_all_features.py
```

## Semi-Cold Start: HGT

```bash
python experiments/semi_cold_start/hgt/00_convergence_probe.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --val_size 0.05 --random_state 66
python experiments/semi_cold_start/hgt/01_grouped_hyperparameter_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05
python experiments/semi_cold_start/hgt/02_epoch_grid_search.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --split_random_state 66 --cv_random_state 66
python experiments/semi_cold_start/hgt/03_final_grouped_test.py --ingredient_feats rdkit --target_feats probert --test_size 0.05 --random_state 66 --save_plot
```

For repeated final tests:

```bash
python experiments/semi_cold_start/hgt/run_final_tests_all_features.py
```

Semi-cold-start outputs are written under model-specific directories:
`results/semi_cold_start/heterosage/<ingredient_features>_<target_features>/`
and `results/semi_cold_start/hgt/<ingredient_features>_<target_features>/`.
Repeated final-test outputs are copied to each combination's `repeated_tests/`
subdirectory.
The `00_convergence_probe.py` scripts run a 1000-epoch training/validation loss
probe and write `long_trial_losses.csv` and `loss_plot.png` under each
combination's `convergence_probe/` subdirectory.

## Baseline: One-Hot GNN Random Split

```bash
python experiments/baselines/onehot_gnn_random_split/00_convergence_probe.py
python experiments/baselines/onehot_gnn_random_split/01_hyperparameter_search.py
python experiments/baselines/onehot_gnn_random_split/02_early_stopping_epoch_search.py
python experiments/baselines/onehot_gnn_random_split/03_final_test.py
```

For repeated final tests:

```bash
python experiments/baselines/onehot_gnn_random_split/run_repeated_tests.py
```

## Ablation

HeteroSAGE zero-feature ablation:

```bash
python experiments/ablation/heterosage/run_zero_feature_ablation.py
```

HGT zero-feature ablation:

```bash
python experiments/ablation/hgt/run_zero_feature_ablation.py
```

Zero-feature ablation outputs are written under
`results/ablation/<model>/<ingredient_features>_<target_features>/`.
