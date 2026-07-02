# Data Files

The data files are distributed through the associated Zenodo record under restricted access. After obtaining access, download the files and place them in the repository `data/` directory. The `data/` directory should then contain the source tables and precomputed features needed by the experiment scripts.

## Core Tables

- `com_shuru.xlsx`: herb-pair compatibility labels (`Herb1`, `Herb2`, `Cij`).
- `ingredient_shuru.xlsx`: herb-ingredient relationships.
- `ingredient_target_known_final.xlsx`: known ingredient-target relationships.
- `ingredients_target_predict_final.xlsx`: predicted ingredient-target relationships.

## Node Features

- `herb_features.csv`: herb attributes encoded from TCM property, flavor, and meridian information.
- `ingredient_features_maccs.csv`: MACCS molecular fingerprints.
- `ingredient_features_morgan.csv`: Morgan molecular fingerprints.
- `ingredient_features_rdkit.csv`: RDKit topological fingerprints.
- `target_features_esm.csv`: ESM protein embeddings.
- `target_features_probert.csv`: ProtBert protein embeddings.
