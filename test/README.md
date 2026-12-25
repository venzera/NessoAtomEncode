# MoleculeACE benchmark

This folder contains a two-dataset MoleculeACE example comparing Nesso-1 mean-pooled embeddings with Morgan fingerprints on CHEMBL219_Ki (DRD4) and CHEMBL2971_Ki (JAK2). Both endpoints are Ki.

## Setup

Set up the `nesso` environment as described in the main [README](../README.md). Install MoleculeACE in a separate Python 3.8 environment:

```bash
conda create -n moleculeace python=3.8 -y
conda activate moleculeace
python -m pip install -r test/requirements-moleculeace.txt
```

On this machine the `moleculeace` environment already existed. MoleculeACE 3.0.0, scikit-learn, pandas, NumPy, matplotlib and RDKit were already installed. XGBoost was missing, so the working environment received `xgboost==1.7.6`, which supports Python 3.8.

`conda run -n moleculeace python` can resolve a system interpreter if `python` on `PATH` is not the environment binary. The workflow therefore calls `python3` inside each environment.

## Reproduce

From the repository root:

```bash
bash test/run_benchmark.sh
```

The script exports the two activity tables, generates features in the `nesso` environment, then fits, evaluates and plots in the `moleculeace` environment.

## Activity tables

- [test_data/CHEMBL219_Ki.csv](test_data/CHEMBL219_Ki.csv)
- [test_data/CHEMBL2971_Ki.csv](test_data/CHEMBL2971_Ki.csv)

Each table keeps the original SMILES, `exp_mean [nM]`, `y`, `cliff_mol` and official `split`. `row_id` is the zero-based row index from the MoleculeACE source CSV. `target` is the exact MoleculeACE `y` value used for regression.

`y` is already the MoleculeACE log activity: `-log10(Ki [nM])`. The benchmark does not round this value and does not apply a second log transform. `exp_mean [nM]` is the untransformed mean Ki in nanomolar.

Three CHEMBL219_Ki rows failed Nesso conformer generation and are listed in [results/exclusions.csv](results/exclusions.csv). Those rows were removed from the activity tables and from both pipelines. CHEMBL2971_Ki had no exclusions.

| Dataset | Train | Test | Test cliffs |
| --- | ---: | ---: | ---: |
| CHEMBL219_Ki (DRD4) | 1490 | 372 | 148 |
| CHEMBL2971_Ki (JAK2) | 779 | 197 | 34 |

## Representations and models

Morgan features are 2048-bit RDKit fingerprints with radius 2 and otherwise default settings. Nesso features are 384-dimensional mean-pooled `NessoAtomEncoder` embeddings. Features are cached by unique SMILES and joined back to the activity tables by `dataset` and `row_id`.

Each dataset and representation is fit with `XGBRegressor(random_state=42)` using default settings. Models are trained on the official training split only. No scaling, tuning or feature concatenation is used.

## Metrics

RMSE is the test-set root mean square error on `target`. RMSE_cliff is MoleculeACE `calc_cliff_rmse` on the official test cliff flags. Pearson is the test-set Pearson correlation between predicted and true `target`. Pearson_cliff is the same correlation on the official test cliff compounds.

- [results/metrics.csv](results/metrics.csv)
- [results/summary.csv](results/summary.csv)
- [results/metrics_random.csv](results/metrics_random.csv)
- [results/summary_random.csv](results/summary_random.csv)
- [results/exclusions.csv](results/exclusions.csv)
- [figures/moleculeace.png](figures/moleculeace.png)

`summary.csv` averages each metric across the two datasets with equal weight.

## Results

On DRD4 with XGBoost, Morgan RMSE was 0.726, RMSE_cliff was 0.772, Pearson was 0.740 and Pearson_cliff was 0.698. Nesso RMSE was 0.980, RMSE_cliff was 0.993, Pearson was 0.465 and Pearson_cliff was 0.457. On JAK2 with XGBoost, Morgan RMSE was 0.643, RMSE_cliff was 0.632, Pearson was 0.890 and Pearson_cliff was 0.871. Nesso RMSE was 0.753, RMSE_cliff was 0.742, Pearson was 0.845 and Pearson_cliff was 0.821. Morgan had the lower error and the higher Pearson correlation on both targets.

The same XGBoost protocol was also run on Nesso embeddings from randomly initialized encoder weights, using PyTorch default initialization and seed 42. On DRD4, random Nesso RMSE was 1.148, RMSE_cliff was 1.133, Pearson was 0.130 and Pearson_cliff was 0.110. On JAK2, random Nesso RMSE was 1.037, RMSE_cliff was 1.104, Pearson was 0.685 and Pearson_cliff was 0.528. The two-dataset means were RMSE 1.093, RMSE_cliff 1.118, Pearson 0.408 and Pearson_cliff 0.319. Random Nesso was worse than pretrained Nesso on both targets.
