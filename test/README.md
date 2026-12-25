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

The script exports the two activity tables, generates features in the `nesso` environment, then fits, evaluates and plots in the `moleculeace` environment. It then runs the pooling-strategy benchmark.

To rerun only the pooling comparison after the activity tables already exist:

```bash
bash test/run_pooling.sh
```

Pooling uses frozen pretrained Nesso embeddings and default `XGBRegressor(random_state=42)` settings. Atom encoding runs in `nesso`. XGBoost fitting runs in `moleculeace`. Figure export needs Plotly and Kaleido in the `nesso` environment:

```bash
conda run -n nesso python3 -m pip install 'plotly==5.24.1' 'kaleido==0.2.1'
```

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

## Pooling strategies

The original Nesso pipeline mean-pools atom embeddings. This follow-up asks whether other reductions of the same frozen pretrained atom matrix \(H \in \mathbb{R}^{N \times 384}\) make a better molecular vector for default XGBoost. Encoder weights are not fine-tuned. Features are not scaled, and no PCA or hyperparameter search is used. The random-weight control is kept in the files above and is not repeated here.

Unpooled embeddings are cached per unique SMILES. RDKit heavy-atom order after `RemoveHs` matches encoder output order because `featurize_smiles` walks `[atom for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1]` and `atom_to_token` is the identity. Morgan fingerprints and Nesso Mean reproduced the previous XGBoost scores when the pooled means used the same PyTorch reduction as `encoder.encode(smiles, pool="mean")`.

### Representations

**Morgan, 2048 dimensions.** RDKit Morgan fingerprint, radius 2, 2048 bits, default settings. Each bit marks a hashed circular atom environment, so the vector is a sparse structural fingerprint rather than a pooled neural embedding.

**Nesso Mean, 384 dimensions.** The average atom embedding. It describes the typical atom and is invariant to a uniform rescaling of molecule size.

$$
h_{\mathrm{mean}} = \frac{1}{N}\sum_{i=1}^{N} H_i
$$

**Nesso Sum, 384 dimensions.** The sum of atom embeddings, \(h_{\mathrm{sum}} = \sum_{i=1}^{N} H_i\). Unlike the mean, the values grow with the number of heavy atoms.

**Nesso Max, 384 dimensions.** The per-dimension maximum, \(h_{\mathrm{max}} = \max_i H_i\). Each feature keeps the strongest atom response and ignores how many atoms share it.

**Nesso Statistical, 1536 dimensions.** Concatenates mean, standard deviation, maximum and minimum so the vector keeps both central tendency and spread. Inspired by the multiple aggregators in Principal Neighbourhood Aggregation ([Corso et al., 2020](https://arxiv.org/abs/2004.05718)):

$$
h_{\mathrm{stat}} = [h_{\mathrm{mean}} \,\|\, \mathrm{std}(H) \,\|\, h_{\mathrm{max}} \,\|\, \min_i H_i]
$$

The standard deviation uses `unbiased=False`. A molecule with one heavy atom has a zero standard-deviation block.

**Nesso Element-wise, 2304 dimensions.** Mean embeddings are computed separately for carbon, nitrogen, oxygen, sulfur, halogens (F, Cl, Br, I) and all other elements, then concatenated. This keeps a coarse chemical composition signal that a global mean can wash out. An absent group contributes a 384-dimensional zero vector.

**Nesso Autocorrelation, 1920 dimensions.** This adapts classical molecular autocorrelation descriptors to learned atom embeddings. The underlying descriptor family is the one collected by Mordred ([Moriwaki et al., 2018](https://arxiv.org/abs/1708.06017)). RDKit `Chem.GetDistanceMatrix` supplies bond distances. For each \(d \in \{1,2,3,4\}\),

$$
A_d = \frac{1}{|P_d|}\sum_{(i,j)\in P_d} H_i \odot H_j, \qquad P_d = \{(i,j): i < j,\ d_{ij}=d\}.
$$

Disconnected pairs are ignored because their RDKit distance is not in \(\{1,2,3,4\}\). Pairs are counted once. If \(P_d\) is empty, \(A_d = 0\). The molecular vector is \([h_{\mathrm{mean}} \,\|\, A_1 \,\|\, A_2 \,\|\, A_3 \,\|\, A_4]\).

### Pooling results

Macro-averaged metrics:

| Representation | Dimensions | RMSE ↓ | RMSE_cliff ↓ | Pearson ↑ | Pearson_cliff ↑ |
|---|---:|---:|---:|---:|---:|
| Morgan | 2048 | **0.684** | **0.702** | **0.815** | **0.784** |
| Nesso Mean | 384 | 0.866 | 0.868 | 0.655 | 0.639 |
| Nesso Sum | 384 | 0.872 | 0.898 | 0.650 | 0.610 |
| Nesso Max | 384 | 0.915 | 0.988 | 0.620 | 0.530 |
| Nesso Statistical | 1536 | 0.902 | 0.927 | 0.619 | 0.585 |
| Nesso Element-wise | 2304 | 0.847 | 0.942 | 0.670 | 0.585 |
| Nesso Autocorrelation | 1920 | 0.826 | 0.837 | 0.720 | 0.676 |

DRD4 (`CHEMBL219_Ki`):

| Representation | RMSE ↓ | RMSE_cliff ↓ | Pearson ↑ | Pearson_cliff ↑ |
|---|---:|---:|---:|---:|
| Morgan | **0.726** | **0.772** | **0.740** | **0.698** |
| Nesso Mean | 0.980 | 0.993 | 0.465 | 0.457 |
| Nesso Sum | 0.985 | 1.020 | 0.455 | 0.417 |
| Nesso Max | 0.999 | 1.091 | 0.428 | 0.314 |
| Nesso Statistical | 1.014 | 1.032 | 0.409 | 0.401 |
| Nesso Element-wise | 0.962 | 1.047 | 0.488 | 0.401 |
| Nesso Autocorrelation | 0.859 | 0.937 | 0.613 | 0.532 |

JAK2 (`CHEMBL2971_Ki`):

| Representation | RMSE ↓ | RMSE_cliff ↓ | Pearson ↑ | Pearson_cliff ↑ |
|---|---:|---:|---:|---:|
| Morgan | **0.643** | **0.632** | **0.890** | **0.871** |
| Nesso Mean | 0.753 | 0.742 | 0.845 | 0.821 |
| Nesso Sum | 0.760 | 0.777 | 0.845 | 0.803 |
| Nesso Max | 0.831 | 0.884 | 0.812 | 0.746 |
| Nesso Statistical | 0.789 | 0.822 | 0.828 | 0.769 |
| Nesso Element-wise | 0.733 | 0.837 | 0.852 | 0.768 |
| Nesso Autocorrelation | 0.794 | 0.737 | 0.826 | 0.820 |

Nesso Autocorrelation was the best Nesso pooling on the two-dataset average and on every DRD4 metric. On JAK2 it did not beat mean pooling for RMSE or Pearson, element-wise pooling had the lowest Nesso RMSE, and autocorrelation RMSE_cliff was 0.737 versus 0.742 for mean pooling. No Nesso pooling outperformed Morgan on these two datasets. These results should not be generalized beyond CHEMBL219_Ki and CHEMBL2971_Ki.

### Pooling files

- [results/pooling_metrics.csv](results/pooling_metrics.csv)
- [results/pooling_summary.csv](results/pooling_summary.csv)
- [results/pooling_predictions.csv](results/pooling_predictions.csv)
- [figures/pooling_comparison.png](figures/pooling_comparison.png)
- [figures/pooling_comparison.svg](figures/pooling_comparison.svg)
- [figures/pooling_comparison.html](figures/pooling_comparison.html)
- [figures/pooling_by_target.png](figures/pooling_by_target.png)
- [figures/pooling_by_target.svg](figures/pooling_by_target.svg)
- [figures/pooling_by_target.html](figures/pooling_by_target.html)

![Macro-averaged pooling comparison](figures/pooling_comparison.png)

![Per-target pooling comparison](figures/pooling_by_target.png)
