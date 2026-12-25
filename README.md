# NessoAtomEncode

Convert a SMILES string into **384 features per heavy atom** or a single vector for the whole molecule. NessoAtomEncode packages the pretrained input encoder from [Nesso-1](https://github.com/recursionpharma/nesso) for QSAR and molecular property prediction.

**1.1M parameters · 4.2 MiB checkpoint · CPU, CUDA and Apple Silicon**

RDKit generates a reference conformer from SMILES. The encoder runs before the protein–ligand Pairformer, so you can reuse the same ligand embeddings across targets. A downstream model learns the relationship between those features and activity.

## Installation

Use Python 3.10 or later. If you already have a `nesso` Conda environment with PyTorch and RDKit, activate it and skip the `pip install` step.

```bash
git clone https://github.com/venzera/NessoAtomEncode.git
cd NessoAtomEncode
python -m pip install -r requirements.txt
```

The repository includes the [encoder weights](weights/nesso_atom_encoder.pt). Inference needs no protein sequence, ESM-2 weights, CCD dictionary or full Nesso-1 checkpoint.

## Quick start

```python
from nesso_atom_encode import NessoAtomEncoder

encoder = NessoAtomEncoder(seed=42)
smiles = "NCCCO"  # 3-aminopropan-1-ol, five heavy atoms

H = encoder.encode(smiles)                 # (5, 384) atom embeddings
x = encoder.encode(smiles, pool="mean")    # (384,) molecular embedding
```

If you already have `H`, use `H.mean(dim=0)` to get the same vector without encoding the molecule again. The encoder selects MPS, CUDA or CPU in that order. Pass `device="cpu"` to select a device explicitly.

<details>
<summary><strong>Encode a molecular library</strong></summary>

```python
import numpy as np
from nesso_atom_encode import NessoAtomEncoder

encoder = NessoAtomEncoder()
smiles = ["NCCCO", "CCO", "c1ccccc1"]
X = encoder.encode_many(smiles).numpy()    # (3, 384)
np.save("nesso_embeddings.npy", X)
```

`encode_many` returns one mean-pooled vector per molecule in input order.

</details>

<details>
<summary><strong>Use the command line</strong></summary>

```bash
# One vector for the molecule
python encode_smiles.py "NCCCO" --out molecule.npy

# One vector per heavy atom
python encode_smiles.py "NCCCO" --pool none --out atoms.npy

# One mean-pooled vector per input molecule
python encode_smiles.py ligands.smi --out embeddings.npy
python encode_smiles.py ligands.csv --smiles-column smiles --out embeddings.npy
```

SMILES files use the first whitespace-separated field. CSV files use the named column, which defaults to `smiles`.

</details>

## From atom embeddings to molecular features

Each row of **H** represents one heavy atom. Each column represents one of 384 learned features. The six pooling methods start from the same frozen encoder output. Morgan fingerprints follow a separate path through the molecular graph.

```mermaid
flowchart LR
    S["SMILES"] --> E["Nesso-1 encoder"]
    E --> H["N × 384 atom features"]
    H -->|Mean| M["Column averages · 384"]
    H -->|Sum| U["Column sums · 384"]
    H -->|Max| X["Column maxima · 384"]
    H -->|Statistical| T["Mean, SD, max, min · 1,536"]
    H -->|Element-wise| G["Six group means · 2,304"]
    H -->|Autocorrelation| A["Mean and four pair blocks · 1,920"]
    S --> R["RDKit graph"]
    R -->|Elements| G
    R -->|Bond distances| A
    R -->|Radius 2| B["Morgan fingerprint · 2,048 bits"]
```

`encoder.encode` returns atom embeddings by default and supports `pool="mean"` directly. The [benchmark pooling functions](test/pooling.py) implement the other reductions.

### Worked example

For `NCCCO`, suppose **one column** of the atom matrix contains the following values. These numbers illustrate the arithmetic. The benchmark uses the actual encoder outputs.

| Heavy atom in SMILES order | N₁ | C₂ | C₃ | C₄ | O₅ |
|---|---:|---:|---:|---:|---:|
| Example feature | 2 | 1 | −1 | 3 | 4 |

Repeat each operation across all 384 columns. For methods with several outputs, concatenate the 384-value blocks in the order shown.

| Method | Operation on the example column | One value per block |
|---|---|---|
| **Mean** | Divide the sum by five atoms | `[1.8]` |
| **Sum** | Add all five values | `[9]` |
| **Max** | Keep the largest value in this column | `[4]` |
| **Statistical** | Mean, population standard deviation, maximum, minimum | `[1.8, 1.72, 4, −1]` |
| **Element-wise** | Average C, N, O, S, halogens and other atoms separately | `[1, 2, 4, 0, 0, 0]` |
| **Autocorrelation** | Mean followed by mean pair products at 1, 2, 3 and 4 bonds | `[1.8, 2.5, −1, 5, 8]` |

<details>
<summary><strong>How the four autocorrelation blocks are calculated</strong></summary>

RDKit counts bonds along the shortest path between atoms. Multiply each pair of atom vectors element by element, then average the products for pairs at the same distance.

| Distance | Pairs in N₁–C₂–C₃–C₄–O₅ | Calculation for the example column | Result |
|---|---|---|---:|
| 1 bond | 1–2, 2–3, 3–4, 4–5 | (2 − 1 − 3 + 12) / 4 | 2.5 |
| 2 bonds | 1–3, 2–4, 3–5 | (−2 + 3 − 4) / 3 | −1 |
| 3 bonds | 1–4, 2–5 | (6 + 4) / 2 | 5 |
| 4 bonds | 1–5 | 2 × 4 | 8 |

Each unordered pair contributes once. Disconnected atoms contribute no pairs. Empty distance groups and absent element groups produce zero vectors. The halogen group contains F, Cl, Br and I.

</details>

## MoleculeACE benchmark

We compared the six pooling methods with radius-2 Morgan fingerprints on **DRD4** and **JAK2**. Each target and representation used a separate `XGBRegressor(random_state=42)` with default settings and the official [MoleculeACE](https://github.com/molML/MoleculeACE) split. Three DRD4 molecules failed conformer generation and were excluded from every method.

Each score is the equally weighted average of the two target scores. Cliff metrics use only test molecules flagged as activity cliffs. Lower RMSE and higher Pearson correlation indicate better predictions.

| Representation | Features | RMSE ↓ | Cliff RMSE ↓ | Pearson ↑ | Cliff Pearson ↑ |
|---|---:|---:|---:|---:|---:|
| Morgan fingerprint | 2,048 bits | **0.684** | **0.702** | **0.815** | **0.784** |
| Nesso Mean | 384 | 0.866 | 0.868 | 0.655 | 0.639 |
| Nesso Sum | 384 | 0.872 | 0.898 | 0.650 | 0.610 |
| Nesso Max | 384 | 0.915 | 0.988 | 0.620 | 0.530 |
| Nesso Statistical | 1,536 | 0.902 | 0.927 | 0.619 | 0.585 |
| Nesso Element-wise | 2,304 | 0.847 | 0.942 | 0.670 | 0.585 |
| Nesso Autocorrelation | 1,920 | 0.826 | 0.837 | 0.720 | 0.676 |

**Morgan led on both targets.** Autocorrelation had the best two-target average among the Nesso methods, but its effect depended on the target.

- **DRD4** — Autocorrelation improved RMSE from 0.980 to 0.859 relative to mean pooling and raised Pearson correlation from 0.465 to 0.613.
- **JAK2** — Element-wise pooling had the lowest Nesso RMSE (0.733). Autocorrelation increased overall RMSE from 0.753 to 0.794, while cliff RMSE fell slightly from 0.742 to 0.737 across 34 cliff compounds.

A [randomly initialized encoder](test/results/summary_random.csv) with mean pooling gave an average RMSE of 1.093, compared with 0.866 for pretrained weights.

[Reproduce the benchmark](test/README.md) · [Per-target scores](test/results/pooling_metrics.csv) · [Predictions](test/results/pooling_predictions.csv) · [MoleculeACE paper](https://doi.org/10.1021/acs.jcim.2c01073)

<details>
<summary><strong>Model and checkpoint details</strong></summary>

The `input_embedder` from Nesso-1 v1.0.0 contains 1,103,152 parameters. It uses element identity, formal charge, chirality, hybridization and reference coordinates. The standalone encoder produces target-independent features. Predicting affinity requires a separate model.

The [weights](weights/nesso_atom_encoder.pt) and [metadata](weights/nesso_atom_encoder.json) come from the [original checkpoint](https://huggingface.co/recursionpharma/nesso). To repeat the export, provide a directory containing `model.safetensors` and `hparams.json`.

```bash
python -m pip install safetensors
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint
```

</details>

## Citation

If you use NessoAtomEncode in your research, please cite the original Nesso-1 paper.

Shenoy, N. et al. **Nesso-1: Accelerating Open-Source Binding Affinity Predictions.** *bioRxiv* (2026). [doi:10.64898/2026.08.01.742196](https://doi.org/10.64898/2026.08.01.742196)

<details>
<summary>BibTeX</summary>

```bibtex
@article{shenoy2026nesso1,
  author = {Shenoy, Nikhil and Errington, David and Bengio, Emmanuel and
            Kapu{\'s}niak, Kacper and Klaeser, Kerstin and Pang, Yui Tik and
            Radenkovic, Vladimir and Tossou, Prudencio and Bois, Therence and
            Wedlake, Andrew and Di Giovanni, Francesco},
  title = {Nesso-1: Accelerating Open-Source Binding Affinity Predictions},
  journal = {bioRxiv},
  year = {2026},
  doi = {10.64898/2026.08.01.742196}
}
```

</details>

## License

[Apache-2.0](LICENSE). The original encoder and weights were developed by Recursion Pharmaceuticals under the Apache-2.0 license. See [NOTICE](NOTICE) for attribution.
