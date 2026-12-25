# NessoAtomEncode

**Compact molecular embeddings from Nesso-1 for QSAR and drug discovery.**

NessoAtomEncode extracts the pretrained input encoder from [Nesso-1](https://github.com/recursionpharma/nesso) and makes it available as a standalone molecular featurizer. Given a SMILES string, it generates a 3D reference conformer with RDKit and produces a 384-dimensional embedding for each heavy atom. Mean pooling yields a fixed-length representation of the molecule for downstream machine learning.

**1.1M parameters · 4.2 MiB checkpoint · 384-dimensional molecular embeddings**

The encoder runs on CPU, CUDA and Apple Silicon (MPS). Only the input encoder is required, so inference needs no protein sequence, ESM-2 weights, full Nesso installation or chemical component dictionary (CCD).

```mermaid
flowchart LR
    A["SMILES"] --> B["RDKit conformer and atom features"]
    B --> C["Pretrained Nesso-1 input encoder"]
    C --> D["Atom embeddings (N × 384)"]
    D -->|Mean pooling| E["Molecular embedding (384)"]
```

## Installation

Requires Python 3.10+, PyTorch and RDKit.

```bash
git clone https://github.com/venzera/NessoAtomEncode.git
cd NessoAtomEncode
python -m pip install -r requirements.txt
```

If Nesso-1 already runs in your `nesso` Conda environment, you can reuse it directly. The required dependencies are already installed.

```bash
conda activate nesso
git clone https://github.com/venzera/NessoAtomEncode.git
cd NessoAtomEncode
```

The pretrained encoder weights are included in the repository. No separate model download is required.

## Quick start

```python
from nesso_atom_encode import NessoAtomEncoder

encoder = NessoAtomEncoder()

smiles = "CCOc1ccccc1"

atom_embedding = encoder.encode(smiles)                  # (9, 384)
mol_embedding = encoder.encode(smiles, pool="mean")      # (384,)
```

The encoder automatically selects MPS, CUDA or CPU in that order. To select a device explicitly, use `NessoAtomEncoder(device="cpu")`. The default random seed is `42`.

## Encoding a molecular library

Generate a feature matrix directly from a list of molecules.

```python
import numpy as np
from nesso_atom_encode import NessoAtomEncoder

smiles = ["CCOc1ccccc1", "CCO", "c1ccccc1"]
encoder = NessoAtomEncoder()

X = encoder.encode_many(smiles).numpy()
np.save("nesso_embeddings.npy", X)  # (3, 384)
```

`X` can be used as input to a QSAR model, a surrogate model for docking scores or another molecular property prediction task. It can also be combined with Morgan fingerprints or conventional molecular descriptors.

### Command line

```bash
# Molecular embedding
python encode_smiles.py "CCOc1ccccc1" --out phenetole.npy

# Individual heavy-atom embeddings
python encode_smiles.py "CCOc1ccccc1" --pool none --out phenetole_atoms.npy

# Molecular library
python encode_smiles.py ligands.smi --out embeddings.npy
python encode_smiles.py ligands.csv --smiles-column smiles --out embeddings.npy
```

SMILES files use the first whitespace-separated column. CSV files use the named SMILES column (`smiles` by default). Library encoding produces one mean-pooled vector per nonempty SMILES, in input order.

## Model and weights

| Property | Value |
| --- | --- |
| Pretrained model | Nesso-1 v1.0.0 |
| Module | `input_embedder` |
| Encoder parameters | 1,103,152 |
| Checkpoint | 4.2 MiB |
| Atom representation | 384 features per heavy atom |
| Molecular representation | 384 features (mean pooling) |

The encoder operates on ligand atom features, including element identity, formal charge, chirality, hybridization and reference conformer coordinates. Its embeddings are target-independent because they are extracted before the protein–ligand Pairformer. The encoder does not predict binding affinities or docked poses on its own.

The [weights](weights/nesso_atom_encoder.pt) and [metadata](weights/nesso_atom_encoder.json) were extracted from the [original Nesso-1 checkpoint](https://huggingface.co/recursionpharma/nesso). To repeat the export, install `safetensors` and provide a directory containing `model.safetensors` and `hparams.json`.

```bash
python -m pip install safetensors
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint
```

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
