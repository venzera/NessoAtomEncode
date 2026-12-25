# NessoAtomEncode

Run the Nesso-1 input encoder on ligand SMILES and get embeddings for QSAR.

This repository ships the Nesso encoder (`input_embedder`) and its weights. A SMILES string is featurized the same way Nesso featurizes a ligand, then passed through the encoder.

The separated weights are **4.2 MiB** (84 tensors, 1,103,152 parameters). That is small enough to keep in this GitHub repository.

## What the embedding is

Nesso represents a ligand as one token per heavy atom. `encode()` returns those token embeddings:

| Call | Output | Use |
| --- | --- | --- |
| `encoder.encode(smiles)` | `[N_heavy, 384]` | atom-level features |
| `encoder.encode(smiles, pool="mean")` | `[384]` | molecule-level QSAR features |
| `encoder.encode_many(smiles_list)` | `[N_mol, 384]` | batch QSAR table |

These vectors describe the ligand from SMILES alone, so they can be used as QSAR features next to fingerprints or GNINA pose embeddings.

## Install

Python `>=3.10,<3.14`. The encoder uses the installed `nesso` package for ligand featurization and the `InputEmbedder` module.

```bash
conda activate nesso
python -m pip install "nesso @ git+https://github.com/recursionpharma/nesso.git"
cd NessoAtomEncode
```

If you already have a local Nesso checkout:

```bash
python -m pip install -e /path/to/nesso --no-deps
```

On Apple Silicon, use the existing MPS Nesso environment. CUDA kernels are not required.

## Encode one SMILES

```python
from nesso_atom_encode import NessoAtomEncoder

encoder = NessoAtomEncoder("weights/nesso_atom_encoder.pt")
embedding = encoder.encode("CCOc1ccccc1")  # [9, 384]
mol_embedding = encoder.encode("CCOc1ccccc1", pool="mean")  # [384]
```

Command line:

```bash
python encode_smiles.py "CCOc1ccccc1" --pool mean
python encode_smiles.py "CCOc1ccccc1" --pool none --out phenetole.npy
```

## Encode a SMILES file for QSAR

`.smi` files use the first column as SMILES. `.csv` files need a `smiles` column.

```bash
python encode_smiles.py ligands.smi --out nesso_embeddings.npy
python encode_smiles.py ligands.csv --smiles-column smiles --out nesso_embeddings.npy
```

```python
import numpy as np
from nesso_atom_encode import NessoAtomEncoder

smiles = ["CCOc1ccccc1", "CCO", "c1ccccc1"]
encoder = NessoAtomEncoder()
X = encoder.encode_many(smiles).numpy()  # [3, 384]
np.save("nesso_embeddings.npy", X)
```

`X` can replace or sit beside Morgan fingerprints in a QSAR model.

## Weights

| File | Contents |
| --- | --- |
| `weights/nesso_atom_encoder.pt` | `input_embedder` state dict |
| `weights/nesso_atom_encoder.json` | tensor shapes and source hyperparameters |

The weights were exported from the public Nesso-1 checkpoint `recursionpharma/nesso` (`v1.0.0`). To export them again:

```bash
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint --list
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint
```

`--checkpoint` may be the directory that contains `model.safetensors` and `hparams.json`.

## Notes

- Encoding is deterministic with `seed=42`: ETKDG conformer, Nesso reference-conformer augmentation, and the encoder forward pass.
- Invalid SMILES raise an error from RDKit / Nesso parsing.
- The encoder runs on MPS, CUDA, or CPU. The default device is MPS if available, otherwise CUDA, otherwise CPU.
- Nesso-1 code and weights are Apache-2.0, from [recursionpharma/nesso](https://github.com/recursionpharma/nesso).

## Citation

If you use these embeddings, cite Nesso-1:

```
Nesso-1: Accelerating Open-Source Binding Affinity Predictions
https://www.biorxiv.org/content/10.64898/2026.08.01.742196v1
```
