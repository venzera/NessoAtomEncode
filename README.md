# NessoAtomEncode

NessoAtomEncode is a simplified Nesso encoder. It runs the Nesso-1 input encoder on ligand SMILES and returns embeddings for QSAR.

This repository ships only the Nesso encoder (`input_embedder`) and its separated weights. A SMILES string is featurized the same way Nesso featurizes a ligand, then passed through the encoder. Encoding needs PyTorch and RDKit.

The separated weights are **4.2 MiB** (84 tensors, 1,103,152 parameters). That is small enough to keep in this GitHub repository.

Original Nesso-1 resources:

- Paper: [Nesso-1: Accelerating Open-Source Binding Affinity Predictions](https://www.biorxiv.org/content/10.64898/2026.08.01.742196v1)
- Code: [github.com/recursionpharma/nesso](https://github.com/recursionpharma/nesso)
- Weights: [huggingface.co/recursionpharma/nesso](https://huggingface.co/recursionpharma/nesso)
- License: [Apache License 2.0](LICENSE)

## What the embedding is

Nesso represents a ligand as one token per heavy atom. `encode()` returns those token embeddings:

| Call | Output | Use |
| --- | --- | --- |
| `encoder.encode(smiles)` | `[N_heavy, 384]` | atom-level features |
| `encoder.encode(smiles, pool="mean")` | `[384]` | molecule-level QSAR features |
| `encoder.encode_many(smiles_list)` | `[N_mol, 384]` | batch QSAR table |

These vectors describe the ligand from SMILES alone, so they can be used as QSAR features next to fingerprints or GNINA pose embeddings.

## Install

Python `>=3.10`. Encoding needs only PyTorch and RDKit.

```bash
python -m pip install torch rdkit
cd NessoAtomEncode
```

The existing `nesso` conda environment already has both packages.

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

The weights were exported from the original Nesso-1 checkpoint [`recursionpharma/nesso`](https://huggingface.co/recursionpharma/nesso) (`v1.0.0`). To export them again:

```bash
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint --list
python extract_nesso_atom_encoder.py --checkpoint /path/to/nesso/checkpoint
```

`--checkpoint` may be the directory that contains `model.safetensors` and `hparams.json`.

## Notes

- Encoding is deterministic with `seed=42`: ETKDG conformer, Nesso reference-conformer augmentation, and the encoder forward pass.
- Invalid SMILES raise an error from RDKit.
- The encoder runs on MPS, CUDA, or CPU. The default device is MPS if available, otherwise CUDA, otherwise CPU.
- Re-exporting weights from a full Nesso checkpoint uses `extract_nesso_atom_encoder.py` and needs `safetensors`. Encoding does not.

## References

This simplified encoder uses the original Nesso-1 model. Please cite the paper and credit the original code and weights:

- Shenoy, Errington, Bengio, Kapuśniak, Klaeser, Pang, Radenkovic, Tossou, Bois, Wedlake, Di Giovanni. **Nesso-1: Accelerating Open-Source Binding Affinity Predictions**. bioRxiv, 2026. [doi:10.64898/2026.08.01.742196](https://doi.org/10.64898/2026.08.01.742196) · [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.08.01.742196v1)
- Original repository: [https://github.com/recursionpharma/nesso](https://github.com/recursionpharma/nesso)
- Original weights: [https://huggingface.co/recursionpharma/nesso](https://huggingface.co/recursionpharma/nesso)

```bibtex
@article{shenoy2026nesso1,
  author = {Shenoy, Nikhil and Errington, David and Bengio, Emmanuel and Kapu\'sniak, Kacper and Klaeser, Kerstin and Pang, Yui Tik and Radenkovic, Vladimir and Tossou, Prudencio and Bois, Therence and Wedlake, Andrew and Di Giovanni, Francesco},
  title = {Nesso-1: Accelerating Open-Source Binding Affinity Predictions},
  year = {2026},
  url = {https://www.biorxiv.org/content/10.64898/2026.08.01.742196v1},
  doi = {10.64898/2026.08.01.742196},
  journal = {bioRxiv}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).

The vendored encoder code and separated weights come from Nesso-1, which is also Apache-2.0. Copyright 2026 Recursion Pharmaceuticals. See [NOTICE](NOTICE).
