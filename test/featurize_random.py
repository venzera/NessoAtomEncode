#!/usr/bin/env python3
"""Encode the benchmark SMILES with a randomly initialized Nesso encoder."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nesso_atom_encode.encoder import DEFAULT_HPARAMS, NessoAtomEncoder  # noqa: E402
from nesso_atom_encode.features import featurize_smiles  # noqa: E402
from nesso_atom_encode.model import InputEmbedder  # noqa: E402

DATASETS = ("CHEMBL219_Ki", "CHEMBL2971_Ki")
DATA_DIR = ROOT / "test" / "test_data"
FEATURE_DIR = ROOT / "test" / "features"
SEED = 42


def reset_parameters(module: torch.nn.Module) -> None:
    for child in module.modules():
        if hasattr(child, "reset_parameters"):
            child.reset_parameters()


class RandomNessoEncoder:
    def __init__(self, seed: int = SEED) -> None:
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        hparams = DEFAULT_HPARAMS
        embedder_args = hparams["embedder_args"]
        self.embedder = InputEmbedder(
            atom_s=int(hparams["atom_s"]),
            atom_z=int(hparams["atom_z"]),
            token_s=int(hparams["token_s"]),
            token_z=int(hparams["token_z"]),
            atoms_per_window_queries=int(hparams["atoms_per_window_queries"]),
            atoms_per_window_keys=int(hparams["atoms_per_window_keys"]),
            atom_feature_dim=int(hparams["atom_feature_dim"]),
            atom_encoder_depth=int(embedder_args["atom_encoder_depth"]),
            atom_encoder_heads=int(embedder_args["atom_encoder_heads"]),
            add_additional_atom_features=bool(embedder_args["add_additional_atom_features"]),
        )
        reset_parameters(self.embedder)
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        self.device = device
        self.embedder.to(self.device)
        self.embedder.eval()

    @torch.inference_mode()
    def encode(self, smiles: str) -> np.ndarray:
        batch = featurize_smiles(smiles, seed=self.seed)
        batch = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        atom_embeddings = self.embedder(batch)[0]
        mask = batch["token_pad_mask"][0].bool()
        return atom_embeddings[mask].mean(dim=0).detach().cpu().numpy().astype(np.float32)


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    tables = {name: read_table(DATA_DIR / f"{name}.csv") for name in DATASETS}
    unique_smiles = []
    seen = set()
    for rows in tables.values():
        for row in rows:
            if row["smiles"] not in seen:
                seen.add(row["smiles"])
                unique_smiles.append(row["smiles"])

    encoder = RandomNessoEncoder(seed=SEED)
    pretrained = NessoAtomEncoder(device="cpu")
    random_probe = encoder.encode("CCOc1ccccc1")
    pretrained_probe = pretrained.encode("CCOc1ccccc1", pool="mean").numpy()
    if np.allclose(random_probe, pretrained_probe):
        raise RuntimeError("Random encoder matched pretrained embeddings")
    print(f"Random Nesso device: {encoder.device}")
    print(
        "Probe embedding differs from pretrained: "
        f"max abs diff {np.max(np.abs(random_probe - pretrained_probe)):.4f}"
    )

    cache: dict[str, np.ndarray] = {}
    failures = []
    for i, smiles in enumerate(unique_smiles, start=1):
        try:
            cache[smiles] = encoder.encode(smiles)
        except Exception as exc:  # noqa: BLE001
            failures.append((smiles, str(exc)))
        if i % 100 == 0 or i == len(unique_smiles):
            print(f"featurized {i}/{len(unique_smiles)} unique SMILES")
    if failures:
        raise RuntimeError(f"Random encoder failed on {len(failures)} SMILES: {failures[:3]}")

    for dataset, rows in tables.items():
        row_ids = [int(row["row_id"]) for row in rows]
        matrix = np.vstack([cache[row["smiles"]] for row in rows])
        out = FEATURE_DIR / f"{dataset}_nesso_random.npz"
        np.savez_compressed(out, row_id=np.asarray(row_ids, dtype=np.int64), X=matrix)
        print(f"wrote {out} rows={len(rows)}")


if __name__ == "__main__":
    main()
