"""Standalone Nesso-1 encoder for ligand SMILES."""

from __future__ import annotations

import json
import pickle
import random
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from nesso.data import yaml_input
from nesso.data.featurizer import NessoFeaturizer
from nesso.data.inference import collate
from nesso.data.tokenize import tokenize_structure
from nesso.data.types import Tokenized
from nesso.model.modules.trunk import InputEmbedder
from numpy.random import RandomState
from rdkit.Chem import AllChem
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = REPO_ROOT / "weights" / "nesso_atom_encoder.pt"

DEFAULT_HPARAMS = {
    "atom_s": 128,
    "atom_z": 16,
    "token_s": 384,
    "token_z": 128,
    "atom_feature_dim": 390,
    "atoms_per_window_queries": 32,
    "atoms_per_window_keys": 128,
    "embedder_args": {
        "add_additional_atom_features": True,
        "atom_encoder_depth": 3,
        "atom_encoder_heads": 4,
    },
}


def _hparams_from_sidecar(weights_path: Path) -> dict[str, Any]:
    sidecar = weights_path.with_suffix(".json")
    if not sidecar.is_file():
        return dict(DEFAULT_HPARAMS)
    meta = json.loads(sidecar.read_text())
    source = meta.get("source_hparams") or {}
    hparams = dict(DEFAULT_HPARAMS)
    for key in (
        "atom_s",
        "atom_z",
        "token_s",
        "token_z",
        "atom_feature_dim",
        "atoms_per_window_queries",
        "atoms_per_window_keys",
    ):
        if key in source:
            hparams[key] = source[key]
    embedder_args = dict(DEFAULT_HPARAMS["embedder_args"])
    embedder_args.update(source.get("embedder_args") or {})
    hparams["embedder_args"] = embedder_args
    return hparams


class NessoAtomEncoder(nn.Module):
    """Nesso-1 input encoder with ligand SMILES featurization."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        device: str | torch.device | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.weights_path = Path(weights).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Encoder weights not found: {self.weights_path}")
        self.seed = int(seed)
        self.hparams = _hparams_from_sidecar(self.weights_path)
        embedder_args = dict(self.hparams["embedder_args"])
        self.embedder = InputEmbedder(
            atom_s=int(self.hparams["atom_s"]),
            atom_z=int(self.hparams["atom_z"]),
            token_s=int(self.hparams["token_s"]),
            token_z=int(self.hparams["token_z"]),
            atoms_per_window_queries=int(self.hparams["atoms_per_window_queries"]),
            atoms_per_window_keys=int(self.hparams["atoms_per_window_keys"]),
            atom_feature_dim=int(self.hparams["atom_feature_dim"]),
            atom_encoder_depth=int(embedder_args.get("atom_encoder_depth", 3)),
            atom_encoder_heads=int(embedder_args.get("atom_encoder_heads", 4)),
            add_additional_atom_features=bool(
                embedder_args.get("add_additional_atom_features", True)
            ),
        )
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        missing, unexpected = self.embedder.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Encoder weight mismatch: missing={missing} unexpected={unexpected}"
            )
        if device is None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.embedder.to(self.device)
        self.embedder.eval()

    def _seeded_conformer(self, mol):
        if mol.GetNumConformers() == 0:
            opts = AllChem.ETKDGv3()
            opts.clearConfs = False
            opts.randomSeed = self.seed
            cid = AllChem.EmbedMolecule(mol, opts)
            if cid < 0:
                opts.useRandomCoords = True
                AllChem.EmbedMolecule(mol, opts)
        return mol.GetConformer(0)

    def featurize(self, smiles: str) -> dict[str, Tensor]:
        schema = {
            "version": 1,
            "sequences": [{"ligand": {"id": "B", "smiles": smiles}}],
        }
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        original = yaml_input.get_conformer
        yaml_input.get_conformer = self._seeded_conformer
        try:
            with tempfile.TemporaryDirectory() as tmp:
                mol_dir = Path(tmp)
                structure, record, _, _ = yaml_input.parse_schema(
                    schema, mol_dir, record_id="ligand"
                )
                token_data, token_bonds = tokenize_structure(structure)
                tokenized = Tokenized(
                    tokens=token_data,
                    bonds=token_bonds,
                    structure=structure,
                    record=record,
                )
                ligand_pkl = next(mol_dir.glob("*.pkl"))
                with ligand_pkl.open("rb") as handle:
                    mol = pickle.load(handle)
                molecules = {str(structure.residues[0]["name"]).strip(): mol}
                features = NessoFeaturizer(esm_emb_dir=mol_dir).process(
                    tokenized,
                    record=record,
                    molecules=molecules,
                    random=RandomState(self.seed),
                    atoms_per_window_queries=int(
                        self.hparams["atoms_per_window_queries"]
                    ),
                )
        finally:
            yaml_input.get_conformer = original
        return features

    @torch.inference_mode()
    def encode(
        self,
        smiles: str,
        pool: str | None = None,
    ) -> Tensor:
        """Encode a ligand SMILES with the Nesso input encoder.

        Returns per-atom token embeddings of shape ``[N_heavy, 384]``.
        Pass ``pool="mean"`` for a molecule vector of shape ``[384]``.
        """
        features = self.featurize(smiles)
        batch = collate([features])
        batch = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        atom_embeddings = self.embedder(batch)[0]
        mask = batch["token_pad_mask"][0].bool()
        atom_embeddings = atom_embeddings[mask].detach().cpu()
        if pool is None:
            return atom_embeddings
        if pool == "mean":
            return atom_embeddings.mean(dim=0)
        raise ValueError(f"Unsupported pool {pool!r}; use None or 'mean'")

    def encode_many(
        self,
        smiles_list: Iterable[str],
        pool: str | None = "mean",
    ) -> Tensor:
        """Encode many SMILES. Default is one 384-d vector per molecule."""
        rows = [self.encode(smiles, pool=pool) for smiles in smiles_list]
        if pool is None:
            raise ValueError("encode_many requires pool='mean' so rows can be stacked")
        return torch.stack(rows, dim=0)

    def encode_numpy(self, smiles: str, pool: str | None = None) -> np.ndarray:
        return self.encode(smiles, pool=pool).numpy()
