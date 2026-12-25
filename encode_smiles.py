#!/usr/bin/env python3
"""Encode one SMILES or a SMILES file with the Nesso atom encoder."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from nesso_atom_encode import DEFAULT_WEIGHTS, NessoAtomEncoder


def read_smiles(path: Path, smiles_column: str) -> list[str]:
    text = path.read_text().splitlines()
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or smiles_column not in rows[0]:
            raise SystemExit(f"CSV must contain a {smiles_column!r} column")
        return [
            row[smiles_column].strip() for row in rows if row[smiles_column].strip()
        ]
    smiles = []
    for line in text:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        smiles.append(line.split()[0])
    return smiles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode SMILES with the separated Nesso-1 input encoder"
    )
    parser.add_argument("input", help="SMILES string, .smi file, or .csv file")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--pool", choices=["none", "mean"], default="mean")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    encoder = NessoAtomEncoder(args.weights, device=args.device)
    pool = None if args.pool == "none" else args.pool
    source = Path(args.input)
    if source.is_file():
        smiles_list = read_smiles(source, args.smiles_column)
        embeddings = encoder.encode_many(smiles_list, pool="mean").numpy()
        print(f"molecules: {len(smiles_list)}")
        print(f"shape: {tuple(embeddings.shape)}")
        out = args.out or source.with_suffix(".nesso.npy")
        np.save(out, embeddings)
        print(f"wrote {out}")
        return

    embedding = encoder.encode(args.input, pool=pool)
    print(f"smiles: {args.input}")
    print(f"shape: {tuple(embedding.shape)}")
    print(f"mean: {float(embedding.float().mean()):.6f}")
    print(f"std: {float(embedding.float().std()):.6f}")
    if args.out is not None:
        np.save(args.out, embedding.numpy())
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
