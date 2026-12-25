#!/usr/bin/env python3
"""Export the Nesso-1 input encoder weights from a full checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_PREFIX = "input_embedder"
ATOM_HINTS = ("atom", "embed", "encoder")


def read_header(path: Path) -> dict:
    from safetensors import safe_open

    header = {}
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        for key in checkpoint.keys():  # noqa: SIM118
            tensor = checkpoint.get_slice(key)
            header[key] = {
                "shape": list(tensor.get_shape()),
                "dtype": str(tensor.get_dtype()),
            }
    return header


def candidates(header: dict) -> tuple[list[str], list[str]]:
    prefixes = sorted({key.split(".", 1)[0] for key in header})
    exact = [prefix for prefix in prefixes if prefix == DEFAULT_PREFIX]
    other = [
        prefix
        for prefix in prefixes
        if prefix not in exact and any(hint in prefix.lower() for hint in ATOM_HINTS)
    ]
    nested = sorted(
        {
            ".".join(key.split(".")[:2])
            for key in header
            if key.startswith(DEFAULT_PREFIX + ".")
        }
    )
    return exact, other + nested


def show_prefix(header: dict, prefix: str) -> None:
    keys = select_keys(header, prefix)
    n_elem = 0
    for key in keys:
        prod = 1
        for dim in header[key]["shape"]:
            prod *= dim
        n_elem += prod
    print(f"  {prefix}: {len(keys)} tensors, {n_elem:,} elements")


def select_keys(header: dict, prefix: str) -> list[str]:
    return sorted(
        key for key in header if key == prefix or key.startswith(prefix + ".")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Nesso input-encoder weights to a standalone .pt file."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Nesso checkpoint directory or model.safetensors path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "weights" / "nesso_atom_encoder.pt",
    )
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    path = args.checkpoint.expanduser()
    if path.is_dir():
        path = path / "model.safetensors"
    if not path.is_file():
        parser.error(f"Checkpoint not found: {path}")
    header = read_header(path)
    exact, other = candidates(header)
    print(f"Checkpoint: {path}")
    print("Atom encoder candidates:")
    for prefix in exact:
        show_prefix(header, prefix)
    if not exact:
        print("  (no exact naming matches)")
    if args.list or (args.prefix is None and len(exact) != 1):
        print("Other atom-related or embedder modules (inspect only):")
        for prefix in other:
            show_prefix(header, prefix)
        if args.list:
            return
        parser.error(
            "Choose the verified atom encoder module using --prefix; no weights were exported."
        )
    prefix = args.prefix.rstrip(".") if args.prefix else exact[0]
    keys = select_keys(header, prefix)
    if not keys:
        parser.error(f"No tensors under module {prefix!r}")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Output or metadata file already exists; choose another --output.")
    try:
        import torch
        from safetensors import safe_open
    except ImportError as exc:
        parser.error(f"Run in an environment with torch and safetensors: {exc}")
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
        for key in keys:
            state[key[len(prefix) + 1 :]] = checkpoint.get_tensor(key).clone()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    reloaded = torch.load(args.output, map_location="cpu", weights_only=True)
    if set(reloaded) != set(state) or any(
        not torch.equal(reloaded[k], state[k]) for k in state
    ):
        raise RuntimeError("Export verification failed")
    config_path = path.parent / "hparams.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else None
    metadata = {
        "source_checkpoint": str(path),
        "source_prefix": prefix,
        "tensor_count": len(state),
        "tensor_elements": sum(v.numel() for v in state.values()),
        "tensor_bytes": sum(v.numel() * v.element_size() for v in state.values()),
        "shapes": {key: list(value.shape) for key, value in state.items()},
        "source_hparams": config,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Exported {len(state)} tensors to {args.output}")
    print(f"Tensor elements: {metadata['tensor_elements']:,}")
    print(f"Size: {args.output.stat().st_size / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
