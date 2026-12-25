"""Pooling functions for pretrained Nesso atom embeddings."""

from __future__ import annotations

import numpy as np
import torch

HALOGENS = {9, 17, 35, 53}
ELEMENT_GROUPS = (
    ("carbon", {6}),
    ("nitrogen", {7}),
    ("oxygen", {8}),
    ("sulfur", {16}),
    ("halogen", HALOGENS),
    ("other", None),
)
REPRESENTATIONS = (
    ("Morgan", 2048),
    ("Nesso Mean", 384),
    ("Nesso Sum", 384),
    ("Nesso Max", 384),
    ("Nesso Statistical", 1536),
    ("Nesso Element-wise", 2304),
    ("Nesso Autocorrelation", 1920),
)


def _as_tensor(H: np.ndarray | torch.Tensor) -> torch.Tensor:
    tensor = H.detach().cpu() if torch.is_tensor(H) else torch.as_tensor(np.asarray(H))
    tensor = tensor.to(dtype=torch.float32)
    if tensor.ndim != 2 or tensor.shape[1] != 384:
        raise ValueError(f"Expected atom embeddings of shape (N, 384), got {tuple(tensor.shape)}")
    if tensor.shape[0] < 1:
        raise ValueError("Molecule has no heavy-atom embeddings")
    if not torch.isfinite(tensor).all():
        raise ValueError("Atom embeddings contain NaN or infinite values")
    return tensor


def pool_mean(H: np.ndarray | torch.Tensor) -> np.ndarray:
    return _as_tensor(H).mean(dim=0).numpy()


def pool_sum(H: np.ndarray | torch.Tensor) -> np.ndarray:
    return _as_tensor(H).sum(dim=0).numpy()


def pool_max(H: np.ndarray | torch.Tensor) -> np.ndarray:
    return _as_tensor(H).amax(dim=0).numpy()


def pool_statistical(H: np.ndarray | torch.Tensor) -> np.ndarray:
    tensor = _as_tensor(H)
    return torch.cat(
        [
            tensor.mean(dim=0),
            tensor.std(dim=0, unbiased=False),
            tensor.amax(dim=0),
            tensor.amin(dim=0),
        ]
    ).numpy()


def _group_mask(atomic_numbers: np.ndarray, members: set[int] | None) -> torch.Tensor:
    if members is None:
        known = {6, 7, 8, 16} | HALOGENS
        values = [int(z) not in known for z in atomic_numbers]
    else:
        values = [int(z) in members for z in atomic_numbers]
    return torch.tensor(values, dtype=torch.bool)


def pool_elementwise(
    H: np.ndarray | torch.Tensor,
    atomic_numbers: np.ndarray,
) -> np.ndarray:
    tensor = _as_tensor(H)
    atomic_numbers = np.asarray(atomic_numbers)
    if atomic_numbers.shape != (tensor.shape[0],):
        raise ValueError("Atomic numbers must align with atom embeddings")
    parts = []
    for _name, members in ELEMENT_GROUPS:
        mask = _group_mask(atomic_numbers, members)
        if bool(mask.any()):
            parts.append(tensor[mask].mean(dim=0))
        else:
            parts.append(torch.zeros(tensor.shape[1], dtype=tensor.dtype))
    return torch.cat(parts).numpy()


def pool_autocorrelation(
    H: np.ndarray | torch.Tensor,
    distance_matrix: np.ndarray,
) -> np.ndarray:
    tensor = _as_tensor(H)
    dist = np.asarray(distance_matrix, dtype=np.float64)
    n_atoms = tensor.shape[0]
    if dist.shape != (n_atoms, n_atoms):
        raise ValueError("Distance matrix must align with atom embeddings")
    parts = [tensor.mean(dim=0)]
    for distance in (1, 2, 3, 4):
        products = []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if dist[i, j] == distance:
                    products.append(tensor[i] * tensor[j])
        if products:
            parts.append(torch.stack(products, dim=0).mean(dim=0))
        else:
            parts.append(torch.zeros(tensor.shape[1], dtype=tensor.dtype))
    return torch.cat(parts).numpy()


def pool_representation(
    name: str,
    H: np.ndarray | torch.Tensor | None = None,
    atomic_numbers: np.ndarray | None = None,
    distance_matrix: np.ndarray | None = None,
    morgan: np.ndarray | None = None,
) -> np.ndarray:
    if name == "Morgan":
        if morgan is None:
            raise ValueError("Morgan fingerprints are required")
        vector = np.asarray(morgan, dtype=np.float32)
    elif name == "Nesso Mean":
        vector = pool_mean(H)
    elif name == "Nesso Sum":
        vector = pool_sum(H)
    elif name == "Nesso Max":
        vector = pool_max(H)
    elif name == "Nesso Statistical":
        vector = pool_statistical(H)
    elif name == "Nesso Element-wise":
        vector = pool_elementwise(H, atomic_numbers)
    elif name == "Nesso Autocorrelation":
        vector = pool_autocorrelation(H, distance_matrix)
    else:
        raise ValueError(f"Unknown representation {name!r}")
    expected = dict(REPRESENTATIONS)[name]
    if vector.shape != (expected,):
        raise ValueError(f"{name} produced shape {vector.shape}, expected {(expected,)}")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} produced NaN or infinite values")
    return vector
