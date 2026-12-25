"""Ligand SMILES featurization matching Nesso-1 atom/token inputs."""

from __future__ import annotations

import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch.nn.functional import one_hot

NUM_TOKENS = 33
NUM_ELEMENTS = 128
UNK_TOKEN_ID = 22  # protein UNK, used by Nesso for ligand atom tokens
CHIRALITY = {
    "CHI_UNSPECIFIED": 0,
    "CHI_TETRAHEDRAL_CW": 1,
    "CHI_TETRAHEDRAL_CCW": 2,
    "CHI_SQUAREPLANAR": 3,
    "CHI_OCTAHEDRAL": 4,
    "CHI_TRIGONALBIPYRAMIDAL": 5,
    "CHI_OTHER": 6,
}
HYBRIDIZATION = {
    "S": 0,
    "SP": 1,
    "SP2": 2,
    "SP2D": 3,
    "SP3": 4,
    "SP3D": 5,
    "SP3D2": 6,
    "OTHER": 7,
    "UNSPECIFIED": 8,
}


def _copysign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)


def _quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    stacked = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return stacked.reshape(quaternions.shape[:-1] + (3, 3))


def _random_rotations(n: int, dtype, device) -> torch.Tensor:
    quaternions = torch.randn((n, 4), dtype=dtype, device=device)
    scale = (quaternions * quaternions).sum(1)
    quaternions = quaternions / _copysign(torch.sqrt(scale), quaternions[:, 0])[:, None]
    return _quaternion_to_matrix(quaternions)


def _center_random_augmentation(
    coords: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    atom_mean = torch.sum(coords * mask[:, :, None], dim=1, keepdim=True) / torch.sum(
        mask[:, :, None], dim=1, keepdim=True
    )
    coords = coords - atom_mean
    rotation = _random_rotations(len(coords), coords.dtype, coords.device)
    coords = torch.einsum("bmd,bds->bms", coords, rotation)
    coords = coords + torch.randn_like(coords[:, 0:1, :])
    return coords


def _atom_name_chars(name: str) -> tuple[int, int, int, int]:
    values = [ord(char) - 32 for char in name]
    values = values + [0] * (4 - len(values))
    return tuple(values[:4])


def mol_from_smiles(smiles: str, seed: int) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    opts = AllChem.ETKDGv3()
    opts.clearConfs = False
    opts.randomSeed = seed
    cid = AllChem.EmbedMolecule(mol, opts)
    if cid < 0:
        opts.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol, opts)
    if cid < 0:
        raise RuntimeError(f"Could not generate a conformer for {smiles!r}")
    mol = Chem.RemoveHs(mol, sanitize=False)
    for atom, rank in zip(mol.GetAtoms(), AllChem.CanonicalRankAtoms(mol)):
        symbol = atom.GetSymbol().upper()
        atom.SetProp("name", f"{symbol}{int(rank) + 1}"[:4])
    return mol


def featurize_smiles(
    smiles: str,
    seed: int = 42,
    atoms_per_window_queries: int = 32,
) -> dict[str, torch.Tensor]:
    mol = mol_from_smiles(smiles, seed)
    conf = mol.GetConformer()
    atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() != 1]
    n_atoms = len(atoms)
    if n_atoms == 0:
        raise ValueError(f"SMILES has no heavy atoms: {smiles!r}")

    names = torch.tensor(
        [_atom_name_chars(atom.GetProp("name").strip()) for atom in atoms],
        dtype=torch.long,
    )
    ref_atom_name_chars = one_hot(names, num_classes=64).reshape(n_atoms, -1).float()
    elements = torch.tensor([atom.GetAtomicNum() for atom in atoms], dtype=torch.long)
    ref_element = one_hot(elements, num_classes=NUM_ELEMENTS).float()
    ref_charge = torch.tensor(
        [atom.GetFormalCharge() for atom in atoms], dtype=torch.float32
    )
    ref_chirality = torch.tensor(
        [
            CHIRALITY.get(atom.GetChiralTag().name, CHIRALITY["CHI_OTHER"])
            for atom in atoms
        ],
        dtype=torch.long,
    )
    ref_hybridization = torch.tensor(
        [
            HYBRIDIZATION.get(
                atom.GetHybridization().name, HYBRIDIZATION["UNSPECIFIED"]
            )
            for atom in atoms
        ],
        dtype=torch.long,
    )
    ref_pos = torch.tensor(
        [
            [
                conf.GetAtomPosition(atom.GetIdx()).x,
                conf.GetAtomPosition(atom.GetIdx()).y,
                conf.GetAtomPosition(atom.GetIdx()).z,
            ]
            for atom in atoms
        ],
        dtype=torch.float32,
    )
    resolved = torch.ones(n_atoms, dtype=torch.float32)
    ref_pos = _center_random_augmentation(ref_pos[None], resolved[None])[0]
    ref_space_uid = torch.zeros(n_atoms, dtype=torch.long)
    atom_to_token = torch.eye(n_atoms, dtype=torch.float32)
    atom_pad_mask = torch.ones(n_atoms, dtype=torch.float32)
    res_type = one_hot(
        torch.full((n_atoms,), UNK_TOKEN_ID, dtype=torch.long),
        num_classes=NUM_TOKENS,
    ).float()
    token_pad_mask = torch.ones(n_atoms, dtype=torch.float32)

    pad_len = (
        (n_atoms - 1) // atoms_per_window_queries + 1
    ) * atoms_per_window_queries - n_atoms
    if pad_len > 0:
        ref_pos = torch.nn.functional.pad(ref_pos, (0, 0, 0, pad_len))
        ref_atom_name_chars = torch.nn.functional.pad(
            ref_atom_name_chars, (0, 0, 0, pad_len)
        )
        ref_element = torch.nn.functional.pad(ref_element, (0, 0, 0, pad_len))
        ref_charge = torch.nn.functional.pad(ref_charge, (0, pad_len))
        ref_chirality = torch.nn.functional.pad(ref_chirality, (0, pad_len))
        ref_hybridization = torch.nn.functional.pad(ref_hybridization, (0, pad_len))
        ref_space_uid = torch.nn.functional.pad(ref_space_uid, (0, pad_len))
        atom_to_token = torch.nn.functional.pad(atom_to_token, (0, 0, 0, pad_len))
        atom_pad_mask = torch.nn.functional.pad(atom_pad_mask, (0, pad_len))

    return {
        "ref_pos": ref_pos.unsqueeze(0),
        "ref_atom_name_chars": ref_atom_name_chars.unsqueeze(0),
        "ref_element": ref_element.unsqueeze(0),
        "ref_charge": ref_charge.unsqueeze(0),
        "ref_chirality": ref_chirality.unsqueeze(0),
        "ref_hybridization": ref_hybridization.unsqueeze(0),
        "ref_space_uid": ref_space_uid.unsqueeze(0),
        "atom_to_token": atom_to_token.unsqueeze(0),
        "atom_pad_mask": atom_pad_mask.unsqueeze(0),
        "res_type": res_type.unsqueeze(0),
        "token_pad_mask": token_pad_mask.unsqueeze(0),
    }
