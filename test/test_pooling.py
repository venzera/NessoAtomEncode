#!/usr/bin/env python3
"""Unit tests for Nesso atom pooling strategies."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "test"))

from cache_atoms import molecule_arrays  # noqa: E402
from pooling import (  # noqa: E402
    REPRESENTATIONS,
    pool_autocorrelation,
    pool_elementwise,
    pool_mean,
    pool_representation,
)
from nesso_atom_encode import NessoAtomEncoder  # noqa: E402
from nesso_atom_encode.features import mol_from_smiles  # noqa: E402


class PoolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = NessoAtomEncoder(device="cpu", seed=42)

    def _encode(self, smiles: str):
        H = self.encoder.encode(smiles).numpy()
        atomic_numbers, distance = molecule_arrays(smiles)
        return H, atomic_numbers, distance

    def test_output_dimensions_and_finite_values(self) -> None:
        H, atomic_numbers, distance = self._encode("CCOc1ccccc1")
        morgan = np.zeros(2048, dtype=np.float64)
        for name, dim in REPRESENTATIONS:
            vector = pool_representation(
                name,
                H=H,
                atomic_numbers=atomic_numbers,
                distance_matrix=distance,
                morgan=morgan,
            )
            self.assertEqual(vector.shape, (dim,))
            self.assertTrue(np.isfinite(vector).all())
        mean = pool_mean(H)
        self.assertTrue(np.allclose(mean, H.mean(axis=0), atol=1e-6))

    def test_missing_element_groups_are_zero(self) -> None:
        H, atomic_numbers, _distance = self._encode("C")
        vector = pool_elementwise(H, atomic_numbers)
        self.assertEqual(vector.shape, (2304,))
        self.assertTrue(np.allclose(vector[:384], H[0]))
        self.assertTrue(np.allclose(vector[384:], 0.0))

    def test_single_heavy_atom(self) -> None:
        H, atomic_numbers, distance = self._encode("C")
        self.assertEqual(H.shape, (1, 384))
        stats = pool_representation("Nesso Statistical", H=H)
        self.assertTrue(np.allclose(stats[384:768], 0.0))
        auto = pool_autocorrelation(H, distance)
        self.assertTrue(np.allclose(auto[384:], 0.0))
        self.assertTrue(np.isfinite(pool_elementwise(H, atomic_numbers)).all())

    def test_autocorrelation_on_ethanol(self) -> None:
        H = np.arange(9, dtype=np.float64).reshape(3, 3)
        # Use a 3-d toy embedding by padding to 384 for the public function.
        padded = np.zeros((3, 384), dtype=np.float64)
        padded[:, :3] = H
        mol = Chem.MolFromSmiles("CCO")
        distance = Chem.GetDistanceMatrix(mol)
        vector = pool_autocorrelation(padded, distance)
        expected_d1 = np.mean([padded[0] * padded[1], padded[1] * padded[2]], axis=0)
        expected_d2 = padded[0] * padded[2]
        self.assertTrue(np.allclose(vector[384:768], expected_d1))
        self.assertTrue(np.allclose(vector[768:1152], expected_d2))
        self.assertTrue(np.allclose(vector[1152:], 0.0))

    def test_consistent_atom_reordering(self) -> None:
        H, atomic_numbers, distance = self._encode("CCO")
        order = np.array([2, 0, 1])
        reordered = pool_representation(
            "Nesso Autocorrelation",
            H=H[order],
            distance_matrix=distance[order][:, order],
        )
        original = pool_representation(
            "Nesso Autocorrelation",
            H=H,
            distance_matrix=distance,
        )
        self.assertTrue(np.allclose(original, reordered))
        element_original = pool_elementwise(H, atomic_numbers)
        element_reordered = pool_elementwise(H[order], atomic_numbers[order])
        self.assertTrue(np.allclose(element_original, element_reordered))
        for name in ("Nesso Mean", "Nesso Sum", "Nesso Max", "Nesso Statistical"):
            self.assertTrue(
                np.allclose(
                    pool_representation(name, H=H),
                    pool_representation(name, H=H[order]),
                )
            )

    def test_mean_matches_encoder_pool(self) -> None:
        smiles = "CCOc1ccccc1"
        H = self.encoder.encode(smiles)
        pooled = self.encoder.encode(smiles, pool="mean").numpy()
        self.assertTrue(np.allclose(pool_mean(H), pooled, atol=0.0))
        self.assertTrue(np.array_equal(pool_mean(H), pooled))
        mol = mol_from_smiles(smiles, seed=42)
        self.assertEqual(H.shape[0], mol.GetNumHeavyAtoms())


if __name__ == "__main__":
    unittest.main()
