"""Check physical UUID pairing independently of CUDA, Ray and local GPU order."""

import importlib.util
import random
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location("nvlink", Path(__file__).resolve().parents[3] / "verl/utils/nvlink.py")
nvlink = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nvlink)


class NvlinkPairTests(unittest.TestCase):
    def test_permuted_bundles_and_nonconsecutive_devices(self):
        # Physical links connect opposite halves of the machine. Slurm may
        # allocate a subset and Ray may hand the bundles out in any order.
        ids = [f"GPU-{i}" for i in range(8)]
        inventory = "\n".join(f"{i}, {gpu}" for i, gpu in enumerate(ids))
        topology = " ".join(f"GPU{i}" for i in range(8)) + " NIC0 CPU Affinity\n"
        for i in range(8):
            row = ["X" if i == j else "NV12" if i ^ j == 4 else "SYS" for j in range(8)]
            topology += f"GPU{i} " + " ".join(row) + " PIX 0-31\n"

        rng = random.Random(42)
        for count in (1, 2, 3, 4):
            allocated = list(range(count)) + list(range(4, 4 + count))
            for _ in range(20):
                rng.shuffle(allocated)
                reports = [(ids[i], nvlink.nvlink_peers(ids[i], inventory, topology), None) for i in allocated]
                order = nvlink.paired_bundle_order(reports)
                self.assertEqual(sorted(order), list(range(count * 2)))
                for left, right in zip(order[::2], order[1::2]):
                    self.assertEqual(allocated[left] ^ allocated[right], 4)

    def test_incomplete_ambiguous_duplicate_or_unavailable_topology(self):
        for reports in (
            [('a', ['b'], None), ('c', ['d'], None)],
            [('a', ['b'], None), ('b', [], None)],
            [('a', ['b', 'c'], None), ('b', ['a'], None), ('c', ['a'], None)],
            [('a', ['b'], None), ('a', ['b'], None)],
            [(None, [], 'nvidia-smi failed')],
        ):
            with self.subTest(reports=reports), self.assertRaises(ValueError):
                nvlink.paired_bundle_order(reports)


if __name__ == "__main__":
    unittest.main()
