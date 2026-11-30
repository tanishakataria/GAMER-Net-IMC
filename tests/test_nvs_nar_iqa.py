import sys
import unittest
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from imc.nvs_nar_iqa import (
    compute_symmetric_epipolar_distance,
    compute_geometric_nvs_quality,
    compute_correlations
)

class TestNVSNARIQA(unittest.TestCase):
    def test_epipolar_distance(self):
        k0 = np.array([[100.0, 150.0], [200.0, 250.0]])
        k1 = np.array([[105.0, 152.0], [202.0, 248.0]])
        # Mock fundamental matrix
        F = np.array([
            [1e-6, 2e-6, -1e-3],
            [-2e-6, 1e-6, -2e-3],
            [1e-3, 2e-3, 0.05]
        ])
        sed = compute_symmetric_epipolar_distance(k0, k1, F)
        self.assertEqual(len(sed), 2)
        self.assertTrue(np.all(sed >= 0.0))

    def test_geometric_nvs_quality(self):
        k0 = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        k1 = np.array([[12.0, 21.0], [31.0, 39.0], [90.0, 90.0]])
        mask = np.array([True, True, False])
        F = np.eye(3) * 1e-4
        res = compute_geometric_nvs_quality(k0, k1, mask, F)
        self.assertEqual(res["inliers"], 2)
        self.assertEqual(res["total_matches"], 3)
        self.assertAlmostEqual(res["inlier_ratio"], 66.67, places=1)
        self.assertGreater(res["geometric_quality_score"], 0.0)

    def test_correlations(self):
        pred = [10.0, 20.0, 30.0, 40.0, 50.0]
        mos = [12.0, 19.0, 31.0, 42.0, 49.0]
        corr = compute_correlations(pred, mos)
        self.assertGreater(corr["srcc"], 0.95)
        self.assertGreater(corr["plcc"], 0.95)

if __name__ == "__main__":
    unittest.main()
