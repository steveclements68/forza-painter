from __future__ import annotations

import unittest

import numpy as np

from forza_gpu.cpu_backend import CpuBackend


class BackendTests(unittest.TestCase):
    def setUp(self):
        target = np.zeros((16, 16, 4), dtype=np.uint8)
        target[:, :, 0] = 200
        target[:, :, 1] = 50
        target[:, :, 2] = 25
        target[:, :, 3] = 255
        initial = np.zeros_like(target)
        initial[:, :, :] = np.array([0, 0, 0, 255], dtype=np.uint8)
        self.target = target
        self.initial = initial
        self.candidates = np.array(
            [
                [8.0, 8.0, 4.0, 3.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 0.0],
                [8.0, 8.0, 7.0, 7.0, 45.0],
            ],
            dtype=np.float32,
        )

    def test_cpu_backend_scores_improving_shape(self):
        backend = CpuBackend(self.target, self.initial)
        scores, colors = backend.score_candidates(self.candidates)
        self.assertTrue(np.isfinite(scores).all())
        self.assertLess(float(scores[0]), 0.0)
        self.assertEqual(colors[0].tolist(), [200, 50, 25, 255])

    def test_opencl_backend_matches_cpu_reference_when_available(self):
        try:
            from forza_gpu.opencl_backend import OpenClBackend
        except Exception as exc:
            self.skipTest(f"PyOpenCL unavailable: {exc}")

        cpu = CpuBackend(self.target, self.initial)
        gpu = OpenClBackend(self.target, self.initial)
        cpu_scores, cpu_colors = cpu.score_candidates(self.candidates)
        gpu_scores, gpu_colors = gpu.score_candidates(self.candidates)
        np.testing.assert_allclose(gpu_scores, cpu_scores, rtol=1e-4, atol=1e-3)
        np.testing.assert_array_equal(gpu_colors, cpu_colors)


if __name__ == "__main__":
    unittest.main()
