"""CPU checks for tied-code calibration."""

import unittest

import calibrate_echo as echo
import numpy as np
import torch


class CalibrationTest(unittest.TestCase):
    def test_input_codes_and_peak_stay_fixed_at_both_bounds(self):
        weights = np.linspace(-0.45, 0.45, 2001, dtype=np.float32)
        base, low, high, _ = echo.values(weights)
        self.assertTrue((low < high).any())
        for codes in (base, low, high):
            recovered = echo.encode(weights, codes)
            np.testing.assert_array_equal(
                np.rint(weights * 32), np.rint(recovered * 32)
            )
            np.testing.assert_array_equal(echo.values(recovered)[0], codes)
            self.assertEqual(abs(weights).max(), abs(recovered).max())

    def test_invalid_peak(self):
        for w in (0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                echo.values(np.array([w], dtype=np.float32))

    def test_padded_topk_matches_dense_outer_products(self):
        # Both populated classes end in a partial tile. The final example
        # must contribute only once, even when clamping trailing indices.
        x = torch.tensor([[1.0, 2.0], [-1.0, -2.0], [2.0, 3.0]])
        codes = torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
        unit = 0.25
        probs = ((x @ codes.T) * unit).softmax(1)
        weights = (probs * (1 - probs)).sqrt()
        weights *= probs == probs.amax(1, keepdim=True)
        z = (weights.T[:, :, None] * x).bfloat16()
        expected = torch.bmm(z.mT, z).float() * unit**2
        torch.testing.assert_close(echo.gram(x, codes, unit, k=1), expected)

    def test_correlated_coordinates(self):
        h = torch.tensor([[[2.0, 1.0], [1.0, 3.0]]])
        g = torch.tensor([[10.0, -1.0]])
        z = echo.solve(h, g, torch.full_like(g, -2), torch.full_like(g, 2), 0.1, 73, 5)
        torch.testing.assert_close(z, torch.tensor([[2.0, -1.0]]))


if __name__ == "__main__":
    unittest.main()
