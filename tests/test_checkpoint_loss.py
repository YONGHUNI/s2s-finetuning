import unittest

from models.graphcast.verify_checkpoint import compare_losses, parameter_metrics


class CheckpointLossTests(unittest.TestCase):
    def test_decreased(self):
        result = compare_losses(1.5, 1.25)
        self.assertTrue(result["loss_decreased"])
        self.assertEqual(result["loss_change"], -0.25)
        self.assertAlmostEqual(result["loss_reduction_percent"], 100 / 6)

    def test_unchanged_or_increased(self):
        self.assertFalse(compare_losses(1.5, 1.5)["loss_decreased"])
        self.assertFalse(compare_losses(1.5, 1.75)["loss_decreased"])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            compare_losses(1.5, float("nan"))

    def test_zero_baseline(self):
        self.assertIsNone(compare_losses(0.0, 0.0)["loss_reduction_percent"])

    def test_parameter_counts(self):
        result = parameter_metrics(100, 98)
        self.assertEqual(result["parameter_count"], 100)
        self.assertEqual(result["changed_parameter_elements"], 98)
        self.assertEqual(result["unchanged_parameter_elements"], 2)
        self.assertEqual(result["changed_parameter_percent"], 98.0)

    def test_invalid_parameter_counts(self):
        for total, changed in [(0, 0), (10, -1), (10, 11)]:
            with self.assertRaises(ValueError):
                parameter_metrics(total, changed)
