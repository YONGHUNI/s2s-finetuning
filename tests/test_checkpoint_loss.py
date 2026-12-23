import unittest

from models.graphcast.verify_checkpoint import compare_losses


class CheckpointLossTests(unittest.TestCase):
    def test_decreased(self):
        result = compare_losses(1.5, 1.25)
        self.assertTrue(result["loss_decreased"])
        self.assertEqual(result["loss_change"], -0.25)

    def test_unchanged_or_increased(self):
        self.assertFalse(compare_losses(1.5, 1.5)["loss_decreased"])
        self.assertFalse(compare_losses(1.5, 1.75)["loss_decreased"])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            compare_losses(1.5, float("nan"))
