import unittest
from models.graphcast.prepare_example import choose_dataset


class ExampleTests(unittest.TestCase):
    def test_selects_smallest_operational_example(self):
        items = [
            {"name": "graphcast/dataset/source-era5_res-0.25_levels-13_steps-1.nc", "size": "1"},
            {"name": "graphcast/dataset/source-hres_res-0.25_levels-37_steps-1.nc", "size": "2"},
            {"name": "graphcast/dataset/source-hres_res-0.25_levels-13_steps-4.nc", "size": "100"},
            {"name": "graphcast/dataset/source-hres_res-0.25_levels-13_steps-1.nc", "size": "20"},
        ]
        self.assertEqual(choose_dataset(items), items[-1])
        with self.assertRaises(RuntimeError):
            choose_dataset(items[:2])
