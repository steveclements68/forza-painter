from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from forza_gpu.config import load_profile, with_overrides
from forza_gpu.json_output import ShapeRecord, write_json


class ConfigAndJsonTests(unittest.TestCase):
    def test_loads_existing_profile_keys(self):
        config = load_profile("settings/a. keemstar fast - extremely fast.ini")
        self.assertEqual(config.max_resolution, 500)
        self.assertEqual(config.random_samples, 500)
        self.assertEqual(config.mutated_samples, 80)
        self.assertEqual(config.stop_at, 3000)

    def test_applies_cli_style_overrides(self):
        config = with_overrides(load_profile(None), stop_at=3, random_samples=12, max_shape_fraction=0.2)
        self.assertEqual(config.stop_at, 3)
        self.assertEqual(config.random_samples, 12)
        self.assertEqual(config.max_shape_fraction, 0.2)

    def test_writes_forza_array_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            write_json(
                path,
                20,
                10,
                (255, 0, 255, 0),
                [ShapeRecord(5, 6, 7, 8, 90, (1, 2, 3, 255), 0.25)],
            )
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data[0]["type"], 1)
        self.assertEqual(data[0]["data"], [0, 0, 20, 10])
        self.assertEqual(data[1]["type"], 16)
        self.assertEqual(data[1]["data"], [5, 6, 7, 8, 90])
        self.assertEqual(data[1]["color"], [1, 2, 3, 255])


if __name__ == "__main__":
    unittest.main()

