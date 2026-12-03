import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from island_sim.model import IslandModel
from island_sim.persistence import CameraState, ViewState, load_game, save_game
from island_sim.volcano import EruptionCycle


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "island.island"

    def assert_same_frame(self, first, second):
        for name, field in vars(first.model).items():
            if isinstance(field, np.ndarray):
                np.testing.assert_array_equal(field, getattr(second.model, name), err_msg=name)
            else:
                self.assertEqual(field, getattr(second.model, name), name)
        self.assertEqual(first.hours, second.hours)
        self.assertEqual(first.first_land_hours, second.first_land_hours)
        self.assertEqual(first.phase, second.phase)
        self.assertEqual(first.hours_to_next_phase, second.hours_to_next_phase)
        self.assertEqual(first.effective_flows, second.effective_flows)
        self.assertEqual(first.event_log, second.event_log)
        self.assertEqual(first._random.getstate(), second._random.getstate())
        self.assertEqual(first._supply_random.getstate(), second._supply_random.getstate())

    def test_active_fissure_vents_and_future_episodes_resume_exactly(self):
        original = EruptionCycle(IslandModel(size=51, seed=42))
        original.advance_to_next_phase()
        while not original._open_automatic and original.phase == "eruption":
            original.advance(2)
        self.assertTrue(original._open_automatic)
        original.model.move_vent(original.model.vents[0], 24, 24)
        original.model.add_vent(10, 11, intensity=40).active = False
        view = ViewState(eruption_minutes=1, selected_vent=2, water_visible=False,
                         camera=CameraState((1, 2, 3), 42, 55, -10, 65))
        save_game(self.path, original, view)
        restored, settings = load_game(self.path)
        self.assertEqual(settings, view)
        self.assertIs(restored._open_automatic[0], restored.model.vents[1])
        self.assertIs(restored._automatic[0], restored.model.vents[1])
        self.assert_same_frame(original, restored)

        for cycle in (original, restored):
            cycle.advance(1 / 60)
            cycle.advance_to_next_phase()
            cycle.advance_erosion(1200)
            cycle.advance_to_next_phase()
            cycle.advance(6)
        self.assert_same_frame(original, restored)

    def test_dormant_checkpoint_survives_overwrite_and_resumes_natural_onset(self):
        cycle = EruptionCycle(IslandModel(size=31, seed=1))
        save_game(self.path, cycle)
        for _ in range(2):
            cycle.advance_to_next_phase()
        cycle.advance_erosion(300)
        self.assertTrue(cycle.is_dormant)
        view = ViewState(mode="erosion", height_exaggerated=True, erosion_years=6000)
        save_game(self.path, cycle, view)
        resumed, restored_view = load_game(self.path)
        self.assertEqual(restored_view, view)
        self.assertTrue(resumed.is_dormant)
        for sim in (cycle, resumed):
            sim.advance_to_next_phase()
            sim.advance(1 / 60)
        self.assert_same_frame(cycle, resumed)

    def test_failed_replacement_preserves_old_checkpoint_and_removes_temporary_file(self):
        cycle = EruptionCycle(IslandModel(size=21))
        save_game(self.path, cycle)
        original = self.path.read_bytes()
        cycle.advance_to_next_phase()
        with patch("island_sim.persistence.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                save_game(self.path, cycle)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_unknown_version_wrong_shape_and_invalid_receiver_are_rejected(self):
        save_game(self.path, EruptionCycle(IslandModel(size=21)))
        with ZipFile(self.path) as archive:
            contents = {name: archive.read(name) for name in archive.namelist()}
        for fault in ("version", "grid", "vent"):
            with self.subTest(fault=fault):
                damaged = dict(contents)
                header = json.loads(damaged["metadata.json"])
                if fault == "version":
                    header["version"] = 2
                elif fault == "grid":
                    damaged["grids/height.f64"] = damaged["grids/height.f64"][:-8]
                else:
                    header["cycle"]["automatic"] = [10000]
                damaged["metadata.json"] = json.dumps(header).encode()
                with ZipFile(self.path, "w") as archive:
                    for name, data in damaged.items():
                        archive.writestr(name, data)
                with self.assertRaises(ValueError):
                    load_game(self.path)


if __name__ == "__main__":
    unittest.main()
