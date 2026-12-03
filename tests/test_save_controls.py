import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from island_sim.app import IslandWindow
from island_sim.model import IslandModel
from island_sim.persistence import ViewState, load_game, save_game
from island_sim.volcano import EruptionCycle


class SaveControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arguments = ["save-controls-test"]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            arguments.extend(["-platform", "offscreen"])
        cls.app = QApplication.instance() or QApplication(arguments)

    def wait_for(self, condition):
        deadline = monotonic() + 8
        while not condition() and monotonic() < deadline:
            QTest.qWait(5)
        self.assertTrue(condition())

    def test_slow_save_captures_displayed_state_while_later_edits_and_steps_continue(self):
        window = IslandWindow(seed=42, cell_size=100)
        self.addCleanup(window.close)
        window.skip_phase.click()
        self.wait_for(lambda: window.cycle.phase == "eruption")
        window.model.add_vent(13, 25, intensity=150)
        window._sync_vents()
        window.vent_choice.setCurrentIndex(1)
        window.eruption_hours.setValue(0)
        window.eruption_minutes.setValue(3)
        window.ocean_visible.setChecked(False)
        window.exaggerate_height.setChecked(True)
        window._focus_vent()
        saved_view = window._view_state()
        saved_hours = window.cycle.hours
        started, release = Event(), Event()

        def delayed_write(*args):
            started.set()
            if not release.wait(timeout=8):
                raise TimeoutError("Save blocked the user interface")
            return save_game(*args)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.island"
            with patch("island_sim.app.save_game", delayed_write):
                window._save_to(path)
                try:
                    self.wait_for(started.is_set)
                    window.rate.setValue(990)
                    window.step_button.click()
                    self.wait_for(lambda: window.cycle.hours > saved_hours)
                    window.modes.button(1).click()
                finally:
                    release.set()
                self.wait_for(lambda: window._file_job is None)

            window._load_from(path)
            self.wait_for(lambda: window._file_job is None)
            self.assertEqual(window._save_path, path)
            self.assertEqual(window.cycle.hours, saved_hours)
            self.assertEqual(window.model.vents[1].intensity, 150)
            self.assertEqual(window._view_state(), saved_view)
            self.assertFalse(window.timer.isActive())

    def test_new_scenario_supersedes_a_slow_load(self):
        window = IslandWindow(seed=42, cell_size=100)
        self.addCleanup(window.close)
        started, release = Event(), Event()

        def delayed_read(path):
            started.set()
            if not release.wait(timeout=8):
                raise TimeoutError("Load blocked the user interface")
            return load_game(path)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "old.island"
            save_game(path, window.cycle, ViewState())
            with patch("island_sim.app.load_game", delayed_read):
                window._load_from(path)
                try:
                    self.wait_for(started.is_set)
                    cycle = EruptionCycle(IslandModel.from_cell_size(100, seed=7))
                    window._replace_simulation(cycle, ViewState(), None)
                finally:
                    release.set()
                self.wait_for(lambda: window._file_job is None)
            self.assertIs(window.cycle, cycle)
            self.assertIsNone(window._save_path)


if __name__ == "__main__":
    unittest.main()
