import os
from threading import Event
from time import monotonic
import unittest
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from island_sim.app import IslandWindow
from island_sim.volcano import EruptionCycle


class EruptionControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arguments = ["volcanic-island-test"]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            arguments.extend(["-platform", "offscreen"])
        cls.app = QApplication.instance() or QApplication(arguments)

    def wait_for(self, condition):
        deadline = monotonic() + 5
        while not condition() and monotonic() < deadline:
            QTest.qWait(5)
        self.assertTrue(condition())

    def test_manual_eruption_step_advances_and_displays_one_minute(self):
        window = IslandWindow(seed=42, cell_size=100)
        self.addCleanup(window.close)
        self.assertEqual(window._eruption_step_hours(), 6)
        window.eruption_hours.setValue(47)
        window.eruption_minutes.setValue(59)
        window.eruption_hours.setValue(48)
        self.assertEqual(window._eruption_step_hours(), 48)
        window.eruption_hours.setValue(0)
        self.assertEqual(window.eruption_minutes.minimum(), 1)
        self.assertEqual(window._eruption_step_hours(), 1 / 60)

        window.skip_phase.click()
        self.wait_for(lambda: window.phase_label.text() == "Извержение № 1")
        before = window.cycle.hours
        window.step_button.click()
        self.wait_for(lambda: "Идёт 1 мин" in window.phase_clock.text())
        self.assertAlmostEqual(window.cycle.hours - before, 1 / 60)
        self.assertEqual(window._time_text(6 + 1 / 60), "6 ч 1 мин")

    def test_slow_step_accepts_input_and_cannot_publish_after_pause(self):
        window = IslandWindow(seed=42, cell_size=100)
        self.addCleanup(window.close)
        started, release, paused = Event(), Event(), Event()
        original = EruptionCycle.advance_to_next_phase

        def slow_step(cycle):
            original(cycle)
            started.set()
            release.wait(timeout=5)

        def pause_from_event_loop():
            if started.is_set():
                pulse.stop()
                self.assertIsNone(QApplication.activeModalWidget())
                window.run_button.click()
                paused.set()

        with patch.object(EruptionCycle, "advance_to_next_phase", slow_step):
            # A blocked GUI would return only after the wait timed out and
            # could already have published the in-flight eruption.
            window.skip_phase.click()
            pulse = QTimer(window)
            pulse.timeout.connect(pause_from_event_loop)
            pulse.start(5)
            try:
                self.wait_for(paused.is_set)
                self.assertEqual(window.cycle.hours, 0)
                self.assertEqual(window.run_button.text(), "Старт")
            finally:
                pulse.stop()
                release.set()

        # The second request must start from the last committed frame,
        # even when the canceled worker returns a fully calculated cycle.
        window.skip_phase.click()
        self.wait_for(lambda: window.cycle.phase == "eruption")
        reference = EruptionCycle(type(window.model).from_cell_size(100, seed=42))
        reference.advance_to_next_phase()
        self.assertEqual(window.cycle.event_log, reference.event_log)
        self.assertEqual(window.cycle.hours, reference.hours)


if __name__ == "__main__":
    unittest.main()
