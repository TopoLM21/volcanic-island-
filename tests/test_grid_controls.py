import os
import sys
import unittest
from unittest.mock import patch

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QComboBox, QLabel

from island_sim.app import IslandWindow, main


class GridControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = ["grid-controls-test"]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            args += ["-platform", "offscreen"]
        cls.app = QApplication.instance() or QApplication(args)

    def test_new_island_dialog_creates_and_remembers_fractional_grid_on_larger_map(self):
        window = IslandWindow(seed=17, cell_size=100)
        self.addCleanup(window.close)
        observed = []
        notes = []

        def select(accept):
            dialog = QApplication.activeModalWidget()
            controls = {box.accessibleName(): box for box in dialog.findChildren(QComboBox)}
            width, spacing = controls["Размер карты"], controls["Шаг сетки"]
            observed.append((width.currentData(), spacing.currentData()))
            if accept:
                width.setCurrentIndex(width.findData(20_000))
                spacing.setCurrentIndex(spacing.findText("2,5 м"))
                notes.append(next(label.text() for label in dialog.findChildren(QLabel)
                                  if label.accessibleName() == "Детализация расчёта"))
                dialog.accept()
            else:
                dialog.reject()

        QTimer.singleShot(0, lambda: select(True))
        window.scenario_button.click()
        self.assertEqual(window.model.domain_width, 20_000)
        self.assertEqual(window.model.cell_size, 2.5)
        self.assertEqual(window.model.size, 8001)
        self.assertIn("20 × 20 км", window.scenario_button.text())
        self.assertIn("2,5 м", window.scenario_button.text())
        current = window.model

        QTimer.singleShot(0, lambda: select(False))
        window.scenario_button.click()
        self.assertIs(window.model, current)
        self.assertEqual(observed, [(10_000, 100), (20_000, 2.5)])
        self.assertIn("2,5 м", notes[0])
        self.assertIn("50 м", notes[0])

    def test_cli_passes_map_width_and_decimal_spacing_to_window(self):
        for decimal in ("2.5", "2,5"):
            with self.subTest(decimal=decimal):
                args = ["volcanic-island", "--seed", "17", "--map-size-km", "20", "--cell-size", decimal]
                with patch.object(sys, "argv", args), patch("island_sim.app.QApplication"), \
                        patch("island_sim.app.IslandWindow") as create:
                    main()
                create.assert_called_once_with(seed=17, cell_size=2.5, domain_width=20_000)
