import os
import unittest

import numpy as np
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QApplication

from island_sim.view import TerrainView


class ShorelineRenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = ["waterline-test"]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            args += ["-platform", "offscreen"]
        cls.app = QApplication.instance() or QApplication(args)

    def test_water_and_centimetre_high_shore_have_distinct_depths(self):
        view = TerrainView()
        self.addCleanup(view.close)
        field = np.zeros((101, 101))
        view.set_terrain(field, field, field, cell_size=100)
        self.assertTrue(np.all(view._ocean_vertices[:, 2] == 0))

        viewport = (0, 0, 800, 600)
        for distance in (28, 180):
            with self.subTest(distance=distance):
                view.setCameraPosition(pos=QVector3D(0, 0, 0), distance=distance, elevation=67)
                projection = view.projectionMatrix(viewport, viewport)
                # Evaluate in double precision before integer depth quantisation.
                camera = np.array(view.viewMatrix().data(), dtype=float).reshape(4, 4).T
                transform = np.array(projection.data(), dtype=float).reshape(4, 4).T @ camera
                locations = [[0, 0, height / 100, 1] for height in (-0.01, 0, 0.01)]
                clip = np.asarray(locations) @ transform.T
                depth = (clip[:, 2] / clip[:, 3] + 1) / 2
                self.assertTrue(np.all((depth > 0) & (depth < 1)))
                self.assertTrue(np.all(-np.diff(depth) > 1 / (2**24 - 1)))
