import os
import unittest

import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QApplication

from island_sim.view import TerrainView


class SampledWorld:
    # A 400-million-node map with bounded samples and a distinguishable peak.
    size = 20_001
    cell_size = 1.0

    def __init__(self):
        self.sample_sizes = []

    def sample_fields(self, rows, cols):
        self.sample_sizes.append((len(rows), len(cols)))
        height = np.where((rows[:, None] == 3017) & (cols == 17039), 8, -2.0)
        empty = np.zeros_like(height)
        return dict(height=height, lava=empty, basalt_thickness=empty, rivers=empty,
                    vegetation=empty, water_contact=empty)


class LargeMapViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = ["large-view-test"]
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            args += ["-platform", "offscreen"]
        cls.app = QApplication.instance() or QApplication(args)

    def test_overview_focus_and_picking_use_full_world_coordinates(self):
        view = TerrainView()
        self.addCleanup(view.close)
        view.resize(800, 600)
        world = SampledWorld()
        row, col = 3017, 17039
        view.set_world(world, [(row, col)])

        self.assertLess(view._vertices.shape[0], 110_000)
        self.assertEqual(view._vertices[:, 2].max(), 8)
        np.testing.assert_equal(view._vertices[:, 0].min(), -10_000)
        np.testing.assert_equal(view._vertices[:, 1].max(), 10_000)
        self.assertEqual(view._grid_shape, (20_001, 20_001))

        view.focus_cell(row, col)
        center = view.opts["center"]
        self.assertEqual((center.x(), center.y(), center.z()), (7039, -6983, 8))
        view.setCameraPosition(distance=120, elevation=90)
        view._refresh_world()
        self.assertTrue(np.all(np.isin([row - 1, row, row + 1], view._draw_rows)))
        self.assertTrue(np.all(np.isin([col - 1, col, col + 1], view._draw_cols)))
        self.assertEqual(view._vertices[:, 2].max(), 8)
        view._draw_vent_rings(0.1)
        self.assertEqual(view._cell_at(QPointF(400, 300)), (row, col))

        # Panning near a different corner updates both sampling and picks;
        # the untargeted part of the map is still displayed in the same mesh.
        view.setCameraPosition(pos=QVector3D(-8790, 8900, -2))
        view._refresh_world()
        self.assertEqual(view._cell_at(QPointF(400, 300)), (18_900, 1210))
        self.assertTrue(all(max(shape) <= 455 for shape in world.sample_sizes))
        view.reset_camera()
        view._refresh_world()
        self.assertLess(view._vertices.shape[0], 110_000)
