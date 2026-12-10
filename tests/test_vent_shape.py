import unittest
from math import cos, sin

import numpy as np

from island_sim.model import IslandModel


class VentShapeTests(unittest.TestCase):
    def test_mature_shorelines_differ_in_shape_and_orientation(self):
        shapes = {}
        offsets = []
        for seed in (4, 42, 73):
            model = IslandModel(seed=seed)
            vent = model.vents[0]
            vent.intensity = 600.0

            model.step_eruption(hours=480.0)

            land = np.argwhere(model.height > 0)
            variances, axes = np.linalg.eigh(np.cov(land.T))
            aspect = np.sqrt(variances[-1] / variances[0])
            rift = np.array([sin(model.rift_azimuth), cos(model.rift_azimuth)])
            offsets.append(np.linalg.norm(land.mean(axis=0) - (vent.row, vent.col)) * model.cell_size)
            shapes[seed] = aspect, axes[:, -1], rift

        # A single vent can feed compact or elongated connected shields.
        # A downhill flank may shift the coastline away from the vent, while
        # a blocked feeder can leave the vent near the centre of another island.
        self.assertGreater(max(offsets), 200.0)
        compact, compact_axis, _ = min(shapes.values(), key=lambda shape: shape[0])
        elongated, elongated_axis, rift = max(shapes.values(), key=lambda shape: shape[0])
        self.assertLess(compact, 1.35)
        self.assertGreater(elongated, 1.4)
        self.assertGreater(abs(elongated_axis @ rift), 0.94)
        self.assertLess(abs(compact_axis @ elongated_axis), 0.6)

    def test_a_vent_cannot_feed_a_distal_outlet_across_uncovered_ground(self):
        for spacing in (100, 25):
            with self.subTest(spacing=spacing):
                model = IslandModel.from_cell_size(spacing)
                vent = model.vents[0]
                vent.intensity = 600
                rows, cols = np.ogrid[:model.size, :model.size]
                y = (rows - vent.row) * spacing
                x = (cols - vent.col) * spacing
                radius = np.hypot(x, y)
                # A mature source and old basalt on the far spur, separated
                # by fresh seabed. The far outcrop does not have its own vent.
                model.height[radius <= 180] += 95
                tip_x = cos(model._spur_azimuth) * model._spur_reach
                tip_y = sin(model._spur_azimuth) * model._spur_reach
                model.height[np.hypot(x - tip_x, y - tip_y) < 250] += 80
                before = model.height.copy()

                model.step_eruption(1 / 60)

                new_lava = model.height - before + model.lava
                self.assertFalse(np.any(new_lava[radius > 320 + 2 * spacing]))
                self.assertGreater(new_lava[radius <= 180].sum(), 0)
                self.assertAlmostEqual(new_lava.sum() * spacing**2, vent.intensity * 60, places=6)

    def test_a_mature_vent_builds_a_shallow_basin_and_a_broad_shield(self):
        model = IslandModel()
        vent = model.vents[0]
        vent.intensity = 600.0
        rows, cols = np.ogrid[:model.size, :model.size]
        radius = np.hypot(rows - vent.row, cols - vent.col) * model.cell_size
        initial_height = model.height.copy()

        model.step_eruption(hours=480.0)

        floor = float(model.height[vent.row, vent.col])
        rim = float(model.height[(radius >= 100) & (radius < 200)].max())
        slope = float(model.height[(radius >= 300) & (radius < 400)].mean())
        self.assertGreater(floor, 0.0)
        self.assertGreater(rim - floor, 1.0)
        self.assertLess(rim - floor, 16.0)
        self.assertGreater(rim, slope)
        self.assertLess(rim - slope, 65.0)

        retained = (model.height - initial_height + model.lava).sum() * model.cell_size**2
        self.assertAlmostEqual(retained / (600.0 * 480.0 * 3600.0), 1.0, places=10)

    def test_multiple_vents_at_edges_conserve_volume_after_moving_on_two_grids(self):
        for size in (51, 151):
            with self.subTest(size=size):
                model = IslandModel(size)
                main_vent = model.vents[0]
                edge_vent = model.add_vent(0, size - 1)
                original = model.height.copy()
                flows = [(main_vent, 540.0), (edge_vent, 400.0)]

                model.step_eruption(hours=12.0, effusion_profile=flows)
                first_deposit = model.height - original + model.lava
                self.assertGreater(first_deposit[0, -1], 0.0)

                model.move_vent(edge_vent, size - 1, 0)
                model.step_eruption(hours=12.0, effusion_profile=flows)
                total_deposit = model.height - original + model.lava
                self.assertGreater(total_deposit[-1, 0], 0.0)
                self.assertTrue(np.all(model.lava >= 0.0))

                retained = total_deposit.sum() * model.cell_size**2
                erupted = (540.0 + 400.0) * 24.0 * 3600.0
                self.assertAlmostEqual(retained / erupted, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
