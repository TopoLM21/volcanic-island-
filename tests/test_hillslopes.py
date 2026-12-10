import unittest
from copy import deepcopy

import numpy as np

from island_sim.model import IslandModel


class HillslopeTests(unittest.TestCase):
    def test_steep_slope_fails_into_its_foot_in_all_directions(self):
        model = IslandModel.from_cell_size(100, seed=213658)
        model.height.fill(10.0)
        model._marine_sediment.fill(0.0)
        center = (50, 50)
        model.height[center] += 180
        gentle = deepcopy(model)
        gentle.height[center] = 28
        initial = model.height.copy()
        model._erode_hillslopes(0.2)
        gentle._erode_hillslopes(0.2)

        # Crossing the failure angle raises the fraction of relief transported.
        loss = initial[center] - model.height[center]
        gentle_loss = 28 - gentle.height[center]
        self.assertGreater(loss / 180, 10 * gentle_loss / 18)
        self.assertGreater(model.height[49, 49], 10)
        self.assertGreater(model.height[50, 49], model.height[49, 49])
        self.assertAlmostEqual((model.height - initial).sum(), 0.0)
        self.assertAlmostEqual(model._marine_sediment.sum(), loss)
        self.assertEqual(model._marine_sediment[center], 0)

    def test_surf_cuts_a_low_coast_below_datum_and_reaches_the_next_face(self):
        model = IslandModel.from_cell_size(50)
        model.height.fill(-10)
        model.height[93:108, 93:108] = 0.12
        model._wind_x = model._wind_y = 0
        initial = model.height.copy()

        model._abrade_coast(1)
        self.assertLess(model.height[100, 93], 0)
        self.assertEqual(model.height[100, 94], initial[100, 94])
        model._abrade_coast(1)
        self.assertLess(model.height[100, 94], 0)
        self.assertEqual(model.height[100, 100], initial[100, 100])
        removed = (initial - model.height).sum() * model.cell_size**2
        self.assertAlmostEqual(removed, model.coastal_sediment_export_m3, delta=1e-5)

    def test_shallow_sediment_loses_checkerboard_relief_without_swapping_peaks(self):
        model = IslandModel(size=51)
        row, col = np.indices(model.height.shape)
        model.height[:] = -4 + (row + col) % 2
        model._marine_sediment.fill(2)
        initial_sum = model.height.sum()
        model._redistribute_seafloor(2000, model._ocean_mask())
        contrast = model.height[25, 26] - model.height[25, 25]
        self.assertGreaterEqual(contrast, 0)
        self.assertLess(contrast, 0.3)
        self.assertAlmostEqual(model.height.sum(), initial_sum)

    def test_long_interval_tracks_the_same_shoreline_as_shorter_intervals(self):
        model = IslandModel(size=41, seed=213658)
        row, col = np.indices(model.height.shape)
        model.height[:] = np.maximum(-15, 130 - 0.10 * model.cell_size * np.hypot(row - 20, col - 20))
        model._marine_sediment.fill(0)
        repeated = deepcopy(model)
        initial_area = np.count_nonzero(model.height > 0)

        model.step_erosion(140_000)
        for _ in range(14):
            repeated.step_erosion(10_000)

        self.assertGreater(model.height.max(), 5)
        self.assertLess(np.count_nonzero(model.height > 0), 0.6 * initial_area)
        np.testing.assert_allclose(model.height, repeated.height, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
