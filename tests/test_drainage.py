import unittest
from math import atan2, pi

import numpy as np

from island_sim.model import IslandModel


class DrainageTests(unittest.TestCase):
    def test_oblique_plane_routes_between_cardinal_and_diagonal(self):
        island = IslandModel(size=21)
        rows, cols = np.indices(island.height.shape)
        island.height[:] = 100 - 2 * rows - cols

        primary, secondary, split = island._flow_receivers(island.height)

        self.assertEqual(primary[10, 10], 11 * island.size + 10)
        self.assertEqual(secondary[10, 10], 11 * island.size + 11)
        self.assertAlmostEqual(split[10, 10], atan2(1, 2) * 4 / pi)

    def test_depression_spills_to_the_lowland_without_carving_a_false_slope(self):
        island = IslandModel(size=21)
        rows, _ = np.indices(island.height.shape)
        island.height[:] = 30 - 1.2 * rows
        island.height[8:13, 9:14] -= 18
        island._rainfall.fill(1)
        island._wind_x = island._wind_y = 0
        terrain_before = island.height.copy()

        ocean = island._ocean_mask()
        filled = island._drainage_surface(ocean)
        runoff, slope, ponded = island._runoff()

        self.assertTrue(ponded[11, 11])
        self.assertLess(island.height[11, 11], 0)
        self.assertFalse(ocean[11, 11])
        self.assertAlmostEqual(filled[11, 11], island.height[13, 11], places=4)
        self.assertEqual(slope[11, 11], 0.0)
        unit_catchment = (island.cell_size / 100) ** 2
        self.assertAlmostEqual(runoff[-1, :].sum() / unit_catchment, np.count_nonzero(island.height > 0))
        np.testing.assert_array_equal(island.height, terrain_before)

    def test_tributaries_merge_and_the_trunk_persists_through_erosion(self):
        island = IslandModel(size=31)
        rows, cols = np.indices(island.height.shape)
        valley_offset = np.maximum(9 - 0.66 * rows, 0)
        valley_distance = np.minimum(abs(cols - (15 - valley_offset)), abs(cols - (15 + valley_offset)))
        island.height[:] = 100 + 1.7 * (30 - rows) + 3 * valley_distance
        island._rainfall.fill(1)
        island._wind_x = island._wind_y = 0

        runoff, _, _ = island._runoff()
        self.assertGreater(runoff[13, 15], runoff[12, 14] + runoff[12, 16])
        unit_catchment = (island.cell_size / 100) ** 2
        self.assertAlmostEqual(runoff[-1, 15] / unit_catchment, island.height.size)

        island.step_erosion(years=1200.0)
        runoff, _, _ = island._runoff()
        self.assertGreater(runoff[19, 15], 4 * runoff[19, 10])
        self.assertGreater(runoff[12, 14], 4 * runoff[12, 10])
        self.assertGreater(runoff[12, 16], 4 * runoff[12, 20])
        self.assertGreater(island.rivers[19, 15], 0.3)

    def test_orographic_rain_is_wetter_upwind_and_seeded(self):
        island = IslandModel(size=21, seed=73)
        repeated = IslandModel(size=21, seed=73)
        _, cols = np.indices(island.height.shape)
        for model in (island, repeated):
            model.height[:] = 70 - 4.0 * abs(cols - 10)
        np.testing.assert_array_equal(island._rain_over_terrain(), repeated._rain_over_terrain())

        island._rainfall.fill(1)
        island._wind_x = 1
        island._wind_y = 0
        rain = island._rain_over_terrain()
        self.assertGreater(rain[10, 5], 1.0)
        self.assertLess(rain[10, 15], 1.0)


if __name__ == "__main__":
    unittest.main()
