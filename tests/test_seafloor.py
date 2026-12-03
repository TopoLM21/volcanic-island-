import unittest

import numpy as np

from island_sim.model import IslandModel


class SeafloorTests(unittest.TestCase):
    def test_submerged_shelf_erodes_and_deposits_without_gaining_rock(self):
        island = IslandModel()
        initial_height = island.height.copy()

        island.advance_repose(hours=6.0)
        np.testing.assert_array_equal(island.height, initial_height)

        island.step_erosion(years=10_000.0)
        shift = island.height - initial_height

        self.assertLess(float(shift.min()), -0.1)
        self.assertGreater(float(shift.max()), 0.1)
        self.assertLess(float(island.height.max()), 0.0)
        self.assertAlmostEqual(float(shift.sum() * island.cell_size**2), 0.0, delta=1e-4)
        self.assertEqual(island.coastal_sediment_export_m3, 0.0)
        self.assertFalse(np.any(island.basalt_thickness))

    def test_same_relief_changes_slower_in_deep_water(self):
        reductions = []
        for level in (-20.0, -350.0):
            island = IslandModel(size=51)
            center = island.size // 2
            island.height.fill(level)
            island.height[center, center] += 8.0
            initial_peak = island.height[center, center]

            island.step_erosion(years=1000.0)

            reductions.append(initial_peak - island.height[center, center])
        shallow_loss, deep_loss = reductions
        self.assertGreater(deep_loss, 0.0)
        self.assertGreater(shallow_loss, 10 * deep_loss)

    def test_isolated_depression_is_not_open_ocean(self):
        island = IslandModel(size=51)
        island.height.fill(-40.0)
        island.height[18:33, 18:33] = 10.0
        island.height[22:29, 22:29] = -40.0
        island.height[25, 25] = -32.0
        island.height[10, 10] = -32.0

        island.step_erosion(years=500.0)

        self.assertEqual(island.height[25, 25], -32.0)
        self.assertLess(island.height[10, 10], -32.0)
        self.assertGreater(island.height[10, 11], -40.0)

    def test_lava_cover_protects_sediment_on_the_same_slope(self):
        center = (25, 25)
        for cool_before_erosion in (False, True):
            with self.subTest(cool_before_erosion=cool_before_erosion):
                bare = IslandModel(size=51)
                capped = IslandModel(size=51)
                bare.height.fill(-20.0)
                capped.height.fill(-20.0)
                bare.height[center] = -12.0
                capped.lava[center] = 8.0
                if cool_before_erosion:
                    capped._cool_lava(hours=240.0)

                bare.step_erosion(years=1000.0)
                capped.step_erosion(years=1000.0)

                bare_loss = -12.0 - bare.height[center]
                capped_loss = -12.0 - capped.height[center]
                self.assertGreater(bare_loss, 0.1)
                self.assertLess(abs(capped_loss), 0.001 * bare_loss)

    def test_coastal_sediment_deposited_over_basalt_can_move_again(self):
        island = IslandModel(size=51)
        center = (25, 25)
        shore = (24, 25)
        island.height.fill(-20.0)
        island.lava[center] = 15.0
        island._cool_lava(hours=240.0)
        initial_rock = island.height[center]
        island.height[shore] = 8.0

        island._abrade_coast(millennia=1.0)
        with_deposit = island.height[center]
        island.height[shore] = -20.0
        island.step_erosion(years=1000.0)

        self.assertGreater(with_deposit, initial_rock)
        self.assertLess(island.height[center], with_deposit)
        self.assertGreaterEqual(island.height[center], initial_rock - 1e-9)

    def test_waves_abrade_ocean_shore_but_not_inner_lake(self):
        island = IslandModel(size=21)
        island.height.fill(-2.0)
        island.height[6:15, 6:15] = 6.0
        island.height[8:13, 8:13] = -2.0
        lake_before = island.height[8:13, 8:13].copy()

        island._abrade_coast(millennia=1.0)

        self.assertLess(island.height[6, 10], 6.0)
        self.assertEqual(island.height[7, 10], 6.0)
        np.testing.assert_array_equal(island.height[8:13, 8:13], lake_before)

    def test_windward_coast_retreats_faster_than_opposite_coast(self):
        island = IslandModel(size=21)
        island._wind_x, island._wind_y = 1.0, 0.0
        island.height.fill(-20.0)
        island.height[6:15, 6:15] = 8.0

        island._abrade_coast(millennia=0.5)

        west_loss = 8.0 - island.height[10, 6]
        east_loss = 8.0 - island.height[10, 14]
        self.assertGreater(east_loss, 0)
        self.assertGreater(west_loss, 2 * east_loss)

    def test_long_steps_respect_the_initial_sediment_inventory(self):
        island = IslandModel(size=51)
        initial_height = island.height.copy()

        island.step_erosion(years=1_000_000.0)

        change = island.height - initial_height
        self.assertTrue(np.all(np.isfinite(island.height)))
        self.assertGreaterEqual(island.height.min(), initial_height.min())
        self.assertLessEqual(island.height.max(), initial_height.max())
        self.assertGreaterEqual(change.min(), -5.0)
        self.assertAlmostEqual(float(change.sum() * island.cell_size**2), 0.0, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
