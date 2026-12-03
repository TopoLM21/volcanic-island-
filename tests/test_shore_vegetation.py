import unittest

import numpy as np

from island_sim.model import IslandModel


class ShoreVegetationTests(unittest.TestCase):
    def test_river_builds_an_emergent_bar_that_pioneers_can_colonise(self):
        island = IslandModel(51)
        row, col = np.indices(island.height.shape)
        island.height[:] = np.where(row < 25, 15 + 1.5 * (24 - row) + abs(col - 25), -0.2 - 0.6 * (row - 25))
        island._wind_x, island._wind_y = 0, 1
        island._rainfall.fill(1)
        mouth = 25, 25
        initial = island.height.copy()
        initial_rock = island.basalt_thickness[mouth]
        detached = np.zeros_like(initial)
        detached[24, 25] = 6.0

        island._transport_river_sediment(island._river_network(), detached, 1.0)

        self.assertLess(initial[mouth], 0)
        self.assertGreater(island.height[mouth], 0)
        self.assertLessEqual(island.height[mouth], 1)
        self.assertAlmostEqual(island.basalt_thickness[mouth], initial_rock)
        self.assertAlmostEqual((initial - island.height).sum() * island.cell_size**2, island.river_exported_m3)
        self.assertEqual(island.vegetation[mouth], 0)

        island.step_erosion(140)
        self.assertGreater(island.vegetation[mouth], 0.2)
        self.assertLess(island.vegetation[mouth], 0.8)
        self.assertFalse(np.any(island.vegetation[island.height <= 0]))

    def test_swash_limits_cover_on_the_exposed_side_of_a_sandy_shore(self):
        def coastal_cover(wind):
            island = IslandModel(51)
            row = np.arange(51)[:, None]
            island.height[:] = np.where(row < 26, 1.5 + 0.01 * (25 - row), -0.3 - 0.02 * (row - 26))
            island._wind_x, island._wind_y = 0, wind
            island._rainfall.fill(1)
            island._marine_sediment.fill(2)
            island.step_erosion(200)
            return island.vegetation[25, 25], island.vegetation[24, 25]

        exposed, backshore = coastal_cover(-1)
        sheltered, _ = coastal_cover(1)
        self.assertLess(exposed, 0.6 * sheltered)
        self.assertLess(sheltered, backshore)

    def test_rootable_stable_sediment_grows_cover_faster_than_mobile_sand_or_bare_rock(self):
        island = IslandModel(21)
        island.height.fill(2)
        island._marine_sediment.fill(2)
        island._rainfall.fill(1)
        drainage = island._river_network()
        island._grow_vegetation(island.height, drainage, None, 120)
        stable = island.vegetation.copy()

        island.vegetation.fill(0)
        island._marine_sediment[7, 7] = 0
        previous = island.height.copy()
        previous[7, 8] -= 1
        island._grow_vegetation(previous, drainage, None, 120)
        self.assertGreater(stable[7, 8], 2 * island.vegetation[7, 8])
        self.assertGreater(stable[7, 7], 2 * island.vegetation[7, 7])

        island.vegetation.fill(0)
        island._marine_sediment.fill(2)
        for _ in range(4):
            island._grow_vegetation(island.height, drainage, None, 30)
        np.testing.assert_allclose(island.vegetation, stable)

    def test_slow_lowering_of_a_vegetated_upland_does_not_strip_the_whole_root_layer(self):
        island = IslandModel(21)
        island.height.fill(120)
        island.vegetation.fill(0.6)
        drainage = island._river_network()
        island._grow_vegetation(island.height, drainage, None, 500)
        stable = island.vegetation.copy()

        island.vegetation.fill(0.6)
        island._grow_vegetation(island.height + 1.0, drainage, None, 500)
        np.testing.assert_allclose(island.vegetation, stable, atol=0.01)


if __name__ == "__main__":
    unittest.main()
