import unittest

import numpy as np

from island_sim.model import IslandModel


class IslandModelTests(unittest.TestCase):
    def setUp(self):
        self.island = IslandModel(size=51, seed=42)

    def test_eruption_conserves_emitted_lava_as_it_flows_and_cools(self):
        island = self.island
        initial_height = island.height.copy()
        vent = island.vents[0]
        vent.intensity = 180.0

        island.step_eruption(hours=6.0)
        island.step_eruption(hours=12.0)
        vent.intensity = 0.0
        island.step_eruption(hours=24.0)

        thickness = island.height - initial_height + island.lava
        emitted_volume = 180.0 * 18.0 * 3600.0
        retained_volume = thickness.sum(dtype=np.float64) * island.cell_size**2
        np.testing.assert_allclose(retained_volume, emitted_volume, rtol=1e-5)
        self.assertGreater(np.count_nonzero(thickness > 0.01), 1)
        self.assertTrue(np.any(island.height > initial_height))
        self.assertTrue(np.all(island.lava >= 0))

    def test_second_vent_can_erupt_and_move_independently(self):
        island = self.island
        initial_height = island.height.copy()
        main = island.vents[0]
        main.active = False
        second = island.add_vent(main.row, main.col + 12, intensity=120.0)

        island.step_eruption(hours=6.0)

        thickness = island.height - initial_height + island.lava
        self.assertEqual(len(island.vents), 2)
        self.assertGreater(thickness[second.row, second.col], 0.0)
        self.assertAlmostEqual(thickness[main.row, main.col], 0.0)

        island.move_vent(second, 0, 0)
        island.step_eruption(hours=1.0)

        self.assertEqual((second.row, second.col), (0, 0))
        self.assertEqual(len(island.vents), 2)
        self.assertGreater(island.height[0, 0] - initial_height[0, 0] + island.lava[0, 0], 0.0)

    def test_erosion_and_new_eruption_keep_one_island(self):
        island = self.island
        main = island.vents[0]
        island.add_vent(main.row + 10, main.col, intensity=0.0)
        island.step_eruption(hours=48.0)
        before_erosion = island.height + island.lava
        years_before_erosion = island.years

        island.step_erosion(years=4000.0)

        land = island.height > 0.0
        self.assertTrue(np.any((before_erosion > 0.0) & (island.height < before_erosion)))
        self.assertGreater(np.count_nonzero(island.rivers[land]), 0)
        self.assertGreater(np.count_nonzero(island.vegetation[land]), 0)
        self.assertFalse(np.any(island.vegetation[~land]))
        self.assertFalse(np.any(island.lava))
        self.assertAlmostEqual(island.years, years_before_erosion + 4000.0)
        eroded_height = island.height.copy()
        eroded_year = island.years

        island.step_eruption(hours=6.0)

        self.assertGreater(island.years, eroded_year)
        self.assertEqual(len(island.vents), 2)
        self.assertGreater((island.height - eroded_height + island.lava).sum(), 0.0)
        self.assertTrue(np.all(island.height >= eroded_height))
        self.assertGreater(np.count_nonzero(island.vegetation), 0)

    def test_matching_seed_and_actions_reproduce_the_terrain(self):
        other = IslandModel(size=51, seed=42)
        for island in (self.island, other):
            island.step_eruption(hours=12.0)
            island.step_erosion(years=1500.0)
            island.step_eruption(hours=6.0)

        for field in ("height", "lava", "rivers", "vegetation"):
            with self.subTest(field=field):
                self.assertTrue(np.all(np.isfinite(getattr(self.island, field))))
                np.testing.assert_array_equal(getattr(self.island, field), getattr(other, field))


if __name__ == "__main__":
    unittest.main()
