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
        island.step_eruption(hours=240.0, effusion_profile=[(main, 1200.0)])
        self.assertTrue(np.any(island.height > 0.0))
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

    def test_first_eruption_builds_dry_land_from_a_submerged_bank(self):
        island = IslandModel()
        initial_height = island.height.copy()
        self.assertLess(initial_height.max(), 0.0)
        self.assertGreater(np.ptp(initial_height), 100.0)
        self.assertFalse(np.any(island.vegetation))
        self.assertFalse(np.any(island.basalt_thickness))

        island.step_eruption(hours=6.0)
        self.assertFalse(np.any(island.height > 0.0))
        self.assertTrue(np.any(island.height > initial_height))
        np.testing.assert_allclose(island.basalt_thickness, island.height - initial_height)
        self.assertGreater(island.lava.max(), 0.0)
        self.assertGreater(island.water_contact.max(), 0.0)

        island.step_eruption(hours=54.0)
        land = island.height > 0.0
        self.assertGreater(np.count_nonzero(land), 0)
        self.assertTrue(np.all(initial_height[land] < 0.0))

    def test_coastal_abrasion_lowers_the_exposed_shore_and_moves_sediment(self):
        island = IslandModel(size=11)
        island.step_erosion(years=3000.0)
        self.assertFalse(np.any(island.basalt_thickness))
        self.assertEqual(island.coastal_sediment_export_m3, 0.0)

        island.height.fill(-0.1)
        island.height[3:8, 3:8] = 6.0
        island.height[3, 4] = 25.0
        before = island.height.copy()

        island._abrade_coast(millennia=1.0)

        self.assertLess(island.height[3, 3], before[3, 3])
        self.assertEqual(island.height[5, 5], before[5, 5])
        # Waves undercut the toe of even the tall coastal cliff.
        self.assertLess(island.height[3, 4], before[3, 4])
        self.assertGreater(island.height[2, 3], before[2, 3])
        self.assertLess(island.height[2, 3], 0.0)
        self.assertGreater(island.coastal_sediment_export_m3, 0.0)
        exported = (before - island.height).sum() * island.cell_size**2
        np.testing.assert_allclose(exported, island.coastal_sediment_export_m3)

    def test_seawater_quenches_lava_faster_while_retaining_the_rock(self):
        wet = self.island
        dry = IslandModel(size=51, seed=42)
        dry.height += 600.0
        wet_start = wet.height.copy()
        dry_start = dry.height.copy()

        for island in (wet, dry):
            island.step_eruption(hours=6.0)

        self.assertGreater((wet.height - wet_start).sum(), (dry.height - dry_start).sum())
        self.assertLess(wet.lava.sum(), dry.lava.sum())
        self.assertGreater(wet.water_contact.max(), 0.0)
        self.assertFalse(np.any(dry.water_contact))

        wet.advance_repose(hours=1000.0)

        retained_volume = (wet.height - wet_start + wet.lava).sum() * wet.cell_size**2
        np.testing.assert_allclose(retained_volume, 120.0 * 6.0 * 3600.0, rtol=1e-5)
        self.assertLess(wet.water_contact.max(), 0.001)
        self.assertLess(wet.lava.max(), 0.001)
        self.assertAlmostEqual(wet.years, 1006.0 / (365.25 * 24))

    def test_matching_seed_and_actions_reproduce_the_terrain(self):
        other = IslandModel(size=51, seed=42)
        for island in (self.island, other):
            island.step_eruption(hours=12.0)
            island.step_erosion(years=1500.0)
            island.step_eruption(hours=6.0)

        for field in ("height", "lava", "water_contact", "rivers", "vegetation"):
            with self.subTest(field=field):
                self.assertTrue(np.all(np.isfinite(getattr(self.island, field))))
                np.testing.assert_array_equal(getattr(self.island, field), getattr(other, field))


if __name__ == "__main__":
    unittest.main()
