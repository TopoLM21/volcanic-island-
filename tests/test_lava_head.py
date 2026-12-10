import unittest

import numpy as np

from island_sim.model import IslandModel


class LavaHeadTests(unittest.TestCase):
    def test_closed_crater_rim_holds_effusion_until_the_pond_overtops_it(self):
        island = IslandModel.from_cell_size(25, seed=213658)
        vent = island.vents[0]
        rows, cols = np.ogrid[:island.size, :island.size]
        radius = island.cell_size * np.hypot(rows - vent.row, cols - vent.col)
        island._initial_seabed.fill(-50)
        island.height.fill(98)
        island.height[radius < 100] = 100
        island.height[(radius >= 75) & (radius < 130)] = 108
        before = island.height.copy()

        # An intact rim isolates the apron even though the apron is lower than
        # the vent floor. Both the mouth and the overflow must respect the rim.
        island.step_eruption(1 / 60, effusion_profile=[(vent, 600)])
        fresh = island.height - before + island.lava
        self.assertEqual(fresh[radius >= 130].sum(), 0)
        self.assertAlmostEqual(fresh.sum() * island.cell_size**2, 600 * 60, places=5)

        # A filled pond can overflow the same barrier on a later step.
        island.lava[radius < 75] += 10
        before = island.height + island.lava
        island.step_eruption(1 / 60, effusion_profile=[(vent, 600)])
        self.assertGreater((island.height + island.lava - before)[radius >= 130].sum(), 0)

    def test_existing_tube_cannot_feed_an_uphill_field_or_cross_a_sill(self):
        for spacing in (100, 25):
            for barrier in (False, True):
                with self.subTest(spacing=spacing, barrier=barrier):
                    island = IslandModel.from_cell_size(spacing, seed=213658)
                    vent = island.vents[0]
                    vent.intensity = 600
                    island.rift_azimuth = island._spur_azimuth = island._rift_bend = 0.0
                    island._dominant_flank = 1
                    island._rift_reach = island._spur_reach = 2000.0

                    # The first kilometre drops from 100 to 70 m. The field
                    # beyond is either higher than the vent, or lower but cut
                    # off from the lower channel by an intervening 85 m sill.
                    x = (np.arange(island.size) - vent.col) * spacing
                    island.height[:] = 100.0 - 0.03 * np.clip(x, 0, 1000)
                    if barrier:
                        island.height[:, (x >= 1000) & (x <= 1200)] = 85
                    else:
                        island.height[:, x >= 1000] = 105
                    island._initial_seabed.fill(-20)  # Continuous older basalt along the whole tube.
                    before = island.height.copy()

                    island.step_eruption(1 / 60)

                    fresh = island.height - before + island.lava
                    self.assertGreater(fresh[:, (x > 420) & (x < 980)].sum(), 0)
                    self.assertFalse(np.any(fresh[:, x >= 1300]))
                    self.assertAlmostEqual(fresh.sum() * spacing**2, 600 * 60, places=5)

    def test_an_open_breakout_fills_only_to_available_head(self):
        island = IslandModel.from_cell_size(50, seed=213658)
        vent = island.vents[0]
        x = (np.arange(island.size) - vent.col) * island.cell_size
        island.height[:] = 100.0 - 0.005 * np.clip(x, 0, 1200)
        island._initial_seabed.fill(-20)
        branch = island._fissure(vent, length=1100, angle=0.11, bend=0.02, supply=1.0)

        # The second pulse encounters the liquid already deposited by the
        # first. Overlapping interpolation weights must share a cell's room.
        supplied = 500.0
        retained = 0.0
        for _ in range(2):
            retained += island._feed_fissures([branch], supplied)

        self.assertGreater(island.lava[:, x > 800].sum(), 0)
        self.assertLessEqual((island.height + island.lava).max(), 100.0)
        self.assertGreater(retained, 0)
        self.assertAlmostEqual(retained + island.lava.sum(), 2 * supplied)
