import unittest

import numpy as np

from island_sim.model import GRID_CELL_SIZES, IslandModel
from island_sim.volcano import EruptionCycle


class GridResolutionTests(unittest.TestCase):
    def test_finer_grids_sample_the_same_ten_kilometre_scenario(self):
        coarse = IslandModel.from_cell_size(100, seed=73)
        for spacing in GRID_CELL_SIZES:
            with self.subTest(spacing=spacing):
                island = IslandModel.from_cell_size(spacing, seed=73)
                self.assertEqual(island.cell_size, spacing)
                self.assertEqual((island.size - 1) * spacing, 10_000)
                stride = 100 // spacing
                np.testing.assert_allclose(island.height[::stride, ::stride], coarse.height)
                self.assertEqual(island.vents[0].row * spacing, 5000)
                self.assertEqual(island.vents[0].col * spacing, 5000)
        with self.assertRaises(ValueError):
            IslandModel.from_cell_size(0)

    def test_an_episode_on_a_mature_shield_leaves_inactive_flanks_on_both_grids(self):
        # A smooth mature shield would expose sheet flow even without local
        # channel relief. Compare the same 2.4 km cone under the same eruption.
        peaks = []
        volumes = []
        for spacing in (100, 50):
            island = IslandModel.from_cell_size(spacing)
            rows, cols = np.ogrid[:island.size, :island.size]
            vent = island.vents[0]
            radius = np.hypot(rows - vent.row, cols - vent.col) * spacing
            island.height[:] = 100 * (1 - radius / 1200) - 4 * np.exp(-0.5 * (radius / 100)**2)
            initial = island.height.copy()
            land = initial > 0
            cycle = EruptionCycle(island)
            cycle.advance_to_next_phase()

            peak = 0.0
            while cycle.phase == "eruption":
                cycle.advance(min(6.0, cycle.hours_to_next_phase))
                peak = max(peak, np.mean(island.lava[land] >= 0.25))
            peaks.append(peak)
            additional = island.height - initial + island.lava
            volumes.append(additional.sum() * spacing**2)
            self.assertGreater(peak, 0.1)
            self.assertLess(peak, 0.65)
            self.assertLess(np.mean(additional[land] >= 1), 0.75)

        self.assertLess(abs(peaks[1] - peaks[0]), 0.12)
        self.assertAlmostEqual(volumes[0] / volumes[1], 1.0, places=10)

    def test_local_lava_window_matches_full_grid_at_an_edge(self):
        local = IslandModel.from_cell_size(50, seed=73)
        reference = IslandModel.from_cell_size(50, seed=73)
        reference._lava_window = lambda footprints, halo: np.s_[:, :]
        for island in (local, reference):
            island.move_vent(island.vents[0], 0, island.size // 2)
            # The integrator must also discover liquid left by a distant source.
            island.lava[-3, -3] = 1.5
            island.step_eruption(hours=4.0)
            island.advance_repose(hours=4.0)
        for field in ("height", "lava", "water_contact"):
            np.testing.assert_allclose(getattr(local, field), getattr(reference, field), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
