import unittest

import numpy as np

from island_sim.model import IslandModel


class ShieldGrowthTests(unittest.TestCase):
    def test_repeated_moderate_effusions_build_the_lower_flanks(self):
        island = IslandModel.from_cell_size(100, seed=213658)
        vent = island.vents[0]
        vent.intensity = 55.0
        rows, cols = np.ogrid[:island.size, :island.size]
        radius = np.hypot(rows - vent.row, cols - vent.col) * island.cell_size
        # Grow on a pre-existing low shield over the actual uneven shelf.
        island.height += np.maximum(120.0 - 0.075 * radius, 0)
        initial = island.height.copy()

        for _ in range(4):
            island.step_eruption(96.0)
            island.advance_repose(1000.0)

        deposited = island.height + island.lava - initial
        self.assertGreater(deposited[radius > 1000].sum() / deposited.sum(), 0.45)
        self.assertLess(island.height.max() - initial.max(), 25.0)
        volume = deposited.sum() * island.cell_size**2
        self.assertAlmostEqual(volume / (4 * 96 * 3600 * vent.intensity), 1.0, places=10)

    def test_converging_flows_cannot_fill_above_their_feeding_surface(self):
        island = IslandModel.from_cell_size(100)
        row = col = island.size // 2
        basin = np.s_[row - 1:row + 2, col - 1:col + 2]
        island.height.fill(40.0)
        island.height[basin] = 20.0
        island.lava[basin] = 12.0
        island.height[row, col] = 25.0
        island.lava[row, col] = 0.0
        available_head = float((island.height[basin] + island.lava[basin]).max())
        liquid_before = island.lava.sum()

        for _ in range(10):
            island._move_lava(0.5)
            self.assertLessEqual((island.height + island.lava)[row, col], available_head)

        self.assertGreater(island.lava[row, col], 0.0)
        self.assertGreaterEqual(island.lava.min(), 0.0)
        self.assertAlmostEqual(island.lava.sum(), liquid_before)


if __name__ == "__main__":
    unittest.main()
