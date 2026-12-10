from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from island_sim.model import IslandModel
from island_sim.regional import RegionalIsland


class RegionalStepTests(unittest.TestCase):
    def test_distant_side_vent_uses_local_coordinates_and_retains_its_aperture(self):
        world = RegionalIsland(5, seed=42, domain_width=20_000)
        main = world.vents[0]
        side = world.add_vent(5, world.size - 1, intensity=84)
        world.step_eruption(1 / 60, effusion_profile=[(main, 120), (side, 84)])
        self.assertEqual(len(world.patches), 2)
        self.assertLess(max(p.size for p in world.patches), 200)
        corner = next(p for p in world.patches if p.origin[0] == 0)
        interior = next(p for p in world.patches if p is not corner)

        reference = IslandModel(size=corner.size, seed=world.seed, domain_width=world.domain_width,
                                cell_size=world.cell_size, origin=corner.origin)
        secondary = reference.add_vent(side.row - corner.origin[0], side.col - corner.origin[1], side.intensity)
        reference.step_eruption(1 / 60, effusion_profile=[(secondary, 84)])
        np.testing.assert_array_equal(corner.height, reference.height)
        np.testing.assert_array_equal(corner.lava, reference.lava)
        for p, rate in ((corner, 84), (interior, 120)):
            volume = (p.height - p._initial_seabed + p.lava).sum() * world.cell_size**2
            self.assertAlmostEqual(volume, rate * 60, places=6)

        # A moved vent can leave still-hot lava behind in either old region.
        old_lava = corner.lava.sum()
        world.move_vent(side, world.size - 1, 0)
        world.step_eruption(1 / 60, effusion_profile=[(side, 84)])
        self.assertEqual(len(world.patches), 3)
        self.assertLess(corner.lava.sum(), old_lava)
        self.assertTrue(any(p.lava[-1, 0] > 0 for p in world.patches if p.origin[1] == 0))

    def test_active_front_grows_and_coalesces_with_existing_rock(self):
        world = RegionalIsland(5, seed=213658, domain_width=20_000)
        world.step_eruption(1 / 60)
        west = world.patches[0]
        side = world.add_vent(world.vents[0].row, world.vents[0].col + 179, intensity=60)
        world.step_eruption(1 / 60, effusion_profile=[(side, 60)])
        self.assertEqual(len(world.patches), 2)
        east = next(p for p in world.patches if p is not west)
        # A hot channel enters the padding from the west, close to the east region.
        west.lava[west.size // 2, -4] = 6
        east.river_exported_m3 = 120
        before = deepcopy(world.patches)
        world._ensure_regions((), halo=32)
        self.assertEqual(len(world.patches), 1)
        merged = world.patches[0]
        self.assertEqual(world.river_exported_m3, 120)
        for p in before:
            r = p.origin[0] - merged.origin[0]
            c = p.origin[1] - merged.origin[1]
            area = np.s_[r:r + p.size, c:c + p.size]
            for name in ("height", "lava", "water_contact", "_marine_sediment", "_marine_displacement"):
                np.testing.assert_array_equal(getattr(merged, name)[area], getattr(p, name))

    def test_ground_refined_after_repose_inherits_offshore_weathering(self):
        world = RegionalIsland(5, seed=42, domain_width=20_000)
        world.step_erosion(2500)
        world._ensure_regions([(world.vents[0], 1)], halo=8)
        region = world.patches[0]
        row, col = region.origin
        offset = round(world.overview.cell_size / world.cell_size)
        i, j = (-row) % offset, (-col) % offset
        global_row, global_col = (row + i) // offset, (col + j) // offset
        self.assertAlmostEqual(region.height[i, j], world.overview.height[global_row, global_col])
        self.assertAlmostEqual(region._marine_sediment[i, j], world.overview._marine_sediment[global_row, global_col])
        self.assertAlmostEqual(region.years, world.years)

    def test_submerged_working_region_does_not_trap_sediment_at_artificial_edges(self):
        world = RegionalIsland(5, seed=213658, domain_width=20_000)
        world.step_eruption(1 / 60)
        world.step_erosion(2500)
        p = world.patches[0]
        rows = np.arange(p.origin[0], p.origin[0] + p.size)
        cols = np.arange(p.origin[1], p.origin[1] + p.size)
        ambient = world.interpolate_overview(world.overview.height - world.overview._initial_seabed, rows, cols)
        delta = p.height - p._initial_seabed - ambient
        # With a sealed regional sea floor the same patch developed a ledge of
        # more than one metre in just 500 years. The boundary is now underwater.
        self.assertLess(np.max(np.abs(delta[[0, -1], :])), 0.3)
        self.assertLess(np.max(np.abs(delta[:, [0, -1]])), 0.3)
        self.assertGreaterEqual(float(p._marine_sediment.min()), 0)
        # Only loose sediment crosses the interface. All erupted rock remains.
        self.assertAlmostEqual(float(p.basalt_thickness.sum()) * 25, 120 * 60, places=5)

    def test_liquid_at_working_edge_advances_as_on_a_larger_dense_grid(self):
        world = RegionalIsland(5, seed=213658, domain_width=20_000)
        world.step_eruption(1 / 60)
        p = world.patches[0]
        p.lava[p.size // 2, -1] = 14
        margin = 100
        reference = IslandModel(p.size + 2 * margin, seed=world.seed, domain_width=world.domain_width,
                                cell_size=world.cell_size, origin=tuple(x - margin for x in p.origin))
        for name in ("height", "lava", "water_contact"):
            getattr(reference, name)[margin:-margin, margin:-margin] = getattr(p, name)
        world.advance_repose(1 / 60)
        reference.advance_repose(1 / 60)

        grown = world.patches[0]
        self.assertGreater(grown.size, p.size)
        row, col = (a - b for a, b in zip(grown.origin, reference.origin))
        area = np.s_[row:row + grown.size, col:col + grown.size]
        np.testing.assert_allclose(grown.height, reference.height[area], atol=1e-12)
        np.testing.assert_allclose(grown.lava, reference.lava[area], atol=1e-12)
        boundary = p.origin[1] + p.size - grown.origin[1]
        self.assertGreater(grown.lava[:, boundary:].sum(), 0)

    def test_insufficient_memory_keeps_published_patch_layout(self):
        world = RegionalIsland(5, seed=42, domain_width=20_000)
        world.step_eruption(1 / 60)
        original = list(world.patches)
        with patch('island_sim.regional_steps.require_memory', side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                world._ensure_regions([(world.add_vent(0, 0), 60)], halo=16)
        self.assertEqual(world.patches, original)
