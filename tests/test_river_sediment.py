import unittest

import numpy as np

from island_sim.model import IslandModel


class RiverSedimentTests(unittest.TestCase):
    def valley(self, size=101):
        model = IslandModel(size=size, seed=11)
        x, y = np.meshgrid(np.linspace(-5000, 5000, size), np.linspace(0, 10000, size))
        channel_bed = 30.0 + 0.006 * (7000 - y) + 0.10 * np.maximum(4000 - y, 0)
        model.height[:] = channel_bed + 0.20 * np.abs(x)
        model.height[y >= 8500] = -20.0
        model._rainfall.fill(1)
        model._wind_x = model._wind_y = 0
        return model

    def test_complete_erosion_step_balances_river_and_coastal_exports(self):
        model = self.valley()
        initial = model.height.copy()
        model.step_erosion(years=1600)

        self.assertGreater(model.river_eroded_m3, 0)
        self.assertGreater(model.river_deposited_m3, 0)
        self.assertGreater(model.river_exported_m3, 0)
        self.assertAlmostEqual(
            model.river_eroded_m3, model.river_deposited_m3 + model.river_exported_m3, delta=1e-4
        )
        lost_volume = (initial - model.height).sum() * model.cell_size**2
        self.assertAlmostEqual(lost_volume, model.river_exported_m3 + model.coastal_sediment_export_m3, delta=1e-4)

    def test_same_parcel_settles_faster_on_the_gentle_channel_bed(self):
        fractions = []
        for row in (25, 60):
            model = self.valley()
            cell = (row, model.size // 2)
            source = np.zeros_like(model.height)
            source[cell] = 0.15
            initial = model.height[cell]
            model._transport_river_sediment(model._river_network(), source, 1.0)
            fractions.append((model.height[cell] - initial + source[cell]) / source[cell])
            self.assertAlmostEqual(model.river_eroded_m3, 0.15 * model.cell_size**2)
        self.assertGreater(fractions[1], 2 * fractions[0])

    def test_mouth_deposits_are_mobile_sediment_and_only_the_rest_is_exported(self):
        for size in (101, 201):
            with self.subTest(size=size):
                model = self.valley(size)
                land = model.height > 0
                last_land_row = np.flatnonzero(land[:, size // 2])[-1]
                source = np.zeros_like(model.height)
                source[last_land_row, size // 2] = 10_000 / model.cell_size**2
                bed_before = model.height.copy()
                rock_before = model.basalt_thickness
                model._transport_river_sediment(model._river_network(), source, 1.0)
                mouth = (last_land_row + 1, size // 2)
                self.assertGreater(model.height[mouth], bed_before[mouth])
                self.assertAlmostEqual(model.basalt_thickness[mouth], rock_before[mouth])
                self.assertGreater(model.river_exported_m3, 0)
                self.assertAlmostEqual(model.river_eroded_m3, 10_000)
                self.assertAlmostEqual(model.river_exported_m3 + model.river_deposited_m3, 10_000)

    def test_mouth_fan_spreads_in_connected_water_and_cannot_cross_a_spit(self):
        model = IslandModel.from_cell_size(25)
        model.height.fill(-10.0)
        model.height[:, 199] = 3.0
        load = np.zeros_like(model.height)
        load[200, 200] = 1.0
        deposits = np.zeros_like(load)

        export = model._settle_at_mouths(load, model._ocean_mask(), deposits)

        self.assertGreater(deposits[200, 203], 0)
        self.assertFalse(deposits[:, :200].any())
        self.assertAlmostEqual(deposits.sum(), 0.65)
        self.assertAlmostEqual(export, 0.35)

    def test_subsea_pond_behind_a_spit_passes_excess_sediment_to_the_ocean(self):
        model = IslandModel.from_cell_size(50, seed=213658)
        rows, cols = np.indices(model.height.shape)
        model.height[:] = 30.0 + (100 - rows) + 2.0 * abs(100 - cols)
        model.height[100:, :] = -10.0
        pond = (99, 100)
        model.height[pond] = -50.0
        model.height[100, 100:102] = 5.0
        model.height[99, [99, 101]] = 5.0
        source = np.zeros_like(model.height)
        source[65:95, 95:106] = 2.0
        before = model.height.copy()

        drainage = model._river_network()
        self.assertFalse(drainage.ocean[pond])
        self.assertAlmostEqual(drainage.pond_depth[pond], 55.0, places=4)
        pond_cell = np.ravel_multi_index(pond, model.height.shape)
        first, second, split = next(edge[1:] for edge in drainage.edges if edge[0] == pond_cell)
        self.assertFalse(drainage.ocean.flat[first])
        if split:
            self.assertFalse(drainage.ocean.flat[second])
        model._transport_river_sediment(drainage, source, 1.0)

        self.assertGreater(model.height[pond], before[pond])
        self.assertLessEqual(model.height[pond], 5.0)
        self.assertGreater(model.river_exported_m3, 0)
        self.assertAlmostEqual(model.river_eroded_m3, model.river_exported_m3 + model.river_deposited_m3)
        self.assertAlmostEqual((before - model.height).sum() * model.cell_size**2, model.river_exported_m3)

    def test_concentrated_load_builds_a_low_fan_on_deep_flat_shelf(self):
        for spacing in (100, 50):
            with self.subTest(spacing=spacing):
                model = IslandModel.from_cell_size(spacing)
                model.height.fill(-80.0)
                ocean = model._ocean_mask()
                load = np.zeros_like(model.height)
                load[model.size // 2, model.size // 2] = 375_000 / spacing**2
                before = model.height.copy()
                exported = 0.0
                for _ in range(4):
                    deposits = np.zeros_like(load)
                    exported += model._settle_at_mouths(load, ocean, deposits)
                    model.height += deposits

                delta = model.height - before
                self.assertGreater(np.count_nonzero(delta), 5)
                for axis in (0, 1):
                    self.assertLessEqual(np.abs(np.diff(model.height, axis=axis)).max() / spacing, 0.040001)
                self.assertGreater(exported, 0)
                self.assertAlmostEqual((delta.sum() + exported) * spacing**2, 4 * 375_000)

    def test_dry_boundary_outlet_exports_its_load(self):
        model = self.valley()
        model.height[:] = 100.0 - np.arange(model.size)[:, None] * 0.5
        source = np.zeros_like(model.height)
        source[-1, model.size // 2] = 2.0

        model._transport_river_sediment(model._river_network(), source, 1.0)

        self.assertEqual(model.river_deposited_m3, 0)
        self.assertEqual(model.river_exported_m3, source.sum() * model.cell_size**2)


if __name__ == "__main__":
    unittest.main()
