import unittest
from math import hypot
from unittest.mock import patch

import numpy as np

from island_sim.model import IslandModel
from island_sim.volcano import HOURS_PER_YEAR, EruptionCycle


class EruptionCycleTests(unittest.TestCase):
    def test_first_episode_builds_dry_land_after_a_quiet_start(self):
        island = IslandModel()
        cycle = EruptionCycle(island)
        initial_height = island.height.copy()
        self.assertLess(initial_height.max(), 0.0)
        self.assertGreater(cycle.pressure, 0.9)
        self.assertLess(cycle.pressure, 1.0)

        cycle.advance(cycle.hours_to_next_phase / 2)
        self.assertEqual(cycle.phase, "repose")
        self.assertEqual(cycle.effective_flows, (0.0,))
        self.assertFalse(np.any(island.lava))
        np.testing.assert_array_equal(island.height, initial_height)

        cycle.advance_to_next_phase()
        onset = cycle.hours
        self.assertEqual(cycle.phase, "eruption")
        self.assertIsNone(cycle.first_land_hours)
        cycle.advance_to_next_phase()

        self.assertEqual(cycle.phase, "repose")
        self.assertGreater(island.height.max(), 0.0)
        self.assertIsNotNone(cycle.first_land_hours)
        self.assertLess(onset, cycle.first_land_hours)
        self.assertLess(cycle.first_land_hours, cycle.hours)
        self.assertGreater(cycle.hours_to_next_phase, 24.0)
        self.assertAlmostEqual(cycle.hours, island.years * HOURS_PER_YEAR)

    def test_pulses_change_discharge_and_side_vents_share_supply(self):
        island = IslandModel(size=51)
        cycle = EruptionCycle(island)
        main = island.vents[0]
        cycle.advance_to_next_phase()
        initial_discharge = sum(cycle.effective_flows)
        discharge = [initial_discharge]
        automatic_vent_flowed = False

        while cycle.phase == "eruption":
            cycle.advance(2.0)
            flows = cycle.effective_flows
            discharge.append(sum(flows))
            self.assertLessEqual(discharge[-1], main.intensity + 1e-8)
            automatic_vent_flowed |= any(
                flow > 0 for vent, flow in zip(island.vents, flows) if cycle.is_automatic(vent)
            )

        self.assertGreater(max(discharge), 2 * initial_discharge)
        self.assertLess(discharge[-2], 0.2 * max(discharge))
        self.assertTrue(automatic_vent_flowed)
        auto_vent = next(vent for vent in island.vents if cycle.is_automatic(vent))
        distance = hypot(auto_vent.row - main.row, auto_vent.col - main.col) * island.cell_size
        self.assertGreater(distance, 0.0)
        self.assertLess(distance, 2000.0)
        self.assertEqual(main.intensity, 120.0)
        self.assertTrue(auto_vent.active)
        self.assertFalse(any(cycle.effective_flows))
        self.assertIn("vent_opened", [event.kind for event in cycle.event_log])

    def test_higher_user_intensity_can_empty_the_reservoir_early(self):
        island = IslandModel(size=51)
        cycle = EruptionCycle(island)
        cycle.advance_to_next_phase()
        scheduled_end = cycle.hours + cycle.hours_to_next_phase
        initial_discharge = cycle.effective_flows[0]

        island.vents[0].intensity = 900.0
        self.assertGreater(cycle.effective_flows[0], initial_discharge)
        cycle.advance_to_next_phase()

        self.assertEqual(island.vents[0].intensity, 900.0)
        self.assertEqual(cycle.phase, "repose")
        self.assertLess(cycle.hours, scheduled_end)
        self.assertEqual(cycle.event_log[-1].kind, "cessation")

    def test_recharge_depends_on_the_magma_that_was_withdrawn(self):
        fed = EruptionCycle(IslandModel(size=51))
        quiet = EruptionCycle(IslandModel(size=51))
        quiet.model.vents[0].active = False
        for cycle in (fed, quiet):
            cycle.advance_to_next_phase()
            cycle.advance_to_next_phase()

        self.assertGreater(fed.hours_to_next_phase, quiet.hours_to_next_phase)
        self.assertLess(quiet.hours_to_next_phase, 7 * 24)
        self.assertLess(fed.pressure, quiet.pressure)
        residual = fed.pressure
        fed.advance(fed.hours_to_next_phase / 2)
        self.assertGreater(fed.pressure, residual)
        self.assertLess(fed.pressure, 1.0)

    def test_fissure_stays_near_the_feeding_vent_when_main_is_disabled(self):
        island = IslandModel(size=51)
        cycle = EruptionCycle(island)
        main = island.vents[0]
        main.active = False
        feed = island.add_vent(10, 10, intensity=120.0)
        cycle.advance_to_next_phase()
        cycle.advance_to_next_phase()

        auto_vent = next(vent for vent in island.vents if cycle.is_automatic(vent))
        distance = hypot(auto_vent.row - feed.row, auto_vent.col - feed.col) * island.cell_size
        self.assertGreater(distance, 0.0)
        self.assertLess(distance, 2000.0)
        self.assertFalse(main.active)

    def test_manual_erosion_expires_the_wait_without_emitting_then_resumes(self):
        island = IslandModel(size=51)
        cycle = EruptionCycle(island)
        cycle.advance(24.0)
        self.assertEqual(cycle.phase, "eruption")
        island.vents[0].intensity = 210.0
        erosion_started = cycle.hours

        cycle.advance_erosion(0.0)
        self.assertEqual(cycle.phase, "eruption")
        self.assertEqual(cycle.hours, erosion_started)
        cycle.advance_erosion(500.0)
        ended_at = cycle.hours
        eroded_height = island.height.copy()
        self.assertEqual(cycle.phase, "repose")
        self.assertEqual(cycle.hours_to_next_phase, 0.0)
        self.assertEqual(cycle.episode, 1)
        self.assertFalse(np.any(island.lava))
        self.assertAlmostEqual(ended_at - erosion_started, 500 * HOURS_PER_YEAR)
        self.assertAlmostEqual(ended_at, island.years * HOURS_PER_YEAR)

        cycle.advance(min(6.0, cycle.hours_to_next_phase))
        self.assertEqual(cycle.phase, "eruption")
        self.assertEqual(cycle.episode, 2)
        self.assertEqual(cycle.hours, ended_at)
        np.testing.assert_array_equal(island.height, eroded_height)
        cycle.advance(6.0)
        self.assertEqual(island.vents[0].intensity, 210.0)
        self.assertGreater(float((island.height - eroded_height + island.lava).sum()), 0.0)

    def test_erosion_dates_newly_cooled_land_even_if_it_wears_away(self):
        island = IslandModel(size=51)
        cycle = EruptionCycle(island)
        cycle.advance_to_next_phase()
        started = cycle.hours
        island.height.fill(-1.0)
        island.height[25, 25] = -0.01
        island.lava[25, 25] = 1.0
        self.assertLess(island.height.max(), 0.0)
        self.assertGreater((island.height + island.lava).max(), 0.0)

        cycle.advance_erosion(2000.0)

        self.assertIsNotNone(cycle.first_land_hours)
        self.assertGreater(cycle.first_land_hours, started)
        self.assertLessEqual(cycle.first_land_hours, started + 1.0)
        self.assertFalse(np.any(island.height > 0.0))
        self.assertFalse(np.any(island.lava))
        self.assertAlmostEqual(cycle.hours, started + 2000 * HOURS_PER_YEAR)
        self.assertEqual(cycle.event_log[-1].kind, "cessation")
        self.assertEqual(cycle.event_log[-1].hours, started)

    def test_switch_to_erosion_lets_thick_lava_finish_cooling(self):
        island = IslandModel(size=21)
        island.height.fill(100)
        island.lava.fill(80)
        island._tube_potential.fill(0.7)
        cycle = EruptionCycle(island)
        cycle.first_land_hours = 0

        cycle.advance_erosion(300 / HOURS_PER_YEAR)

        self.assertGreater(island.lava.min(), 1)
        np.testing.assert_allclose(island.height + island.lava, 180)
        self.assertAlmostEqual(cycle.hours, 300)

    def test_empty_repose_lengths_vary_and_the_seed_reproduces_events(self):
        left = EruptionCycle(IslandModel(size=51, seed=17))
        right = EruptionCycle(IslandModel(size=51, seed=17), seed=17)
        gap_hours = []
        for _ in range(3):
            gap_hours.append(left.hours_to_next_phase)
            for cycle in (left, right):
                cycle.advance_to_next_phase()
                cycle.advance_to_next_phase()

        self.assertEqual(left.event_log, right.event_log)
        self.assertGreater(len(set(gap_hours[1:])), 1)
        self.assertAlmostEqual(left.model.years * HOURS_PER_YEAR, left.hours)
        np.testing.assert_array_equal(left.model.height, right.model.height)

    def test_dormant_volcano_weathers_for_millennia_and_resumes_at_the_scheduled_time(self):
        island = IslandModel(size=31, seed=1)
        cycle = EruptionCycle(island)
        cycle.advance_to_next_phase()
        cycle.advance_to_next_phase()
        self.assertTrue(cycle.is_dormant)
        wait = cycle.hours_to_next_phase
        self.assertGreater(wait / HOURS_PER_YEAR, 1000)
        onset = cycle.hours + wait
        residual_pressure = cycle.pressure
        with patch.object(island, "step_erosion", wraps=island.step_erosion) as weather:
            cycle.advance(wait / 2)
            self.assertTrue(cycle.is_dormant)
            self.assertEqual(cycle.pressure, residual_pressure)
            self.assertFalse(any(cycle.effective_flows))
            cycle.advance_to_next_phase()

        weathered_years = sum(call.args[0] for call in weather.call_args_list)
        self.assertAlmostEqual(weathered_years, wait / HOURS_PER_YEAR)
        self.assertLess(weather.call_count, 30)
        self.assertFalse(cycle.is_dormant)
        self.assertEqual(cycle.phase, "eruption")
        self.assertEqual(cycle.episode, 2)
        self.assertEqual(cycle.event_log[-1].hours, onset)
        self.assertAlmostEqual(island.years * HOURS_PER_YEAR, onset, delta=1e-6)

        before = island.height + island.lava
        cycle.advance(1 / 60)
        self.assertAlmostEqual((cycle.hours - onset) * 60, 1.0, delta=1e-6)
        self.assertGreater((island.height + island.lava - before).sum(), 0.0)

    def test_manual_erosion_partway_through_dormancy_preserves_next_onset(self):
        cycle = EruptionCycle(IslandModel(size=21, seed=1))
        cycle.advance_to_next_phase()
        cycle.advance_to_next_phase()
        onset = cycle.hours + cycle.hours_to_next_phase
        cycle.advance_erosion(300)
        self.assertTrue(cycle.is_dormant)
        self.assertEqual(cycle.episode, 1)
        self.assertAlmostEqual(cycle.hours + cycle.hours_to_next_phase, onset)
        cycle.advance_to_next_phase()
        self.assertEqual(cycle.hours, onset)


if __name__ == "__main__":
    unittest.main()
