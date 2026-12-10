"""Seeded eruption episodes above the terrain and lava integrator."""

from dataclasses import dataclass
from math import ceil, cos, exp, hypot, inf, isfinite, log, radians, sin
from random import Random
from typing import Literal

import numpy as np

from .model import MIN_MOBILE_LAVA_M, IslandModel, Vent


HOURS_PER_YEAR = 365.25 * 24
WEATHERING_INTERVAL = 5 * HOURS_PER_YEAR


@dataclass(frozen=True)
class EruptionEvent:
    kind: Literal["onset", "cessation", "vent_opened"]
    hours: float
    episode: int
    vent: tuple[int, int] | None = None


@dataclass(frozen=True)
class Pulse:
    end_hour: float
    scale: float


class EruptionCycle:
    """Recharge a magma reservoir between episodes and vent it in pulses.

    Pressure and fissure thresholds are proxies for subsurface processes.
    Nominal vent settings remain editable throughout the cycle.
    """

    def __init__(self, model: IslandModel, *, seed: int | None = None) -> None:
        self.model = model
        seed = model.seed if seed is None else seed
        self._random = Random(seed)
        # Deep supply is independent of the random pulses and local fissures.
        self._supply_random = Random(f"{seed}:deep-supply")
        self._rift_azimuth = model.rift_azimuth + radians(self._random.uniform(-8.0, 8.0))
        self._hours = model.years * HOURS_PER_YEAR
        self.phase: Literal["repose", "eruption"] = "repose"
        self._phase_start = self._hours
        self._recharge_start = self._hours
        # Start with an edifice that is already close to its initial failure threshold.
        self._phase_end = self._hours + self._random.uniform(6.0, 14.0)
        self._repose_pressure = 0.95
        self._weathered_through = self._hours
        self.episode = 0
        self.event_log: list[EruptionEvent] = []
        self.first_land_hours: float | None = None
        self._track_first_land()

        self._pulses: list[Pulse] = []
        self._pulse_index = 0
        self._capacity = 0.0
        self._emitted = 0.0
        self._fracture_at = inf
        self._automatic: list[Vent] = []
        self._open_automatic: list[Vent] = []

    @property
    def hours(self) -> float:
        return self._hours

    @property
    def phase_hours(self) -> float:
        return self._hours - self._phase_start

    @property
    def hours_to_next_phase(self) -> float:
        """Time to recharge or to the scheduled eruption end."""
        return max(0.0, self._phase_end - self._hours)

    @property
    def is_dormant(self) -> bool:
        """Deep magma supply is interrupted during this part of the repose."""
        return self.phase == "repose" and self._hours < self._recharge_start

    @property
    def pressure(self) -> float:
        """Dimensionless chamber pressure, relative to the onset threshold."""
        if self.phase == "repose":
            recharge = max(0.0, self._hours - self._recharge_start)
            fraction = min(1.0, recharge / (self._phase_end - self._recharge_start))
            return self._repose_pressure + (1.0 - self._repose_pressure) * fraction
        return 1.0 - 0.82 * self._emitted / self._capacity

    @property
    def effective_flows(self) -> tuple[float, ...]:
        """Current discharge in m³/s for every model vent, in model order."""
        if self.phase == "repose":
            return (0.0,) * len(self.model.vents)
        demand, peak = self._vent_demand()
        scale = self._pulses[self._pulse_index].scale
        total_demand = sum(demand)
        if total_demand > peak:
            scale *= peak / total_demand
        return tuple(rate * scale for rate in demand)

    def is_automatic(self, vent: Vent) -> bool:
        return any(existing is vent for existing in self._automatic)

    def advance(self, hours: float) -> None:
        """Advance through any events that occur during a time interval."""
        if not isfinite(hours) or hours < 0:
            raise ValueError("Cycle duration must be finite and nonnegative.")
        target = self._hours + hours
        if not isfinite(target):
            raise ValueError("Cycle time must be finite.")
        # A long manual erosion step can leave an onset due at the current time.
        if self.phase == "repose" and self._hours >= self._phase_end:
            self._advance_repose(self._hours)
        while self._hours < target:
            self._advance_phase(target)

    def advance_to_next_phase(self) -> None:
        """Stop at the very next onset or cessation."""
        initial_phase = self.phase
        while self.phase == initial_phase:
            self._advance_phase(self._phase_end)

    def advance_erosion(self, years: float) -> None:
        """Suspend new effusion, cool residual lava, and weather the terrain."""
        if not isfinite(years) or years < 0:
            raise ValueError("Erosion duration must be finite and nonnegative.")
        target = self._hours + years * HOURS_PER_YEAR
        if not isfinite(target):
            raise ValueError("Cycle time must be finite.")
        if target == self._hours:
            return
        if self.phase == "eruption":
            self._end_episode()

        # An insulated lobe can keep moving for longer than ten days. Wait
        # for the residual layer to stall before starting geological erosion.
        while self._hours < target and self.model.max_lava() > 0:
            self._cool_step(min(target, self._hours + 240.0))
            if self.model.max_lava() <= MIN_MOBILE_LAVA_M:
                break
        while self._hours < target and self._lava_could_form_land():
            self._cool_step(target)

        self.model.step_erosion((target - self._hours) / HOURS_PER_YEAR, advance_clock=False)
        self.model.years = target / HOURS_PER_YEAR
        self.observe_erosion()
        self._weathered_through = self._hours

    def observe_erosion(self) -> None:
        """Apply manually elapsed geological time with eruptions suspended."""
        updated_hours = self.model.years * HOURS_PER_YEAR
        if updated_hours <= self._hours + 1e-6:
            return
        if self.phase == "eruption":
            self._end_episode()
        self._hours = updated_hours
        self._weathered_through = self._hours
        self._track_first_land()

    def _advance_phase(self, target: float) -> None:
        if self.phase == "eruption":
            self._advance_eruption(target)
        else:
            self._advance_repose(target)

    def _advance_repose(self, target: float) -> None:
        end = min(target, self._phase_end)
        while self._hours < end:
            interval = WEATHERING_INTERVAL
            if self._phase_end - self._phase_start >= 100 * HOURS_PER_YEAR:
                # Start with five years while the fresh surface changes fast.
                # Older surfaces can use longer batches; the erosion model
                # subdivides each batch according to the physical grid spacing.
                age = self._weathered_through - self._phase_start
                interval = max(interval, min(age, 1000 * HOURS_PER_YEAR))
            next_weathering = self._weathered_through + interval
            self._cool_step(min(end, next_weathering))
            if self._hours >= next_weathering:
                self._weather_repose()
        if self._hours >= self._phase_end:
            if self._hours - self._weathered_through >= 30 * 24:
                self._weather_repose()
            self._begin_episode()

    def _cool_step(self, end: float) -> None:
        if self._lava_could_form_land():
            end = min(end, self._hours + 1.0)
        self.model.advance_repose(end - self._hours)
        self._hours = end
        self._track_first_land()

    def _lava_could_form_land(self) -> bool:
        return self.first_land_hours is None and self.model.max_surface_height() > 0

    def _weather_repose(self) -> None:
        self.model.step_erosion((self._hours - self._weathered_through) / HOURS_PER_YEAR, advance_clock=False)
        self._weathered_through = self._hours
        self._track_first_land()

    def _begin_episode(self) -> None:
        self.phase = "eruption"
        self.episode += 1
        self._phase_start = self._hours
        if self.episode == 1:
            duration = self._random.uniform(145.0, 175.0)
        else:
            duration = min(336.0, max(18.0, self._random.lognormvariate(4.5, 0.75)))
        self._phase_end = self._hours + duration
        self._emitted = 0.0
        self._make_pulses(duration)

        self._open_automatic = []
        active_feeds = [
            vent for vent in self.model.vents
            if vent.active and vent.intensity > 0 and not self.is_automatic(vent)
        ]
        dormant_vents = [
            vent for vent in self._automatic
            if vent.active and (not active_feeds or any(self._distance(vent, feed) <= 2500 for feed in active_feeds))
        ]
        if dormant_vents and self._random.random() < 0.28:
            self._open_automatic.append(self._random.choice(dormant_vents))

        _, peak = self._vent_demand()
        pulse_starts = [self._phase_start] + [pulse.end_hour for pulse in self._pulses[:-1]]
        scaled_hours = sum(
            (pulse.end_hour - start) * pulse.scale for start, pulse in zip(pulse_starts, self._pulses)
        )
        self._capacity = max(120.0, peak) * scaled_hours * 3600 * self._random.uniform(0.92, 1.22)
        # Greater discharge and loading increase stress along the rift.
        self._fracture_at = self._capacity * self._random.uniform(0.32, 1.42)
        self.event_log.append(EruptionEvent("onset", self._hours, self.episode))

    def _make_pulses(self, duration: float) -> None:
        self._pulses = []
        self._pulse_index = 0
        elapsed = 0.0
        while elapsed < duration:
            end = min(duration, elapsed + self._random.uniform(2.0, 7.0))
            progress = (elapsed + end) / (2 * duration)
            # A rapid rise, followed by a long decline as the pressure falls.
            envelope = (progress / 0.23) ** 0.75 * ((1 - progress) / 0.77) ** 2.5
            surge = self._random.uniform(0.68, 1.18)
            if self._random.random() < 0.12:
                surge *= 0.30
            self._pulses.append(Pulse(self._hours + end, min(1.0, envelope * surge)))
            elapsed = end

    def _vent_demand(self) -> tuple[list[float], float]:
        demand = []
        manual_peak = 0.0
        automatic_peak = 0.0
        for vent in self.model.vents:
            automatic = self.is_automatic(vent)
            eligible = vent.active and (not automatic or any(vent is open_vent for open_vent in self._open_automatic))
            rate = float(vent.intensity) if eligible else 0.0
            if not isfinite(rate) or rate < 0:
                raise ValueError("Source intensity must be finite and nonnegative.")
            demand.append(rate)
            if automatic:
                automatic_peak = max(automatic_peak, rate)
            else:
                manual_peak += rate
        return demand, max(manual_peak, automatic_peak)

    def _advance_eruption(self, target: float) -> None:
        pulse_end = self._pulses[self._pulse_index].end_hour
        deadline = min(target, pulse_end)
        if self.first_land_hours is None:
            deadline = min(deadline, self._hours + 1.0)
        flows = self.effective_flows
        rate = sum(flows) * 3600.0
        next_volume = min(self._capacity, self._fracture_at)
        volume_delta = next_volume - self._emitted
        reaches_threshold = rate > 0 and volume_delta <= rate * (deadline - self._hours)
        if reaches_threshold:
            deadline = min(deadline, self._hours + volume_delta / rate)

        hours = deadline - self._hours
        if hours > 0:
            if rate > 0:
                self.model.step_eruption(hours, effusion_profile=list(zip(self.model.vents, flows)))
            else:
                self.model.advance_repose(hours)
            self._hours = deadline
            self._emitted = next_volume if reaches_threshold else self._emitted + rate * hours
            self._track_first_land()

        if reaches_threshold:
            if next_volume == self._capacity:
                self._end_episode()
                return
            self._fracture_at = inf
            feed_index = max(range(len(flows)), key=flows.__getitem__)
            self._open_fissure(self.model.vents[feed_index])

        if self._hours >= self._phase_end:
            self._end_episode()
        elif self._hours >= pulse_end:
            self._pulse_index += 1

    def _end_episode(self) -> None:
        self.event_log.append(EruptionEvent("cessation", self._hours, self.episode))
        self._repose_pressure = self.pressure
        self.phase = "repose"
        self._phase_start = self._hours
        self._weathered_through = self._hours
        refill_rate = min(8.0, max(0.02, self._random.lognormvariate(log(0.48), 1.3)))
        sealing_hours = self._random.uniform(18, 72)
        refill_hours = self._emitted / (3600 * refill_rate)
        self._recharge_start = self._hours
        # A scenario parameter for occasional breaks between eruptive
        # clusters. There is no universal recurrence rate for volcanoes.
        if self._emitted > 0 and self._supply_random.random() < 0.08:
            dormant_years = 10 ** self._supply_random.uniform(2.0, 4.0)
            self._recharge_start += dormant_years * HOURS_PER_YEAR
        self._phase_end = self._recharge_start + (sealing_hours + refill_hours)
        self._open_automatic = []

    def _open_fissure(self, feed: Vent) -> None:
        if len(self._automatic) >= 8:
            return
        cell_size = self.model.cell_size
        reach = ceil(1800 / cell_size)
        rift_x, rift_y = cos(self._rift_azimuth), sin(self._rift_azimuth)
        candidates = []
        weights = []
        # Fracture location is a geological choice over kilometres. Sample
        # the search area at no finer than 10 m, then use the native grid
        # for the vent and its subsequent flows.
        stride = max(1, round(10 / cell_size))
        # Shift that lattice between events so any native node can host a vent.
        row_offset = self._random.randrange(stride) if stride > 1 else 0
        col_offset = self._random.randrange(stride) if stride > 1 else 0
        rows = range(max(0, feed.row - reach) + row_offset, min(self.model.size, feed.row + reach + 1), stride)
        cols = range(max(0, feed.col - reach) + col_offset, min(self.model.size, feed.col + reach + 1), stride)
        heights = self.model.sample_heights(np.asarray(rows), np.asarray(cols))
        source_height = self.model.sample_heights([feed.row], [feed.col])[0, 0]
        for i, row in enumerate(rows):
            for j, col in enumerate(cols):
                x, y = (col - feed.col) * cell_size, (row - feed.row) * cell_size
                distance = hypot(x, y)
                along, across = x * rift_x + y * rift_y, y * rift_x - x * rift_y
                rift_width = 100 + 0.15 * abs(along)
                if not (300 <= distance <= 1800 and abs(across) <= rift_width):
                    continue
                if any(hypot(row - vent.row, col - vent.col) * cell_size < 250 for vent in self.model.vents):
                    continue
                relief = max(0.0, source_height - heights[i, j])
                weight = exp(-2 * abs(across) / rift_width) * (1 + min(relief / 160, 1.0))
                candidates.append((row, col))
                weights.append(weight)
        if candidates:
            row, col = self._random.choices(candidates, weights=weights)[0]
            nominal = min(300.0, max(120.0, feed.intensity) * self._random.uniform(0.15, 0.33))
            vent = self.model.add_vent(row, col, intensity=nominal)
            self._automatic.append(vent)
            self._open_automatic.append(vent)
            self.event_log.append(EruptionEvent("vent_opened", self._hours, self.episode, (row, col)))

    def _distance(self, first: Vent, second: Vent) -> float:
        return hypot(first.row - second.row, first.col - second.col) * self.model.cell_size

    def _track_first_land(self) -> None:
        if self.first_land_hours is None and self.model.max_height() > 0:
            self.first_land_hours = self._hours
