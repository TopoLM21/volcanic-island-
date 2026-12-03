"""Height-field model for alternating eruptions and long periods of erosion."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, exp, expm1, hypot, isfinite
from numbers import Integral

import numpy as np


@dataclass
class Vent:
    """An eruption source on the grid, with discharge in cubic metres per second."""

    row: int
    col: int
    intensity: float = 120.0
    active: bool = True


class IslandModel:
    """Terrain and lava in metres, sea level at zero, and time in years.

    All fields are indexed by row and column. Surface elevation during an
    eruption is the sum of the solid terrain and liquid lava thickness.
    Water contact, river visibility, and vegetation cover are scaled to 0–1.
    """

    def __init__(self, size: int = 101, seed: int = 42) -> None:
        if not isinstance(size, Integral) or size < 5:
            raise ValueError("Grid size must be an integer of at least 5.")

        self.size = int(size)
        self.cell_size = 10_000.0 / (self.size - 1)
        self.years = 0.0
        self.vents = [Vent(self.size // 2, self.size // 2)]

        coordinates = np.linspace(-1, 1, self.size)
        x, y = np.meshgrid(coordinates, coordinates)
        bank_x = x + 0.18 * y + 0.04
        bank_y = 1.55 * y - 0.12 * x - 0.04
        angle = np.arctan2(bank_y, bank_x)
        bank_radius = np.hypot(bank_x, bank_y) * (
            1 + 0.13 * np.sin(3 * angle + 0.4) + 0.09 * np.cos(5 * angle - 0.6)
        )
        rng = np.random.default_rng(seed)
        broad_noise = self._noise(rng, 9)
        fine_noise = self._noise(rng, 27)
        # The broad submarine shelf is the substrate for volcanic growth.
        bank = np.exp(-((bank_radius / 0.56) ** 4))
        basin = -415.0 + 59.0 * broad_noise + 19.0 * fine_noise + 31.0 * x - 27.0 * y
        shelf = -28.0 + 11.0 * broad_noise + 6.0 * fine_noise
        self.height = basin * (1 - bank) + shelf * bank
        self._initial_seabed = self.height.copy()
        self.coastal_sediment_export_m3 = 0.0
        self.lava = np.zeros_like(self.height)
        self.water_contact = np.zeros_like(self.height)
        self.rivers = np.zeros_like(self.height)
        self.vegetation = np.zeros_like(self.height)
        self._rainfall = 1 + 0.4 * broad_noise
        self._cells = np.arange(self.size**2).reshape(self.height.shape)

        self._neighbors = []
        for row_offset, col_offset in (
            (1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)
        ):
            source = (
                slice(max(0, -row_offset), min(self.size, self.size - row_offset)),
                slice(max(0, -col_offset), min(self.size, self.size - col_offset)),
            )
            destination = (
                slice(max(0, row_offset), min(self.size, self.size + row_offset)),
                slice(max(0, col_offset), min(self.size, self.size + col_offset)),
            )
            self._neighbors.append((source, destination, hypot(row_offset, col_offset)))

    @property
    def basalt_thickness(self) -> np.ndarray:
        """Net solid buildup above the starting seabed in metres."""
        return np.maximum(self.height - self._initial_seabed, 0)

    def _noise(self, rng: np.random.Generator, resolution: int) -> np.ndarray:
        """Interpolate random values on a coarse grid to create smooth relief."""
        noise = rng.uniform(-1, 1, (resolution, resolution))
        points = np.arange(resolution)
        samples = np.linspace(0, resolution - 1, self.size)
        along_rows = np.array([np.interp(samples, points, row) for row in noise])
        return np.array([np.interp(samples, points, col) for col in along_rows.T]).T

    @staticmethod
    def _nonnegative(value: float, name: str) -> float:
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
        return float(value)

    def add_vent(self, row: int, col: int, intensity: float = 120.0) -> Vent:
        """Add a source at an unoccupied grid cell, on land or underwater."""
        self._validate_vent_position(row, col)
        vent = Vent(int(row), int(col), self._nonnegative(intensity, "Source intensity"))
        self.vents.append(vent)
        return vent

    def move_vent(self, vent: Vent, row: int, col: int) -> None:
        """Move a source belonging to this island to another unoccupied cell."""
        if not any(existing is vent for existing in self.vents):
            raise ValueError("This lava source does not belong to the island.")
        self._validate_vent_position(row, col, moving=vent)
        vent.row, vent.col = int(row), int(col)

    def _validate_vent_position(self, row: int, col: int, moving: Vent | None = None) -> None:
        if not all(isinstance(index, Integral) and 0 <= index < self.size for index in (row, col)):
            raise ValueError("Source coordinates must be grid indices.")
        if any(vent is not moving and (vent.row, vent.col) == (row, col) for vent in self.vents):
            raise ValueError("This cell already has a lava source.")

    def step_eruption(
        self,
        hours: float = 6.0,
        *,
        effusion_profile: Sequence[tuple[Vent, float]] | None = None,
    ) -> None:
        """Advance an eruption with active vent settings or explicit rates.

        A supplied profile maps existing vents to actual discharge in cubic
        metres per second for this step, leaving the vent settings unchanged.
        """
        hours = self._nonnegative(hours, "Eruption duration")
        if hours == 0:
            return
        if effusion_profile is None:
            effusion_profile = [(vent, vent.intensity) for vent in self.vents if vent.active]

        known_vents = {id(vent) for vent in self.vents}
        sources = []
        used_vents = set()
        for vent, intensity in effusion_profile:
            if id(vent) not in known_vents or id(vent) in used_vents:
                raise ValueError("An effusion profile must name distinct sources on the island.")
            used_vents.add(id(vent))
            rate = self._nonnegative(intensity, "Source intensity")
            if rate > 0:
                sources.append((vent, rate))

        self._advance_lava(hours, sources)
        self.years += hours / (365.25 * 24)

    def advance_repose(self, hours: float) -> None:
        """Advance the clock and let existing flows spread and cool without effusion."""
        hours = self._nonnegative(hours, "Repose duration")
        if hours == 0:
            return

        # After ten days even the thickest flow is nearly solid. Integrate the
        # remaining cooling in place so long pauses need no hourly loop.
        moving_hours = min(hours, 240.0)
        self._advance_lava(moving_hours, ())
        if hours > moving_hours:
            self._cool_lava(hours - moving_hours)
        self.years += hours / (365.25 * 24)

    def _advance_lava(self, hours: float, sources: Sequence[tuple[Vent, float]]) -> None:
        if not sources and not np.any(self.lava):
            self.water_contact *= exp(-hours / 2.0)
            return

        steps = ceil(hours)
        step_hours = hours / steps
        mobility = -expm1(-step_hours / 0.65)
        cell_area = self.cell_size**2

        # Feed a small area around each source to represent the mouth of a vent.
        emissions = np.zeros_like(self.lava)
        vent_weights = np.array([[0.25, 1, 0.25], [1, 4, 1], [0.25, 1, 0.25]])
        for vent, intensity in sources:
            row_start, row_end = max(0, vent.row - 1), min(self.size, vent.row + 2)
            col_start, col_end = max(0, vent.col - 1), min(self.size, vent.col + 2)
            weights = vent_weights[
                row_start - vent.row + 1 : row_end - vent.row + 1,
                col_start - vent.col + 1 : col_end - vent.col + 1,
            ]
            thickness = intensity * 3600.0 * step_hours / cell_area
            emissions[row_start:row_end, col_start:col_end] += thickness * weights / weights.sum()

        for _ in range(steps):
            self.lava += emissions
            self._move_lava(mobility)
            self._cool_lava(step_hours)

    def _cool_lava(self, hours: float) -> None:
        water_depth = np.maximum(-self.height, 0)
        submerged_lava = np.minimum(water_depth, self.lava)
        immersed = np.divide(
            submerged_lava, self.lava, out=np.zeros_like(self.lava), where=self.lava > 0
        )
        # Water increases the local cooling rate up to fivefold. Partial
        # immersion changes the rate smoothly as the flow emerges.
        dry_cooling_hours = 8.0 + 36.0 * self.lava / (self.lava + 3.0)
        cooling_rate = (1.0 + 4.0 * immersed) / dry_cooling_hours
        solidified = self.lava * -np.expm1(-hours * cooling_rate)
        wet_solidified = solidified * immersed
        if hours > 1.0:
            # Only the last hour can still have visible interaction after
            # integrating a long cooling interval.
            wet_solidified = (
                submerged_lava * np.exp(-(hours - 1.0) * cooling_rate) * -np.expm1(-cooling_rate)
            )
        undisturbed = np.exp(-self.lava / 2.0)
        self.vegetation *= undisturbed
        self.rivers *= undisturbed
        self.lava -= solidified
        self.height += solidified

        self.water_contact *= exp(-hours / 2.0)
        contact = -np.expm1(-wet_solidified / 1.5)
        np.maximum(self.water_contact, contact, out=self.water_contact)

    def _move_lava(self, mobility: float) -> None:
        surface = self.height + self.lava
        outgoing = np.zeros_like(surface)
        transfers = []
        for source, destination, distance in self._neighbors:
            drop = surface[source] - surface[destination] - 0.008 * self.cell_size * distance
            demand = np.maximum(drop, 0) / distance
            outgoing[source] += demand
            transfers.append(demand)

        # All neighbors share the same outgoing budget. Every transfer is
        # subtracted and added exactly once, including flows along the boundary.
        budget = np.minimum(mobility * self.lava, 0.25 * mobility * outgoing)
        fraction = np.divide(budget, outgoing, out=np.zeros_like(outgoing), where=outgoing > 0)
        self.lava -= budget
        for (source, destination, _), demand in zip(self._neighbors, transfers):
            self.lava[destination] += demand * fraction[source]

    def step_erosion(self, years: float = 500.0, *, advance_clock: bool = True) -> None:
        """Apply geological changes, optionally to time already counted by the caller."""
        years = self._nonnegative(years, "Erosion duration")
        if years == 0:
            return

        self.height += self.lava
        self.lava.fill(0)
        self.water_contact.fill(0)
        steps = max(1, min(120, ceil(years / 1000.0)))
        millennia = years / (1000.0 * steps)
        for _ in range(steps):
            runoff, steepest_slope = self._runoff()
            # Incision follows water discharge, but cannot cut below the
            # downstream cell in one step.
            incision = 90.0 * millennia * steepest_slope**0.65 * np.sqrt(runoff / 35.0)
            incision = np.minimum(incision, 0.42 * steepest_slope * self.cell_size)
            exposed_rock = np.clip(self.height / 32.0, 0, 1)
            weathering = 5.0 * millennia * exposed_rock * (1 - 0.5 * self.vegetation)
            self.height -= np.minimum(incision + weathering, np.maximum(self.height, 0))

            # Only use south and east pairs here so each edge is handled once.
            spreading = -expm1(-0.14 * millennia) / 8
            smoothing = np.zeros_like(self.height)
            for source, destination, _ in self._neighbors[:2]:
                above_water = (self.height[source] > 0) | (self.height[destination] > 0)
                transport = spreading * (self.height[source] - self.height[destination])
                transport *= above_water
                smoothing[source] -= transport
                smoothing[destination] += transport
            self.height += smoothing
            self._abrade_coast(millennia)

        runoff, steepest_slope = self._runoff()
        runoff_per_width = runoff * (100.0 / self.cell_size)
        self.rivers[:] = np.clip(np.log1p(runoff_per_width / 8.0) - 0.50, 0, 1)
        low_altitude = np.clip(self.height / 42.0, 0, 1)
        high_altitude = np.clip((2100.0 - self.height) / 1100.0, 0, 1)
        suitability = low_altitude * high_altitude * np.exp(-2.8 * steepest_slope)
        suitability *= np.clip(self._rainfall, 0, 1) * (1 - 0.55 * self.rivers)
        self.vegetation += (suitability - self.vegetation) * -expm1(-years / 650.0)
        self.vegetation[self.height <= 0] = 0
        if advance_clock:
            self.years += years

    def _abrade_coast(self, millennia: float) -> None:
        height = self.height
        wave_band = (height > 0) & (height < 20)
        if not np.any(wave_band):
            return

        sea = height <= 0
        wet_neighbors = np.zeros(height.shape, dtype=np.uint8)
        for source, destination, _ in self._neighbors[:4]:
            wet_neighbors[source] += sea[destination]

        # Up to one metre per millennium for each exposed side at sea level.
        exposure = np.where(wave_band, 1 - height / 20, 0) * wet_neighbors
        erodible = np.minimum(0.20 * np.maximum(height, 0), self.basalt_thickness)
        removed = np.minimum(millennia * exposure, erodible)
        shares = np.divide(
            removed, wet_neighbors, out=np.zeros_like(removed), where=wet_neighbors > 0
        )
        deposits = np.zeros_like(height)
        for source, destination, _ in self._neighbors[:4]:
            deposits[destination] += shares[source] * sea[destination]

        # Shallow neighbors accept sediment up to half of their current depth.
        # Excess sediment is counted as offshore export.
        retained = np.minimum(deposits, 0.50 * np.maximum(-height, 0))
        height += retained - removed
        self.coastal_sediment_export_m3 += float((deposits - retained).sum()) * self.cell_size**2

    def _runoff(self) -> tuple[np.ndarray, np.ndarray]:
        """Route rain to the steepest lower neighbor and sum each catchment."""
        steepest_slope = np.zeros_like(self.height)
        receiver = np.full(self.height.shape, -1, dtype=np.intp)
        for source, destination, distance in self._neighbors:
            slope = (self.height[source] - self.height[destination]) / (self.cell_size * distance)
            steeper = slope > steepest_slope[source]
            np.copyto(steepest_slope[source], slope, where=steeper)
            np.copyto(receiver[source], self._cells[destination], where=steeper)

        land = self.height > 0
        runoff = self._rainfall * land * (self.cell_size / 100.0) ** 2
        order = np.argsort(self.height.ravel())[::-1]
        outlets = receiver.ravel()
        downstream_cells = order[(outlets[order] >= 0) & land.ravel()[order]]
        accumulated = runoff.ravel()
        for cell in downstream_cells:
            accumulated[outlets[cell]] += accumulated[cell]
        runoff[~land] = 0
        steepest_slope[~land] = 0
        return runoff, steepest_slope
