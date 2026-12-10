"""Height-field model for alternating eruptions and long periods of erosion."""

from collections.abc import Sequence
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import ceil, cos, exp, expm1, hypot, isfinite, pi, sin, sqrt
from numbers import Integral
from random import Random
from threading import Event

import numpy as np

DOMAIN_WIDTH_M = 10_000
DOMAIN_WIDTHS_M = (DOMAIN_WIDTH_M, 20_000)
GRID_CELL_SIZES = (100, 50, 25, 10, 5, 2.5, 1)
DEFAULT_CELL_SIZE = 50
MAX_DENSE_GRID_SIZE = 1001
MIN_MOBILE_LAVA_M = 0.075


@dataclass
class Vent:
    """An eruption source on the grid, with discharge in cubic metres per second."""

    row: int
    col: int
    intensity: float = 120.0
    active: bool = True


@dataclass(frozen=True)
class _Fissure:
    # Each sample along strike shares up to four grid cells with its neighbors.
    distance: np.ndarray
    center_cells: np.ndarray
    cells: np.ndarray
    corners: np.ndarray
    weights: np.ndarray
    supply: float


@dataclass
class _EffusionFootprint:
    patch: tuple[slice, slice]
    center: tuple[int, int]
    near_vent: np.ndarray
    thickness: float
    mouth: np.ndarray
    apron: np.ndarray
    rim: tuple[np.ndarray, np.ndarray]
    rim_bias: np.ndarray
    rim_dy2: np.ndarray
    rim_dx2: np.ndarray
    upstream: list[np.ndarray]
    branches: list[_Fissure]
    throat_heat: np.ndarray
    fracture: float
    last_lip: int = -1
    last_lobe: np.ndarray | None = None

    def overflow_lobe(self, lip: int) -> np.ndarray:
        # A 1 m vent apron can cover 411,000 nodes. Keep the active breach
        # and build a new lobe only when the lava lake finds another outlet.
        if self.last_lip != lip or self.last_lobe is None:
            distance_sq = self.rim_dx2[lip] + self.rim_dy2[lip, :, None]
            lobe = self.apron * np.exp(-0.5 * distance_sq / 62.0**2)
            self.last_lobe = 0.14 * (self.apron / self.apron.sum()) + 0.86 * (lobe / lobe.sum())
            self.last_lip = lip
        return self.last_lobe


@dataclass
class _RiverNetwork:
    runoff: np.ndarray
    slope: np.ndarray
    pond_depth: np.ndarray
    ocean: np.ndarray
    # Source, two receiving cells and fraction sent to the second,
    # in descending hydraulic elevation. Water and sediment share these edges.
    edges: list[tuple[int, int, int, float]]
    rainfall: np.ndarray


class _Geography:
    """Procedural substrate on selected rows and columns of the physical map."""

    _fields = ("_initial_seabed", "_tube_potential", "_rainfall", "_fluvial_erodibility")

    def __init__(
        self, rows: np.ndarray, cols: np.ndarray, *, seed: int, domain_width: int, cell_size: float,
        bed_only: bool = False, cancel: Event | None = None,
    ) -> None:
        self.seed = int(seed)
        self.domain_width = int(domain_width)
        self.cell_size = cell_size
        # Many temporary relief and noise arrays are needed per node.
        # Generate tall patches in strips; only the four final fields span
        # the whole patch. Global coordinates make strip boundaries invisible.
        strip_rows = max(1, 500_000 // max(1, len(cols)))
        if len(rows) <= strip_rows:
            self._sample_substrate(rows, cols, bed_only)
            return
        names = ("_initial_seabed",) if bed_only else self._fields
        arrays = {name: np.empty((len(rows), len(cols))) for name in names}
        for top in range(0, len(rows), strip_rows):
            if cancel is not None and cancel.is_set():
                raise CancelledError
            strip = slice(top, top + strip_rows)
            self._sample_substrate(rows[strip], cols, bed_only)
            for name, array in arrays.items():
                array[strip] = getattr(self, name)
        for name, array in arrays.items():
            setattr(self, name, array)

    def _sample_substrate(self, rows: np.ndarray, cols: np.ndarray, bed_only: bool) -> None:
        geology = Random(self.seed)
        self.rift_azimuth = geology.uniform(0, pi)
        self._dominant_flank = 1 if geology.getrandbits(1) else -1
        self._rift_bend = geology.uniform(-0.34, 0.34)
        self._rift_reach = geology.uniform(650.0, 950.0)

        # Global node indices make overlapping windows sample the same substrate.
        x = (cols * self.cell_size - self.domain_width / 2)[None, :]
        y = (rows * self.cell_size - self.domain_width / 2)[:, None]
        along, across = self._rift_coordinates(x, y)
        bank_x = along / 3050.0 + 0.075
        bank_y = across / geology.uniform(1420.0, 1850.0) - 0.06
        angle = np.arctan2(bank_y, bank_x)
        bank_radius = np.hypot(bank_x, bank_y) * (
            1 + 0.13 * np.sin(3 * angle + 0.4) + 0.09 * np.cos(5 * angle - 0.6)
        )
        rng = np.random.default_rng(self.seed)
        broad_noise = self._noise(rng, 9, rows, cols)
        fine_noise = self._noise(rng, 27, rows, cols)
        # The broad submarine shelf is the substrate for volcanic growth.
        bank = np.exp(-(bank_radius**4))
        basin = -415.0 + 59.0 * broad_noise + 19.0 * fine_noise + (31.0 * x - 27.0 * y) / 5000.0
        shelf = -28.0 + 11.0 * broad_noise + 6.0 * fine_noise
        platform_width = geology.uniform(540.0, 710.0)
        platform = np.exp(-0.5 * ((across / platform_width) ** 2 + (along / 1800.0) ** 2))
        self._counter_reach = geology.uniform(255.0, 760.0)
        self._counter_strength = geology.uniform(0.22, 1.27)
        self._splay_offset = geology.choice((-1, 1)) * geology.uniform(205.0, 465.0)
        self._splay_strength = geology.uniform(0.14, 0.90)

        # An oblique spur extends the submerged platform from the rift. Its
        # crest and a neighboring submarine valley set different runoff paths.
        spur_angle = self.rift_azimuth + self._dominant_flank * 0.40 + self._splay_offset / 420.0
        spur_x, spur_y = cos(spur_angle), sin(spur_angle)
        spur_along = self._dominant_flank * (x * spur_x + y * spur_y)
        spur_across = y * spur_x - x * spur_y
        spur_length = geology.uniform(1050.0, 2350.0)
        spur_width = geology.uniform(245.0, 520.0)
        self._spur_azimuth = spur_angle + (pi if self._dominant_flank < 0 else 0)
        self._spur_reach = spur_length
        # The ridge bends along strike. Fault-block relief shifts its crest
        # and varies its width instead of ending the shelf in a smooth oval.
        bend = self._rift_bend * spur_along**2 / (550.0 + np.abs(spur_along))
        crest = bend + 0.55 * spur_width * fine_noise
        half_width = spur_width * (1 + 0.25 * broad_noise + 0.20 * fine_noise)
        ridge_distance = (spur_across - crest) / half_width
        spur = np.exp(-0.5 * (((spur_along - spur_length) / (0.8 * spur_length)) ** 2 + ridge_distance**2))
        platform += (1 - platform) * self._splay_strength * spur
        spur_bank = 0.56 + 0.40 * self._splay_strength
        bank += (1 - bank) * spur_bank * spur
        shelf -= 44.0 * (1 - platform)
        offshore_bank = self._splay_strength * spur * -np.expm1(-((spur_along / 750.0) ** 2))
        crest_height = -16.0 + 8.0 * broad_noise + 6.0 * fine_noise
        shelf += offshore_bank * np.maximum(crest_height - shelf, 0.0)
        # A shallow, curved submarine trough routes lava toward one flank.
        trough = np.exp(-0.5 * (across / 260.0) ** 2)
        flank_depth = 8.0 + 6.0 * np.tanh(self._dominant_flank * along / 700.0)
        shelf -= flank_depth * trough * -np.expm1(-((along / 430.0) ** 2))
        valley_angle = self.rift_azimuth + geology.uniform(0.60, 1.57) * geology.choice((-1, 1))
        valley_x, valley_y = cos(valley_angle), sin(valley_angle)
        valley_along = x * valley_x + y * valley_y
        valley_across = y * valley_x - x * valley_y
        valley_head = geology.uniform(220.0, 520.0)
        valley_width = geology.uniform(195.0, 465.0)
        valley_depth = geology.uniform(55.0, 160.0)
        valley_reach = np.maximum(valley_along - valley_head, 0.0)
        valley = np.exp(-0.5 * (valley_across / valley_width) ** 2) * -np.expm1(-((valley_reach / 300.0) ** 2))
        shelf -= valley_depth * valley
        self._initial_seabed = basin * (1 - bank) + shelf * bank
        if bed_only:
            return
        self._tube_potential = (0.28 + 0.55 * self._splay_strength) * spur
        self._tube_potential *= np.exp(-0.5 * (ridge_distance / 0.42) ** 2)
        self._tube_potential *= -np.expm1(-((np.maximum(spur_along - 180.0, 0.0) / 350.0) ** 2))
        self._rainfall = 1 + 0.36 * broad_noise + 0.20 * fine_noise
        wind_azimuth = rng.uniform(0, 2 * pi)
        self._wind_x = cos(wind_azimuth)
        self._wind_y = sin(wind_azimuth)
        self._fluvial_erodibility = 1 + 0.30 * self._noise(rng, 17, rows, cols)
        # Shorter patches represent jointed rock and loose volcanic cover.
        # Their ~110 m spacing stays fixed when the sampling grid changes.
        self._fluvial_erodibility += 0.20 * self._noise(rng, 91, rows, cols)

    def _noise(self, rng: np.random.Generator, resolution: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Sample the same physical noise lattice at any spacing or window origin."""
        noise = rng.uniform(-1, 1, (resolution, resolution))
        if not rows.size or not cols.size:
            return np.empty((rows.size, cols.size))
        # Keep all of the original 10 km knots and the scenario RNG sequence.
        # The surrounding shelf uses an independent deterministic outer band.
        pad = (resolution - 1) // 2 if self.domain_width > DOMAIN_WIDTH_M else 0
        if pad:
            exterior_rng = np.random.default_rng([self.seed, resolution, 1])
            extended = exterior_rng.uniform(-1, 1, (resolution + 2 * pad,) * 2)
            extended[pad:pad + resolution, pad:pad + resolution] = noise
            noise = extended
        points = np.arange(-pad, resolution + pad)
        # The lattice's knot zero lies at -5 km, on both maps.
        offset = (self.domain_width - DOMAIN_WIDTH_M) / (2 * self.cell_size)
        scale = (resolution - 1) / (DOMAIN_WIDTH_M / self.cell_size)
        x = (cols - offset) * scale
        y = (rows - offset) * scale
        along_rows = np.array([np.interp(x, points, row) for row in noise])
        return np.array([np.interp(y, points, col) for col in along_rows.T]).T

    def _rift_coordinates(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates in metres along and across the volcanic rift."""
        rift_x, rift_y = cos(self.rift_azimuth), sin(self.rift_azimuth)
        along = rift_x * x + rift_y * y
        across = rift_x * y - rift_y * x
        across -= self._rift_bend * along**2 / (550.0 + np.abs(along))
        return along, across


class IslandModel(_Geography):
    """Terrain and lava in metres, sea level at zero, and time in years.

    All fields are indexed by row and column. Surface elevation during an
    eruption is the sum of the solid terrain and liquid lava thickness.
    Water contact, river visibility, and vegetation cover are scaled to 0–1.
    """

    def __init__(
        self, size: int = 101, seed: int = 42, *, domain_width: int = DOMAIN_WIDTH_M,
        cell_size: float | None = None, origin: tuple[int, int] = (0, 0), cancel: Event | None = None,
    ) -> None:
        if not isinstance(size, Integral) or size < 5:
            raise ValueError("Grid size must be an integer of at least 5.")
        if domain_width not in DOMAIN_WIDTHS_M:
            raise ValueError(f"Map width in metres must be one of {DOMAIN_WIDTHS_M}.")
        spacing = domain_width / (size - 1) if cell_size is None else float(cell_size)
        if not isfinite(spacing) or spacing <= 0:
            raise ValueError("Cell size must be positive and finite.")
        if len(origin) != 2 or not all(isinstance(i, Integral) and i >= 0 for i in origin):
            raise ValueError("Grid origin must be a pair of nonnegative indices.")
        if (max(origin) + size - 1) * spacing > domain_width + 1e-8:
            raise ValueError("Requested grid extends beyond the map.")

        self._cancel_event = cancel
        self._check_cancelled()
        self.size = int(size)
        self.origin = tuple(map(int, origin))
        self.years = 0.0
        self.vents = [Vent(self.size // 2, self.size // 2)]
        indices = np.arange(self.size)
        super().__init__(indices + self.origin[0], indices + self.origin[1],
                         seed=seed, domain_width=domain_width, cell_size=spacing, cancel=cancel)
        self._check_cancelled()
        self.height = self._initial_seabed.copy()
        # Surficial sediment is already included in the elevation.
        self._marine_sediment = 2.0 + 3.0 * np.exp(self.height / 125.0)
        self._marine_displacement = np.zeros_like(self.height)
        self.coastal_sediment_export_m3 = 0.0
        self.lava = np.zeros_like(self.height)
        self.water_contact = np.zeros_like(self.height)
        self.rivers = np.zeros_like(self.height)
        self.river_eroded_m3 = 0.0
        self.river_deposited_m3 = 0.0
        self.river_exported_m3 = 0.0
        self.vegetation = np.zeros_like(self.height)
        self._cells = np.arange(self.size**2).reshape(self.height.shape)

        self._neighbors = []
        for row_offset, col_offset in (
            (1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)
        ):
            # Relative ends work on both the terrain and the smaller lava window.
            source = tuple(slice(max(0, -offset), -offset if offset > 0 else None)
                           for offset in (row_offset, col_offset))
            destination = tuple(slice(max(0, offset), offset if offset < 0 else None)
                                for offset in (row_offset, col_offset))
            self._neighbors.append((source, destination, hypot(row_offset, col_offset)))

    @contextmanager
    def background_step(self, cancel: Event):
        """Give a worker snapshot its own writable terrain; geography is read-only during a step."""
        self._cancel_event = cancel
        geography = {"_initial_seabed", "_tube_potential", "_cells", "_rainfall", "_fluvial_erodibility"}
        try:
            for name, field in vars(self).items():
                if isinstance(field, np.ndarray) and name not in geography:
                    self._check_cancelled()
                    setattr(self, name, field.copy())
            yield
        finally:
            self._cancel_event = None

    def _check_cancelled(self) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise CancelledError

    @classmethod
    def from_cell_size(
        cls, cell_size: float = DEFAULT_CELL_SIZE, *, seed: int = 42, domain_width: int = DOMAIN_WIDTH_M,
    ) -> "IslandModel":
        """Start a scenario at the selected physical width and spacing, in metres."""
        if cell_size not in GRID_CELL_SIZES:
            raise ValueError(f"Cell size in metres must be one of {GRID_CELL_SIZES}.")
        if domain_width not in DOMAIN_WIDTHS_M:
            raise ValueError(f"Map width in metres must be one of {DOMAIN_WIDTHS_M}.")
        size = round(domain_width / cell_size) + 1
        if size > MAX_DENSE_GRID_SIZE:
            from .regional import RegionalIsland
            return RegionalIsland(cell_size, seed=seed, domain_width=domain_width)
        return cls(size=size, seed=seed, domain_width=domain_width)

    @property
    def basalt_thickness(self) -> np.ndarray:
        """Net rock buildup above the seabed, excluding marine sediment transport."""
        return np.maximum(self.height - self._initial_seabed - self._marine_displacement, 0)

    def max_lava(self) -> float:
        return float(self.lava.max())

    def max_height(self) -> float:
        return float(self.height.max())

    def max_surface_height(self) -> float:
        return float((self.height + self.lava).max())

    def land_area_km2(self) -> float:
        return np.count_nonzero(self.height > 0) * (self.cell_size / 1000)**2

    def sample_heights(self, rows, cols) -> np.ndarray:
        return self.height[np.ix_(rows, cols)]

    def snapshot_arrays(self):
        return (field for field in vars(self).values() if isinstance(field, np.ndarray))

    @staticmethod
    def sample_geography(
        rows, cols, *, seed: int, domain_width: int, cell_size: float, fields: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Sample original terrain at global node indices, without creating a full grid."""
        rows, cols = np.asarray(rows), np.asarray(cols)
        for axis in (rows, cols):
            if axis.ndim != 1 or not np.issubdtype(axis.dtype, np.integer):
                raise ValueError("Geographic samples must be one-dimensional vectors of grid indices.")
            if axis.size and (axis.min() < 0 or axis.max() * cell_size > domain_width + 1e-8):
                raise ValueError("Requested sample is outside the map.")
        supported = (*_Geography._fields, "height", "_marine_sediment")
        names = supported if fields is None else tuple(fields)
        if any(name not in supported for name in names):
            raise ValueError("Unsupported geographic field.")
        bed_only = all(name in ("height", "_initial_seabed", "_marine_sediment") for name in names)
        geography = _Geography(rows, cols, seed=seed, domain_width=domain_width, cell_size=cell_size,
                               bed_only=bed_only)
        samples = {name: getattr(geography, name) for name in names if name in _Geography._fields}
        bed = geography._initial_seabed
        if "height" in names:
            samples["height"] = bed
        if "_marine_sediment" in names:
            samples["_marine_sediment"] = 2.0 + 3.0 * np.exp(bed / 125.0)
        return samples

    def _fissure(self, vent: Vent, length: float, angle: float, bend: float, supply: float) -> _Fissure:
        """Sample a narrow, continuous fracture rooted at the vent, in metres."""
        distance = np.linspace(0, length, 1 + ceil(2 * length / self.cell_size))
        along = distance
        across = bend * distance**2 / (550.0 + distance)
        row = vent.row + (along * sin(angle) + across * cos(angle)) / self.cell_size
        col = vent.col + (along * cos(angle) - across * sin(angle)) / self.cell_size
        inside = (row >= 0) & (row <= self.size - 1) & (col >= 0) & (col <= self.size - 1)
        exits = np.flatnonzero(~inside)
        if exits.size:
            end = exits[0]
            distance, row, col = distance[:end], row[:end], col[:end]
        r = np.minimum(row.astype(np.intp), self.size - 2)
        c = np.minimum(col.astype(np.intp), self.size - 2)
        dy, dx = row - r, col - c
        base = r * self.size + c
        cells = np.array([base, base + 1, base + self.size, base + self.size + 1])
        weights = np.array([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
        centers = np.rint(row).astype(np.intp) * self.size + np.rint(col).astype(np.intp)
        destinations, corners = np.unique(cells, return_inverse=True)
        return _Fissure(distance, centers, destinations, corners.reshape(cells.shape), weights, supply)

    def _feed_fissures(self, branches: list[_Fissure], volume_depth: float) -> float:
        """Feed connected breakouts by gravity; return unused discharge to the vent."""
        total_supply = sum(branch.supply for branch in branches)
        retained = 0.0
        for branch in branches:
            supply = volume_depth * (branch.supply / total_supply)
            centers = branch.center_cells
            buildup = (self.height.flat[centers] + self.lava.flat[centers]
                       - self._initial_seabed.flat[centers] - self._marine_displacement.flat[centers])
            channel_depth = 1.5
            bare = np.flatnonzero(buildup < channel_depth)
            # The first uncovered sample can receive lava at the advancing toe.
            end = int(bare[0]) + 1 if bare.size else len(centers)
            if end == 1:
                retained += supply  # The fracture has not advanced out of the mouth.
                continue
            surface = self.height.flat[branch.cells] + self.lava.flat[branch.cells]
            distance = branch.distance[:end]
            corners = branch.corners[:, :end]
            weights = branch.weights[:, :end]
            profile = (surface[corners] * weights).sum(axis=0)

            # The hydraulic head starts at the vent's liquid surface and loses
            # 1.5 m/km along the conduit. A shallow roof can sustain only a
            # channel depth of pressure above a low section farther down-flank.
            loss = 0.0015 * distance
            head = profile + channel_depth + loss
            head[0] = profile[0]
            head = np.minimum.accumulate(head) - loss
            sill = np.flatnonzero(profile > head)
            if sill.size:
                end = int(sill[0])  # The first sill and everything beyond it are closed.
                distance, head = distance[:end], head[:end]
                corners, weights = corners[:, :end], weights[:, :end]

            outlet = np.exp((distance - distance[-1]) / 115.0)
            portions = weights * (outlet * (supply / outlet.sum()))
            requested = np.bincount(corners.ravel(), weights=portions.ravel(), minlength=surface.size)
            # Several samples (and branches) feed the same cell. Apply its head
            # ceiling to their combined deposit, including its current liquid.
            ceiling = np.full_like(surface, np.inf)
            np.minimum.at(ceiling, corners, np.where(weights > 0, head, np.inf))
            received = np.minimum(requested, np.maximum(ceiling - surface, 0.0))
            self.lava.flat[branch.cells] += received
            retained += (requested - received).sum()
        return retained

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
        self._advance_lava(hours, self._eruption_sources(effusion_profile))
        self.years += hours / (365.25 * 24)

    def _eruption_sources(self, effusion_profile: Sequence[tuple[Vent, float]] | None) -> list[tuple[Vent, float]]:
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

        return sources

    def advance_repose(self, hours: float) -> None:
        """Advance the clock and let existing flows spread and cool without effusion."""
        hours = self._nonnegative(hours, "Repose duration")
        if hours == 0:
            return

        if not np.any(self.lava):
            self.water_contact *= exp(-hours / 2.0)
            self.years += hours / (365.25 * 24)
            return

        self._advance_lava(hours, ())
        self.years += hours / (365.25 * 24)

    def _source_footprint(self, vent: Vent, intensity: float, step_hours: float) -> _EffusionFootprint:
        """Discretize this vent's mouth, possible overflow paths and rift outlets in metres."""
        principal = vent is self.vents[0]
        fissure_scale = 1.0 if principal else 0.54
        reach = ceil(320.0 / self.cell_size)
        row_start, row_end = max(0, vent.row - reach), min(self.size, vent.row + reach + 1)
        col_start, col_end = max(0, vent.col - reach), min(self.size, vent.col + reach + 1)
        patch = np.s_[row_start:row_end, col_start:col_end]
        rows = np.arange(row_start - vent.row, row_end - vent.row)
        cols = np.arange(col_start - vent.col, col_end - vent.col)
        y, x = rows[:, None] * self.cell_size, cols * self.cell_size
        radius = np.hypot(y, x)
        along, across = self._rift_coordinates(x, y)
        # A subsidiary vent has a smaller opening. Both open along the local
        # fracture; a high lip confines the active mouth on uneven ground.
        aperture = 1.0 if principal else float(np.clip(sqrt(vent.intensity / 120.0), 0.45, 0.85))
        lip = np.maximum(self.height[patch] - self.height[vent.row, vent.col], 0.0)
        mouth = np.exp(-0.5 * ((along / (100 * aperture))**2 + (across / (58 * aperture))**2)
                       - lip / 8.0)
        mouth *= np.clip((235 - radius / aperture) / 55, 0, 1)
        apron = np.exp(-0.5 * ((radius - 155.0) / 71.0) ** 2) * (radius <= 320)
        throat = np.exp(-((radius / 92.0) ** 2))
        # Sample potential breaches around the rim. A low saddle or a
        # pre-existing fissure can drain the pond into a localized lobe.
        azimuths = np.linspace(0, 2 * pi, 12, endpoint=False) + self.rift_azimuth
        rim_rows = np.clip(np.rint(155 / self.cell_size * np.sin(azimuths)).astype(int) + vent.row,
                           row_start, row_end - 1) - row_start
        rim_cols = np.clip(np.rint(155 / self.cell_size * np.cos(azimuths)).astype(int) + vent.col,
                           col_start, col_end - 1) - col_start
        rim = rim_rows, rim_cols
        rim_bias = -2.5 * np.cos(azimuths - self._spur_azimuth)
        rim_dx2 = (x - x[rim_cols, None]) ** 2
        rim_dy2 = (y[:, 0] - y[rim_rows, 0, None]) ** 2
        direction = self.rift_azimuth + (pi if self._dominant_flank < 0 else 0)
        bend = self._rift_bend * self._dominant_flank
        branches = [
            self._fissure(vent, self._rift_reach * fissure_scale, direction, bend, 1.0),
            self._fissure(vent, self._counter_reach * fissure_scale, direction + pi, -bend, self._counter_strength),
        ]
        if principal:
            spur_supply = 0.5 + self._splay_strength * self._spur_reach / self._rift_reach
            branches.append(self._fissure(vent, self._spur_reach, self._spur_azimuth, -bend, spur_supply))
        thickness = intensity * 3600.0 * step_hours / self.cell_size**2
        resolution = min(1.0, (320.0 / self.cell_size) ** 2)
        heat = 0.92 * resolution * intensity / (intensity + 22.0)
        center = (vent.row - row_start, vent.col - col_start)
        near_vent = radius <= float(np.clip(self.cell_size, 170.0, 320.0))
        # For every cell on the apron, precompute a continuous grid path back
        # to the throat. Successive lookups cover 1, 2, 4, ... grid edges.
        dy, dx = np.broadcast_arrays(rows[:, None], cols)
        steps = np.maximum(np.abs(dy), np.abs(dx))
        span = np.maximum(steps, 1)
        parent_y = dy + center[0] - np.rint(dy / span).astype(np.intp)
        parent_x = dx + center[1] - np.rint(dx / span).astype(np.intp)
        parent = (parent_y * radius.shape[1] + parent_x).astype(np.int32).ravel()
        upstream = []
        for _ in range(int(steps.max()).bit_length()):
            upstream.append(parent)
            parent = parent[parent]
        pressure = intensity / (intensity + 75.0)
        fracture = float(np.clip((pressure - 0.47) / 0.37, 0, 1))
        return _EffusionFootprint(
            patch, center, near_vent, thickness, mouth / mouth.sum(), apron,
            rim, rim_bias, rim_dy2, rim_dx2, upstream, branches, heat * throat, fracture,
        )

    def _feed_vent(self, footprint: _EffusionFootprint, volume_depth: float, spill: float) -> None:
        lava = self.lava[footprint.patch]
        surface = self.height[footprint.patch] + lava
        # Pond level after this increment of effusion. A high wall can isolate
        # lower ground on the far side, even if its endpoints lie below the pond.
        head = surface[footprint.center] + volume_depth * footprint.mouth[footprint.center]
        connected = (surface <= head).ravel()
        for parent in footprint.upstream:
            connected &= connected[parent]
        connected = connected.reshape(surface.shape)
        room = np.where(connected, np.maximum(head - surface, 0.0), 0.0)

        open_lips = connected[footprint.rim]
        if spill > 0 and np.any(open_lips):
            lip = np.argmin(np.where(open_lips, surface[footprint.rim] + footprint.rim_bias, np.inf))
            overflow = np.minimum(spill * volume_depth * footprint.overflow_lobe(lip), room)
            lava += overflow
            room -= overflow
            volume_depth -= overflow.sum()

        mouth = footprint.mouth * connected
        emitted = np.minimum((volume_depth / mouth.sum()) * mouth, room)
        lava += emitted
        # If the apron is closed, the rest raises the lava lake at the actual
        # source. The surface solver can overtop the rim once it fills.
        lava[footprint.center] += max(0.0, volume_depth - emitted.sum())

    def _advance_lava(self, hours: float, sources: Sequence[tuple[Vent, float]]) -> None:
        if not sources and not np.any(self.lava):
            self.water_contact *= exp(-hours / 2.0)
            return

        # Resolve the fastest flows with smaller steps when cells are smaller.
        steps = ceil(hours / min(1.0, self.cell_size / 320.0))
        step_hours = hours / steps
        footprints = [self._source_footprint(vent, rate, step_hours) for vent, rate in sources]

        vent_heat = np.zeros_like(self.lava) if footprints else None
        # On fine grids a box enclosing every potential fissure tip can span
        # millions of unheated cells. Rebound the stencil after actual discharge.
        follow_outlets = self.cell_size < 10 and any(fp.fracture for fp in footprints)
        for step in range(steps):
            self._check_cancelled()
            # Transport can cross at most one grid edge per substep. This halo
            # makes the stencil identical to the full-grid update for 12 steps.
            if not follow_outlets and step % 12 == 0:
                window = self._lava_window(footprints, min(12, steps - step))
            if vent_heat is not None:
                for footprint in footprints:
                    vent_heat[footprint.patch] = 0
            elif self.lava[window].max() <= MIN_MOBILE_LAVA_M:
                # The residual layer is below the mobile thickness everywhere.
                self._cool_lava((steps - step) * step_hours, patch=window)
                break
            for footprint in footprints:
                # A growing, exposed vent spills from a small lava pond onto
                # its apron. The renewed lava delays crust growth in the throat.
                patch = footprint.patch
                ground = self.height[patch]
                local_height = ground[footprint.near_vent]
                substrate = self._initial_seabed[patch] + self._marine_displacement[patch]
                buildup = local_height - substrate[footprint.near_vent]
                maximum_height = local_height.max()
                maximum_buildup = buildup.max()
                emerged = np.clip((maximum_height + 2.0) / 12.0, 0, 1)
                developed = np.clip((maximum_buildup - 16.0) / 15.0, 0, 1)

                # A deeper basin traps more of the fresh lava before it can
                # reach the overflow. Its floor then catches up with the rim.
                depth = max(0.0, maximum_height - ground[footprint.center])
                pond_depth = np.clip(0.10 * maximum_buildup, 5.0, 14.0)
                overflow = max(0.0, 1.0 - depth / pond_depth)
                pond = emerged * developed * overflow
                spill = 0.96 * pond
                # Weak pulses feed the local vent. Opening distant fractures
                # needs a stronger supply from the reservoir.
                fissure_share = footprint.fracture * (0.06 + 0.60 * emerged * developed)
                local_supply = footprint.thickness * (1 - fissure_share)
                if fissure_share:
                    local_supply += self._feed_fissures(footprint.branches, footprint.thickness * fissure_share)
                self._feed_vent(footprint, local_supply, spill)
                np.maximum(vent_heat[patch], pond * footprint.throat_heat, out=vent_heat[patch])
            if follow_outlets:
                window = self._lava_window(footprints, 1)
            channel_depth_factor = self._move_lava(step_hours, window)
            if not footprints and channel_depth_factor is None:
                # Freezing changes the liquid fraction but leaves the free
                # surface at the same level. A stalled flow cannot restart.
                self._cool_lava((steps - step) * step_hours, patch=window)
                break
            self._cool_lava(step_hours, vent_heat, window, channel_depth_factor)

    def _lava_window(self, footprints: list[_EffusionFootprint], halo: int) -> tuple[slice, slice]:
        active = (self.lava > 0) | (self.water_contact > 0)
        for footprint in footprints:
            active[footprint.patch] |= footprint.apron > 0
            if footprint.fracture and self.cell_size >= 10:
                for branch in footprint.branches:
                    active.flat[branch.cells] = True
        bounds = []
        for axis in (1, 0):
            indices = np.flatnonzero(np.any(active, axis=axis))
            bounds.append(slice(max(0, indices[0] - halo), min(self.size, indices[-1] + halo + 1)))
        return bounds[0], bounds[1]

    def _cool_lava(
        self, hours: float, vent_heat: np.ndarray | None = None, patch=np.s_[:, :],
        channel_depth_factor: np.ndarray | None = None,
    ) -> None:
        lava = self.lava[patch]
        height = self.height[patch]
        water_depth = np.maximum(-height, 0)
        submerged_lava = np.minimum(water_depth, lava)
        immersed = np.divide(
            submerged_lava, lava, out=np.zeros_like(lava), where=lava > 0
        )
        # An exposed toe crusts in hours; the insulated moving core of
        # a thick basalt lobe remains mobile for days. Water contact
        # quenches the immersed fraction, up to ten times the dry rate.
        depth_sq = lava**2 if channel_depth_factor is None else (lava * channel_depth_factor)**2
        dry_cooling_hours = 1.6 + 65.0 * depth_sq / (depth_sq + 1.35**2)
        cooling_rate = (1.0 + 9.0 * immersed) / dry_cooling_hours
        # Successive flows can reuse insulated paths along the flank. A tube
        # needs a cooled basalt cover before it can extend a later flow.
        basalt_cover = np.clip((height - self._initial_seabed[patch] - self._marine_displacement[patch]) / 18.0, 0, 1)
        cooling_rate *= 1.0 - self._tube_potential[patch] * basalt_cover * (1.0 - 0.55 * immersed)
        if vent_heat is not None:
            cooling_rate *= 1.0 - vent_heat[patch] * (1.0 - immersed)
        solidified = lava * -np.expm1(-hours * cooling_rate)
        wet_solidified = solidified * immersed
        if hours > 1.0:
            # Only the last hour can still have visible interaction after
            # integrating a long cooling interval.
            wet_solidified = (
                submerged_lava * np.exp(-(hours - 1.0) * cooling_rate) * -np.expm1(-cooling_rate)
            )
        undisturbed = np.exp(-solidified / 0.25)
        self.vegetation[patch] *= undisturbed
        self.rivers[patch] *= undisturbed
        lava -= solidified
        self._add_solidified_lava(solidified, patch)

        # The visible plume responds to the underwater solidification rate
        # (m/h), with a two-hour response time shared across all grid sizes.
        # Even on a one-minute step the signal grows and fades in model time.
        wet_rate = wet_solidified / min(hours, 1.0)
        target_contact = -np.expm1(-wet_rate / 3.0)
        contact = self.water_contact[patch]
        contact += (target_contact - contact) * -expm1(-hours / 2.0)

    def _add_solidified_lava(self, thickness: np.ndarray, patch=np.s_[:, :]) -> None:
        self.height[patch] += thickness
        # A half metre of new rock reduces the exposed sediment area by one
        # e-fold. Buried material still contributes to the terrain elevation.
        self._marine_sediment[patch] *= np.exp(-thickness / 0.5)

    def _move_lava(self, hours: float, patch=np.s_[:, :]) -> np.ndarray | None:
        """Route mobile basalt downhill and estimate the depth in active channels."""
        # Thick channels remain mobile under an insulating crust. Submarine
        # lobes advance more slowly as their quenched shells build up.
        lava = self.lava[patch]
        surface = self.height[patch] + lava
        exposed = np.clip((surface + 6.0) / 8.0, 0, 1)
        speed = (85.0 + 35.0 * exposed) + (185.0 + 215.0 * exposed) * lava / (lava + 1.8)
        mobility = -np.expm1(-hours * speed / self.cell_size)
        steepest = np.zeros_like(surface)
        weights = np.zeros_like(surface)
        transfers = []
        for source, destination, distance in self._neighbors:
            drop = surface[source] - surface[destination] - 0.004 * self.cell_size * distance
            demand = np.maximum(drop, 0) / distance
            np.maximum(steepest[source], demand, out=steepest[source])
            weight = demand**4
            weights[source] += weight
            transfers.append(weight)

        # All neighbors share the same outgoing budget. Every transfer is
        # subtracted and added exactly once, including flows along the boundary.
        # The basal yield stress leaves a stationary skin. Thin fronts stall
        # on gentle grades; mobile lava preferentially follows steeper routes.
        slope = steepest / self.cell_size
        yield_depth = np.maximum(MIN_MOBILE_LAVA_M, (0.020 - 0.010 * exposed) / np.maximum(slope, 0.004))
        mobile = np.maximum(lava - yield_depth, 0)
        budget = mobility * np.minimum(mobile, 0.50 * steepest)
        if not np.any(budget):
            return None
        fraction = np.divide(budget, weights, out=np.zeros_like(weights), where=weights > 0)
        incoming = np.zeros_like(surface)
        source_head = np.zeros_like(surface)
        for (source, destination, _), flux in zip(self._neighbors, transfers):
            flux *= fraction[source]
            incoming[destination] += flux
            head = np.where(flux > 0, surface[source] - surface[destination], 0.0)
            np.maximum(source_head[destination], head, out=source_head[destination])
        # A depression can receive from eight directions in the same substep.
        # Limit their combined fill to the available head; keep the excess upstream.
        scale = np.divide(0.50 * source_head, incoming, out=np.ones_like(incoming), where=incoming > 0)
        np.minimum(scale, 1, out=scale)
        for (source, destination, _), flux in zip(self._neighbors, transfers):
            flux *= scale[destination]
            lava[source] -= flux
            lava[destination] += flux
        # Above a ~4° grade, moving lava can drain into narrow channels.
        # Its hot core is deeper than the grid-averaged layer. A pond or a
        # submarine toe cools at its resolved depth. No extra mass is added.
        mobile_share = np.divide(mobile, mobile + yield_depth)
        steep_grade = np.maximum(slope - 0.07, 0.0)
        return 1.0 + 3.0 * exposed * mobile_share * steep_grade / (steep_grade + 0.09)

    def step_erosion(self, years: float = 500.0, *, advance_clock: bool = True, _offshore=None) -> None:
        """Apply geological changes, optionally to time already counted by the caller."""
        years = self._nonnegative(years, "Erosion duration")
        if years == 0:
            return

        self._add_solidified_lava(self.lava)
        self.lava.fill(0)
        self.water_contact.fill(0)
        stable_years = 1000.0 * min(1.0, self.cell_size / 100.0)
        steps = max(1, ceil(years / stable_years))
        millennia = years / steps / 1000.0
        width_factor = 100.0 / self.cell_size
        while steps:
            self._check_cancelled()
            has_land = np.any(self.height > 0)
            if not has_land and steps > 120:
                # Once the last land is drowned, only bounded marine transport
                # remains. Take larger increments without skipping coast retreat.
                millennia *= steps / 120
                steps = 120
            steps -= 1
            if has_land:
                previous_height = self.height.copy()
                drainage = self._river_network()
                channel_flow = np.maximum(width_factor * drainage.runoff - 3.0, 0.0)
                stream_power = drainage.slope**0.75 * np.sqrt(channel_flow / 35.0)
                incision = 85.0 * millennia * self._fluvial_erodibility * stream_power
                incision = np.minimum(incision, 0.42 * drainage.slope * self.cell_size)
                # Channels incise their beds. Interfluves supply debris by
                # weathering and downslope movement rather than being scraped
                # off at a common rate set by elevation above sea level.
                detached = np.minimum(incision, np.maximum(self.height, 0))
                detached[drainage.pond_depth > 0.05] = 0
                self._transport_river_sediment(drainage, detached, millennia)
            else:
                drainage = None

            self._erode_hillslopes(millennia)
            ocean = self._ocean_mask()
            wave_exposure = self._abrade_coast(millennia, ocean)
            self._redistribute_seafloor(millennia, ocean, _offshore)
            if drainage is not None:
                self._grow_vegetation(previous_height, drainage, wave_exposure, 1000 * millennia)
            else:
                self.vegetation.fill(0)

        runoff, _, ponded = self._runoff()
        self.rivers[:] = self._channel_cover(runoff)
        self.rivers[ponded] = 0
        if advance_clock:
            self.years += years

    def _slope_edges(self):
        # Unique face and diagonal pairs of the isotropic nine-point Laplacian.
        for index in (0, 1, 6, 7):
            source, destination, distance = self._neighbors[index]
            yield source, destination, distance, (2 / 3 if index < 2 else 1 / 6)

    def _erode_hillslopes(self, millennia: float) -> None:
        """Creep and gravitational failure, transferring debris to the foot of a slope."""
        land = self.height > 0
        if not land.any():
            return
        rows = np.flatnonzero(land.any(axis=1))
        cols = np.flatnonzero(land.any(axis=0))
        area = np.s_[max(0, rows[0] - 1):rows[-1] + 2, max(0, cols[0] - 1):cols[-1] + 2]
        height = self.height[area]
        sediment = self._marine_sediment[area]
        cover = -np.expm1(-sediment / 0.65)
        incoming = np.zeros_like(height)
        outgoing = np.zeros_like(height)
        years = 1000 * millennia
        failure = -expm1(-years / 80.0)
        for source, destination, distance, weight in self._slope_edges():
            drop = height[source] - height[destination]
            donor_cover = np.where(drop > 0, cover[source], cover[destination])
            # Effective creep diffusivity (m²/year) includes the supply from
            # slow bedrock weathering. Loose colluvium moves more readily.
            diffusivity = 0.025 + 0.045 * donor_cover
            creep = -np.expm1(-6 * diffusivity * years / self.cell_size**2) / 6
            # Failure moves only relief in excess of the limiting grade.
            # Loose debris approaches 31°, coherent basalt can sustain 40°.
            critical = (0.84 - 0.24 * donor_cover) * distance * self.cell_size
            excess = np.maximum(np.abs(drop) - critical, 0)
            moved = weight * (creep * np.abs(drop) + (1 / 6 - creep) * failure * excess)
            moved *= np.maximum(height[source], height[destination]) > 0
            positive = np.where(drop > 0, moved, 0)
            negative = moved - positive
            incoming[destination] += positive
            outgoing[source] += positive
            incoming[source] += negative
            outgoing[destination] += negative

        height += incoming - outgoing
        loose_change = incoming - np.minimum(outgoing, sediment)
        sediment += loose_change
        self._marine_displacement[area] += loose_change

    def _channel_cover(self, runoff: np.ndarray) -> np.ndarray:
        # Small rills need both specific discharge and a minimum catchment
        # area to occupy a visible fraction of a cell.
        concentrated = min(100.0 / self.cell_size, 2.0) * runoff
        return np.minimum(np.sqrt(np.maximum(concentrated - 4.75, 0.0) / 16.0), 1.0)

    def _grow_vegetation(
        self, previous_height: np.ndarray, drainage: _RiverNetwork,
        wave_exposure: np.ndarray | None, years: float,
    ) -> None:
        dry = (self.height > 0) & (drainage.pond_depth <= 0.05)
        self.vegetation[~dry] = 0
        height = self.height[dry]
        substrate = -np.expm1(-self._marine_sediment[dry] / 0.35)
        # Rootable sediment can support pioneers even a metre above sea level.
        # Swash limits cover on exposed forebeaches, including thick sand.
        exposure = 0.0 if wave_exposure is None else np.minimum(wave_exposure[dry], 3.0)
        above_swash = -np.expm1(-height / (0.35 + exposure))
        rock_habitat = 0.15 + 0.85 * np.minimum(height / 42.0, 1.0)
        habitat = above_swash * (rock_habitat + substrate * (1 - rock_habitat))
        habitat *= np.clip((2100.0 - height) / 1100.0, 0, 1) * np.exp(-2.8 * drainage.slope[dry])
        habitat *= np.clip(drainage.rainfall[dry], 0, 1) * (1 - 0.55 * self._channel_cover(drainage.runoff[dry]))

        change = height - previous_height[dry]
        # Estimate the emerged fraction of the interval on a newly formed bar.
        dry_years = years * np.minimum(1.0, height / np.maximum(height, change))
        colonisation = 1.0 / (650.0 - 580.0 * substrate)
        # Mobile sand can bury seedlings or undercut their roots. Slow
        # lowering of an upland rock slope does not turn over its whole cover.
        mobile_shore = substrate / (1.0 + (height / 5.0)**2)
        disturbance = mobile_shore * np.abs(change) / (0.35 * years)
        rate = colonisation + disturbance
        target = habitat * colonisation / rate
        cover = self.vegetation[dry]
        self.vegetation[dry] = cover + (target - cover) * -np.expm1(-dry_years * rate)

    def _transport_river_sediment(self, drainage: _RiverNetwork, detached: np.ndarray, millennia: float) -> None:
        """Route detached rock and soil downstream, accounting for every cubic metre."""
        if not detached.any():
            return

        # Settling is integrated over a physical travel distance. Steep,
        # high-discharge channels carry a parcel further than sheet flow.
        travel_length = 65.0 + 6200.0 * drainage.slope * (1 + np.sqrt(drainage.runoff / 35.0))
        settling = -np.expm1(-self.cell_size / travel_length)
        room = np.maximum(0.5 * millennia, 0.45 * self.cell_size * drainage.slope)
        ponded = drainage.pond_depth > 0.05
        settling[ponded] = 1.0
        room[ponded] = drainage.pond_depth[ponded]
        floodplain_bed = np.where(drainage.ocean, 0.0, self.height - detached)
        room = np.minimum(room, self._alluvial_room(floodplain_bed))
        settling, room = settling.ravel(), room.ravel()

        # All cells have the same area. A load can travel as equivalent depth
        # in one cell until conversion to m³ for the cumulative budget.
        load = detached.ravel().copy()
        deposits = np.zeros_like(detached)
        bed = deposits.ravel()
        for cell, first, second, split in drainage.edges:
            settled = min(load[cell] * settling[cell], room[cell])
            bed[cell] = settled
            passing = load[cell] - settled
            load[cell] = 0.0
            load[first] += passing * (1 - split)
            if split:
                load[second] += passing * split

        # A fraction of the load settles where fresh water enters the sea;
        # excess bypasses the mouth. Dry map outlets can also export sediment.
        remaining = load.reshape(detached.shape)
        mouth_load = np.where(drainage.ocean, remaining, 0.0)
        offshore_export = self._settle_at_mouths(mouth_load, drainage.ocean, deposits)
        # Every interior cell has a route to a spillway or the sea. The only
        # inland cells left holding a load are outlets on the map boundary.
        boundary_export = float(remaining[~drainage.ocean].sum())

        # Remobilise loose cover first; fresh deposits can later be moved
        # again by rivers or marine currents without being counted as basalt.
        loose_change = deposits - np.minimum(detached, self._marine_sediment)
        self._marine_sediment += loose_change
        self._marine_displacement += loose_change
        self.height += deposits - detached
        area = self.cell_size**2
        self.river_eroded_m3 += float(detached.sum()) * area
        self.river_deposited_m3 += float(deposits.sum()) * area
        self.river_exported_m3 += (offshore_export + boundary_export) * area

    def _alluvial_room(self, bed: np.ndarray) -> np.ndarray:
        """Available fill under a 4% fan grade above the neighbouring beds."""
        ceiling = np.full_like(bed, np.inf)
        for source, neighbor, distance in self._neighbors:
            np.minimum(ceiling[source], bed[neighbor] + 0.04 * self.cell_size * distance, out=ceiling[source])
        return np.maximum(ceiling - bed, 0.0)

    def _settle_at_mouths(self, mouth_load: np.ndarray, ocean: np.ndarray, deposits: np.ndarray) -> float:
        """Spread the settling fraction across ~150 m of connected receiving water."""
        rows, cols = np.nonzero(mouth_load)
        if not rows.size:
            return 0.0

        hops = ceil(150.0 / self.cell_size)
        halo = hops + 1  # Include the beds supporting the outer edge of the fan.
        region = np.s_[max(0, rows.min() - halo):rows.max() + halo + 1,
                       max(0, cols.min() - halo):cols.max() + halo + 1]
        bed = self.height[region]
        water = ocean[region]
        load = 0.65 * mouth_load[region]
        offshore = float(mouth_load.sum()) * 0.35
        # Flood-borne sand can build a low emergent mouth bar. The ~1 m
        # freeboard allows the next flood to enter the sea farther seaward.
        room = np.minimum(0.65 * np.maximum(-bed, 0) + 1.0, self._alluvial_room(bed))
        neighbor_weights = []
        outgoing = np.zeros_like(bed)
        for source, destination, _ in self._neighbors[:4]:
            drop = bed[source] - bed[destination]
            navigable = water[source] & water[destination] & (drop >= 0)
            weight = navigable * (0.02 * self.cell_size + np.maximum(drop, 0))
            outgoing[source] += weight
            neighbor_weights.append(weight)

        settle_fraction = -expm1(-self.cell_size / 90.0)
        for hop in range(hops + 1):
            last = hop == hops
            settling = np.minimum(load if last else load * settle_fraction, room)
            deposits[region] += settling
            room -= settling
            load -= settling
            if last:
                break
            # Keep trapped loads in place; spread other loads towards deeper
            # water without jumping across a beach or entering a closed lake.
            per_weight = np.divide(load, outgoing, out=np.zeros_like(bed), where=outgoing > 0)
            load = np.where(outgoing > 0, 0.0, load)
            for (source, destination, _), weight in zip(self._neighbors[:4], neighbor_weights):
                load[destination] += weight * per_weight[source]
        return offshore + float(load.sum())

    def _abrade_coast(self, millennia: float, ocean: np.ndarray | None = None) -> np.ndarray | None:
        wave_base = 3.0
        # Only cells above the shallow wave-cut platform and their immediate
        # neighbors can supply or receive wave-worked debris in this step.
        wave_band = self.height > -wave_base
        if not wave_band.any():
            return None
        rows = np.flatnonzero(wave_band.any(axis=1))
        cols = np.flatnonzero(wave_band.any(axis=0))
        area = np.s_[max(0, rows[0] - 1):rows[-1] + 2, max(0, cols[0] - 1):cols[-1] + 2]
        height = self.height[area]
        land = height > 0
        if ocean is None:
            ocean = self._ocean_mask()
        ocean = ocean[area]
        sediment = self._marine_sediment[area]
        displacement = self._marine_displacement[area]
        basalt = np.maximum(height - self._initial_seabed[area] - displacement, 0.0)
        wet_weight = np.zeros_like(height)
        exposure = np.zeros_like(self.height)
        wave_exposure = exposure[area]
        # Short-crested swell reaches both cardinal and oblique shore faces.
        # Give diagonals a smaller share of the wave front.
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        for (source, destination, distance), (row, col) in zip(self._neighbors, directions):
            weight = 0.6 if distance == 1 else 0.2
            facing = -(self._wind_y * row + self._wind_x * col) / distance
            water = weight * ocean[destination]
            wet_weight[source] += water
            wave_exposure[source] += water * (0.4 + 1.6 * max(0.0, facing))

        # A retreat distance is a fraction of a coastal cell. Removing that
        # fraction of the cliff prism represents both undercutting and collapse.
        # Work down to a shallow wave-cut bench so the surf can cross datum.
        # Sheltered loose beaches can still build and revegetate between storms.
        retreat = 18.0 * millennia / self.cell_size
        # Waves keep scouring the top of a drowned basalt ledge toward
        # wave base. Without this, channels cut to datum leave an immutable
        # pavement exactly at zero after the last dry cells disappear.
        shoal_loss = np.minimum(np.maximum(height + wave_base, 0) * -expm1(-0.010 * millennia), basalt)
        removed = np.where(land, (height + wave_base) * -np.expm1(-retreat * wave_exposure),
                           np.where(ocean, shoal_loss, 0))
        removed = np.minimum(removed, basalt + sediment)
        shares = np.divide(removed, wet_weight, out=np.zeros_like(removed), where=wet_weight > 0)
        deposits = np.zeros_like(height)
        for source, destination, distance in self._neighbors:
            weight = 0.6 if distance == 1 else 0.2
            deposits[destination] += weight * shares[source] * ocean[destination]

        # Swell carries fines off the shoreface. Coarser debris can accumulate
        # on the adjacent submerged platform, up to its available water depth.
        retained = np.minimum(0.45 * deposits, 0.50 * np.maximum(-height, 0))
        height += retained - removed
        loose_change = retained - np.minimum(removed, sediment)
        sediment += loose_change
        displacement += loose_change
        self.coastal_sediment_export_m3 += float(removed.sum() - retained.sum()) * self.cell_size**2
        return exposure

    def _redistribute_seafloor(self, millennia: float, ocean: np.ndarray, offshore=None) -> None:
        """Move loose sediment downhill on the bottom connected to the ocean."""
        if not ocean.any():
            return

        height, sediment = self.height, self._marine_sediment
        if offshore is not None:
            height, sediment, ocean = offshore.embed(height, sediment, ocean)
        outgoing = np.zeros_like(height)
        transfers = []
        time_per_area = 1000.0 * millennia / self.cell_size**2
        for source, destination, _, weight in self._slope_edges():
            wet_edge = ocean[source] & ocean[destination]
            mean_depth = -0.5 * (height[source] + height[destination])
            mean_depth = np.maximum(mean_depth, 0.0)
            # Effective diffusivity in m²/year. Surface waves dominate shallow
            # water, with a much weaker contribution from bottom stirring.
            diffusivity = 0.45 * np.exp(-mean_depth / 42.0) + 0.012 * np.exp(-mean_depth / 350.0)
            # Bounded diffusion on eight directions avoids alternating
            # one-cell bars on the shallow shelf during long geological steps.
            fraction = -np.expm1(-6 * diffusivity * time_per_area) / 6
            transfer = weight * fraction * (height[source] - height[destination]) * wet_edge
            outgoing[source] += np.maximum(transfer, 0.0)
            outgoing[destination] += np.maximum(-transfer, 0.0)
            transfers.append(transfer)

        # Each cell shares its finite loose sediment layer across the outgoing edges.
        share = np.divide(
            np.minimum(sediment, outgoing), outgoing,
            out=np.zeros_like(outgoing), where=outgoing > 0,
        )
        change = np.zeros_like(height)
        for (source, destination, _, _), transfer in zip(self._slope_edges(), transfers):
            limited = transfer * np.where(transfer >= 0, share[source], share[destination])
            change[source] -= limited
            change[destination] += limited

        if offshore is not None:
            change = change[offshore.interior]
        previous_height = self.height.copy()
        self.height += change
        self._marine_displacement += self.height - previous_height
        np.maximum(self._marine_sediment + change, 0.0, out=self._marine_sediment)

    def _ocean_mask(self) -> np.ndarray:
        """Flood the submerged cells reachable from the model boundary."""
        submerged = self.height <= 0.0
        if submerged.all():
            return submerged

        # Reach straight from all four edges first. On an island this covers
        # most offshore water at once, including on the finest grid.
        ocean = np.logical_and.accumulate(submerged, axis=1)
        ocean |= np.logical_and.accumulate(submerged[:, ::-1], axis=1)[:, ::-1]
        ocean |= np.logical_and.accumulate(submerged, axis=0)
        ocean |= np.logical_and.accumulate(submerged[::-1], axis=0)[::-1]
        if np.array_equal(ocean, submerged):
            return ocean
        count = np.count_nonzero(ocean)
        while count:
            reached = ocean.copy()
            for source, destination, _ in self._neighbors[:4]:
                reached[destination] |= ocean[source]
            reached &= submerged
            reached_count = np.count_nonzero(reached)
            if reached_count == count:
                break
            ocean, count = reached, reached_count
        return ocean

    def _runoff(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Accumulate rainfall through drainage facets and across spillways."""
        land = self.height > 0
        if not land.any():
            return np.zeros_like(self.height), np.zeros_like(self.height), np.zeros_like(land)

        drainage = self._river_network()
        return drainage.runoff, drainage.slope, drainage.pond_depth > 0.05

    def _river_network(self) -> _RiverNetwork:
        land = self.height > 0
        ocean = self._ocean_mask()
        routing_height = self._drainage_surface(ocean)
        primary, secondary, split = self._flow_receivers(routing_height, active=~ocean)
        rainfall = self._rain_over_terrain()
        source_rain = rainfall * (1 - 0.28 * self.vegetation)
        runoff = source_rain * land * (self.cell_size / 100.0) ** 2

        # Strictly descending routing heights make this a topological pass.
        # Update the land network in place, avoiding a million offshore
        # Python float objects on the finest grid.
        flowing = np.flatnonzero((primary >= 0) & ~ocean)
        order = flowing[np.argsort(routing_height.ravel()[flowing])[::-1]]
        edges = list(zip(order.tolist(), primary.ravel()[order].tolist(),
                         secondary.ravel()[order].tolist(), split.ravel()[order].tolist()))
        accumulated = runoff.ravel()
        for cell, first, second, diverts in edges:
            amount = accumulated[cell]
            accumulated[first] += amount * (1 - diverts)
            if diverts:
                accumulated[second] += amount * diverts

        runoff = accumulated.reshape(self.height.shape)
        runoff[~land] = 0
        # The filled surface is a routing aid. Compute stream power from
        # the real bed and suppress incision in standing-water depressions.
        pond_depth = routing_height - self.height
        pond_depth[ocean] = 0.0
        slope = self._receiver_slope(primary, ocean) * (1 - split) + self._receiver_slope(secondary, ocean) * split
        slope[(pond_depth > 0.05) | ~land] = 0
        return _RiverNetwork(runoff, slope, pond_depth, ocean, edges, rainfall)

    def _rain_over_terrain(self) -> np.ndarray:
        row_slope, col_slope = np.gradient(np.maximum(self.height, 0.0), self.cell_size)
        upslope = self._wind_y * row_slope + self._wind_x * col_slope
        return self._rainfall * (1.0 + 0.60 * np.tanh(upslope / 0.13))

    def _drainage_surface(self, ocean: np.ndarray) -> np.ndarray:
        """Fill depressions to their lowest connected spill using a priority flood."""
        outlet = np.zeros_like(ocean)
        outlet[[0, -1], :] = True
        outlet[:, [0, -1]] = True
        shore = np.zeros_like(ocean)
        for source, destination, _ in self._neighbors[:4]:
            shore[source] |= ocean[destination]
        shore &= ~ocean
        outlet |= shore
        outlet &= ~ocean

        # Rivers enter the ocean at its free surface. An inland pit touching
        # the sea only at a grid corner must fill to a connected spillway.
        surface = np.where(ocean, 0.0, self.height)
        surface[shore] = np.maximum(surface[shore], 1e-6)
        has_descent = outlet | ocean
        for source, destination, _ in self._neighbors:
            has_descent[source] |= ~ocean[destination] & (surface[source] > surface[destination])
        if has_descent.all():
            return surface

        # A padded frame around all non-ocean cells is sufficient: adjacent
        # ocean cells already mark outlets. Keep large offshore plains out of
        # the Python heap and its associated per-node state.
        active = ~ocean
        rows = np.flatnonzero(active.any(axis=1))
        cols = np.flatnonzero(active.any(axis=0))
        region = np.s_[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        local_height = surface[region]
        width = local_height.shape[1] + 2
        offsets = (width, 1, -width, -1, -width - 1, -width + 1, width - 1, width + 1)
        levels = np.pad(local_height, 1).ravel().tolist()
        visited = np.pad(ocean[region] | outlet[region], 1, constant_values=True).ravel().tolist()
        heap = [(levels[cell], cell) for cell in np.flatnonzero(np.pad(outlet[region], 1)).tolist()]
        heapify(heap)
        while heap:
            elevation, cell = heappop(heap)
            for offset in offsets:
                neighbor = cell + offset
                if not visited[neighbor]:
                    visited[neighbor] = True
                    # The micrometre increment resolves ties on newly filled flats.
                    level = max(levels[neighbor], elevation + 1e-6)
                    levels[neighbor] = level
                    heappush(heap, (level, neighbor))
        surface[region] = np.asarray(levels).reshape(-1, width)[1:-1, 1:-1]
        return surface

    def _flow_receivers(
        self, surface: np.ndarray, active: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find the steepest triangular facet and divide flow between its edges."""
        primary = np.full(surface.shape, -1, dtype=np.intp)
        secondary = primary.copy()
        split = np.zeros_like(surface)
        rows, cols = np.s_[:, :]
        if active is not None:
            active_rows = np.flatnonzero(active.any(axis=1))
            active_cols = np.flatnonzero(active.any(axis=0))
            if not len(active_rows):
                return primary, secondary, split
            rows = slice(max(0, active_rows[0] - 1), min(self.size, active_rows[-1] + 2))
            cols = slice(max(0, active_cols[0] - 1), min(self.size, active_cols[-1] + 2))
            active = active[rows, cols]

        # Only the island, its inland depressions and one ocean neighbor
        # ring need slope facets. Keep global receiver indices in the view.
        surface = surface[rows, cols]
        cells = self._cells[rows, cols]
        first, second, fraction = primary[rows, cols], secondary[rows, cols], split[rows, cols]
        drops = []
        for source, destination, distance in self._neighbors:
            difference = np.zeros_like(surface)
            difference[source] = surface[source] - surface[destination]
            # Mouths cross a shoreline face. A diagonal shortcut could drain
            # a pond through the corner of its enclosing ridge.
            if active is not None and distance > 1:
                difference[source] *= active[destination]
            drops.append(difference)

        steepest = np.zeros_like(surface)
        size = self.size
        offsets = (size, 1, -size, -1, -size - 1, -size + 1, size - 1, size + 1)
        for cardinal, diagonal in ((0, 7), (1, 7), (1, 5), (2, 5), (2, 4), (3, 4), (3, 6), (0, 6)):
            straight_drop = drops[cardinal]
            side_drop = drops[diagonal] - straight_drop
            diagonal_only = (side_drop > 0) & (side_drop >= straight_drop)
            facet = np.where(
                side_drop <= 0, straight_drop,
                np.where(diagonal_only, drops[diagonal] / sqrt(2), np.hypot(straight_drop, side_drop)),
            )
            steeper = facet > steepest
            between = steeper & (side_drop > 0) & ~diagonal_only
            first_offset = np.where(diagonal_only[steeper], offsets[diagonal], offsets[cardinal])
            first[steeper] = cells[steeper] + first_offset
            second[steeper] = -1
            second[between] = cells[between] + offsets[diagonal]
            fraction[steeper] = 0
            fraction[between] = np.arctan2(side_drop[between], straight_drop[between]) * (4 / pi)
            steepest[steeper] = facet[steeper]
        return primary, secondary, split

    def _receiver_slope(self, receiver: np.ndarray, ocean: np.ndarray) -> np.ndarray:
        """Slope to the actual receiving cell, excluding artificial spill raises."""
        source = np.flatnonzero(receiver >= 0)
        destination = receiver.ravel()[source]
        difference = np.abs(source - destination)
        diagonal = (difference != 1) & (difference != self.size)
        distance = self.cell_size * np.where(diagonal, sqrt(2), 1.0)
        heights = self.height.ravel()
        drop = heights[source] - np.where(ocean.ravel()[destination], 0.0, heights[destination])
        slope = np.zeros_like(self.height)
        slope.flat[source] = np.maximum(drop, 0.0) / distance
        return slope
