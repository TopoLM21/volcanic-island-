"""A fine logical grid with dense working regions over a submarine overview."""

from contextlib import ExitStack, contextmanager

import numpy as np

from .memory import require_memory
from .model import DOMAIN_WIDTHS_M, GRID_CELL_SIZES, MAX_DENSE_GRID_SIZE, IslandModel, Vent
from .regional_steps import RegionalSteps, _HISTORY


OVERVIEW_CELL_SIZE = 50


class RegionalIsland(RegionalSteps, IslandModel):
    """The global vent coordinates and simulation clock belong to this world.

    The deep seafloor evolves on the overview. A working region takes over
    its part of the map at the requested cell size when lava is supplied there.
    """

    def __init__(self, cell_size: float, *, seed: int, domain_width: int) -> None:
        if cell_size not in GRID_CELL_SIZES or domain_width not in DOMAIN_WIDTHS_M:
            raise ValueError("Unsupported map width or cell size.")
        self.seed = int(seed)
        self.cell_size = float(cell_size)
        self.domain_width = int(domain_width)
        self.size = round(domain_width / cell_size) + 1
        if self.size <= MAX_DENSE_GRID_SIZE:
            raise ValueError("This map fits a uniform grid. Use IslandModel.from_cell_size().")
        self.years = 0.0
        self._cancel_event = None
        self.overview = IslandModel(size=domain_width // OVERVIEW_CELL_SIZE + 1, seed=seed, domain_width=domain_width)
        self.overview.vents = []
        self.patches: list[IslandModel] = []
        self.vents = [Vent(self.size // 2, self.size // 2)]

    @property
    def rift_azimuth(self):
        return self.overview.rift_azimuth

    @property
    def coastal_sediment_export_m3(self):
        return self.overview.coastal_sediment_export_m3 + sum(p.coastal_sediment_export_m3 for p in self.patches)

    @property
    def river_eroded_m3(self):
        return self.overview.river_eroded_m3 + sum(p.river_eroded_m3 for p in self.patches)

    @property
    def river_deposited_m3(self):
        return self.overview.river_deposited_m3 + sum(p.river_deposited_m3 for p in self.patches)

    @property
    def river_exported_m3(self):
        return self.overview.river_exported_m3 + sum(p.river_exported_m3 for p in self.patches)

    def snapshot_arrays(self):
        """Share published arrays until a worker acquires its private writable copy."""
        for region in (self.overview, *self.patches):
            yield from (field for field in vars(region).values() if isinstance(field, np.ndarray))

    @contextmanager
    def background_step(self, cancel):
        require_memory(sum(getattr(region, name).nbytes for region in (self.overview, *self.patches)
                           for name in _HISTORY))
        self._cancel_event = cancel
        try:
            with ExitStack() as stack:
                for region in (self.overview, *self.patches):
                    stack.enter_context(region.background_step(cancel))
                yield
        finally:
            self._cancel_event = None
            for patch in self.patches:
                patch._cancel_event = None

    def max_lava(self):
        return max((patch.max_lava() for patch in self.patches), default=0.0)

    def _overview_outside(self):
        """Overview samples that are not superseded by a fine working region."""
        step = round(self.overview.cell_size / self.cell_size)
        outside = np.ones(self.overview.height.shape, dtype=bool)
        for patch in self.patches:
            row, col = patch.origin
            outside[(row + step - 1) // step:(row + patch.size - 1) // step + 1,
                    (col + step - 1) // step:(col + patch.size - 1) // step + 1] = False
        return outside

    def max_height(self):
        outside = self._overview_outside()
        return max(float(self.overview.height.max(where=outside, initial=-np.inf)),
                   max((patch.max_height() for patch in self.patches), default=-np.inf))

    def max_surface_height(self):
        # No vents discharge on the overview.
        outside = self._overview_outside()
        return max(float(self.overview.height.max(where=outside, initial=-np.inf)),
                   max((patch.max_surface_height() for patch in self.patches), default=-np.inf))

    def land_area_km2(self):
        outside = self._overview_outside()
        coarse_area = np.count_nonzero((self.overview.height > 0) & outside) * (self.overview.cell_size / 1000)**2
        return coarse_area + sum(patch.land_area_km2() for patch in self.patches)

    def interpolate_overview(self, field, rows, cols):
        """Bilinear interpolation at Cartesian axes in fine global grid indices."""
        ratio = self.cell_size / self.overview.cell_size
        y, x = np.asarray(rows) * ratio, np.asarray(cols) * ratio
        r = np.minimum(y.astype(np.intp), self.overview.size - 2)
        c = np.minimum(x.astype(np.intp), self.overview.size - 2)
        dy, dx = (y - r)[:, None], x - c
        top = (1 - dx) * field[np.ix_(r, c)] + dx * field[np.ix_(r, c + 1)]
        bottom = (1 - dx) * field[np.ix_(r + 1, c)] + dx * field[np.ix_(r + 1, c + 1)]
        return (1 - dy) * top + dy * bottom

    def _sample(self, rows, cols, fields):
        rows, cols = np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)
        if any(axis.ndim != 1 or np.any((axis < 0) | (axis >= self.size)) for axis in (rows, cols)):
            raise ValueError("Sample indices must be within the map.")
        coarse = self.overview
        stride = round(coarse.cell_size / self.cell_size)
        if np.all(rows % stride == 0) and np.all(cols % stride == 0):
            height = coarse.height[np.ix_(rows // stride, cols // stride)]
        else:
            geography = IslandModel.sample_geography(rows, cols, seed=self.seed, domain_width=self.domain_width,
                                                      cell_size=self.cell_size, fields=("height",))
            height = geography["height"] + self.interpolate_overview(coarse.height - coarse._initial_seabed, rows, cols)
        samples = {"height": height}
        for name in fields:
            if name != "height":
                samples[name] = self.interpolate_overview(getattr(coarse, name), rows, cols)
        for patch in self.patches:
            y, x = patch.origin
            ry = np.flatnonzero((rows >= y) & (rows < y + patch.size))
            cx = np.flatnonzero((cols >= x) & (cols < x + patch.size))
            if not ry.size or not cx.size:
                continue
            destination = np.ix_(ry, cx)
            source = np.ix_(rows[ry] - y, cols[cx] - x)
            for name, sampled in samples.items():
                if name == "basalt_thickness":
                    sampled[destination] = np.maximum(patch.height[source] - patch._initial_seabed[source]
                                                      - patch._marine_displacement[source], 0)
                else:
                    sampled[destination] = getattr(patch, name)[source]
        return samples

    def sample_heights(self, rows, cols):
        return self._sample(rows, cols, ("height",))["height"]

    def sample_fields(self, rows, cols):
        return self._sample(rows, cols, ("height", "lava", "vegetation", "rivers", "water_contact", "basalt_thickness"))
