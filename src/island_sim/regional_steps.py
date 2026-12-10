"""Advance disjoint fine grids around vents, lava flows and emerged land."""

from math import ceil
from typing import NamedTuple

import numpy as np

from .model import IslandModel, MIN_MOBILE_LAVA_M, Vent
from .memory import require_memory


class _Box(NamedTuple):
    row: int
    col: int
    size: int

    def overlaps(self, other):
        return (self.row < other.row + other.size and other.row < self.row + self.size
                and self.col < other.col + other.size and other.col < self.col + self.size)


# Static geography is reconstructed from global coordinates. Only these fields
# record the history of a fine node and must move intact when regions coalesce.
_HISTORY = ("height", "lava", "water_contact", "vegetation", "rivers", "_marine_sediment", "_marine_displacement")
_BUDGETS = ("coastal_sediment_export_m3", "river_eroded_m3", "river_deposited_m3", "river_exported_m3")
_HOURS_PER_YEAR = 365.25 * 24


class _OffshoreHalo:
    """Prescribed open-ocean bed and sediment across the artificial faces."""

    def __init__(self, world, patch):
        r, c = patch.origin
        n = patch.size
        top, left = int(r > 0), int(c > 0)
        bottom, right = int(r + n < world.size), int(c + n < world.size)
        rows = np.arange(r - top, r + n + bottom)
        cols = np.arange(c - left, c + n + right)
        self.interior = np.s_[top:top + n, left:left + n]
        self.height = np.empty((rows.size, cols.size))
        self.sediment = np.empty_like(self.height)
        self.ocean = np.empty(self.height.shape, dtype=bool)
        base = world.overview
        displacement = base.height - base._initial_seabed
        loose_change = base._marine_sediment - (2.0 + 3.0 * np.exp(base._initial_seabed / 125.0))

        def fill(ry, cx):
            y, x = rows[ry], cols[cx]
            original = IslandModel.sample_geography(y, x, seed=world.seed, domain_width=world.domain_width,
                                                    cell_size=world.cell_size, fields=("height", "_marine_sediment"))
            bed = original["height"] + world.interpolate_overview(displacement, y, x)
            self.height[ry, cx] = bed
            self.sediment[ry, cx] = np.maximum(original["_marine_sediment"]
                                               + world.interpolate_overview(loose_change, y, x), 0)
            self.ocean[ry, cx] = bed <= 0

        if top:
            fill(slice(0, 1), slice(None))
        if bottom:
            fill(slice(-1, None), slice(None))
        if left:
            fill(slice(top, top + n), slice(0, 1))
        if right:
            fill(slice(top, top + n), slice(-1, None))

    def embed(self, height, sediment, ocean):
        self.height[self.interior] = height
        self.sediment[self.interior] = sediment
        self.ocean[self.interior] = ocean
        return self.height, self.sediment, self.ocean


class RegionalSteps:
    def _square(self, top, left, bottom, right):
        """Smallest square containing the requested rectangle, clipped to the map."""
        top, left = max(0, top), max(0, left)
        bottom, right = min(self.size, bottom), min(self.size, right)
        size = max(bottom - top, right - left, 5)
        row = max(0, min((top + bottom - size) // 2, self.size - size))
        col = max(0, min((left + right - size) // 2, self.size - size))
        return _Box(row, col, size)

    def _ensure_regions(self, sources, halo, *, erosion=False):
        old = {_Box(*patch.origin, patch.size): patch for patch in self.patches}
        boxes = list(old)
        # Reserve some space when growing so successive advances of a front
        # do not repeatedly reallocate the same rock just to add a single row.
        reserve = max(16, ceil(48 / self.cell_size))

        def cover(top, left, bottom, right):
            desired = self._square(top, left, bottom, right)
            if any(box.row <= desired.row and box.col <= desired.col
                   and box.row + box.size >= desired.row + desired.size
                   and box.col + box.size >= desired.col + desired.size for box in boxes):
                return
            new = self._square(top - reserve, left - reserve, bottom + reserve, right + reserve)
            # The bounding square of a union can intersect a third region.
            # Repeat until all stored regions have unique ownership of each node.
            i = 0
            while i < len(boxes):
                box = boxes[i]
                if not new.overlaps(box):
                    i += 1
                    continue
                boxes.pop(i)
                new = self._square(min(new.row, box.row), min(new.col, box.col),
                                   max(new.row + new.size, box.row + box.size),
                                   max(new.col + new.size, box.col + box.size))
                i = 0
            boxes.append(new)

        for vent, _ in sources:
            radius = ceil(320 / self.cell_size) + halo
            cover(vent.row - radius, vent.col - radius, vent.row + radius + 1, vent.col + radius + 1)

        for patch in self.patches:
            self._check_cancelled()
            if erosion:
                active = patch.height + patch.lava > 0
            else:
                active = patch.lava > MIN_MOBILE_LAVA_M
                if sources:
                    # An existing basalt path may feed the advancing tip of a
                    # fissure even where there was no liquid in the last frame.
                    active |= (patch.height - patch._initial_seabed - patch._marine_displacement) >= 1.5
            rows = np.flatnonzero(active.any(axis=1))
            if rows.size:
                cols = np.flatnonzero(active.any(axis=0))
                r, c = patch.origin
                cover(r + int(rows[0]) - halo, c + int(cols[0]) - halo,
                      r + int(rows[-1]) + 1 + halo, c + int(cols[-1]) + 1 + halo)

        if set(boxes) == set(old):
            return
        replacement = []
        for box in sorted(boxes):
            if box in old:
                replacement.append(old[box])
                continue
            self._check_cancelled()
            # Includes geography generation and the dense solver's largest
            # simultaneous stencils, while old arrays still exist for copying.
            require_memory(48 * 8 * box.size**2)
            patch = IslandModel(size=box.size, seed=self.seed, domain_width=self.domain_width,
                                cell_size=self.cell_size, origin=(box.row, box.col), cancel=self._cancel_event)
            patch.vents = []
            patch.years = self.years
            base = self.overview
            if np.any(base._marine_displacement):
                # Newly refined offshore nodes inherit past seabed reworking.
                # Interpolate the *change*, retaining the native fine bed shape.
                rows = np.arange(box.row, box.row + box.size)
                cols = np.arange(box.col, box.col + box.size)
                change = self.interpolate_overview(base._marine_displacement, rows, cols)
                patch.height += self.interpolate_overview(base.height - base._initial_seabed, rows, cols)
                patch._marine_displacement += change
                initial_loose = 2.0 + 3.0 * np.exp(base._initial_seabed / 125.0)
                patch._marine_sediment += self.interpolate_overview(base._marine_sediment - initial_loose, rows, cols)
                np.maximum(patch._marine_sediment, 0.0, out=patch._marine_sediment)
            for previous, source in old.items():
                if not box.overlaps(previous):
                    continue
                row, col = previous.row - box.row, previous.col - box.col
                region = np.s_[row:row + previous.size, col:col + previous.size]
                for field in _HISTORY:
                    getattr(patch, field)[region] = getattr(source, field)
                for field in _BUDGETS:
                    setattr(patch, field, getattr(patch, field) + getattr(source, field))
            replacement.append(patch)
        self.patches = replacement

    def _advance_lava(self, hours, sources):
        if self.patches and (sources or any(np.any(p.lava) for p in self.patches)):
            require_memory(max(p.size for p in self.patches)**2 * 8 * 28)
        remaining = hours
        # Each dense substep can advance liquid across one edge. Fissure
        # samples are spaced at half an edge and use four interpolation nodes.
        step = min(1.0, self.cell_size / 320)
        while remaining > 0:
            self._check_cancelled()
            mobile = sources or any(patch.lava.max() > MIN_MOBILE_LAVA_M for patch in self.patches)
            interval = min(remaining, 32 * step) if mobile else remaining
            if mobile:
                self._ensure_regions(sources, halo=2 * ceil(interval / step) + 3)
            for patch in self.patches:
                self._check_cancelled()
                r, c = patch.origin
                local = []
                primary = None
                for vent, rate in sources:
                    if r <= vent.row < r + patch.size and c <= vent.col < c + patch.size:
                        local_vent = Vent(vent.row - r, vent.col - c, vent.intensity, vent.active)
                        local.append((local_vent, rate))
                        if vent is self.vents[0]:
                            primary = local_vent
                # The dense solver identifies the principal source by object
                # identity. A remote secondary vent keeps its smaller aperture.
                patch.vents = [primary] if primary is not None else [self.vents[0]]
                try:
                    patch._advance_lava(interval, local)
                finally:
                    patch.vents = []
            remaining -= interval
        for patch in [self.overview, *self.patches]:
            patch.years = self.years + hours / _HOURS_PER_YEAR

    def advance_repose(self, hours):
        hours = self._nonnegative(hours, "Repose duration")
        if hours:
            self._advance_lava(hours, ())
            self.years += hours / _HOURS_PER_YEAR

    def step_erosion(self, years=500.0, *, advance_clock=True):
        years = self._nonnegative(years, "Erosion duration")
        if not years:
            return
        require_memory(max(p.size for p in [self.overview, *self.patches])**2 * 8 * 42)
        remaining = years
        while remaining > 0:
            self._check_cancelled()
            land = any(np.any(patch.height + patch.lava > 0) for patch in self.patches)
            if land:
                # A mouth fan can spread 150 m per geological substep. Let it
                # occupy new coastal nodes before solving the next river network.
                self._ensure_regions((), halo=ceil(150 / self.cell_size) + 3, erosion=True)
                interval = min(remaining, 1000 * min(1.0, self.cell_size / 100.0))
            else:
                interval = remaining
            self.overview.step_erosion(interval, advance_clock=False)
            for patch in self.patches:
                self._check_cancelled()
                # Offshore sediment can cross this numerical boundary. At a
                # real map edge there is no halo and the stencil stays closed.
                offshore = _OffshoreHalo(self, patch)
                patch.step_erosion(interval, advance_clock=False, _offshore=offshore)
            remaining -= interval
        if advance_clock:
            self.years += years
        for patch in [self.overview, *self.patches]:
            patch.years = self.years
