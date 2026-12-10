"""Versioned checkpoints: JSON state and little-endian float64 grids in a ZIP."""

from dataclasses import asdict, dataclass
import json
from math import inf, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import numpy as np

from .memory import require_memory
from .model import DOMAIN_WIDTH_M, DOMAIN_WIDTHS_M, GRID_CELL_SIZES, MAX_DENSE_GRID_SIZE, IslandModel, Vent
from .regional import OVERVIEW_CELL_SIZE, RegionalIsland
from .volcano import EruptionCycle, EruptionEvent, Pulse


@dataclass(frozen=True)
class CameraState:
    center: tuple[float, float, float]
    distance: float
    elevation: float
    azimuth: float
    fov: float


@dataclass(frozen=True)
class ViewState:
    mode: str = "volcanism"
    eruption_minutes: int = 360
    repose_days: int = 90
    erosion_years: int = 500
    selected_vent: int = 0
    water_visible: bool = True
    height_exaggerated: bool = False
    camera: CameraState | None = None


class _StoredGrid(NamedTuple):
    prefix: str
    side: int
    origin: tuple[int, int]
    state: dict


_VERSION = 2
_GRIDS = (
    "height", "lava", "water_contact", "vegetation", "rivers",
    "_marine_sediment", "_marine_displacement", "_initial_seabed",
    "_tube_potential", "_rainfall", "_fluvial_erodibility",
)
_GEOGRAPHY = (
    "rift_azimuth", "_dominant_flank", "_rift_bend", "_rift_reach",
    "_counter_reach", "_counter_strength", "_splay_offset", "_splay_strength",
    "_spur_azimuth", "_spur_reach", "_wind_x", "_wind_y",
)
_BUDGETS = (
    "years", "coastal_sediment_export_m3", "river_eroded_m3",
    "river_deposited_m3", "river_exported_m3",
)
_CYCLE_NUMBERS = (
    "_hours", "_phase_start", "_phase_end", "_recharge_start", "_weathered_through",
    "_repose_pressure", "_capacity", "_emitted", "_rift_azimuth",
)

# The header includes the complete event log. Bound allocations separately from
# the terrain grids, whose byte counts must match the declared side exactly.
_MAX_HEADER = 16 * 1024**2
_MAX_LOGICAL_SIZE = int(max(DOMAIN_WIDTHS_M) / min(GRID_CELL_SIZES)) + 1
# Disjoint fine regions can cover at most the logical map. Allow room for the
# additional overview, ZIP entries and incompressible numerical data.
_MAX_FILE = len(_GRIDS) * (_MAX_LOGICAL_SIZE**2 + MAX_DENSE_GRID_SIZE**2) * 8 * 1.02 + 4 * _MAX_HEADER
_IO_BLOCK = 1024**2


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Некорректные данные в сохранении острова.")


def _number(value, lower=-inf, upper=inf) -> float:
    _require(type(value) in (int, float) and isfinite(value) and lower <= value <= upper)
    return float(value)


def _integer(value, lower, upper) -> int:
    _require(type(value) is int and lower <= value <= upper)
    return value


def _grid_name(field: str, prefix: str) -> str:
    return f"{prefix}/{field.lstrip('_')}.f64"


def _model_state(model: IslandModel) -> dict:
    return {name.lstrip("_"): getattr(model, name) for name in (*_GEOGRAPHY, *_BUDGETS)}


def _header(cycle: EruptionCycle, settings: ViewState) -> tuple[bytes, list[tuple[str, IslandModel]]]:
    model = cycle.model
    vent_ids = {id(vent): index for index, vent in enumerate(model.vents)}
    fields = {name.lstrip("_"): getattr(cycle, name) for name in _CYCLE_NUMBERS}
    fields.update(
        phase=cycle.phase, episode=cycle.episode, first_land_hours=cycle.first_land_hours,
        pulses=[(p.end_hour, p.scale) for p in cycle._pulses], pulse_index=cycle._pulse_index,
        fracture_at=None if cycle._fracture_at == inf else cycle._fracture_at,
        automatic=[vent_ids[id(v)] for v in cycle._automatic],
        open_automatic=[vent_ids[id(v)] for v in cycle._open_automatic],
        events=[(e.kind, e.hours, e.episode, e.vent) for e in cycle.event_log],
        random=cycle._random.getstate(), supply_random=cycle._supply_random.getstate(),
    )
    header = {
        "format": "volcanic-island", "version": _VERSION,
        "size": model.size, "seed": model.seed, "domain_width": model.domain_width,
        "vents": [(v.row, v.col, v.intensity, v.active) for v in model.vents],
        "cycle": fields, "view": asdict(settings),
    }
    if isinstance(model, RegionalIsland):
        components = [("overview", model.overview)] + [
            (f"patches/{i}", patch) for i, patch in enumerate(model.patches)
        ]
        header.update(layout="regional", cell_size=model.cell_size, years=model.years,
                      regions=[{"origin": part.origin, "size": part.size, "model": _model_state(part)}
                               for _, part in components])
    else:
        _integer(model.size, 5, MAX_DENSE_GRID_SIZE)
        _require(model.origin == (0, 0) and model.cell_size == model.domain_width / (model.size - 1))
        components = [("grids", model)]
        header.update(layout="dense", model=_model_state(model))
    data = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > _MAX_HEADER:
        raise ValueError("История событий превышает размер заголовка формата сохранения.")
    return data, components


def save_game(path: str | Path, cycle: EruptionCycle, settings: ViewState = ViewState()) -> None:
    """Atomically save the supplied complete simulation frame at the exact path."""
    path = Path(path)
    model = cycle.model
    _view_state(asdict(settings), len(model.vents))
    header, components = _header(cycle, settings)
    temporary = None
    try:
        # Keep the temporary file on the destination filesystem for atomic replace.
        with NamedTemporaryFile(dir=path.parent, prefix=".island-", delete=False) as stream:
            temporary = Path(stream.name)
            with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                archive.writestr("metadata.json", header)
                for prefix, part in components:
                    for field in _GRIDS:
                        grid = np.asarray(getattr(part, field), dtype="<f8", order="C")
                        _require(grid.shape == (part.size, part.size))
                        buf = memoryview(grid).cast("B")
                        with archive.open(_grid_name(field, prefix), "w", force_zip64=grid.nbytes >= 2**31) as member:
                            for offset in range(0, grid.nbytes, _IO_BLOCK):
                                member.write(buf[offset:offset + _IO_BLOCK])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _view_state(data: dict, vent_count: int) -> ViewState:
    _require(data["mode"] in ("volcanism", "erosion"))
    _require(type(data["water_visible"]) is bool and type(data["height_exaggerated"]) is bool)
    camera = data["camera"]
    if camera is not None:
        center = tuple(_number(v) for v in camera["center"])
        _require(len(center) == 3)
        camera = CameraState(center, _number(camera["distance"]), _number(camera["elevation"]),
                             _number(camera["azimuth"]), _number(camera["fov"]))
        _require(camera.distance > 0 and 0 < camera.fov < 180)
    return ViewState(
        data["mode"], _integer(data["eruption_minutes"], 1, 2880),
        _integer(data["repose_days"], 1, 3650), _integer(data["erosion_years"], 100, 10_000),
        _integer(data["selected_vent"], 0, vent_count - 1), data["water_visible"],
        data["height_exaggerated"], camera,
    )


def _restore_random(generator, state) -> None:
    version, words, gaussian = state
    _require(version == 3 and len(words) == 625 and any(words[:-1]))
    for word in words[:-1]:
        _integer(word, 0, 2**32 - 1)
    _integer(words[-1], 0, 624)
    if gaussian is not None:
        _number(gaussian)
    generator.setstate((version, tuple(words), gaussian))


def _restore_cycle(model: IslandModel, data: dict) -> EruptionCycle:
    cycle = EruptionCycle(model)
    for name in _CYCLE_NUMBERS:
        lower = -inf if name == "_rift_azimuth" else 0
        setattr(cycle, name, _number(data[name.lstrip("_")], lower))
    cycle.phase = data["phase"]
    _require(cycle.phase in ("repose", "eruption") and cycle._phase_start <= cycle.hours)
    _require(cycle._weathered_through <= cycle.hours and cycle._phase_end > cycle._phase_start)
    _require(all(t + 1 / 60 > t for t in (cycle.hours, cycle._phase_end)))
    _require(cycle._repose_pressure <= 1 and cycle._emitted <= cycle._capacity)
    cycle.episode = _integer(data["episode"], 0, 2**63 - 1)
    first_land = data["first_land_hours"]
    cycle.first_land_hours = None if first_land is None else _number(first_land, 0, cycle.hours)
    threshold = data["fracture_at"]
    cycle._fracture_at = inf if threshold is None else _number(threshold, 0)
    cycle._pulses = [Pulse(_number(end, 0), _number(scale, 0, 1)) for end, scale in data["pulses"]]
    cycle._pulse_index = _integer(data["pulse_index"], 0, max(len(cycle._pulses) - 1, 0))
    if cycle.phase == "eruption":
        _require(cycle._pulses and cycle._capacity > 0 and cycle._emitted <= cycle._fracture_at)
        _require(cycle.hours < cycle._pulses[cycle._pulse_index].end_hour)
        _require(cycle._pulses[-1].end_hour == cycle._phase_end)
        _require(all(a.end_hour < b.end_hour for a, b in zip(cycle._pulses, cycle._pulses[1:])))
    else:
        # Manual geological erosion can continue beyond a scheduled onset.
        _require(cycle._phase_start <= cycle._recharge_start < cycle._phase_end)

    def vent_indices(key):
        indices = [_integer(i, 0, len(model.vents) - 1) for i in data[key]]
        _require(len(set(indices)) == len(indices))
        return indices

    automatic = vent_indices("automatic")
    opened = vent_indices("open_automatic")
    _require(set(opened).issubset(automatic))
    cycle._automatic = [model.vents[i] for i in automatic]
    cycle._open_automatic = [model.vents[i] for i in opened]
    for kind, hours, episode, vent in data["events"]:
        _require(kind in ("onset", "cessation", "vent_opened"))
        _require((vent is not None) == (kind == "vent_opened"))
        if vent is not None:
            row, col = vent
            vent = (_integer(row, 0, model.size - 1), _integer(col, 0, model.size - 1))
        cycle.event_log.append(EruptionEvent(kind, _number(hours, 0, cycle.hours),
                                            _integer(episode, 1, cycle.episode), vent))
    _restore_random(cycle._random, data["random"])
    _restore_random(cycle._supply_random, data["supply_random"])
    return cycle


def _restore_grids(archive: ZipFile, prefix: str, model: IslandModel, data: dict) -> None:
    for field in _GRIDS:
        array = getattr(model, field)
        # Some seeded fields are Fortran-contiguous. Archives use a single,
        # explicit byte order and row order on every platform.
        array = np.ascontiguousarray(array, dtype="<f8")
        buf = memoryview(array).cast("B")
        with archive.open(_grid_name(field, prefix)) as member:
            for offset in range(0, array.nbytes, _IO_BLOCK):
                block = buf[offset:offset + _IO_BLOCK]
                _require(member.readinto(block) == len(block))
        _require(np.isfinite(array).all())
        if field in ("water_contact", "rivers", "vegetation", "_tube_potential"):
            _require(np.min(array) >= 0 and np.max(array) <= 1)
        elif field in ("lava", "_marine_sediment", "_rainfall", "_fluvial_erodibility"):
            _require(np.min(array) >= 0)
        setattr(model, field, array.astype(np.float64, copy=False))
    for field in (*_GEOGRAPHY, *_BUDGETS):
        value = data[field.lstrip("_")]
        setattr(model, field, _number(value, 0 if field in _BUDGETS else -inf))
    _require(model._dominant_flank in (-1, 1))
    model._dominant_flank = int(model._dominant_flank)
    # These lengths determine the number of samples allocated along each
    # fissure. A straight branch can span at most the map's diagonal.
    for reach in (model._rift_reach, model._counter_reach, model._spur_reach):
        _require(0 < reach <= 2 * model.domain_width)
    _require(model._counter_strength >= 0 and model._splay_strength >= 0)


def _restore_vents(model, vents) -> None:
    size = model.size
    model.vents = []
    positions = set()
    for row, col, intensity, active in vents:
        row, col = _integer(row, 0, size - 1), _integer(col, 0, size - 1)
        _require((row, col) not in positions and type(active) is bool)
        model.vents.append(Vent(row, col, _number(intensity, 0), active))
        positions.add((row, col))
    _require(model.vents)


def _check_entry(entry, size: int) -> None:
    _require(entry.file_size == size and not (entry.flag_bits & 1))
    _require(entry.compress_type in (ZIP_STORED, ZIP_DEFLATED))


def _region_specs(regions: list, size: int, width: int) -> list[_StoredGrid]:
    _require(isinstance(regions, list) and regions)
    parts = []
    for i, region in enumerate(regions):
        side = _integer(region["size"], 5, size)
        row, col = (_integer(axis, 0, size - side) for axis in region["origin"])
        if i == 0:
            _require((row, col) == (0, 0) and side == width // OVERVIEW_CELL_SIZE + 1)
        parts.append(_StoredGrid("overview" if i == 0 else f"patches/{i - 1}", side, (row, col), region["model"]))

    # Check boundaries and disjoint ownership before constructing any fine region.
    active = []
    for _, side, (row, col), _ in sorted(parts[1:], key=lambda part: part.origin):
        active = [(end, left, right) for end, left, right in active if end > row]
        _require(all(col >= right or col + side <= left for _, left, right in active))
        active.append((row + side, col, col + side))
    return parts


def _load(archive: ZipFile) -> tuple[EruptionCycle, ViewState]:
    info = archive.getinfo("metadata.json")
    _require(info.file_size <= _MAX_HEADER)
    _check_entry(info, info.file_size)
    header = json.loads(archive.read(info))
    _require(header["format"] == "volcanic-island")
    version = header["version"]
    if type(version) is not int or version not in (1, _VERSION):
        raise ValueError("Эта версия формата сохранения не поддерживается.")
    seed = _integer(header["seed"], 0, inf)
    width = DOMAIN_WIDTH_M if version == 1 else _integer(header["domain_width"], 1, max(DOMAIN_WIDTHS_M))
    _require(width in DOMAIN_WIDTHS_M)
    layout = "dense" if version == 1 else header["layout"]
    _require(layout in ("dense", "regional"))
    if layout == "dense":
        size = _integer(header["size"], 5, MAX_DENSE_GRID_SIZE)
        parts = [_StoredGrid("grids", size, (0, 0), header["model"])]
    else:
        size = _integer(header["size"], 5, _MAX_LOGICAL_SIZE)
        spacing = _number(header["cell_size"], 1, width)
        _require(spacing in GRID_CELL_SIZES and (size - 1) * spacing == width)
        parts = _region_specs(header["regions"], size, width)

    names = ["metadata.json"]
    for prefix, side, _, _ in parts:
        for field in _GRIDS:
            name = _grid_name(field, prefix)
            _check_entry(archive.getinfo(name), side * side * 8)
            names.append(name)
    _require(sorted(archive.namelist()) == sorted(names))
    # Count the physical arrays and index grids, plus temporary arrays for
    # generating the largest region. The logical world side never enters this estimate.
    cells = sum(part.side**2 for part in parts)
    largest = max(part.side**2 for part in parts)
    require_memory(8 * ((len(_GRIDS) + 1) * cells + 24 * largest))

    if layout == "dense":
        model = IslandModel(size=size, seed=seed, domain_width=width)
        _restore_grids(archive, "grids", model, header["model"])
    else:
        model = RegionalIsland(spacing, seed=seed, domain_width=width)
        _restore_grids(archive, "overview", model.overview, parts[0].state)
        for prefix, side, origin, state in parts[1:]:
            part = IslandModel(size=side, seed=seed, domain_width=width, cell_size=spacing, origin=origin)
            _restore_grids(archive, prefix, part, state)
            part.vents = []
            model.patches.append(part)
        model.years = _number(header["years"], 0)
    _restore_vents(model, header["vents"])
    return _restore_cycle(model, header["cycle"]), _view_state(header["view"], len(model.vents))


def load_game(path: str | Path) -> tuple[EruptionCycle, ViewState]:
    """Read and validate a checkpoint into fresh objects before publishing it."""
    with open(path, "rb") as stream:
        _require(os.fstat(stream.fileno()).st_size <= _MAX_FILE)
        try:
            with ZipFile(stream) as archive:
                return _load(archive)
        except (BadZipFile, KeyError, TypeError, IndexError, EOFError, UnicodeError,
                OverflowError, RecursionError, NotImplementedError, RuntimeError,
                json.JSONDecodeError, zlib.error) as error:
            raise ValueError("Файл повреждён или не содержит сохранение острова.") from error
