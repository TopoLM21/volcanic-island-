"""Versioned checkpoints: JSON state and little-endian float64 grids in a ZIP."""

from dataclasses import asdict, dataclass
import json
from math import inf, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import numpy as np

from .model import DOMAIN_WIDTH_M, GRID_CELL_SIZES, IslandModel, Vent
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


_VERSION = 1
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
_MAX_SIZE = DOMAIN_WIDTH_M // min(GRID_CELL_SIZES) + 1
_MAX_FILE = len(_GRIDS) * _MAX_SIZE**2 * 8 + _MAX_HEADER + 1024**2


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Некорректные данные в сохранении острова.")


def _number(value, lower=-inf, upper=inf) -> float:
    _require(type(value) in (int, float) and isfinite(value) and lower <= value <= upper)
    return float(value)


def _integer(value, lower, upper) -> int:
    _require(type(value) is int and lower <= value <= upper)
    return value


def _grid_name(field: str) -> str:
    return f"grids/{field.lstrip('_')}.f64"


def _header(cycle: EruptionCycle, settings: ViewState) -> bytes:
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
        "size": model.size, "seed": model.seed,
        "model": {name.lstrip("_"): getattr(model, name) for name in (*_GEOGRAPHY, *_BUDGETS)},
        "vents": [(v.row, v.col, v.intensity, v.active) for v in model.vents],
        "cycle": fields, "view": asdict(settings),
    }
    data = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > _MAX_HEADER:
        raise ValueError("История событий превышает размер заголовка формата сохранения.")
    return data


def save_game(path: str | Path, cycle: EruptionCycle, settings: ViewState = ViewState()) -> None:
    """Atomically save the supplied complete simulation frame at the exact path."""
    path = Path(path)
    model = cycle.model
    _integer(model.size, 5, _MAX_SIZE)
    _view_state(asdict(settings), len(model.vents))
    header = _header(cycle, settings)
    temporary = None
    try:
        # Keep the temporary file on the destination filesystem for atomic replace.
        with NamedTemporaryFile(dir=path.parent, prefix=".island-", delete=False) as stream:
            temporary = Path(stream.name)
            with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                archive.writestr("metadata.json", header)
                for field in _GRIDS:
                    grid = np.asarray(getattr(model, field), dtype="<f8", order="C")
                    _require(grid.shape == (model.size, model.size))
                    archive.writestr(_grid_name(field), memoryview(grid).cast("B"))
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


def _load(archive: ZipFile) -> tuple[EruptionCycle, ViewState]:
    names = ["metadata.json", *(_grid_name(field) for field in _GRIDS)]
    info = archive.getinfo("metadata.json")
    _require(info.file_size <= _MAX_HEADER)
    _require(not (info.flag_bits & 1) and info.compress_type in (ZIP_STORED, ZIP_DEFLATED))
    header = json.loads(archive.read(info))
    _require(header["format"] == "volcanic-island")
    if type(header["version"]) is not int or header["version"] != _VERSION:
        raise ValueError("Эта версия формата сохранения не поддерживается.")
    _require(sorted(archive.namelist()) == sorted(names))
    size = _integer(header["size"], 5, _MAX_SIZE)
    for name in names:
        entry = archive.getinfo(name)
        _require(not (entry.flag_bits & 1) and entry.compress_type in (ZIP_STORED, ZIP_DEFLATED))
        if name != "metadata.json":
            _require(entry.file_size == size * size * 8)

    model = IslandModel(size=size, seed=_integer(header["seed"], 0, inf))
    for field in _GRIDS:
        array = np.frombuffer(archive.read(_grid_name(field)), dtype="<f8").reshape(size, size)
        _require(np.isfinite(array).all())
        if field in ("water_contact", "rivers", "vegetation", "_tube_potential"):
            _require(np.min(array) >= 0 and np.max(array) <= 1)
        elif field in ("lava", "_marine_sediment", "_rainfall", "_fluvial_erodibility"):
            _require(np.min(array) >= 0)
        setattr(model, field, array.astype(np.float64, copy=True))
    for field in (*_GEOGRAPHY, *_BUDGETS):
        value = header["model"][field.lstrip("_")]
        setattr(model, field, _number(value, 0 if field in _BUDGETS else -inf))
    _require(model._dominant_flank in (-1, 1))
    model._dominant_flank = int(model._dominant_flank)
    # These lengths determine the number of samples allocated along each
    # fissure. A straight branch can span at most the map's diagonal.
    for reach in (model._rift_reach, model._counter_reach, model._spur_reach):
        _require(0 < reach <= 2 * DOMAIN_WIDTH_M)
    _require(model._counter_strength >= 0 and model._splay_strength >= 0)
    model.vents = []
    positions = set()
    for row, col, intensity, active in header["vents"]:
        row, col = _integer(row, 0, size - 1), _integer(col, 0, size - 1)
        _require((row, col) not in positions and type(active) is bool)
        model.vents.append(Vent(row, col, _number(intensity, 0), active))
        positions.add((row, col))
    _require(model.vents)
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
