import argparse
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from secrets import randbelow
from threading import Event

from PySide6.QtCore import QLocale, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPalette, QShortcut, QVector3D
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .model import DEFAULT_CELL_SIZE, DOMAIN_WIDTH_M, DOMAIN_WIDTHS_M, GRID_CELL_SIZES, MAX_DENSE_GRID_SIZE, IslandModel
from .persistence import CameraState, ViewState, load_game, save_game
from .regional import RegionalIsland
from .view import TerrainView
from .volcano import EruptionCycle


MAX_SEED = 2**31 - 1  # Largest seed accepted by Qt's integer input.


@dataclass
class _PendingStep:
    future: Future
    cancel: Event
    operation: Callable
    args: tuple


@dataclass
class _FileJob:
    future: Future
    path: Path
    loading: bool
    scenario_id: int


def _run_step(cycle, cancel, operation, args):
    # Small controls and the RNG are already private. Copy writable arrays on
    # the worker so a fine grid never has to be duplicated by the GUI thread.
    with cycle.model.background_step(cancel):
        operation(cycle, *args)
    return cycle


class IslandWindow(QMainWindow):
    def __init__(
        self, seed: int | None = None, cell_size: float = DEFAULT_CELL_SIZE, domain_width: int = DOMAIN_WIDTH_M,
    ) -> None:
        super().__init__()
        self._load_scenario(randbelow(1_000_000) if seed is None else seed, cell_size, domain_width)
        self.volcanism = True
        self.locale = QLocale("ru_RU")
        self.placing: str | None = None
        self.setWindowTitle("Вулканический остров")
        self.resize(1180, 740)
        self.setMinimumSize(900, 600)

        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="island")
        self._pending: _PendingStep | None = None
        self._completion = QTimer(self, interval=20)
        self._completion.timeout.connect(self._publish_step)
        self._file_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="island-file")
        self._file_job: _FileJob | None = None
        self._file_timer = QTimer(self, interval=50)
        self._file_timer.timeout.connect(self._finish_file)
        self._scenario_id = 0
        self._save_path: Path | None = None
        self._file_directory = Path.home()
        file_menu = self.menuBar().addMenu("&Файл")
        self.load_action = file_menu.addAction("Загрузить…", self._choose_load)
        self.load_action.setShortcut(QKeySequence.StandardKey.Open)
        self.save_action = file_menu.addAction("Сохранить", self._save)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_as_action = file_menu.addAction("Сохранить как…", self._choose_save_as)
        self.save_as_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.view = TerrainView()
        self.view.cell_selected.connect(self._place_vent)
        self.timer = QTimer(self, interval=125)
        self.timer.timeout.connect(self._advance)
        QApplication.instance().aboutToQuit.connect(self._stop_worker)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(14)
        root.addLayout(self._build_header())
        workspace = QHBoxLayout()
        workspace.setSpacing(14)
        workspace.addWidget(self._build_sidebar())
        workspace.addWidget(self._build_viewport(), 1)
        root.addLayout(workspace, 1)
        self.setCentralWidget(central)

        self.cancel_placement = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.cancel_placement.activated.connect(lambda: self._set_placement(None))
        self._set_placement(None)
        self._select_vent(0)
        self._render(terrain_changed=True)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        title = QVBoxLayout()
        title.setSpacing(0)
        title.addWidget(QLabel("Вулканический остров", objectName="title"))
        self.scenario_button = QPushButton(self._scenario_caption(), objectName="scenario")
        self.scenario_button.setToolTip("Выбрать сценарий, размер карты и шаг сетки")
        self.scenario_button.clicked.connect(self._choose_scenario)
        title.addWidget(self.scenario_button, alignment=Qt.AlignmentFlag.AlignLeft)
        header.addLayout(title)
        header.addStretch()
        self.age_value = self._add_metric(header, "Прошло времени")
        self.area_value = self._add_metric(header, "Площадь суши")
        self.height_value = self._add_metric(header, "Высшая точка")
        return header

    def _scenario_caption(self) -> str:
        km = self.model.domain_width / 1000
        metres = self.locale.toString(float(self.model.cell_size), 'g', 6)
        return f"Сценарий {self.seed}  ·  {km:g} × {km:g} км  ·  Сетка {metres} м…"

    def _load_scenario(self, seed: int, cell_size: float, domain_width: int) -> None:
        model = IslandModel.from_cell_size(cell_size, seed=seed, domain_width=domain_width)
        cycle = EruptionCycle(model)
        self.seed, self.model, self.cycle = seed, model, cycle

    def _choose_scenario(self) -> None:
        running = self.timer.isActive()
        scenario_id = self._scenario_id
        self.timer.stop()
        dialog = QDialog(self)
        dialog.setWindowTitle("Новый остров")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        seed_row = QHBoxLayout()
        seed = QSpinBox()
        seed.setAccessibleName("Номер сценария")
        seed.setRange(0, MAX_SEED)
        seed.setValue(min(self.seed, MAX_SEED))
        seed_row.addWidget(seed, 1)
        shuffle = QPushButton("Случайный номер")

        def randomize_seed():
            suggested = randbelow(1_000_000)
            seed.setValue((suggested + 1) % 1_000_000 if suggested == seed.value() else suggested)

        shuffle.clicked.connect(randomize_seed)
        seed_row.addWidget(shuffle)
        form.addRow("Номер сценария", seed_row)
        map_size = QComboBox()
        map_size.setAccessibleName("Размер карты")
        for width in DOMAIN_WIDTHS_M:
            km = width // 1000
            map_size.addItem(f"{km} × {km} км ({km * km} км²)", width)
        map_size.setCurrentIndex(map_size.findData(self.model.domain_width))
        form.addRow("Размер карты", map_size)
        spacing = QComboBox()
        for metres in GRID_CELL_SIZES:
            spacing.addItem(f"{self.locale.toString(float(metres), 'g', 6)} м", metres)
        current_spacing = self.model.cell_size if self.model.cell_size in GRID_CELL_SIZES else DEFAULT_CELL_SIZE
        spacing.setCurrentIndex(GRID_CELL_SIZES.index(current_spacing))
        spacing.setAccessibleName("Шаг сетки")
        form.addRow("Шаг сетки", spacing)
        layout.addLayout(form)
        grid_info = QLabel(wordWrap=True)
        grid_info.setMinimumWidth(320)
        grid_info.setAccessibleName("Детализация расчёта")

        def describe_grid():
            nodes = round(map_size.currentData() / spacing.currentData()) + 1
            if nodes > MAX_DENSE_GRID_SIZE:
                grid_info.setText(f"Лава и эрозия острова рассчитываются с шагом {spacing.currentText()}. "
                                  "Осадки на удалённом морском дне перемещаются с шагом 50 м.")
            else:
                grid_info.setText(f"Шаг расчёта на всей карте — {spacing.currentText()}.")

        map_size.currentIndexChanged.connect(describe_grid)
        spacing.currentIndexChanged.connect(describe_grid)
        describe_grid()
        layout.addWidget(grid_info)
        layout.addWidget(QLabel("Новый остров начнёт расти с морского дна.", wordWrap=True))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Создать остров")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        accepted = dialog.exec()
        chosen_seed, chosen_width, chosen_spacing = seed.value(), map_size.currentData(), spacing.currentData()
        dialog.deleteLater()
        if not accepted:
            if running and scenario_id == self._scenario_id:
                self.timer.start()
            self._update_playback()
            return

        settings = ViewState(water_visible=self.ocean_visible.isChecked(),
                             height_exaggerated=self.exaggerate_height.isChecked())
        model = IslandModel.from_cell_size(chosen_spacing, seed=chosen_seed, domain_width=chosen_width)
        self._replace_simulation(EruptionCycle(model), settings, None)

    def _replace_simulation(self, cycle: EruptionCycle, settings: ViewState, path: Path | None) -> None:
        self.timer.stop()
        self._cancel_step()
        self._scenario_id += 1
        self._save_path = path
        self.cycle, self.model, self.seed = cycle, cycle.model, cycle.model.seed
        self.scenario_button.setText(self._scenario_caption())
        self._update_playback()
        hours, minutes = divmod(settings.eruption_minutes, 60)
        self.eruption_hours.setValue(hours)
        self.eruption_minutes.setValue(minutes)
        self.repose_days.setValue(settings.repose_days)
        self.erosion_years.setValue(settings.erosion_years)
        self.ocean_visible.setChecked(settings.water_visible)
        with QSignalBlocker(self.exaggerate_height):
            self.exaggerate_height.setChecked(settings.height_exaggerated)
        with QSignalBlocker(self.vent_choice):
            self.vent_choice.clear()
            self.vent_choice.addItem("Основной источник")
            self._sync_vents()
            self.vent_choice.setCurrentIndex(settings.selected_vent)
        mode_id = 0 if settings.mode == "volcanism" else 1
        self.modes.button(mode_id).setChecked(True)
        self._change_mode(mode_id)
        self._select_vent(settings.selected_vent)
        self._render(terrain_changed=True)
        camera = settings.camera
        if camera is None:
            self.view.reset_camera()
        else:
            self.view.opts["fov"] = camera.fov
            self.view.setCameraPosition(pos=QVector3D(*camera.center), distance=camera.distance,
                                        elevation=camera.elevation, azimuth=camera.azimuth)

    def _view_state(self) -> ViewState:
        view = self.view.opts
        center = view["center"]
        camera = CameraState(center=(center.x(), center.y(), center.z()), distance=view["distance"],
                             elevation=view["elevation"], azimuth=view["azimuth"], fov=view["fov"])
        return ViewState(mode="volcanism" if self.volcanism else "erosion",
                         eruption_minutes=self.eruption_hours.value() * 60 + self.eruption_minutes.value(),
                         repose_days=self.repose_days.value(), erosion_years=self.erosion_years.value(),
                         selected_vent=self.vent_choice.currentIndex(), water_visible=self.ocean_visible.isChecked(),
                         height_exaggerated=self.exaggerate_height.isChecked(), camera=camera)

    def _save(self) -> None:
        if self._save_path is None:
            self._choose_save_as()
        else:
            self._save_to(self._save_path)

    def _choose_save_as(self) -> None:
        # Capture the frame at the command, even if playback continues inside the file chooser.
        snapshot = self._snapshot(), self._view_state()
        suggested = self._save_path or self._file_directory / f"Остров-{self.seed}.island"
        dialog = QFileDialog(self, "Сохранить остров", str(suggested), "Сохранения островов (*.island)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("island")
        if dialog.exec():
            self._save_to(Path(dialog.selectedFiles()[0]), snapshot)
        dialog.deleteLater()

    def _choose_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить остров", str(self._file_directory), "Сохранения островов (*.island);;Все файлы (*)"
        )
        if path:
            self._load_from(Path(path))

    def _save_to(self, path: Path, snapshot=None) -> None:
        cycle, settings = snapshot if snapshot is not None else (self._snapshot(), self._view_state())
        self._start_file(path, self._file_worker.submit(save_game, path, cycle, settings), loading=False)

    def _load_from(self, path: Path) -> None:
        self._start_file(path, self._file_worker.submit(load_game, path), loading=True)

    def _start_file(self, path: Path, future: Future, *, loading: bool) -> None:
        self._file_job = _FileJob(future, path, loading, self._scenario_id)
        self._file_directory = path.parent
        for action in (self.load_action, self.save_action, self.save_as_action):
            action.setEnabled(False)
        self.hint.setText("Загрузка острова…" if loading else "Сохранение острова…")
        self._file_timer.start()

    def _finish_file(self) -> None:
        job = self._file_job
        if job is None or not job.future.done():
            return
        self._file_timer.stop()
        self._file_job = None
        for action in (self.load_action, self.save_action, self.save_as_action):
            action.setEnabled(True)
        current_scenario = job.scenario_id == self._scenario_id
        if job.loading and not current_scenario:
            return  # A newer scenario selected while this file was in flight takes precedence.
        try:
            result = job.future.result()
        except Exception as exc:
            action = "загрузить" if job.loading else "сохранить"
            self.hint.setText(f"Не удалось {action} остров. {exc}")
            return
        if job.loading:
            self._replace_simulation(*result, job.path)
        elif current_scenario:
            self._save_path = job.path
        action = "Загружен" if job.loading else "Сохранён"
        self.hint.setText(f"{action} файл {job.path.name}")

    @staticmethod
    def _add_metric(parent: QHBoxLayout, caption: str) -> QLabel:
        metric = QFrame(objectName="metric")
        layout = QVBoxLayout(metric)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(2)
        layout.addWidget(QLabel(caption, objectName="muted"))
        value = QLabel(objectName="value")
        layout.addWidget(value)
        parent.addWidget(metric)
        return value

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame(objectName="panel")
        sidebar.setFixedWidth(246)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(15, 16, 15, 16)
        layout.setSpacing(5)
        layout.addWidget(QLabel("Режим", objectName="section"))

        mode_row = QHBoxLayout()
        self.modes = QButtonGroup(self)
        for index, name in enumerate(("Вулканизм", "Эрозия")):
            mode = QPushButton(name, checkable=True, checked=index == 0)
            self.modes.addButton(mode, index)
            mode_row.addWidget(mode)
        self.modes.idClicked.connect(self._change_mode)
        layout.addLayout(mode_row)

        self.step_size = QStackedWidget()
        self.eruption_minutes = QSpinBox()
        self.eruption_minutes.setRange(0, 59)
        self.eruption_minutes.setSuffix(" мин")
        self.eruption_minutes.setAccessibleName("Минуты шага извержения")
        self.eruption_hours = self._add_step_control("Шаг извержения", 0, 48, 6, 1, self.eruption_minutes)
        self.eruption_hours.setSuffix(" ч")
        self.eruption_hours.setAccessibleName("Часы шага извержения")
        self.eruption_hours.valueChanged.connect(self._limit_eruption_minutes)
        self.repose_days = self._add_step_control("Шаг покоя, суток", 1, 3650, 90, 1)
        self.erosion_years = self._add_step_control("Шаг эрозии, лет", 100, 10_000, 500, 100)
        self.step_size.setFixedHeight(self.step_size.sizeHint().height())
        layout.addWidget(self.step_size)

        time_row = QHBoxLayout()
        self.run_button = QPushButton("Старт", objectName="primary")
        self.run_button.clicked.connect(self._toggle_running)
        self.step_button = QPushButton("Один шаг")
        self.step_button.clicked.connect(self._advance)
        time_row.addWidget(self.run_button, 1)
        time_row.addWidget(self.step_button, 1)
        layout.addLayout(time_row)

        layout.addSpacing(14)
        layout.addWidget(QLabel("Источники лавы", objectName="section"))
        self.vent_choice = QComboBox()
        self.vent_choice.addItem("Основной источник")
        self.vent_choice.setAccessibleName("Выбранный источник лавы")
        self.vent_choice.currentIndexChanged.connect(self._select_vent)
        layout.addWidget(self.vent_choice)

        self.rate = QSpinBox()
        self.rate.setRange(0, 3000)
        self.rate.setSingleStep(10)
        self.rate.setGroupSeparatorShown(True)
        self.rate.setKeyboardTracking(False)
        self.rate.valueChanged.connect(self._set_vent_rate)
        rate_label = QLabel("Пиковый расход, м³/с", objectName="muted")
        rate_label.setBuddy(self.rate)
        self.rate.setAccessibleName(rate_label.text())
        layout.addWidget(rate_label)
        layout.addWidget(self.rate)
        self.flow_label = QLabel(objectName="muted")
        layout.addWidget(self.flow_label)

        self.vent_active = QCheckBox("Источник включён")
        self.vent_active.toggled.connect(self._set_vent_active)
        layout.addWidget(self.vent_active)
        self.add_button = QPushButton("Новый источник", checkable=True)
        self.move_button = QPushButton("Переместить источник", checkable=True)
        self.add_button.clicked.connect(lambda enabled: self._set_placement("add" if enabled else None))
        self.move_button.clicked.connect(lambda enabled: self._set_placement("move" if enabled else None))
        layout.addWidget(self.add_button)
        layout.addWidget(self.move_button)
        layout.addStretch()

        self.hint = QLabel(objectName="hint", wordWrap=True)
        self.hint.setMinimumHeight(36)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(self.hint)
        return sidebar

    def _limit_eruption_minutes(self, hours: int) -> None:
        self.eruption_minutes.setRange(1 if hours == 0 else 0, 0 if hours == 48 else 59)

    def _eruption_step_hours(self) -> float:
        return self.eruption_hours.value() + self.eruption_minutes.value() / 60

    def _add_step_control(
        self, caption: str, minimum: int, maximum: int, initial: int, increment: int, minutes: QSpinBox | None = None
    ) -> QSpinBox:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        label = QLabel(caption, objectName="muted")
        control = QSpinBox()
        control.setRange(minimum, maximum)
        control.setSingleStep(increment)
        control.setValue(initial)
        control.setGroupSeparatorShown(True)
        control.setAccessibleName(caption)
        label.setBuddy(control)
        layout.addWidget(label)
        row = QHBoxLayout()
        row.addWidget(control, 1)
        if minutes is not None:
            row.addWidget(minutes, 1)
        layout.addLayout(row)
        self.step_size.addWidget(page)
        return control

    def _build_viewport(self) -> QWidget:
        viewport = QFrame(objectName="panel")
        layout = QVBoxLayout(viewport)
        layout.setContentsMargins(1, 1, 1, 9)
        layout.setSpacing(8)
        phase_row = QHBoxLayout()
        phase_row.setContentsMargins(14, 9, 10, 0)
        self.phase_label = QLabel(objectName="section")
        self.phase_clock = QLabel(objectName="muted", wordWrap=True)
        phase_row.addWidget(self.phase_label)
        phase_row.addWidget(self.phase_clock, 1)
        self.skip_phase = QPushButton()
        self.skip_phase.clicked.connect(self._advance_to_boundary)
        phase_row.addWidget(self.skip_phase)
        layout.addLayout(phase_row)
        layout.addWidget(self.view, 1)
        scene_tools = QHBoxLayout()
        scene_tools.setContentsMargins(14, 0, 10, 0)
        self.land_event = QLabel(objectName="muted", wordWrap=True)
        scene_tools.addWidget(self.land_event, 1)
        self.ocean_visible = QCheckBox("Поверхность воды", checked=True)
        self.ocean_visible.setToolTip("Скрыть или показать воду над рельефом дна")
        self.ocean_visible.toggled.connect(self.view.set_ocean_visible)
        scene_tools.addWidget(self.ocean_visible)
        self.exaggerate_height = QCheckBox("Высота ×3")
        self.exaggerate_height.setToolTip("Увеличить вертикальный масштаб для просмотра мелких форм рельефа")
        self.exaggerate_height.toggled.connect(lambda: self._render(terrain_changed=True))
        scene_tools.addWidget(self.exaggerate_height)
        layout.addLayout(scene_tools)
        footer = QHBoxLayout()
        footer.setContentsMargins(14, 0, 10, 0)
        footer.setSpacing(8)
        for caption, color in (
            ("Океан", "#33758d"),
            ("Порода", "#978575"),
            ("Лава", "#fc792e"),
            ("Русла", "#70b3d5"),
            ("Зелень", "#74a35a"),
        ):
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {color};")
            footer.addWidget(dot)
            footer.addWidget(QLabel(caption, objectName="muted"))
            footer.addSpacing(4)
        footer.addStretch()
        focus = QPushButton("К жерлу")
        focus.setToolTip("Приблизить выбранный источник")
        focus.clicked.connect(self._focus_vent)
        footer.addWidget(focus)
        camera = QPushButton("Общий вид")
        camera.setToolTip("Вернуть исходный ракурс")
        camera.clicked.connect(self.view.reset_camera)
        footer.addWidget(camera)
        layout.addLayout(footer)
        return viewport

    def _change_mode(self, index: int) -> None:
        if self.volcanism != (index == 0):
            self._cancel_step()
        self.volcanism = index == 0
        self.add_button.setEnabled(self.volcanism)
        self.move_button.setEnabled(self.volcanism)
        self._set_placement(None)
        self._render()

    def _focus_vent(self) -> None:
        vent = self.model.vents[self.vent_choice.currentIndex()]
        self.view.focus_cell(vent.row, vent.col)

    def _update_playback(self) -> None:
        active = self.timer.isActive() or self._pending is not None
        self.run_button.setText("Пауза" if active else "Старт")
        self.step_button.setEnabled(not active)

    def _toggle_running(self) -> None:
        if self.timer.isActive() or self._pending is not None:
            self.timer.stop()
            self._cancel_step()
        else:
            self.timer.start()
        self._update_playback()

    def _advance(self) -> None:
        if self._pending is not None:
            return  # Playback ticks must never build a backlog.
        if self.volcanism:
            if self.cycle.phase == "eruption":
                hours = self._eruption_step_hours()
            else:
                hours = self.repose_days.value() * 24
            self._calculate(EruptionCycle.advance, min(hours, self.cycle.hours_to_next_phase))
        else:
            self._calculate(EruptionCycle.advance_erosion, self.erosion_years.value())

    def _advance_to_boundary(self) -> None:
        if self._pending is not None and self._pending.operation is EruptionCycle.advance_to_next_phase:
            return
        self._cancel_step()
        self._calculate(EruptionCycle.advance_to_next_phase)

    def _calculate(self, operation, *args) -> None:
        # Keep the published frame available for picking, camera and controls.
        # The worker takes ownership of its own terrain before writing to it.
        snapshot = self._snapshot()
        cancel = Event()
        future = self._worker.submit(_run_step, snapshot, cancel, operation, args)
        self._pending = _PendingStep(future, cancel, operation, args)
        self._completion.start()
        self._update_playback()

    def _snapshot(self) -> EruptionCycle:
        # Completed arrays stay read-only. Vents, clock and random generators
        # get private copies for saving or advancing from the published frame.
        arrays = {id(a): a for a in self.model.snapshot_arrays()}
        return deepcopy(self.cycle, arrays)

    def _cancel_step(self) -> None:
        if self._pending is not None:
            self._pending.cancel.set()
            self._pending.future.cancel()
            self._pending = None
            self._completion.stop()
            self._update_playback()

    def _vents_changed(self, *, placed: bool = False) -> None:
        # A user edit during a step takes effect from the displayed state.
        # The superseded worker cannot overwrite the new source or its rate.
        pending = self._pending
        if pending is not None:
            self._cancel_step()
            self._calculate(pending.operation, *pending.args)
        # A new location on the finest map needs a locally detailed mesh
        # immediately, including when the user places a vent while paused.
        self._render(terrain_changed=placed and self.model.cell_size < 25)

    def _publish_step(self) -> None:
        pending = self._pending
        if pending is None or not pending.future.done():
            return
        self._pending = None
        self._completion.stop()
        try:
            cycle = pending.future.result()
        except Exception as exc:
            self.timer.stop()
            self.hint.setText(f"Ошибка расчёта: {exc}")
        else:
            self.cycle, self.model = cycle, cycle.model
            self._render(terrain_changed=True)
        self._update_playback()

    def _stop_worker(self) -> None:
        self.timer.stop()
        self._cancel_step()
        self._worker.shutdown(wait=False, cancel_futures=True)
        self._file_timer.stop()
        self._file_worker.shutdown(wait=False)

    def closeEvent(self, event) -> None:
        self._stop_worker()
        super().closeEvent(event)

    def _select_vent(self, index: int) -> None:
        vent = self.model.vents[index]
        was_blocked = self.rate.blockSignals(True)
        self.rate.setValue(round(vent.intensity))
        self.rate.blockSignals(was_blocked)
        was_blocked = self.vent_active.blockSignals(True)
        self.vent_active.setChecked(vent.active)
        self.vent_active.blockSignals(was_blocked)
        self._render()

    def _set_vent_rate(self, rate: int) -> None:
        self.model.vents[self.vent_choice.currentIndex()].intensity = rate
        self._vents_changed()

    def _set_vent_active(self, active: bool) -> None:
        self.model.vents[self.vent_choice.currentIndex()].active = active
        self._vents_changed()

    def _set_placement(self, action: str | None) -> None:
        self.placing = action
        self.add_button.setChecked(action == "add")
        self.move_button.setChecked(action == "move")
        self.view.set_placement_enabled(action is not None)
        hints = {
            "add": "Щёлкните по карте, чтобы добавить источник. Esc отменяет выбор.",
            "move": "Щёлкните по карте, чтобы переместить выбранный источник. Esc отменяет выбор.",
            None: "Поворот мышью · масштаб колёсиком",
        }
        self.hint.setText(hints[action])

    def _place_vent(self, row: int, col: int) -> None:
        if self.placing is None:
            return
        selected = self.vent_choice.currentIndex()
        for index, vent in enumerate(self.model.vents):
            if (vent.row, vent.col) == (row, col):
                if self.placing == "add" or index == selected:
                    self.vent_choice.setCurrentIndex(index)
                    self._set_placement(None)
                else:
                    self.hint.setText("В этой точке уже есть источник. Выберите другую точку.")
                return

        if self.placing == "add":
            self.model.add_vent(row, col)
            index = len(self.model.vents) - 1
            self._sync_vents()
            self.vent_choice.setCurrentIndex(index)
        else:
            self.model.move_vent(self.model.vents[selected], row, col)
        self._set_placement(None)
        self._vents_changed(placed=True)

    def _sync_vents(self) -> None:
        for index in range(self.vent_choice.count(), len(self.model.vents)):
            vent = self.model.vents[index]
            name = "Боковое жерло" if self.cycle.is_automatic(vent) else "Источник"
            self.vent_choice.addItem(f"{name} {index + 1}")

    def _time_text(self, hours: float, *, show_minutes: bool = False) -> str:
        if hours < 48 or show_minutes:
            whole_hours, minutes = divmod(round(hours * 60), 60)
            if not whole_hours:
                return "<1 мин" if hours > 0 and not minutes else f"{minutes} мин"
            return f"{whole_hours} ч {minutes} мин" if minutes else f"{whole_hours} ч"
        if hours < 365.25 * 24:
            value, unit = hours / 24, "сут."
        else:
            value, unit = hours / (365.25 * 24), "г."
        precision = int(value < 100 and abs(round(value) - value) > 0.05)
        return f"{self.locale.toString(value, 'f', precision)} {unit}"

    def _show_activity(self) -> None:
        cycle = self.cycle
        self.skip_phase.setVisible(self.volcanism)
        if self.volcanism:
            active = cycle.phase == "eruption"
            if active:
                label = f"Извержение № {cycle.episode}"
            elif cycle.is_dormant:
                label = "Длительный покой"
            elif cycle.episode:
                label = "Вулканический покой"
            else:
                label = "До первого извержения"
            self.phase_label.setText(label)
            clock = (
                f"Идёт {self._time_text(cycle.phase_hours, show_minutes=True)}" if active
                else f"До извержения {self._time_text(cycle.hours_to_next_phase)}"
            )
            self.phase_clock.setText(f"{clock}  ·  Давление {cycle.pressure:.0%}")
            self.phase_clock.setToolTip("Давление в магматической камере относительно порога извержения")
            self.skip_phase.setText("К концу извержения" if active else "К началу извержения")
            self.step_size.setCurrentIndex(0 if active else 1)
        else:
            self.phase_label.setText("Геологическая эрозия")
            model = self.model
            eroded = self.locale.toString(model.river_eroded_m3, "f", 0)
            deposited = self.locale.toString(model.river_deposited_m3, "f", 0)
            exported = self.locale.toString(model.river_exported_m3, "f", 0)
            self.phase_clock.setText(f"Размыто ручьями {eroded} м³")
            self.phase_clock.setToolTip(
                f"За всё время ручьями размыто {eroded} м³.\n"
                f"Отложено в долинах и устьях {deposited} м³.\n"
                f"Унесено в открытое море или за край карты {exported} м³."
            )
            self.step_size.setCurrentIndex(2)
        rates = cycle.effective_flows
        flow = rates[self.vent_choice.currentIndex()] if self.volcanism else 0.0
        self.flow_label.setText(f"Текущий расход   {self.locale.toString(float(flow), 'f', 1)} м³/с")

    def _render(self, *, terrain_changed: bool = False) -> None:
        model = self.model
        self._sync_vents()
        vents = [(vent.row, vent.col) for vent in model.vents]
        selected = self.vent_choice.currentIndex()
        flows = self.cycle.effective_flows if self.volcanism else [0.0] * len(vents)
        if terrain_changed:
            exaggeration = 3.0 if self.exaggerate_height.isChecked() else 1.0
            if isinstance(model, RegionalIsland):
                self.view.set_world(model, vents, selected_vent=selected, vent_flows=flows,
                                    vertical_exaggeration=exaggeration)
            else:
                self.view.set_terrain(
                    model.height, model.vegetation, model.lava, model.rivers, vents,
                    cell_size=model.cell_size, selected_vent=selected, water_contact=model.water_contact,
                    basalt_thickness=model.basalt_thickness, vent_flows=flows, vertical_exaggeration=exaggeration,
                )
            self.area_value.setText(f"{self.locale.toString(model.land_area_km2(), 'f', 2)} км²")
            self.height_value.setText(f"{self.locale.toString(model.max_height(), 'f', 1)} м")
        else:
            self.view.set_vent_markers(vents, selected, flows)
        self.age_value.setText(self._time_text(model.years * 365.25 * 24))
        birth = self.cycle.first_land_hours
        history = (
            "Подводная стадия" if birth is None
            else f"Первая суша появилась через {self._time_text(birth)} от начала"
        )
        last_vent = next((e for e in reversed(self.cycle.event_log) if e.kind == "vent_opened"), None)
        if last_vent:
            history += f"  ·  Боковое жерло открылось на отметке {self._time_text(last_vent.hours)}"
        self.land_event.setText(history)
        self._show_activity()


def _cell_spacing(text: str) -> float:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        raise argparse.ArgumentTypeError("введите шаг сетки в метрах") from None


def main() -> int:
    parser = argparse.ArgumentParser(description="Симулятор вулканического острова")
    parser.add_argument("--seed", type=int, metavar="N", help="номер сценария для повторного запуска")
    parser.add_argument(
        "--map-size-km", type=int, choices=tuple(width // 1000 for width in DOMAIN_WIDTHS_M),
        default=DOMAIN_WIDTH_M // 1000, help="сторона квадратной карты в километрах (по умолчанию %(default)s)",
    )
    parser.add_argument(
        "--cell-size", type=_cell_spacing, choices=GRID_CELL_SIZES, default=DEFAULT_CELL_SIZE,
        help=f"шаг сетки в метрах (по умолчанию {DEFAULT_CELL_SIZE})",
    )
    args = parser.parse_args()
    if args.seed is not None and not 0 <= args.seed <= MAX_SEED:
        parser.error(f"номер сценария должен быть от 0 до {MAX_SEED}")
    QLocale.setDefault(QLocale("ru_RU"))
    app = QApplication([])
    app.setApplicationName("Вулканический остров")
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Button, QColor("#243137"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#e8ede9"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#4f655f"))
    app.setPalette(palette)
    app.setStyleSheet(Path(__file__).with_name("style.qss").read_text(encoding="utf-8"))
    window = IslandWindow(seed=args.seed, cell_size=args.cell_size, domain_width=args.map_size_km * 1000)
    window.show()
    return app.exec()
