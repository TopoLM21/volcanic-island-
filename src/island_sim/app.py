from pathlib import Path

import numpy as np
from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtGui import QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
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

from .model import IslandModel
from .view import TerrainView


class IslandWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.model = IslandModel()
        self.locale = QLocale("ru_RU")
        self.placing: str | None = None
        self.setWindowTitle("Вулканический остров")
        self.resize(1180, 740)
        self.setMinimumSize(900, 600)

        self.view = TerrainView()
        self.view.cell_selected.connect(self._place_vent)
        self.timer = QTimer(self, interval=125)
        self.timer.timeout.connect(self._advance)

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
        self._select_vent(0)
        self._change_mode(0)

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.addWidget(QLabel("Вулканический остров", objectName="title"))
        header.addStretch()
        self.age_value = self._add_metric(header, "Прошло времени")
        self.area_value = self._add_metric(header, "Площадь суши")
        self.height_value = self._add_metric(header, "Высшая точка")
        return header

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
        layout.setSpacing(9)
        layout.addWidget(QLabel("Режим", objectName="section"))

        mode_row = QHBoxLayout()
        self.modes = QButtonGroup(self)
        for index, name in enumerate(("Извержение", "Эрозия")):
            mode = QPushButton(name, checkable=True, checked=index == 0)
            self.modes.addButton(mode, index)
            mode_row.addWidget(mode)
        self.modes.idClicked.connect(self._change_mode)
        layout.addLayout(mode_row)

        self.step_size = QStackedWidget()
        self.eruption_hours = self._add_step_control("Длительность шага, ч", 1, 48, 6, 1)
        self.erosion_years = self._add_step_control("Длительность шага, лет", 100, 10_000, 500, 100)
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
        rate_label = QLabel("Расход лавы, м³/с", objectName="muted")
        rate_label.setBuddy(self.rate)
        self.rate.setAccessibleName(rate_label.text())
        layout.addWidget(rate_label)
        layout.addWidget(self.rate)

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
        self.hint.setMinimumHeight(64)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(self.hint)
        return sidebar

    def _add_step_control(self, caption: str, minimum: int, maximum: int, initial: int, increment: int) -> QSpinBox:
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
        layout.addWidget(control)
        self.step_size.addWidget(page)
        return control

    def _build_viewport(self) -> QWidget:
        viewport = QFrame(objectName="panel")
        layout = QVBoxLayout(viewport)
        layout.setContentsMargins(1, 1, 1, 9)
        layout.setSpacing(8)
        layout.addWidget(self.view, 1)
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
        camera = QPushButton("Камера")
        camera.setToolTip("Вернуть исходный ракурс")
        camera.clicked.connect(self.view.reset_camera)
        footer.addWidget(camera)
        layout.addLayout(footer)
        return viewport

    def _change_mode(self, index: int) -> None:
        self.erupting = index == 0
        self.step_size.setCurrentIndex(index)
        self.add_button.setEnabled(self.erupting)
        self.move_button.setEnabled(self.erupting)
        self._set_placement(None)

    def _toggle_running(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.run_button.setText("Старт")
        else:
            self.timer.start()
            self.run_button.setText("Пауза")
        self.step_button.setEnabled(not self.timer.isActive())

    def _advance(self) -> None:
        if self.erupting:
            self.model.step_eruption(hours=self.eruption_hours.value())
        else:
            self.model.step_erosion(years=self.erosion_years.value())
        self._render()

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

    def _set_vent_active(self, active: bool) -> None:
        self.model.vents[self.vent_choice.currentIndex()].active = active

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
            self.vent_choice.addItem(f"Источник {index + 1}")
            self.vent_choice.setCurrentIndex(index)
        else:
            self.model.move_vent(self.model.vents[selected], row, col)
        self._set_placement(None)
        self._render()

    def _render(self) -> None:
        model = self.model
        surface = model.height + model.lava
        self.view.set_terrain(
            model.height,
            model.vegetation,
            model.lava,
            model.rivers,
            ((vent.row, vent.col) for vent in model.vents),
            cell_size=model.cell_size,
            selected_vent=self.vent_choice.currentIndex(),
        )
        if model.years < 1:
            hours = model.years * 365.25 * 24
            age = f"{self.locale.toString(hours, 'f', 0)} ч"
        else:
            age = f"{self.locale.toString(model.years, 'f', 0)} лет"
        area = np.count_nonzero(surface > 0) * (model.cell_size / 1000) ** 2
        self.age_value.setText(age)
        self.area_value.setText(f"{self.locale.toString(area, 'f', 1)} км²")
        self.height_value.setText(f"{self.locale.toString(float(surface.max()), 'f', 0)} м")


def main() -> int:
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
    window = IslandWindow()
    window.show()
    return app.exec()
