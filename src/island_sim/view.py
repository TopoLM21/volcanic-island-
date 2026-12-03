"""OpenGL view of the simulation's elevation grid."""

from collections.abc import Iterable

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import QApplication
from pyqtgraph.opengl import GLLinePlotItem, GLMeshItem, GLScatterPlotItem, GLViewWidget


SEA_Z = -0.005
VERTICAL_EXAGGERATION = 3.0
PRIMARY_VENT_COLOR = (1.0, 0.76, 0.31, 1.0)
SECONDARY_VENT_COLOR = (0.39, 0.96, 0.88, 1.0)


def _blend(base: np.ndarray, color, weight: np.ndarray) -> np.ndarray:
    return base + (color - base) * weight[..., None]


def _rgba(rgb: np.ndarray) -> np.ndarray:
    colors = np.ones((*rgb.shape[:-1], 4), dtype=np.float32)
    colors[..., :3] = np.clip(rgb, 0, 1)
    return colors.reshape(-1, 4)


class TerrainView(GLViewWidget):
    """Render an orbitable island and emit (row, column) for placement clicks."""

    cell_selected = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        surface_format = self.format()
        surface_format.setSamples(4)
        self.setFormat(surface_format)
        self.setBackgroundColor("#101b27")
        self._grid_shape = None
        self._vertices = None
        self._placement_enabled = False
        self._placement_press = None
        self._terrain = GLMeshItem(computeNormals=False)
        self._ocean = GLMeshItem(computeNormals=False)
        self._outline = GLLinePlotItem(color=(0.32, 0.57, 0.69, 0.72), glOptions="translucent")
        self._stems = GLLinePlotItem(mode="lines", glOptions="translucent")
        self._markers = GLScatterPlotItem(pxMode=True, glOptions="opaque")
        for item in (self._terrain, self._ocean, self._outline, self._stems, self._markers):
            self.addItem(item)
        self.reset_camera()

    def reset_camera(self):
        self.opts["fov"] = 58
        span = max(self._grid_shape or (101, 101)) - 1
        self.setCameraPosition(
            pos=QVector3D(0, 0, -0.075 * span),
            distance=1.67 * span,
            elevation=37,
            azimuth=-52,
        )

    def set_placement_enabled(self, enabled: bool):
        self._placement_enabled = enabled
        self._placement_press = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def _build_grid(self, shape: tuple[int, int]):
        self._grid_shape = shape
        rows, cols = shape
        yy, xx = np.indices(shape, dtype=np.float32)
        self._xy = np.stack((xx - (cols - 1) / 2, yy - (rows - 1) / 2), axis=-1)
        self._texture = 0.6 * np.sin(xx * 0.37 + yy * 0.49) + 0.4 * np.cos(xx * 1.27 - yy * 0.93)
        self._ripples = 0.008 * np.sin(yy * 0.62 + 0.85 * np.sin(xx * 0.12))

        indexes = np.arange(rows * cols, dtype=np.uint32).reshape(shape)
        a = indexes[:-1, :-1].ravel()
        b = indexes[:-1, 1:].ravel()
        c = indexes[1:, :-1].ravel()
        d = indexes[1:, 1:].ravel()
        self._faces = np.column_stack((a, b, d, a, d, c)).reshape(-1, 3)
        self._vertices = np.empty((rows * cols, 3), dtype=np.float32)
        self._vertices[:, :2] = self._xy.reshape(-1, 2)
        self._ocean_vertices = self._vertices.copy()
        self._ocean_vertices[:, 2] = SEA_Z
        corners = indexes[[0, 0, -1, -1, 0], [0, -1, -1, 0, 0]]
        outline = self._ocean_vertices[corners]
        outline[:, 2] += 0.025
        self._outline.setData(pos=outline)
        self.reset_camera()

    def set_terrain(
        self,
        height: np.ndarray,
        vegetation: np.ndarray,
        lava: np.ndarray,
        rivers: np.ndarray | None = None,
        vents: Iterable[tuple[int, int]] = (),
        *,
        cell_size: float = 100.0,
        selected_vent: int | None = None,
    ):
        """Update the meshes from aligned fields, with elevation and cell size in metres."""
        if self._grid_shape != height.shape:
            self._build_grid(height.shape)

        surface = height + lava
        scaled = surface * (VERTICAL_EXAGGERATION / cell_size)
        self._vertices[:, 2] = scaled.ravel()
        self._land_faces = self._faces[np.any(self._vertices[self._faces, 2] > SEA_Z, axis=1)]
        self._terrain.setVisible(len(self._land_faces) > 0)
        if len(self._land_faces):
            self._terrain.setMeshData(
                vertexes=self._vertices,
                faces=self._land_faces,
                vertexColors=self._land_colors(surface, scaled, vegetation, lava, rivers),
            )

        depth = np.clip(-surface / 420, 0, 1)
        shallow_water = np.array((0.18, 0.56, 0.59), dtype=np.float32)
        ocean = _blend(shallow_water, np.array((0.05, 0.23, 0.34)), depth**0.55)
        ocean += self._ripples[..., None]
        self._ocean.setMeshData(
            vertexes=self._ocean_vertices,
            faces=self._faces,
            vertexColors=_rgba(ocean),
        )
        self._set_vent_markers(vents, selected_vent)

    def _land_colors(self, surface, scaled, vegetation, lava, rivers) -> np.ndarray:
        low_rock = np.array((0.43, 0.37, 0.31), dtype=np.float32)
        high_rock = np.array((0.52, 0.54, 0.53), dtype=np.float32)
        rgb = _blend(low_rock, high_rock, np.clip(surface / 520, 0, 1))
        rgb += self._texture[..., None] * 0.034
        shoreline = np.clip(1 - np.maximum(surface, 0) / 27, 0, 1)
        rgb = _blend(rgb, np.array((0.65, 0.57, 0.42)), shoreline)

        green = _blend(
            np.array((0.17, 0.39, 0.20)),
            np.array((0.43, 0.59, 0.25)),
            0.44 + self._texture * 0.27,
        )
        rgb = _blend(rgb, green, np.clip(vegetation * 1.35, 0, 1) ** 0.72)
        slope_y, slope_x = np.gradient(scaled)
        light = (0.80 + 0.47 * slope_x + 0.37 * slope_y) / np.sqrt(1 + slope_x**2 + slope_y**2)
        rgb *= (0.62 + 0.46 * np.clip(light, 0, 1))[..., None]

        if rivers is not None:
            river_opacity = 0.87 * np.clip(rivers, 0, 1) ** 0.65
            rgb = _blend(rgb, np.array((0.17, 0.59, 0.66)), river_opacity)

        molten = np.clip(lava / 40, 0, 1)
        hot = _blend(np.array((0.91, 0.14, 0.045)), np.array((1.0, 0.77, 0.23)), molten)
        rgb = _blend(rgb, hot, np.clip(lava / 6, 0, 1) ** 0.55)
        return _rgba(rgb)

    def _set_vent_markers(self, vents: Iterable[tuple[int, int]], selected_vent: int | None):
        points = np.asarray(tuple(vents), dtype=np.intp).reshape(-1, 2)
        visible = len(points) > 0
        self._stems.setVisible(visible)
        self._markers.setVisible(visible)
        if not visible:
            return

        rows, cols = points.T
        bases = self._vertices.reshape(*self._grid_shape, 3)[rows, cols].copy()
        bases[:, 2] = np.maximum(bases[:, 2], SEA_Z) + 0.04
        tips = bases.copy()
        tips[:, 2] += 2.1
        colors = np.tile(SECONDARY_VENT_COLOR, (len(tips), 1))
        colors[0] = PRIMARY_VENT_COLOR
        sizes = np.full(len(tips), 8.0)
        sizes[0] = 10.0
        if selected_vent is not None and 0 <= selected_vent < len(sizes):
            sizes[selected_vent] += 5.0
        sizes *= self.devicePixelRatioF()
        stems = np.stack((bases, tips), axis=1).reshape(-1, 3)
        self._stems.setData(pos=stems, color=np.repeat(colors, 2, axis=0))
        self._markers.setData(pos=tips, color=colors, size=sizes)

    def mousePressEvent(self, event):
        if self._placement_enabled and event.button() == Qt.MouseButton.LeftButton:
            self._placement_press = event.position()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._placement_press is not None:
            delta = (event.position() - self._placement_press).manhattanLength()
            if delta < QApplication.startDragDistance():
                return
            self._placement_press = None
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._placement_press is not None and event.button() == Qt.MouseButton.LeftButton:
            self._placement_press = None
            cell = self._cell_at(event.position())
            if cell is not None:
                self.cell_selected.emit(*cell)
        super().mouseReleaseEvent(event)

    def _cell_at(self, position) -> tuple[int, int] | None:
        if self._vertices is None or self.width() == 0 or self.height() == 0:
            return None

        viewport = self.getViewport()
        transform = self.projectionMatrix(viewport, viewport) * self.viewMatrix()
        inverse, invertible = transform.inverted()
        if not invertible:
            return None
        x = 2.0 * position.x() / self.width() - 1.0
        y = 1.0 - 2.0 * position.y() / self.height()
        near = inverse.map(QVector3D(x, y, -1.0))
        far = inverse.map(QVector3D(x, y, 0.5))
        origin = np.array((near.x(), near.y(), near.z()))
        ray = far - near
        direction = np.array((ray.x(), ray.y(), ray.z()))
        direction /= np.linalg.norm(direction)

        # Intersect the same triangles that are rendered in the view.
        a, b, c = self._vertices[self._land_faces].transpose(1, 0, 2)
        edge_ab, edge_ac = b - a, c - a
        cross = np.cross(direction, edge_ac)
        determinant = np.sum(edge_ab * cross, axis=1)
        valid = np.abs(determinant) > 1e-7
        inverse_det = np.divide(1, determinant, out=np.zeros_like(determinant), where=valid)
        from_a = origin - a
        u = np.sum(from_a * cross, axis=1) * inverse_det
        reverse_cross = np.cross(from_a, edge_ab)
        v = np.sum(direction * reverse_cross, axis=1) * inverse_det
        distances = np.sum(edge_ac * reverse_cross, axis=1) * inverse_det
        valid &= (u >= 0) & (v >= 0) & (u + v <= 1) & (distances >= 0)
        distances = np.where(valid, distances, np.inf)
        distance = np.min(distances, initial=np.inf)

        rows, cols = self._grid_shape
        half_cols, half_rows = (cols - 1) / 2, (rows - 1) / 2
        if abs(direction[2]) > 1e-7:
            water_distance = (SEA_Z - origin[2]) / direction[2]
            water_x, water_y = origin[:2] + water_distance * direction[:2]
            if 0 <= water_distance < distance and abs(water_x) <= half_cols and abs(water_y) <= half_rows:
                distance = water_distance
        if not np.isfinite(distance):
            return None

        hit_x, hit_y = origin[:2] + distance * direction[:2]
        return round(hit_y + half_rows), round(hit_x + half_cols)
