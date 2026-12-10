"""OpenGL view of the simulation's elevation grid."""

from collections.abc import Iterable
from math import hypot, isfinite, radians, tan

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QVector3D, QVector4D
from PySide6.QtWidgets import QApplication
from pyqtgraph.opengl import GLLinePlotItem, GLMeshItem, GLViewWidget


SEA_Z = 0.0
PRIMARY_VENT_COLOR = (1.0, 0.76, 0.31, 1.0)
SECONDARY_VENT_COLOR = (0.39, 0.96, 0.88, 1.0)
RING_ANGLES = np.linspace(0, 2 * np.pi, 33)
RING_OFFSETS = np.column_stack((np.sin(RING_ANGLES), np.cos(RING_ANGLES)))


def _blend(base: np.ndarray, color, weight: np.ndarray) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    color = np.asarray(color, dtype=np.float32)
    return base + (color - base) * weight[..., None]


def _rgba(rgb: np.ndarray, alpha: float | np.ndarray = 1.0) -> np.ndarray:
    colors = np.empty((*rgb.shape[:-1], 4), dtype=np.float32)
    colors[..., :3] = np.clip(rgb, 0, 1)
    colors[..., 3] = alpha
    return colors.reshape(-1, 4)


def _grid_faces(indexes: np.ndarray) -> np.ndarray:
    a, b = indexes[:-1, :-1].ravel(), indexes[:-1, 1:].ravel()
    c, d = indexes[1:, :-1].ravel(), indexes[1:, 1:].ravel()
    return np.column_stack((a, b, d, a, d, c)).reshape(-1, 3)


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
        self._scene_top = 0.0
        self._vertical_exaggeration = 1.0
        self._vent_points = np.empty((0, 2))
        self._last_marker_scale = None
        self._placement_enabled = False
        self._placement_press = None
        self._terrain = GLMeshItem(computeNormals=False)
        self._terrain.hide()
        self._ocean = GLMeshItem(computeNormals=False, glOptions="translucent")
        self._water_sides = GLMeshItem(computeNormals=False, glOptions="translucent")
        self._water_sides.updateGLOptions({GL.GL_CULL_FACE: True})
        self._outline = GLLinePlotItem(color=(0.32, 0.57, 0.69, 0.72), glOptions="translucent")
        self._vent_rings = GLLinePlotItem(mode="lines", width=2.0, antialias=True, glOptions="translucent")
        layers = (self._terrain, self._vent_rings, self._ocean, self._water_sides, self._outline)
        for depth, item in enumerate(layers):
            item.setDepthValue(depth)
            self.addItem(item)
        self.set_ocean_visible(True)
        self.reset_camera()

    def reset_camera(self):
        self.opts["fov"] = 58
        span = max(self._grid_shape or (101, 101)) - 1
        floor = min(0.0, float(self._vertices[:, 2].min())) if self._vertices is not None else 0.0
        self.setCameraPosition(
            pos=QVector3D(0, 0, -0.08 * span + 0.22 * floor),
            distance=1.72 * span - 0.60 * floor,
            elevation=37,
            azimuth=-52,
        )

    def projectionMatrix(self, region, viewport):
        matrix = super().projectionMatrix(region, viewport)
        # From offshore, the default depth range can interleave the water and
        # the terrain even a metre apart. Move the near plane into the empty
        # air below the camera, keeping its corners clear of the whole scene.
        distance = self.opts["distance"]
        clearance = self.cameraPosition().z() - self._scene_top
        half_width = tan(radians(self.opts["fov"] / 2))
        corner_distance = hypot(1, half_width, half_width * viewport[3] / viewport[2])
        near = min(0.25 * distance, 0.9 * clearance / corner_distance)
        if near > 0.001 * distance:
            far = 1000 * distance
            matrix.setRow(2, QVector4D(0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)))
        return matrix

    def focus_cell(self, row: int, col: int):
        """Frame about 1.8 kilometres around a source at its current elevation."""
        if self._vertices is None:
            return
        position = self._vertices.reshape(*self._grid_shape, 3)[row, col]
        self.opts["fov"] = 58
        distance = 900 / (self._cell_size * tan(radians(self.opts["fov"] / 2)))
        self.setCameraPosition(pos=QVector3D(*position), distance=distance, elevation=48)

    def set_placement_enabled(self, enabled: bool):
        self._placement_enabled = enabled
        self._placement_press = None
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_ocean_visible(self, visible: bool):
        """Show the translucent water or expose the seabed for inspection."""
        self._ocean_visible = visible
        for item in (self._ocean, self._water_sides, self._outline):
            item.setVisible(visible and self._vertices is not None)

    def _build_grid(self, shape: tuple[int, int], cell_size: float):
        self._grid_shape = shape
        rows, cols = shape
        yy, xx = np.indices(shape, dtype=np.float32)
        rock_texture = np.random.default_rng(78).normal(0, 0.34, shape)
        self._texture = np.clip(rock_texture, -1, 1).astype(np.float32)
        self._ripples = 0.026 * np.sin(yy * cell_size * 0.0047 + 1.25 * np.sin(xx * cell_size * 0.0013))

        indexes = np.arange(rows * cols, dtype=np.uint32).reshape(shape)
        self._draw_rows = self._draw_cols = None
        self._vertices = np.empty((rows * cols, 3), dtype=np.float32)
        self._vertices[:, 0] = xx.ravel() - (cols - 1) / 2
        self._vertices[:, 1] = yy.ravel() - (rows - 1) / 2
        # The flat water surface only needs to sample its depth tint.
        stride = max(1, round(100 / cell_size))
        water_rows = np.r_[np.arange(0, rows - 1, stride), rows - 1]
        water_cols = np.r_[np.arange(0, cols - 1, stride), cols - 1]
        self._water_sample = np.ix_(water_rows, water_cols)
        self._ocean_vertices = self._vertices[indexes[self._water_sample].ravel()]
        self._ocean_vertices[:, 2] = SEA_Z
        water_ids = np.arange(len(self._ocean_vertices), dtype=np.uint32).reshape(len(water_rows), len(water_cols))
        self._ocean_faces = _grid_faces(water_ids)

        # The exposed edges of the water show the depth of the rectangular model.
        self._boundary = np.concatenate((indexes[0, :-1], indexes[:-1, -1], indexes[-1, :0:-1], indexes[:0:-1, 0]))
        edge = np.arange(self._boundary.size, dtype=np.uint32)
        next_edge = np.roll(edge, -1)
        bottom = edge + self._boundary.size
        next_bottom = next_edge + self._boundary.size
        self._side_faces = np.column_stack((edge, bottom, next_edge, next_edge, bottom, next_bottom)).reshape(-1, 3)
        outline = self._ocean_vertices[water_ids[[0, 0, -1, -1, 0], [0, -1, -1, 0, 0]]]
        outline[:, 2] += 0.025
        self._outline.setData(pos=outline)

    def _terrain_sampling(self, surface, lava, basalt, vents):
        # Resolve dry land, hot flows, new basalt and the vents at every model
        # node. The smooth offshore substrate only needs a vertex every 40 m.
        # Shared rows and columns give neighboring triangles matching edges.
        if self._cell_size >= 25:
            return tuple(np.arange(count) for count in surface.shape)
        detailed = (surface >= -2.0) | (lava > 0.02)
        if basalt is not None:
            detailed |= basalt > 0.2
        stride = max(1, round(40 / self._cell_size))
        margin = int(np.ceil(250 / self._cell_size))
        samples = []
        for axis, count in enumerate(surface.shape):
            need = detailed.any(axis=1 - axis)
            need[1:] |= need[:-1].copy()
            need[:-1] |= need[1:].copy()
            for position in vents:
                centre = position[axis]
                need[max(0, centre - margin):centre + margin + 1] = True
            need[::stride] = True
            need[-1] = True
            samples.append(np.flatnonzero(need))
        return samples

    @staticmethod
    def _ocean_colors(surface, ripples):
        depth = np.clip(-surface / 420, 0, 1)
        colors = _blend((0.15, 0.53, 0.58), (0.055, 0.26, 0.41), depth**0.55)
        colors += ripples[..., None]
        return colors, depth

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
        water_contact: np.ndarray | None = None,
        vent_flows: Iterable[float] | None = None,
        basalt_thickness: np.ndarray | None = None,
        vertical_exaggeration: float = 1.0,
    ):
        """Update the meshes with elevation, cell size and cooled basalt thickness in metres."""
        if not isfinite(vertical_exaggeration) or vertical_exaggeration <= 0:
            raise ValueError("Vertical exaggeration must be finite and positive.")
        grid_changed = self._grid_shape != height.shape or self._cell_size != cell_size
        if grid_changed:
            self._build_grid(height.shape, cell_size)

        self._cell_size = cell_size
        # OpenGL consumes 32-bit geometry and color. Keep the physics arrays
        # untouched while limiting temporary allocations on the finer meshes.
        surface = np.add(height, lava, dtype=np.float32)
        scaled = surface * (vertical_exaggeration / cell_size)
        self._vertices[:, 2] = scaled.ravel()
        self._scene_top = max(SEA_Z, float(scaled.max())) + 0.05  # Includes the vent rings.
        if grid_changed:
            self.reset_camera()
        elif vertical_exaggeration != self._vertical_exaggeration:
            center = self.opts["center"]
            center_z = center.z() * vertical_exaggeration / self._vertical_exaggeration
            self.setCameraPosition(pos=QVector3D(center.x(), center.y(), center_z))
        self._vertical_exaggeration = vertical_exaggeration
        vents = tuple(vents)
        rows, cols = self._terrain_sampling(surface, lava, basalt_thickness, vents)
        if not np.array_equal(rows, self._draw_rows) or not np.array_equal(cols, self._draw_cols):
            self._draw_rows, self._draw_cols = rows, cols
            draw_ids = np.arange(len(rows) * len(cols), dtype=np.uint32).reshape(len(rows), len(cols))
            self._faces = _grid_faces(draw_ids)
        full = (len(rows), len(cols)) == height.shape
        sample = np.s_[:, :] if full else np.ix_(rows, cols)
        self._draw_vertices = self._vertices.reshape(*height.shape, 3)[sample].reshape(-1, 3)
        self._terrain.setMeshData(
            vertexes=self._draw_vertices, faces=self._faces,
            vertexColors=self._terrain_colors(
                surface[sample], scaled[sample], vegetation[sample], lava[sample],
                rivers[sample] if rivers is not None else None,
                water_contact[sample] if water_contact is not None else None,
                basalt_thickness[sample] if basalt_thickness is not None else None, self._texture[sample],
            ),
        )

        water_rgb, depth = self._ocean_colors(surface[self._water_sample], self._ripples[self._water_sample])
        self._ocean.setMeshData(
            vertexes=self._ocean_vertices, faces=self._ocean_faces, vertexColors=_rgba(water_rgb, 0.22 + 0.13 * depth),
        )
        edge_colors, _ = self._ocean_colors(surface.ravel()[self._boundary], self._ripples.ravel()[self._boundary])
        self._set_water_sides(edge_colors)
        self.set_vent_markers(vents, selected_vent, vent_flows)
        if grid_changed:
            self._terrain.show()
            self.set_ocean_visible(self._ocean_visible)

    def _set_water_sides(self, edge_color: np.ndarray):
        bottom = self._vertices[self._boundary]
        bottom[:, 2] = np.minimum(bottom[:, 2], SEA_Z)
        top = bottom.copy()
        top[:, 2] = SEA_Z
        side_vertices = np.concatenate((top, bottom))
        side_colors = np.concatenate((_rgba(edge_color, 0.37), _rgba(edge_color * 0.57, 0.60)))
        self._water_sides.setMeshData(vertexes=side_vertices, faces=self._side_faces, vertexColors=side_colors)

    def _terrain_colors(self, surface, scaled, vegetation, lava, rivers, water_contact, basalt_thickness, texture) -> np.ndarray:
        vegetation = np.asarray(vegetation, dtype=np.float32)
        lava = np.asarray(lava, dtype=np.float32)
        low_rock = np.array((0.43, 0.37, 0.31), dtype=np.float32)
        high_rock = np.array((0.52, 0.54, 0.53), dtype=np.float32)
        rgb = _blend(low_rock, high_rock, np.clip(surface / 520, 0, 1))
        shelf_rock = np.array((0.31, 0.33, 0.32), dtype=np.float32)
        deep_rock = np.array((0.14, 0.18, 0.21), dtype=np.float32)
        seabed = _blend(shelf_rock, deep_rock, np.clip(-surface / 460, 0, 1) ** 0.65)
        rgb = np.where(surface[..., None] < 0, seabed, rgb)
        rgb += texture[..., None] * 0.034
        shoreline = np.clip(1 - np.maximum(surface, 0) / 27, 0, 1)
        rgb = _blend(rgb, np.array((0.53, 0.45, 0.34)), shoreline * (surface >= 0))

        if basalt_thickness is not None:
            basalt_thickness = np.asarray(basalt_thickness, dtype=np.float32)
            coverage = -np.expm1(-np.maximum(basalt_thickness, 0) / 0.85)
            basalt = _blend(
                np.array((0.095, 0.111, 0.127)),
                np.array((0.235, 0.219, 0.194)),
                np.clip((surface + 4) / 18, 0, 1),
            )
            basalt += texture[..., None] * 0.045
            rgb = _blend(rgb, basalt, coverage)

        green = _blend(
            np.array((0.17, 0.39, 0.20)),
            np.array((0.43, 0.59, 0.25)),
            0.44 + texture * 0.27,
        )
        rgb = _blend(rgb, green, np.clip(vegetation * 1.35, 0, 1) ** 0.72)
        slope_y, slope_x = np.gradient(scaled, self._draw_rows, self._draw_cols)
        light = (0.80 + 0.47 * slope_x + 0.37 * slope_y) / np.sqrt(1 + slope_x**2 + slope_y**2)
        rgb *= (0.62 + 0.46 * np.clip(light, 0, 1))[..., None]

        if rivers is not None:
            rivers = np.asarray(rivers, dtype=np.float32)
            river_opacity = 0.87 * np.clip(rivers, 0, 1) ** 0.65
            rgb = _blend(rgb, np.array((0.17, 0.59, 0.66)), river_opacity)

        molten = np.clip(lava / 40, 0, 1)
        lava_opacity = np.clip(lava / 5, 0, 1) ** 0.52
        hot = _blend(np.array((0.91, 0.14, 0.045)), np.array((1.0, 0.77, 0.23)), molten)
        rgb = _blend(rgb, hot, lava_opacity)
        if water_contact is not None:
            water_contact = np.asarray(water_contact, dtype=np.float32)
            quench = np.clip(water_contact, 0, 1) ** 0.53
            nearby = np.pad(quench, 1)
            halo = np.maximum.reduce((nearby[:-2, 1:-1], nearby[2:, 1:-1], nearby[1:-1, :-2], nearby[1:-1, 2:]))
            pale_edge = 0.82 * np.maximum(quench, 0.72 * halo) * (1 - 0.84 * lava_opacity)
            rgb = _blend(rgb, np.array((0.66, 0.88, 0.94)), pale_edge)
        return _rgba(rgb)

    def set_vent_markers(
        self, vents: Iterable[tuple[int, int]], selected_vent: int | None, vent_flows: Iterable[float] | None
    ):
        self._vent_points = np.asarray(tuple(vents), dtype=np.intp).reshape(-1, 2)
        count = len(self._vent_points)
        self._vent_rings.setVisible(count > 0)
        if not count:
            return

        colors = np.tile(SECONDARY_VENT_COLOR, (count, 1))
        colors[0] = PRIMARY_VENT_COLOR
        if vent_flows is not None:
            idle = np.asarray(tuple(vent_flows)) <= 0
            colors[idle, :3] *= 0.59
        self._vent_radii = np.full(count, 5.0)
        self._vent_radii[0] = 6.0
        if selected_vent is not None and 0 <= selected_vent < count:
            self._vent_radii[selected_vent] += 2.5
        self._vent_ring_colors = np.repeat(colors, 2 * (len(RING_OFFSETS) - 1), axis=0)
        self._last_marker_scale = None
        self.update()

    def paintGL(self):
        marker_scale = 2 * self.opts["distance"] * tan(radians(self.opts["fov"] / 2)) / max(1, self.width())
        if len(self._vent_points) and marker_scale != self._last_marker_scale:
            self._draw_vent_rings(marker_scale)
        super().paintGL()

    def _draw_vent_rings(self, marker_scale: float):
        rows, cols = self._grid_shape
        radii = np.minimum(self._vent_radii * marker_scale, 250.0 / self._cell_size)
        ring = self._vent_points[:, None, :] + radii[:, None, None] * RING_OFFSETS[None, :, :]
        y = np.clip(ring[..., 0], 0, rows - 1)
        x = np.clip(ring[..., 1], 0, cols - 1)
        row = np.minimum(np.floor(y).astype(np.intp), rows - 2)
        col = np.minimum(np.floor(x).astype(np.intp), cols - 2)
        dy, dx = y - row, x - col

        # Use the terrain mesh's diagonal when interpolating each ring vertex.
        heights = self._vertices[:, 2].reshape(self._grid_shape)
        a, b = heights[row, col], heights[row, col + 1]
        c, d = heights[row + 1, col], heights[row + 1, col + 1]
        above_diagonal = a + (b - a) * dx + (d - b) * dy
        below_diagonal = a + (d - c) * dx + (c - a) * dy
        z = np.where(dx >= dy, above_diagonal, below_diagonal) + 0.045
        vertices = np.stack((x - (cols - 1) / 2, y - (rows - 1) / 2, z), axis=-1)
        segments = np.stack((vertices[:, :-1], vertices[:, 1:]), axis=2).reshape(-1, 3)
        self._vent_rings.setData(pos=segments, color=self._vent_ring_colors)
        self._last_marker_scale = marker_scale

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

        rows, cols = self._grid_shape
        half_cols, half_rows = (cols - 1) / 2, (rows - 1) / 2
        faces = self._faces
        if abs(direction[2]) > 1e-7:
            # Only terrain between the lowest and highest possible ray hits
            # can contain the selected cell. Keep touching boundary triangles.
            z = self._vertices[:, 2]
            z_limits = np.array((z.min(), z.max()))
            along_ray = np.maximum(0, (z_limits - origin[2]) / direction[2])
            bounds = origin[:2] + along_ray[:, None] * direction[:2] + (half_cols, half_rows)
            begin = np.maximum(0, np.floor(bounds.min(axis=0)).astype(int) - 1)
            end = np.maximum(0, np.ceil(bounds.max(axis=0)).astype(int) + 1)
            blocks = faces.reshape(len(self._draw_rows) - 1, len(self._draw_cols) - 1, 2, 3)
            region = []
            for axis, ticks in ((1, self._draw_rows), (0, self._draw_cols)):
                start = max(0, np.searchsorted(ticks, begin[axis], side="right") - 1)
                stop = np.searchsorted(ticks, end[axis])
                region.append(slice(start, stop))
            faces = blocks[tuple(region)].reshape(-1, 3)
        a, b, c = self._draw_vertices[faces].transpose(1, 0, 2)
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

        if not np.isfinite(distance) and self._ocean.visible() and abs(direction[2]) > 1e-7:
            water_distance = (SEA_Z - origin[2]) / direction[2]
            water_x, water_y = origin[:2] + water_distance * direction[:2]
            if water_distance >= 0 and abs(water_x) <= half_cols and abs(water_y) <= half_rows:
                distance = water_distance
        if not np.isfinite(distance):
            return None

        hit_x, hit_y = origin[:2] + distance * direction[:2]
        return round(hit_y + half_rows), round(hit_x + half_cols)
