"""Manages all Viser 3D scene handles and visualization state.

Simulator-agnostic: reads geometry and transforms through SimulatorBridge.

Camera tracking uses the Mjlab pattern: instead of moving the camera,
the entire scene is offset so the tracked body stays at the origin.
The user can freely orbit/pan/zoom around the origin.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
import trimesh.visual
import trimesh.visual.material
import viser
from PIL import Image

from ._geometry import quat_shortest_arc, yaw_from_wxyz
from .bridge import SimulatorBridge, SimulatorGeometry
from .looks import get_look
from .scene_config import ViserSceneConfig

_BUNDLED_GROUND_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "ground_texture.png")
_BUNDLED_MARBLE_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "marble_texture.png")
_BUNDLED_CONCRETE_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "concrete_texture.png")
_BUNDLED_CHECKER_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "checker_texture.png")
_BUNDLED_CONSTRUCTION_BACKDROP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "construction_backdrop.png"
)
_BUNDLED_NAVY_GRID_TEXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "navy_grid_texture.png")
_BUNDLED_TAUPE_CHECKER_TEXTURE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "taupe_checker_texture.png"
)
_BUNDLED_STARFIELD_BACKDROP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "starfield_backdrop.png"
)
_GROUND_TEXTURE_ALIASES = {
    "default": _BUNDLED_GROUND_TEXTURE,
    "marble": _BUNDLED_MARBLE_TEXTURE,
    "concrete": _BUNDLED_CONCRETE_TEXTURE,
    "checker": _BUNDLED_CHECKER_TEXTURE,
    "navy_grid": _BUNDLED_NAVY_GRID_TEXTURE,
    "taupe_checker": _BUNDLED_TAUPE_CHECKER_TEXTURE,
}
_SKY_IMAGE_ALIASES = {
    "construction": _BUNDLED_CONSTRUCTION_BACKDROP,
    "starfield": _BUNDLED_STARFIELD_BACKDROP,
}


def _make_sky_image(
    top_rgb: tuple[int, int, int],
    horizon_rgb: tuple[int, int, int],
    sun_rgb: tuple[int, int, int] | None,
    size: int = 512,
) -> np.ndarray:
    """A flat sky backdrop: vertical gradient (sky → horizon haze) + optional sun glow."""
    top = np.asarray(top_rgb, dtype=np.float64)
    horizon = np.asarray(horizon_rgb, dtype=np.float64)
    horizon_y = int(size * 0.62)
    img = np.empty((size, size, 3), dtype=np.float64)
    for y in range(size):
        if y < horizon_y:
            t = y / max(horizon_y - 1, 1)
            img[y] = top * (1.0 - t) + horizon * t
        else:
            t = (y - horizon_y) / max(size - horizon_y - 1, 1)
            img[y] = horizon * (1.0 - 0.16 * t)
    if sun_rgb is not None:
        sun = np.asarray(sun_rgb, dtype=np.float64)
        sx, sy = int(size * 0.28), int(size * 0.20)  # upper-left-ish
        yy, xx = np.mgrid[0:size, 0:size]
        glow = np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * (size * 0.18) ** 2))
        img += glow[..., None] * (sun - img) * 0.6
    return np.clip(img, 0, 255).astype(np.uint8)


def _pbr_visual(
    rgb: tuple[int, int, int],
    metalness: float,
    roughness: float,
    opacity: float = 1.0,
) -> trimesh.visual.TextureVisuals:
    """A texture-less PBR visual (baseColorFactor + metallic/roughness).

    Exported to GLB by ``add_mesh_trimesh`` so viser renders it with a
    Three.js MeshStandardMaterial — i.e. real metalness/roughness.
    """
    a = float(np.clip(opacity, 0.0, 1.0))
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[c / 255.0 for c in rgb] + [a],
        metallicFactor=float(np.clip(metalness, 0.0, 1.0)),
        roughnessFactor=float(np.clip(roughness, 0.0, 1.0)),
        alphaMode="BLEND" if a < 1.0 else "OPAQUE",
        doubleSided=True,
    )
    return trimesh.visual.TextureVisuals(material=material)


_GROUND_QUAD_FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
_FOG_HEIGHT = 0.002  # fog rings float this far above the floor: no z-fighting


def _annulus(r_inner: float, r_outer: float, segments: int) -> trimesh.Trimesh:
    """A flat ring in the XY plane."""
    theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    vertices = np.concatenate([ring * r_inner, ring * r_outer], axis=0)
    nxt = (np.arange(segments) + 1) % segments
    inner, outer = np.arange(segments), np.arange(segments) + segments
    faces = np.concatenate(
        [np.stack([inner, outer, outer[nxt]], axis=1), np.stack([inner, outer[nxt], inner[nxt]], axis=1)], axis=0
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _terrain_face_shading(mesh: trimesh.Trimesh) -> None:
    """Bake slope/height shading into per-face colors, in place.

    A raw heightfield mesh under a uniform material renders as a flat
    white sheet — smooth normals plus a single color leave no cue for
    the bumps. Per-face colors from the face normal (a fixed oblique
    light) and a subtle height tint give the terrain visible relief
    without any texture, and face colors render faceted, which reads
    far better for coarse height grids than smooth shading.
    """
    normals = mesh.face_normals
    light = np.array([0.35, 0.25, 0.9])
    light = light / np.linalg.norm(light)
    shade = np.clip(normals @ light, 0.0, 1.0)  # (F,)

    z = mesh.triangles_center[:, 2]
    z_span = max(float(z.max() - z.min()), 1e-6)
    height = (z - float(z.min())) / z_span  # 0 = valley, 1 = crest

    base = np.array([158.0, 150.0, 136.0])
    high = np.array([196.0, 190.0, 178.0])
    color = base[None, :] + (high - base)[None, :] * height[:, None]
    color = color * (0.55 + 0.45 * shade)[:, None]
    rgba = np.concatenate([color, np.full((len(color), 1), 255.0)], axis=1)
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=rgba.astype(np.uint8))


def _ground_quad_vertices(size: float) -> np.ndarray:
    half = size / 2.0
    return np.array(
        [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]],
        dtype=np.float64,
    )


def _create_plain_ground(
    color: tuple[int, int, int],
    size: float,
    metalness: float,
    roughness: float,
) -> trimesh.Trimesh:
    """A single large square ground quad with a flat PBR material."""
    mesh = trimesh.Trimesh(vertices=_ground_quad_vertices(size), faces=_GROUND_QUAD_FACES, process=False)
    mesh.visual = _pbr_visual(color, metalness, roughness)
    return mesh


def _create_textured_ground(
    texture_path: str,
    size: float,
    tiles: float,
    metalness: float,
    roughness: float,
) -> trimesh.Trimesh:
    """A large ground quad with a tiled image texture (PBR baseColorTexture).

    UVs run 0..``tiles`` so the texture repeats ``tiles`` times across the
    ground (GLTF samplers wrap by default).
    """
    img = Image.open(texture_path).convert("RGB")
    uv = np.array([[0.0, 0.0], [tiles, 0.0], [tiles, tiles], [0.0, tiles]], dtype=np.float64)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img,
        metallicFactor=float(np.clip(metalness, 0.0, 1.0)),
        roughnessFactor=float(np.clip(roughness, 0.0, 1.0)),
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(vertices=_ground_quad_vertices(size), faces=_GROUND_QUAD_FACES, process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)
    return mesh


def _create_checkerboard_ground(
    size: float,
    divisions: int,
    color_a: tuple[int, int, int],
    color_b: tuple[int, int, int],
) -> trimesh.Trimesh:
    """Create a checkerboard ground plane mesh."""
    cell = size / divisions
    half = size / 2.0
    rgba_a = (*color_a, 255)
    rgba_b = (*color_b, 255)

    vertices = []
    faces = []
    face_colors = []

    for i in range(divisions):
        for j in range(divisions):
            x0 = -half + i * cell
            y0 = -half + j * cell
            x1 = x0 + cell
            y1 = y0 + cell

            vi = len(vertices)
            vertices.extend(
                [
                    [x0, y0, 0.0],
                    [x1, y0, 0.0],
                    [x1, y1, 0.0],
                    [x0, y1, 0.0],
                ]
            )
            faces.extend([[vi, vi + 1, vi + 2], [vi, vi + 2, vi + 3]])

            color = rgba_a if (i + j) % 2 == 0 else rgba_b
            face_colors.extend([color, color])

    mesh = trimesh.Trimesh(
        vertices=np.array(vertices, dtype=np.float32),
        faces=np.array(faces, dtype=np.int32),
        process=False,
    )
    mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=np.array(face_colors, dtype=np.uint8))
    return mesh


@dataclass
class TrackedBodyData:
    """Pose and planar velocity of the tracked body, for overlays drawn above it."""

    position: np.ndarray  # (3,) world position
    yaw: float  # heading angle in radians
    scene_offset: np.ndarray  # (3,) offset applied by camera tracking
    body_velocity: np.ndarray | None  # (2,) body-frame [vx, vy] or None


@dataclass
class _ArrowRequest:
    """Queued arrow for batch rendering."""

    start: np.ndarray
    end: np.ndarray
    color: tuple[int, int, int]
    radius: float


@dataclass
class _SphereRequest:
    """Queued sphere for batch rendering."""

    position: np.ndarray
    radius: float
    color: tuple[int, int, int]


class ViserScene:
    """Manages Viser scene handles for simulator-agnostic 3D visualization.

    Camera tracking: offsets the entire scene so the tracked body stays at
    the origin. This lets the user freely orbit/pan/zoom while the robot
    stays centered (same pattern as Mjlab).
    """

    def __init__(
        self,
        server: viser.ViserServer,
        bridge: SimulatorBridge,
        geometry: SimulatorGeometry,
        scene_config: ViserSceneConfig | None = None,
    ):
        self.server = server
        self.bridge = bridge
        self.geometry = geometry
        # Fallback goes through the named "default" look so the package
        # default is declared once, in ``looks.py`` (bare
        # ``ViserSceneConfig()`` is the "polished" marble template).
        self.scene_config = scene_config if scene_config is not None else get_look("default")

        # State.
        self.env_idx: int = 0
        self.camera_tracking_enabled: bool = True
        self.needs_update: bool = True

        # Scene offset for camera tracking (Mjlab pattern).
        self._scene_offset: np.ndarray = np.zeros(3)

        # Per-body parent frame: ``body_id -> SceneNodeHandle``.  Meshes
        # attach as children of the frame; the per-frame update only
        # has to write the body's own pose to this single handle, and
        # viser propagates to all child meshes server-side.  Drops the
        # per-mesh ``handle.position = body_pos`` loop and the message
        # count to one per body per frame.
        self._body_frames: dict[int, Any] = {}
        self._fixed_frame: viser.SceneNodeHandle | None = None
        self._ground_handle: Any = None
        self._fog_handles: list[Any] = []

        # Debug visualization queues.
        self._arrow_queue: deque[_ArrowRequest] = deque()
        self._sphere_queue: deque[_SphereRequest] = deque()
        self._arrow_handles: list[Any] = []
        self._sphere_handles: list[Any] = []

        # Callback.
        self._on_env_switch = None

        # Build scene.
        self._create_mesh_handles()
        self._create_ground_plane()
        self._create_ground_fog()
        self._setup_environment()
        self._setup_lighting()
        self._setup_sky()
        self._setup_camera()

    @classmethod
    def create(
        cls,
        server: viser.ViserServer,
        bridge: SimulatorBridge,
        scene_config: ViserSceneConfig | None = None,
    ) -> ViserScene:
        """Factory method."""
        geometry = bridge.extract_geometry()
        return cls(server=server, bridge=bridge, geometry=geometry, scene_config=scene_config)

    def _create_mesh_handles(self) -> None:
        """Build the scene graph: one parent frame per dynamic body,
        meshes attached as children of that frame.

        For fixed bodies the meshes live directly under the single
        ``/fixed_bodies`` frame (no per-body frame) — they share one
        scene-offset update path and never need an individual pose.
        """
        self._fixed_frame = self.server.scene.add_frame("/fixed_bodies", show_axes=False)
        cfg = self.scene_config

        for group in self.geometry.mesh_groups:
            # Dynamic body: one parent frame, meshes as children.
            if not group.is_fixed:
                frame = self.server.scene.add_frame(f"/body_{group.body_id}", show_axes=False)
                self._body_frames[group.body_id] = frame
                mesh_path = f"/body_{group.body_id}/mesh"
            else:
                mesh_path = f"/fixed_bodies/body_{group.body_id}/mesh"

            for mesh_idx, mesh in enumerate(group.meshes):
                if group.is_fixed:
                    # Terrain / static world geometry gets its own relief
                    # shading — painting it with the robot material (or
                    # leaving it colorless) renders a featureless sheet.
                    mesh = mesh.copy()
                    _terrain_face_shading(mesh)
                elif cfg.robot_color is not None:
                    mesh = mesh.copy()
                    # Fresh material per mesh — sharing a TextureVisuals would
                    # fight over its back-reference to ``mesh``.
                    mesh.visual = _pbr_visual(
                        cfg.robot_color, cfg.robot_metalness, cfg.robot_roughness, cfg.robot_opacity
                    )

                self.server.scene.add_mesh_trimesh(
                    name=f"{mesh_path}_{mesh_idx}",
                    mesh=mesh,
                    cast_shadow=cfg.cast_shadow,
                    receive_shadow=cfg.receive_shadow,
                )

    def _create_ground_plane(self) -> None:
        """Add the ground plane to the scene (look from ViserSceneConfig)."""
        cfg = self.scene_config
        # When the simulator provides a real ground/terrain mesh (e.g. a
        # heightfield), render that alone — the synthetic ground would
        # otherwise overlap it. This mirrors MuJoCo / IsaacLab, which render
        # the actual terrain geom rather than a separate decorative ground.
        if self.geometry.has_ground_mesh:
            self._ground_handle = None
            return
        if cfg.ground_texture is not None:
            path = _GROUND_TEXTURE_ALIASES.get(cfg.ground_texture, cfg.ground_texture)
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"ViserSceneConfig.ground_texture points at a missing file: {path!r}. "
                    "For a bundled texture, run jaxrlworld/rl/vis/viser/_texture_gen.py to (re)bake it; "
                    "or set ground_texture=None to use a flat color / checkerboard ground."
                )
            ground_mesh = _create_textured_ground(
                path, cfg.ground_size, cfg.ground_texture_tiles, cfg.ground_metalness, cfg.ground_roughness
            )
        elif cfg.ground_kind == "none":
            self._ground_handle = None
            return
        elif cfg.ground_kind == "checkerboard":
            ground_mesh = _create_checkerboard_ground(
                cfg.ground_size, cfg.ground_divisions, cfg.ground_color, cfg.ground_color_alt
            )
        else:  # "plane"
            ground_mesh = _create_plain_ground(
                cfg.ground_color, cfg.ground_size, cfg.ground_metalness, cfg.ground_roughness
            )
        self._ground_handle = self.server.scene.add_mesh_trimesh(
            name="/ground_plane",
            mesh=ground_mesh,
            cast_shadow=False,
            receive_shadow=cfg.receive_shadow,
        )

    def _create_ground_fog(self) -> None:
        """Rings of sky color and rising opacity over the floor, from
        ``ground_fog[0]`` to ``ground_fog[1]`` m; the last runs to the
        ground's corner so the quad's edge never shows (see the config)."""
        cfg = self.scene_config
        if cfg.ground_fog is None:
            return
        start, end = cfg.ground_fog
        n = cfg.ground_fog_rings
        edges = np.linspace(start, end, n + 1).tolist() + [cfg.ground_size]
        for i in range(n + 1):
            mesh = _annulus(edges[i], edges[i + 1], segments=96)
            self._fog_handles.append(
                self.server.scene.add_mesh_simple(
                    f"/ground_fog/ring_{i}",
                    vertices=mesh.vertices.astype(np.float32),
                    faces=mesh.faces.astype(np.int32),
                    color=cfg.sky_color,
                    opacity=min(1.0, (i + 1) / n),
                    cast_shadow=False,
                    receive_shadow=False,
                    position=(0.0, 0.0, _FOG_HEIGHT),
                )
            )

    def _setup_environment(self) -> None:
        """Apply image-based lighting (HDRI env map) for glossy reflections.

        Driven by ``ViserSceneConfig.env_map`` (e.g. ``"studio"``).  When set,
        this is what makes low-roughness ground / robot show clean specular
        reflections — the "polished floor" look.  Also doubles as the canvas
        backdrop when ``env_map_as_background=True``.
        """
        cfg = self.scene_config
        if cfg.env_map is None:
            return
        self.server.scene.configure_environment_map(
            hdri=cfg.env_map,
            background=bool(cfg.env_map_as_background),
            background_blurriness=float(cfg.env_map_blurriness),
            environment_intensity=float(cfg.env_map_intensity),
        )

    def _setup_lighting(self) -> None:
        """Explicit light rig: ambient floor + hemisphere + a shadow-casting sun.

        Layered on top of any HDRI env map; with IBL on, the ambient /
        hemisphere intensities are typically kept low so the env map drives
        the diffuse and the sun provides the hard shadow.
        """
        cfg = self.scene_config
        if not cfg.lighting:
            return
        scene = self.server.scene
        scene.configure_default_lights(False)
        scene.add_light_ambient("/lights/ambient", intensity=float(cfg.ambient_intensity))
        # Hemisphere light's "up" is its local +Y; rotate +Y → world +Z (Z-up scene).
        scene.add_light_hemisphere(
            "/lights/hemisphere",
            sky_color=cfg.sky_color,
            ground_color=cfg.hemisphere_ground_color,
            intensity=float(cfg.hemisphere_intensity),
            wxyz=(0.7071067811865476, 0.7071067811865476, 0.0, 0.0),
        )
        # Directional "sun": its shine axis is local -Z; rotate -Z → sun_direction.
        sun_dir = np.asarray(cfg.sun_direction, dtype=np.float64)
        wxyz = quat_shortest_arc(np.array([0.0, 0.0, -1.0]), sun_dir)
        scene.add_light_directional(
            "/lights/sun",
            color=cfg.sun_color,
            intensity=float(cfg.sun_intensity),
            cast_shadow=bool(cfg.sun_cast_shadow),
            wxyz=tuple(float(v) for v in wxyz),
        )

    def _setup_sky(self) -> None:
        """Set a flat canvas-background image (gradient / construction / file).

        Skipped when an HDRI env map is already serving as the background
        (``env_map`` set + ``env_map_as_background=True``)."""
        cfg = self.scene_config
        if not cfg.sky_background:
            return
        if cfg.env_map is not None and cfg.env_map_as_background:
            return
        if cfg.sky_kind == "gradient":
            img = _make_sky_image(cfg.sky_color, cfg.sky_horizon_color, cfg.sun_color if cfg.sky_sun_glow else None)
        elif cfg.sky_kind == "flat":
            img = np.full((64, 64, 3), cfg.sky_color, dtype=np.uint8)
        else:
            path = _SKY_IMAGE_ALIASES.get(cfg.sky_kind, cfg.sky_kind)
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"ViserSceneConfig.sky_kind points at a missing file: {path!r}. "
                    "For a bundled backdrop, run jaxrlworld/rl/vis/viser/_texture_gen.py to (re)bake it; "
                    "or set sky_kind='gradient' for the procedural sky."
                )
            img = np.array(Image.open(path).convert("RGB"))
        self.server.scene.set_background_image(img)

    def _setup_camera(self) -> None:
        """Camera defaults the look asks for, applied to each client as it
        connects (the camera is per client, not per scene)."""
        fov_deg = self.scene_config.camera_fov_deg
        if fov_deg is None:
            return
        fov = float(np.deg2rad(fov_deg))

        @self.server.on_client_connect
        def _(client: viser.ClientHandle) -> None:
            client.camera.fov = fov

    def update(self) -> None:
        """Update all dynamic body transforms from the bridge.

        One viser message per dynamic body (write to its parent frame)
        plus one for the ground / fixed-bodies offset.  The per-mesh
        loop is gone — meshes inherit from their body frame, so the
        cost no longer scales with mesh-per-body fan-out.
        """
        positions, quaternions = self.bridge.get_body_transforms(self.env_idx)

        # Compute scene offset for camera tracking.
        scene_offset = np.zeros(3)
        if self.camera_tracking_enabled and self.geometry.tracked_body_id is not None:
            scene_offset = -positions[self.geometry.tracked_body_id].astype(np.float64)
            # Only offset XY; keep Z so the ground stays at Z=0.
            scene_offset[2] = 0.0
        self._scene_offset = scene_offset

        # Update ground plane position.
        if self._ground_handle is not None:
            self._ground_handle.position = tuple(scene_offset)

        # Update fixed bodies frame.
        if self._fixed_frame is not None:
            self._fixed_frame.position = tuple(scene_offset)

        # Update dynamic bodies — one frame write per body.  Mesh
        # vertices are already in body-local frame (bridges pre-bake the
        # per-mesh shape transform), so no per-mesh math is needed.
        for body_id, frame in self._body_frames.items():
            frame.position = positions[body_id] + scene_offset
            # quaternions is a buffer the bridge may reuse across frames —
            # copy before handing the slice to viser.
            frame.wxyz = quaternions[body_id].copy()

        # Debug visuals.
        self._sync_debug_visuals()
        self.needs_update = False

    @property
    def scene_offset(self) -> np.ndarray:
        """World-to-render translation applied by camera tracking (XY only)."""
        return self._scene_offset

    def begin_frame(self) -> None:
        """Start a render frame: the bridge re-fetches on its next read."""
        self.bridge.begin_frame()

    def get_tracked_body_data(self) -> TrackedBodyData | None:
        tracked_id = self.geometry.tracked_body_id
        if tracked_id is None:
            return None
        pos = self.bridge.get_tracked_position(self.env_idx)
        quats = self.bridge.get_body_quaternions(self.env_idx)
        return TrackedBodyData(
            position=pos,
            yaw=yaw_from_wxyz(quats[tracked_id]),
            scene_offset=self._scene_offset,
            body_velocity=self.bridge.get_body_velocity(self.env_idx),
        )

    # ==================== Debug Visualization ====================

    def add_arrow(
        self,
        start: np.ndarray,
        end: np.ndarray,
        color: tuple[int, int, int] = (255, 0, 0),
        radius: float = 0.01,
    ) -> None:
        """Queue an arrow for batch rendering."""
        self._arrow_queue.append(
            _ArrowRequest(
                start=np.asarray(start, dtype=np.float32),
                end=np.asarray(end, dtype=np.float32),
                color=color,
                radius=radius,
            )
        )

    def add_sphere(
        self,
        position: np.ndarray,
        radius: float = 0.03,
        color: tuple[int, int, int] = (0, 255, 0),
    ) -> None:
        """Queue a sphere for batch rendering."""
        self._sphere_queue.append(
            _SphereRequest(
                position=np.asarray(position, dtype=np.float32),
                radius=radius,
                color=color,
            )
        )

    def clear_debug(self) -> None:
        """Clear queued debug visuals."""
        self._arrow_queue.clear()
        self._sphere_queue.clear()

    def _sync_debug_visuals(self) -> None:
        """Render queued arrows and spheres, clearing previous ones."""
        for h in self._arrow_handles:
            h.remove()
        for h in self._sphere_handles:
            h.remove()
        self._arrow_handles.clear()
        self._sphere_handles.clear()

        offset = self._scene_offset

        for i, req in enumerate(self._arrow_queue):
            direction = req.end - req.start
            length = float(np.linalg.norm(direction))
            if length < 1e-6:
                continue
            r, g, b = req.color
            handle = self.server.scene.add_spline_catmull_rom(
                name=f"/debug/arrow_{i}",
                positions=np.stack([req.start + offset, req.end + offset]),
                color=(r, g, b),
                line_width=max(1.0, req.radius * 200),
            )
            self._arrow_handles.append(handle)

        for i, req in enumerate(self._sphere_queue):
            r, g, b = req.color
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=req.radius)
            mesh.visual = trimesh.visual.ColorVisuals(
                mesh=mesh,
                face_colors=np.tile([r, g, b, 255], (len(mesh.faces), 1)),
            )
            handle = self.server.scene.add_mesh_trimesh(
                name=f"/debug/sphere_{i}",
                mesh=mesh,
                position=tuple(req.position + offset),
            )
            self._sphere_handles.append(handle)

        self._arrow_queue.clear()
        self._sphere_queue.clear()

    # ==================== GUI ====================

    def create_gui(self, tabs: Any) -> None:
        """Create scene-related GUI controls."""
        with tabs.add_tab("Scene", icon=viser.Icon.EYE):
            # Environment selector.
            if self.bridge.num_envs > 1:
                env_slider = self.server.gui.add_slider(
                    "Environment",
                    min=0,
                    max=self.bridge.num_envs - 1,
                    step=1,
                    initial_value=0,
                )

                @env_slider.on_update
                def _(event) -> None:
                    self.env_idx = int(event.target.value)
                    self.needs_update = True
                    if self._on_env_switch:
                        self._on_env_switch()

            # Camera tracking toggle.
            cam_track = self.server.gui.add_checkbox(
                "Camera tracking",
                initial_value=self.camera_tracking_enabled,
            )

            @cam_track.on_update
            def _(event) -> None:
                self.camera_tracking_enabled = event.target.value
                if self.camera_tracking_enabled:
                    # Reset camera look_at to origin when re-enabling.
                    for client in self.server.get_clients().values():
                        client.camera.look_at = (0.0, 0.0, 0.0)

    def set_on_env_switch(self, callback: Any) -> None:
        """Register a callback for environment switch events."""
        self._on_env_switch = callback

    def cleanup(self) -> None:
        """Remove all scene handles."""
        # Removing each body frame removes all its child mesh handles
        # too — viser cleans the subtree when a parent goes away.
        for frame in self._body_frames.values():
            frame.remove()
        self._body_frames.clear()
        if self._fixed_frame is not None:
            self._fixed_frame.remove()
            self._fixed_frame = None
        if self._ground_handle is not None:
            self._ground_handle.remove()
        for h in self._fog_handles:
            h.remove()
        self._fog_handles.clear()
        for h in self._arrow_handles:
            h.remove()
        for h in self._sphere_handles:
            h.remove()
        self._arrow_handles.clear()
        self._sphere_handles.clear()
