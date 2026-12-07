"""Build single-cube and multi-cube MuJoCo grasp models via `mujoco.MjSpec` (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from rbe_501_so101.backends.sim.config import (
    COLLISION_ONLY_GROUP as COLLISION_ONLY_GROUP,
)
from rbe_501_so101.backends.sim.config import (
    DEFAULT_CUBE_FRICTION as DEFAULT_CUBE_FRICTION,
)
from rbe_501_so101.backends.sim.config import (
    DEFAULT_CUBE_SOLIMP as DEFAULT_CUBE_SOLIMP,
)
from rbe_501_so101.backends.sim.config import (
    DEFAULT_CUBE_SOLREF as DEFAULT_CUBE_SOLREF,
)
from rbe_501_so101.backends.sim.config import (
    FIXED_PAD_GEOM as FIXED_PAD_GEOM,
)
from rbe_501_so101.backends.sim.config import (
    INVISIBLE_RGBA as INVISIBLE_RGBA,
)
from rbe_501_so101.backends.sim.config import (
    MOVING_PAD_GEOM as MOVING_PAD_GEOM,
)
from rbe_501_so101.backends.sim.config import (
    PARKED_LEGACY_CUBE_POS as PARKED_LEGACY_CUBE_POS,
)
from rbe_501_so101.backends.sim.config import (
    SPAWN_ROW_Y_START_M as SPAWN_ROW_Y_START_M,
)
from rbe_501_so101.backends.sim.config import (
    SPAWN_ROW_Y_STEP_M as SPAWN_ROW_Y_STEP_M,
)
from rbe_501_so101.core.config import ContactSolverConfig, GripperConfig, ObjectConfig, SimConfig
from rbe_501_so101.core.types import ObjectSpec
from rbe_501_so101.kinematics.model_indices import apply_table_z_to_spec


@dataclass(frozen=True)
class FingerHull:
    """Distal finger vertices (in the jaw geom's frame) and where that geom sits on its body."""

    geom_name: str
    vertices: np.ndarray
    body: str
    pos: np.ndarray
    quat: np.ndarray


def build_grasp_model(
    sim_cfg: SimConfig,
    gripper_cfg: GripperConfig,
    object_cfg: ObjectConfig,
    contact_cfg: ContactSolverConfig = ContactSolverConfig(),
) -> mujoco.MjModel:
    """Compile finger collision hulls and a single cube of the configured size."""
    spec = _base_grasp_spec(sim_cfg, gripper_cfg, contact_cfg)
    spec.geom(object_cfg.geom).size = [object_cfg.side_m / 2.0] * 3
    return spec.compile()


def build_multi_cube_grasp_model(
    sim_cfg: SimConfig,
    gripper_cfg: GripperConfig,
    object_specs: tuple[ObjectSpec, ...],
    contact_cfg: ContactSolverConfig = ContactSolverConfig(),
) -> mujoco.MjModel:
    """Compile finger collision hulls and `N` named free-joint cube bodies via `MjSpec`."""
    if not object_specs:
        raise ValueError("build_multi_cube_grasp_model requires at least one ObjectSpec")
    spec = _base_grasp_spec(sim_cfg, gripper_cfg, contact_cfg)
    friction, solref, solimp = _read_template_cube_contact(spec)
    _park_legacy_cube(spec)
    table_z = sim_cfg.table_z_world_m if sim_cfg.table_z_world_m is not None else 0.475
    for idx, obj in enumerate(object_specs):
        _add_free_cube_body(spec, obj, idx, table_z, friction, solref, solimp)
    return spec.compile()


def _base_grasp_spec(
    sim_cfg: SimConfig,
    gripper_cfg: GripperConfig,
    contact_cfg: ContactSolverConfig,
) -> mujoco.MjSpec:
    """Load `so101.xml`, attach finger collision hulls, shift tabletop, and configure contact solver."""
    hulls = finger_hulls(sim_cfg, gripper_cfg)
    spec = mujoco.MjSpec.from_file(str(sim_cfg.model_path))
    _make_visual_only(spec, {gripper_cfg.fixed_jaw_mesh, gripper_cfg.moving_jaw_mesh})
    for hull in hulls:
        _add_hull_geom(spec, hull, gripper_cfg)
    if sim_cfg.table_z_world_m is not None:
        apply_table_z_to_spec(spec, sim_cfg.table_top_geom, sim_cfg.table_z_world_m)
    spec.site(sim_cfg.target_site).rgba = list(INVISIBLE_RGBA)
    _set_contact_solver(spec, contact_cfg)
    return spec


def _read_template_cube_contact(
    spec: mujoco.MjSpec,
) -> tuple[list[float], list[float], list[float]]:
    """Copy friction/solref/solimp from the scene's default `cube_geom` when available."""
    try:
        geom = spec.geom("cube_geom")
        return list(geom.friction), list(geom.solref), list(geom.solimp)
    except Exception:
        return list(DEFAULT_CUBE_FRICTION), list(DEFAULT_CUBE_SOLREF), list(DEFAULT_CUBE_SOLIMP)


def _park_legacy_cube(spec: mujoco.MjSpec) -> None:
    """Disable collisions and move the template `cube` body far below the desk."""
    try:
        legacy_geom = spec.geom("cube_geom")
        legacy_geom.contype = 0
        legacy_geom.conaffinity = 0
        legacy_geom.rgba = list(INVISIBLE_RGBA)
        legacy_body = spec.body("cube")
        legacy_body.pos = list(PARKED_LEGACY_CUBE_POS)
    except Exception:
        return


def _add_free_cube_body(
    spec: mujoco.MjSpec,
    obj: ObjectSpec,
    index: int,
    table_z_world_m: float,
    friction: list[float],
    solref: list[float],
    solimp: list[float],
) -> None:
    """Spawn one named free-joint cube body with box geom, mass, inertia, and color."""
    half = obj.side_m / 2.0
    body = spec.worldbody.add_body(
        name=obj.object_id,
        pos=[0.0, SPAWN_ROW_Y_START_M + index * SPAWN_ROW_Y_STEP_M, table_z_world_m + half],
    )
    body.add_freejoint(name=f"{obj.object_id}_freejoint")
    body.add_geom(
        name=f"{obj.object_id}_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        mass=float(obj.mass_kg),
        rgba=list(obj.rgba),
        friction=friction,
        solref=solref,
        solimp=solimp,
    )


def finger_hulls(sim_cfg: SimConfig, cfg: GripperConfig) -> tuple[FingerHull, FingerHull]:
    """Fixed- and moving-jaw vertices whose approach coordinate z_b exceeds the cutoffs."""
    model = mujoco.MjModel.from_xml_path(str(sim_cfg.model_path))
    data = mujoco.MjData(model)
    data.qpos[model.joint(sim_cfg.gripper_joint).qposadr[0]] = 0.0
    mujoco.mj_kinematics(model, data)
    site = model.site(sim_cfg.tcp_site).id
    return (
        _distal_hull(model, data, site, cfg.fixed_jaw_mesh, cfg.fixed_pad_cutoff_m, FIXED_PAD_GEOM),
        _distal_hull(model, data, site, cfg.moving_jaw_mesh, cfg.moving_pad_cutoff_m, MOVING_PAD_GEOM),
    )


def _distal_hull(
    model: mujoco.MjModel, data: mujoco.MjData, site: int, mesh_name: str, cutoff_m: float, geom_name: str
) -> FingerHull:
    """Keep the mesh vertices that lie past `cutoff_m` along the approach axis z_b."""
    geom = _geom_using_mesh(model, mesh_name)
    mesh = model.mesh(mesh_name).id
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    vertices = model.mesh_vert[start : start + count]
    z_b = _geom_points_in_site_frame(data, geom, site, vertices)[:, 2]
    return FingerHull(
        geom_name=geom_name,
        vertices=vertices[z_b > cutoff_m].copy(),
        body=model.body(int(model.geom_bodyid[geom])).name,
        pos=model.geom_pos[geom].copy(),
        quat=model.geom_quat[geom].copy(),
    )


def _geom_points_in_site_frame(data: mujoco.MjData, geom: int, site: int, points: np.ndarray) -> np.ndarray:
    """Map geom-frame points to {b}: p_b = R_sb^T (R_sg p_g + p_sg - p_sb)."""
    r_sg = data.geom_xmat[geom].reshape(3, 3)
    p_s = data.geom_xpos[geom] + points @ r_sg.T
    r_sb = data.site_xmat[site].reshape(3, 3)
    return (p_s - data.site_xpos[site]) @ r_sb


def _set_contact_solver(spec: mujoco.MjSpec, cfg: ContactSolverConfig) -> None:
    """Friction cone and impratio for every contact in the scene."""
    if cfg.elliptic_cone:
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = cfg.impratio


def _geom_using_mesh(model: mujoco.MjModel, mesh_name: str) -> int:
    """ID of the geom that renders `mesh_name`."""
    mesh = model.mesh(mesh_name).id
    return next(g for g in range(model.ngeom) if model.geom_dataid[g] == mesh)


def _make_visual_only(spec: mujoco.MjSpec, mesh_names: set[str]) -> None:
    """Stop the whole-jaw meshes from colliding; they still render."""
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH and geom.meshname in mesh_names:
            geom.contype = 0
            geom.conaffinity = 0


def _add_hull_geom(spec: mujoco.MjSpec, hull: FingerHull, cfg: GripperConfig) -> None:
    """Attach a massless, invisible collision geom whose convex hull is the distal finger."""
    mesh_name = f"{hull.geom_name}_hull"
    spec.add_mesh(name=mesh_name, uservert=hull.vertices.ravel().tolist())
    spec.body(hull.body).add_geom(
        name=hull.geom_name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh_name,
        pos=hull.pos,
        quat=hull.quat,
        friction=list(cfg.pad_friction),
        solref=list(cfg.pad_solref),
        solimp=list(cfg.pad_solimp),
        density=0.0,
        group=COLLISION_ONLY_GROUP,
        rgba=list(INVISIBLE_RGBA),
    )
