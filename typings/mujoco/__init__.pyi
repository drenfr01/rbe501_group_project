"""Minimal type stub for compiled `mujoco` C-extension exports used by static type checking."""

from typing import Any

class MjModel:
    ngeom: int
    nbody: int
    njnt: int
    nv: int
    nq: int
    geom_bodyid: Any
    geom_contype: Any
    geom_conaffinity: Any
    geom_type: Any
    geom_size: Any
    geom_pos: Any
    geom_matid: Any
    geom_rgba: Any
    geom_rbound: Any
    body_parentid: Any
    body_mass: Any
    body_inertia: Any
    jnt_qposadr: Any
    jnt_dofadr: Any
    jnt_range: Any
    actuator_gainprm: Any
    actuator_biasprm: Any
    dof_frictionloss: Any
    opt: Any

    def geom(self, name: str | int) -> Any: ...
    def body(self, name: str | int) -> Any: ...
    def joint(self, name: str | int) -> Any: ...
    def site(self, name: str | int) -> Any: ...
    def actuator(self, name: str | int) -> Any: ...
    def camera(self, name: str | int) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class MjData:
    qpos: Any
    qvel: Any
    qacc: Any
    ctrl: Any
    qfrc_bias: Any
    xpos: Any
    xmat: Any
    geom_xpos: Any
    geom_xmat: Any
    site_xpos: Any
    site_xmat: Any
    cvel: Any
    ncon: int
    contact: Any

    def __init__(self, model: MjModel) -> None: ...
    def __getattr__(self, name: str) -> Any: ...

class MjSpec:
    @classmethod
    def from_file(cls, filename: str) -> MjSpec: ...
    def compile(self) -> MjModel: ...
    def __getattr__(self, name: str) -> Any: ...

class mjtGeom:
    mjGEOM_SPHERE: int
    mjGEOM_CAPSULE: int
    mjGEOM_CYLINDER: int
    mjGEOM_BOX: int
    mjGEOM_MESH: int
    mjGEOM_PLANE: int
    mjGEOM_ELLIPSOID: int
    def __getattr__(self, name: str) -> Any: ...

def mj_kinematics(m: MjModel, d: MjData) -> None: ...
def mj_forward(m: MjModel, d: MjData) -> None: ...
def mj_step(m: MjModel, d: MjData, nstep: int = 1) -> None: ...
def mj_resetData(m: MjModel, d: MjData) -> None: ...
def mj_jacSite(m: MjModel, d: MjData, jacp: Any, jacr: Any, site: int) -> None: ...
def mj_geomDistance(
    m: MjModel,
    d: MjData,
    geom1: int,
    geom2: int,
    distmax: float,
    fromto: Any,
) -> float: ...
def mj_name2id(m: MjModel, type: int, name: str) -> int: ...
def mj_id2name(m: MjModel, type: int, id: int) -> str | None: ...
def __getattr__(name: str) -> Any: ...
