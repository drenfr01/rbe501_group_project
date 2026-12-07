"""Opt-in initial vision poses and hand-relative propagation, with simulated contact guards."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from rbe_501_so101.config import SimConfig
from rbe_501_so101.legacy.control.aligned_pick_lift import compensate
from rbe_501_so101.envs.types import GraspState, ObjectState
from rbe_501_so101.perception.localization import SceneEstimate


class InitialPoseFeedback:
    """Freeze camera pose before grasp, then propagate by sensed hand motion; never correct with true cube pose."""

    def __init__(self, inner, initial: np.ndarray, rest_z: float, rotation: Callable) -> None:
        """Preserve robot/contact feedback but replace the entire object-position measurement."""
        self.inner, self.position, self.rest_z, self.rotation = inner, initial.copy(), rest_z, rotation
        self.offset: np.ndarray | None = None
        self.was_grasped = False

    def __getattr__(self, name: str) -> Any:
        """Delegate commands, dynamics, warnings and explicit simulation safety checks."""
        return getattr(self.inner, name)

    def grasp_state(self) -> GraspState:
        """Use simulated contact as attachment signal, without reading the returned object position."""
        sensed = self.inner.grasp_state()
        rotation = self.rotation(sensed.robot.qpos)
        if sensed.grasped and not self.was_grasped:
            self.offset = rotation.T @ (self.position - sensed.p_pinch)
        if sensed.grasped:
            self.position = sensed.p_pinch + rotation @ self.offset
        self.was_grasped = sensed.grasped
        obj = ObjectState(self.position.copy(), self.rest_z, sensed.obj.mass_kg)
        return replace(sensed, obj=obj)


def install_initial_estimate(session, estimate: SceneEstimate) -> InitialPoseFeedback:
    """Replace acquisition/controller pose inputs before computing the first scripted action."""
    sequence, inner = session.env.sequence, session.env.inner
    raw, controller = inner.unwrapped, inner._controller
    cube = session.world_from_base @ estimate.base_from_cube
    target = session.world_from_base @ estimate.base_from_destination
    rest_z = session.cfg.table_z + session.cfg.cube_side_m / 2
    rotation = lambda q: controller._solver.tcp_pose(q)[1]
    feedback = InitialPoseFeedback(sequence.backend, cube.position, rest_z, rotation)
    sequence.backend = sequence.physical = raw.backend = feedback
    controller._solver.cube_yaw = lambda: cube.yaw
    controller.reset()
    session.env.set_destination(target.position[:2])
    refresh_controller(session)
    return feedback


def refresh_controller(session) -> None:
    """Refresh cached scripted observation after a setup transition, without resetting the cube."""
    raw, inner = session.env.inner.unwrapped, session.env.inner
    raw._state = raw.backend.grasp_state()
    inner._obs, inner._base = raw._observation(), None


def transition_clear(session) -> bool:
    """During open-hand setup transitions, reject robot/table or any robot/cube contact."""
    sequence = session.env.sequence
    if sequence.contacts()[1] or sequence.backend.has_warnings():
        return False
    for contact in sequence.backend.data.contact:
        pair = {int(sequence.backend.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)}
        if sequence.cube in pair and bool(pair & sequence.robot_bodies):
            return False
    return True


def move_configuration(session, desired_deg: tuple[float, ...], budget: int = 240) -> bool:
    """Bounded checked joint transition; unchanged gain, gravity, rate and clearance checks."""
    sequence, controller = session.env.sequence, session.env.inner._controller
    target = np.deg2rad(desired_deg)
    corrected = target.copy()
    corrected[:5] = compensate(target[:5], controller.gravity.torque(target), controller.kp,
                                controller._solver._arm_range, controller.options.correction_limit_rad)
    for _ in range(budget):
        state = sequence.backend.grasp_state()
        if np.max(np.abs(state.robot.qpos - target)) < np.deg2rad(2.):
            return transition_clear(session)
        command = state.robot.q_cmd + np.clip(corrected - state.robot.q_cmd, -.02, .02)
        if not sequence.safe_command(state.robot.q_cmd, command) or not transition_clear(session):
            return False
        sequence.backend.apply_delta(command[:5] - state.robot.q_cmd[:5])
        sequence.backend.apply_gripper_delta(float(command[-1] - state.robot.q_cmd[-1]))
        sequence.backend.step()
    return False


def prepare_acquisition(session, estimate: SceneEstimate) -> bool:
    """Capture in observation pose, then return open to baseline home before its original timed script."""
    install_initial_estimate(session, estimate)
    if not move_configuration(session, SimConfig().initial_deg):
        return False
    session.env.inner._controller.reset()
    refresh_controller(session)
    return True
