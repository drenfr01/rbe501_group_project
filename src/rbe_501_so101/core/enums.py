"""Canonical Layer 0 `StrEnum` definitions shared across perception, control, planning, and tasks."""

from __future__ import annotations

from enum import StrEnum


class RlResidualPhase(StrEnum):
    """Active manipulation phases in which a residual RL policy may intervene."""

    DESCEND = "descend"
    LIFT = "lift"
    CARRY = "carry"
    LOWER = "lower"


class PlannedSegmentPhase(StrEnum):
    """Canonical segment names produced by `MotionPlanner`."""

    HOVER_CUBE = "hover_cube"
    DESCEND = "descend"
    LIFT = "lift"
    CARRY = "carry"
    LOWER = "lower"
    LOWER_APPROACH = "lower_approach"
    RETREAT = "retreat"


class SkillPhase(StrEnum):
    """Task and skill state-machine phases logged in transitions and step traces."""

    INIT = "init"
    PARK = "park"
    OBSERVE = "observe"
    HOVER = "hover"
    SETTLE = "settle"
    CLOSE = "close"
    HOLD = "hold"
    DESCEND = "descend"
    LIFT = "lift"
    CARRY = "carry"
    LOWER = "lower"
    LOWER_APPROACH = "lower_approach"
    LOWER_GUARDED = "lower_guarded"
    LOWER_RELAXED = "lower_relaxed"
    RELEASE = "release"
    RETREAT = "retreat"
    VERIFY = "verify"
    ABORT = "abort"
    RETRY_RECOVER = "retry_recover"
    OBSERVATION = "observation"
    RUN = "run"

    def to_rl_phase(self) -> RlResidualPhase | None:
        """Map active skill phases to their corresponding `RlResidualPhase`, or `None` if inactive."""
        return _SKILL_TO_RL_PHASE.get(self)


_SKILL_TO_RL_PHASE: dict[SkillPhase, RlResidualPhase] = {
    SkillPhase.DESCEND: RlResidualPhase.DESCEND,
    SkillPhase.LIFT: RlResidualPhase.LIFT,
    SkillPhase.CARRY: RlResidualPhase.CARRY,
    SkillPhase.LOWER: RlResidualPhase.LOWER,
}


class LoweringStatus(StrEnum):
    """State of the proprioceptive Guarded Move during `LOWER`."""

    DESCENDING = "descending"
    RELAXING = "relaxing"
    READY_TO_RELEASE = "ready_to_release"
    TIMEOUT = "timeout"


class TouchdownTrigger(StrEnum):
    """Reason a proprioceptive Guarded Move transitioned to relaxation or timeout."""

    NONE = ""
    LOWER_TIMEOUT = "lower_timeout"
    PROPRIOCEPTIVE_Z_STALL = "proprioceptive_z_stall"
    CALIBRATED_FLOOR = "calibrated_floor"


class TaskName(StrEnum):
    """Registered manipulation task identifiers."""

    PICK_PLACE = "pick_place"
    STACKING = "stacking"


class ObsSchema(StrEnum):
    """Versioned RL observation contract identifiers."""

    REAL_PICK_PLACE_V1 = "real_pick_place_v1"
    STACK_V1 = "stack_v1"


class WorkspaceZoneId(StrEnum):
    """Named workspace drop/target zone identifiers."""

    DESTINATION = "destination"


class PhysicalSetupStatus(StrEnum):
    """Verification status markers for `physical_setup.json`."""

    MEASURED = "MEASURED_FOR_LOCALIZATION_VALIDATION"


class AprilTagDictionary(StrEnum):
    """Supported OpenCV AprilTag dictionary names."""

    DICT_36H11 = "DICT_APRILTAG_36h11"


class AnchorMode(StrEnum):
    """Table anchor localization mode (`primary` single tag vs. `joint` multi-tag)."""

    PRIMARY = "primary"
    JOINT = "joint"


class LocalizationSource(StrEnum):
    """Provenance tag indicating which perception/sim backend localized an object."""

    APRILTAG_PLANAR = "apriltag_planar"
    CV_CUBE_3D = "cv_cube_3d"
    SIM_GROUND_TRUTH = "sim_ground_truth"
    YOLO_SEG = "yolo_seg"
    GEMINI_ER = "gemini_er"


class FailureCategory(StrEnum):
    """Typed failure taxonomy for deterministic experiment and paper-table aggregation."""

    NONE = "none"
    CALIBRATION_DRIFT = "calibration_drift"
    HARDWARE_PREFLIGHT = "hardware_preflight"
    PERCEPTION_MISS = "perception_miss"
    OOD_SILHOUETTE = "ood_silhouette"
    HEIGHT_MISCLASS = "height_misclass"
    ID_SWAP = "id_swap"
    IK_UNREACHABLE = "ik_unreachable"
    GRASP_MISS = "grasp_miss"
    CARRY_SLIP = "carry_slip"
    LOWER_TIMEOUT_HIGH = "lower_timeout_high"
    JAW_OPEN_FAILED = "jaw_open_failed"
    TOWER_TOPPLE = "tower_topple"
    SAFETY_ABORT = "safety_abort"
    VLM_INVALID_TOOL = "vlm_invalid_tool"
    VLM_API_ERROR = "vlm_api_error"


class ActionMode(StrEnum):
    """Reach environment action parameterization."""

    DELTA = "delta"
    RESIDUAL_IK = "residual_ik"


class MassMode(StrEnum):
    """Simulated object mass sampling mode."""

    FIXED = "fixed"
    RANDOM = "random"


class TimeScalingProfile(StrEnum):
    """Normalized path time-scaling schedule."""

    MINIMUM_JERK = "minimum_jerk"
    TRAPEZOIDAL = "trapezoidal"
    LINEAR = "linear"


class RenderMode(StrEnum):
    """Gymnasium / MuJoCo rendering modes."""

    HUMAN = "human"
    RGB_ARRAY = "rgb_array"
