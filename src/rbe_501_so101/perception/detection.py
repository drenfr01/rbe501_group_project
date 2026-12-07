"""OpenCV 36h11 pixels and IPPE square pose estimation from RGB images only."""

from dataclasses import dataclass

import cv2
import numpy as np

from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.geometry import Pose

DICTIONARY_ID = cv2.aruco.DICT_APRILTAG_36h11
WHITE_BORDER_RATIO = 1.25  # 6 payload + 2 black border modules, plus 2 white modules.
FALLBACK_UPSCALE_FACTOR = 2.0
FALLBACK_MIN_PERIMETER_RATE = 0.01
FALLBACK_ADAPTIVE_THRESH_WIN_MAX = 35
FALLBACK_ADAPTIVE_THRESH_WIN_STEP = 4
FALLBACK_ADAPTIVE_THRESH_CONST = 5


def tag_image(tag_id: int, black_pixels: int = 256) -> np.ndarray:
    """Generate the exact dictionary marker, with one white module on every side."""
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY_ID)
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, black_pixels, borderBits=1)
    border = black_pixels // 8
    return cv2.copyMakeBorder(marker, border, border, border, border, cv2.BORDER_CONSTANT, value=255)


def square_corners(size_m: float) -> np.ndarray:
    """IPPE order: top-left, top-right, bottom-right, bottom-left in tag x-right/y-up."""
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=float)


@dataclass(frozen=True)
class Detection:
    """A measured tag pose in OpenCV camera axes (+X right,+Y down,+Z forward)."""

    tag_id: int
    corners: np.ndarray
    camera_from_tag: Pose
    reprojection_px: float
    timestamp_s: float
    ambiguity_gap_px: float

    @property
    def center(self) -> np.ndarray:
        """Mean detected corner location in pixels."""
        return self.corners.mean(axis=0)


class TagDetector:
    """Detect actual pixels and retain positive-depth, lowest-reprojection IPPE pose."""

    dictionary_id = DICTIONARY_ID

    def __init__(self, max_reprojection_px: float = 2., fallback_upscale: float = FALLBACK_UPSCALE_FACTOR) -> None:
        """Configure primary 1x AprilTag detector plus optional upscaled subpixel fallback for small tags."""
        dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY_ID)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

        fb_params = cv2.aruco.DetectorParameters()
        fb_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        fb_params.minMarkerPerimeterRate = FALLBACK_MIN_PERIMETER_RATE
        fb_params.adaptiveThreshWinSizeMax = FALLBACK_ADAPTIVE_THRESH_WIN_MAX
        fb_params.adaptiveThreshWinSizeStep = FALLBACK_ADAPTIVE_THRESH_WIN_STEP
        fb_params.adaptiveThreshConstant = FALLBACK_ADAPTIVE_THRESH_CONST
        self._fallback_detector = cv2.aruco.ArucoDetector(dictionary, fb_params)
        self._fallback_upscale = float(fallback_upscale)
        self.max_reprojection_px = max_reprojection_px

    def detect(self, frame: CameraFrame, sizes: dict[int, float]) -> list[Detection]:
        """Detect expected tags at 1x, falling back to 2x subpixel detection only for missing IDs."""
        gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        result = self._collect_detections(self.detector, gray, frame, sizes, scale=1.0)
        found_ids = {d.tag_id for d in result}
        missing = {tid: sz for tid, sz in sizes.items() if tid not in found_ids}
        if missing and self._fallback_upscale > 1.0:
            upscaled = cv2.resize(
                gray, (0, 0), fx=self._fallback_upscale, fy=self._fallback_upscale, interpolation=cv2.INTER_CUBIC
            )
            result.extend(self._collect_detections(self._fallback_detector, upscaled, frame, missing, self._fallback_upscale))
        return result

    def _collect_detections(
        self,
        detector: cv2.aruco.ArucoDetector,
        gray: np.ndarray,
        frame: CameraFrame,
        sizes: dict[int, float],
        scale: float,
    ) -> list[Detection]:
        """Run `detector`, map corners back to native pixels, and filter by IPPE reprojection."""
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return []
        result: list[Detection] = []
        for tag_id, points in zip(ids.ravel(), corners, strict=True):
            tid = int(tag_id)
            if tid not in sizes:
                continue
            native_pts = (points.reshape(4, 2) + 0.5) / scale - 0.5 if scale != 1.0 else points.reshape(4, 2)
            measured = self.estimate(tid, native_pts, frame, sizes[tid])
            if measured is not None:
                result.append(measured)
        return result

    def estimate(self, tag_id: int, corners: np.ndarray, frame: CameraFrame, size: float) -> Detection | None:
        """Resolve planar alternatives by cheirality/reprojection and expose ambiguity gap."""
        objects = square_corners(size)
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            objects, corners, frame.intrinsic, frame.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for rvec, tvec in zip(rotations, translations, strict=True):
            rotation = cv2.Rodrigues(rvec)[0]
            if np.min((objects @ rotation.T + tvec.ravel())[:, 2]) <= 0:
                continue
            projected = cv2.projectPoints(objects, rvec, tvec, frame.intrinsic, frame.distortion)[0].reshape(4, 2)
            error = float(np.sqrt(np.mean(np.sum((projected - corners)**2, axis=1))))
            if np.isfinite(error):
                candidates.append((error, Pose.of(rotation, tvec.ravel())))
        candidates.sort(key=lambda item: item[0])
        if not candidates or candidates[0][0] > self.max_reprojection_px:
            return None
        gap = candidates[1][0] - candidates[0][0] if len(candidates) > 1 else float("inf")
        return Detection(tag_id, corners.copy(), candidates[0][1], candidates[0][0], frame.timestamp_s, gap)
