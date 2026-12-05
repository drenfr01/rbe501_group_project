"""OpenCV 36h11 pixels and IPPE square pose estimation from RGB images only."""

from dataclasses import dataclass

import cv2
import numpy as np

from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.geometry import Pose

DICTIONARY_ID = cv2.aruco.DICT_APRILTAG_36h11
WHITE_BORDER_RATIO = 1.25  # 6 payload + 2 black border modules, plus 2 white modules.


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

    def __init__(self, max_reprojection_px: float = 2.) -> None:
        """Configure subpixel refinement without any simulation dependencies."""
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY_ID), params)
        self.max_reprojection_px = max_reprojection_px

    def detect(self, frame: CameraFrame, sizes: dict[int, float]) -> list[Detection]:
        """Ignore unknown IDs and invalid poses explicitly; missing tags stay missing."""
        gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return []
        result = []
        for tag_id, points in zip(ids.ravel(), corners):
            if int(tag_id) in sizes:
                measured = self.estimate(int(tag_id), points.reshape(4, 2), frame, sizes[int(tag_id)])
                if measured is not None:
                    result.append(measured)
        return result

    def estimate(self, tag_id: int, corners: np.ndarray, frame: CameraFrame, size: float) -> Detection | None:
        """Resolve planar alternatives by cheirality/reprojection and expose ambiguity gap."""
        objects = square_corners(size)
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            objects, corners, frame.intrinsic, frame.distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for rvec, tvec in zip(rotations, translations):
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
