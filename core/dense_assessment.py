"""Frontal photo measurements and capture checks for the Pages app.

Coordinates are pixels after image orientation and aspect correction. Distances
describe the image plane. Neither depth nor skeletal anatomy is reconstructed.
See THIRD_PARTY_NOTICES.md for the provenance of the reflection map.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from core.analytics import _optimal_rotation
from core.recommendations import recommendations
from core.frontal_assessment import MIN_SPAN, _distance, _metric, _normalized_landmarks

DENSE_SCHEMA = "mediapipe-478-frontal-v1"
POSE_LIMIT_DEG = 3.0
# Experimental retake heuristics, not calibrated expression probabilities.
EXPRESSION_LIMITS = {
    "jawOpen": 0.15,
    "mouthSmileLeft": 0.25,
    "mouthSmileRight": 0.25,
    "mouthPucker": 0.35,
    "eyeBlinkLeft": 0.35,
    "eyeBlinkRight": 0.35,
}

# Exact (-x, y, z) matches in the pinned canonical OBJ. Its first 248
# vertices contain the midline plus one side. The remaining 220 mirror
# the non-midline vertices in order. Iris vertices are outside that model.
_MIDLINE = frozenset((0, 1, 2, 4, 5, 6, *range(8, 20), 94, 151, 152, 164, 168, 175, 195, 197, 199, 200))


def _mirror_indices() -> tuple[int, ...]:
    indices = list(range(468))
    side = (i for i in range(248) if i not in _MIDLINE)
    for a, b in zip(side, range(248, 468), strict=True):
        indices[a], indices[b] = b, a
    return tuple(indices)


MIRROR_INDICES = _mirror_indices()


def _mirror_rms(points: np.ndarray, cheek: float) -> float | None:
    """Pair homologues, reflect once, then fit only a proper planar rotation."""
    if cheek <= MIN_SPAN:
        return None
    base = points[:468] - points[:468].mean(axis=0)
    if np.linalg.matrix_rank(base, tol=MIN_SPAN) < 2:
        return None
    reflected = base[list(MIRROR_INDICES)] * [-1, 1]
    aligned = reflected @ _optimal_rotation(reflected, base)
    return float(np.linalg.norm(aligned - base) / math.sqrt(len(base)))


def dense_metrics(landmarks: Any) -> list[dict]:
    """Compute projected ratios, roll-relative angles and reflected RMS."""
    points = _normalized_landmarks(landmarks, count=478)

    def distance(a, b):
        return _distance(points, a, b)

    outer = distance(33, 263)
    cheek = distance(234, 454)
    ipd = distance(468, 473)
    axis = (points[263] - points[33]) / outer if outer > MIN_SPAN else None

    def tilt(inner, lateral, side):
        if axis is None:
            return None
        delta = points[lateral] - points[inner]
        outward = side * float(delta @ axis)
        up = float(delta @ [axis[1], -axis[0]])
        return math.degrees(math.atan2(up, outward)) if outward > MIN_SPAN else None

    # Distance perpendicular to the line joining the two iris centres.
    midface = None
    if ipd > MIN_SPAN:
        eye_axis = (points[473] - points[468]) / ipd
        lip_center = (points[13] + points[14]) / 2
        height = float((lip_center - points[468]) @ [-eye_axis[1], eye_axis[0]])
        if height > MIN_SPAN:
            midface = height

    rms = _mirror_rms(points, cheek)
    metrics = [
        _metric("fwhr", "Facial width / upper height", cheek, distance(9, 0),
                [234, 454, 9, 0], "Cheek span divided by the midbrow to upper-lip span (fWHR proxy)."),
        _metric("midface_to_ipd", "Midface height / iris span", midface, ipd,
                [468, 473, 13, 14], "Perpendicular distance from the iris line to the lip opening midpoint, divided by iris spacing."),
        _metric("ipd_to_cheek_width", "Iris span / cheek width", ipd, cheek,
                [468, 473, 234, 454], "Iris centres approximate the pupils. Gaze and perspective affect this ratio."),
        _metric("intercanthal_to_outer_eye_span", "Eye spacing", distance(133, 362), outer,
                [133, 362, 33, 263], "Inner eye-corner span divided by outer eye-corner span."),
        _metric("viewer_left_eye_tilt_deg", "Canthal tilt · viewer left", tilt(133, 33, -1), 1,
                [133, 33, 263], "Relative to the outer-corner line. Positive means the outer corner is higher.", "degrees"),
        _metric("viewer_right_eye_tilt_deg", "Canthal tilt · viewer right", tilt(362, 263, 1), 1,
                [362, 263, 33], "Both sides use the same upward-positive convention.", "degrees"),
        _metric("jaw_outline_to_cheek_width", "Jaw outline / cheek width", distance(172, 397), cheek,
                [172, 397, 234, 454], "Projected width across the lower jaw contour. Skeletal gonion is unobserved."),
        _metric("lower_outline_to_cheek_width", "Chin outline / cheek width", distance(148, 377), cheek,
                [148, 377, 234, 454], "Lower outline near the chin. These two points are close to the tip."),
        _metric("mirror_rms_pct", "Mirror asymmetry", None if rms is None else 100 * rms, cheek,
                [234, 454], "RMS separation of 468 reflected, re-paired and aligned vertices as a percentage of cheek width.",
                "% of cheek span"),
    ]
    # Coincident width landmarks are detector failures. True zero tilt and
    # exact bilateral symmetry, on the other hand, are meaningful results.
    for metric in metrics:
        if metric["unit"] == "ratio" and distance(*metric["landmark_indices"][:2]) <= MIN_SPAN:
            metric.update(value=None, status="unavailable", reason="Required span is too small.")
    return metrics


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pose_angles(matrix: Any) -> dict[str, float]:
    """Read the column-major MediaPipe similarity transform as Rz @ Ry @ Rx."""
    if not isinstance(matrix, list) or len(matrix) != 16 or not all(map(_finite, matrix)):
        raise ValueError("Expected a finite 4 by 4 facial transform.")
    transform = np.reshape(np.asarray(matrix, dtype=float), (4, 4), order="F")
    if not np.allclose(transform[3], [0, 0, 0, 1], rtol=0, atol=1e-6):
        raise ValueError("Invalid homogeneous transform.")
    u, scales, vt = np.linalg.svd(transform[:3, :3])
    rotation = u @ vt
    if (not np.all(np.isfinite(scales)) or scales[-1] < 1e-8
            or scales[0] / scales[-1] > 1.01 or np.linalg.det(rotation) < 0):
        raise ValueError("Facial transform is not a proper similarity.")
    horizontal = math.hypot(rotation[0, 0], rotation[1, 0])
    if horizontal < 1e-8:
        raise ValueError("Ambiguous head pose.")
    return {
        "yaw": math.degrees(math.atan2(-rotation[2, 0], horizontal)),
        "pitch": math.degrees(math.atan2(rotation[2, 1], rotation[2, 2])),
        "roll": math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
    }


def screen_capture(capture: dict) -> dict:
    """Fail closed for comparisons. Keep exploratory viewing a separate choice."""
    reasons = []
    try:
        angles = pose_angles(capture.get("transform"))
    except (ValueError, OverflowError, np.linalg.LinAlgError):
        angles = None
        reasons.append("Pose unavailable. Retake with the whole face centred.")
    else:
        # Allow only roundoff in the conversion at the excluded 3° boundary.
        if any(abs(value) >= POSE_LIMIT_DEG - 1e-10 for value in angles.values()):
            reasons.append("Face the lens squarely. Each absolute pose angle must be below 3°.")

    scores = capture.get("expression")
    if not isinstance(scores, dict) or any(
        not _finite(scores.get(name)) or not 0 <= scores[name] <= 1 for name in EXPRESSION_LIMITS
    ):
        expression = "unavailable"
        reasons.append("Expression check unavailable.")
    elif any(scores[name] >= limit for name, limit in EXPRESSION_LIMITS.items()):
        expression = "retake"
        raised = {key for key, limit in EXPRESSION_LIMITS.items() if scores[key] >= limit}
        if raised.intersection(("eyeBlinkLeft", "eyeBlinkRight")):
            reasons.append("Try another frame between blinks, looking directly at the lens.")
        if raised.intersection(("mouthSmileLeft", "mouthSmileRight")):
            reasons.append("For the measurement photo, let your smile relax before taking the shot.")
        if raised.intersection(("mouthPucker", "jawOpen")):
            reasons.append("Rest the jaw and let the lips meet gently without pursing them.")
    else:
        expression = "passed"

    distance = capture.get("distance_confirmed") is True
    if not distance:
        reasons.append("Confirm at least 1.5 m (5 ft) between camera and face for comparison.")
    if capture.get("in_frame") is not True:
        reasons.append("Include the entire face in the frame.")
    return {
        "passed": not reasons,
        "estimated_degrees": angles,
        "exclusive_limit_degrees": POSE_LIMIT_DEG,
        "expression_screen": expression,
        "distance_self_reported": distance,
        "in_frame": capture.get("in_frame") is True,
        "reasons": reasons,
    }


def assess_dense_json(payload: str) -> str:
    """Keep raw landmarks, transform and expression coefficients out of reports."""
    try:
        data = json.loads(payload)
        if not isinstance(data, dict) or not isinstance(data.get("points"), list):
            raise ValueError("Missing photo measurements.")
        screening = screen_capture(data)
        allowed = screening["passed"] or data.get("explore") is True
        result = {
            "schema_version": DENSE_SCHEMA,
            "screening": screening,
            "status": "screened" if screening["passed"] else "exploratory" if allowed else "retake",
            "metrics": dense_metrics(data["points"]) if allowed else [],
            "reference_comparisons": [],
        }
        result["recommendations"] = recommendations(data, result)
        return json.dumps(result, allow_nan=False)
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
        return json.dumps({"error": "The photo geometry is invalid. Try a new capture."})


def manual_measurement(mode: str, marks: list) -> dict:
    """Measure a separate, user-traced view. Never synthesize profile points."""
    if mode not in ("thirds_nasion", "thirds_glabella", "profile_angle"):
        raise ValueError("Select a tracing method.")
    count = 3 if mode == "profile_angle" else 4
    if not isinstance(marks, list) or len(marks) != count:
        raise ValueError("Complete the indicated marks.")
    points = _normalized_landmarks(marks, count=count)
    if mode == "profile_angle":
        upper, lower = points[0] - points[1], points[2] - points[1]
        cross = upper[0] * lower[1] - upper[1] * lower[0]
        if abs(cross) <= MIN_SPAN:
            raise ValueError("Mark three distinct, non-collinear contour points.")
        values = {"angle_deg": math.degrees(math.atan2(abs(cross), upper @ lower))}
    else:
        # The user levels the profile before marking. Project onto image y,
        # avoiding the extra length introduced by a protruding nose or chin.
        heights = np.diff(points[:, 1])
        if np.min(heights) <= MIN_SPAN:
            raise ValueError("Mark the four levels in descending order on an upright image.")
        fractions = heights / heights.sum()
        values = dict(zip(("upper", "middle", "lower"), fractions.tolist(), strict=True))
    return {"method": mode, "source": "manual_2d_tracing", "values": values}


def trace_json(payload: str) -> str:
    try:
        data = json.loads(payload)
        return json.dumps(manual_measurement(data["mode"], data["marks"]), allow_nan=False)
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        return json.dumps({"error": str(error)})
