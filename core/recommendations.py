"""Reversible styling experiments and a reproducible frontal portrait rubric.

These are explicit design choices. Neither the rubric nor the styling rules
use simulated faces, population statistics or attractiveness labels.
"""

from __future__ import annotations

import math

RUBRIC = "frontal-portrait-v1"
MAX_POINTS = 25
GOALS = {"balance": "Balance the silhouette", "eyes": "Emphasize the eyes", "jaw": "Define the jawline"}


def _valid_pair(values, maximum):
    return (isinstance(values, list) and len(values) == 2
            and all(type(v) in (int, float) and 0 < v <= maximum for v in values))


def _part(key, label, reading, target, action, loss):
    """Round lost points half up, with at least one lost outside the band."""
    earned = None
    if loss is not None:
        loss = min(1.0, max(0.0, loss))
        earned = MAX_POINTS - (max(1, math.floor(round(MAX_POINTS * loss, 10) + 0.5)) if loss else 0)
    return {
        "key": key, "label": label, "reading": reading, "target": target,
        "earned": earned, "available": None if earned is None else MAX_POINTS - earned,
        "action": action if earned != MAX_POINTS else None,
    }


def _pose_part(angles):
    loss, reading = None, None
    action = "Keep the entire face visible and look straight into the lens."
    if angles:
        axis = max(angles, key=lambda k: abs(angles[k]))
        angle = round(abs(angles[axis]), 1)
        loss = (angle - 2) / 13
        reading = f"{axis.capitalize()} {angle:.1f}°"
        action = {
            "pitch": "Move the lens to eye level and bring your chin back to a neutral position.",
            "yaw": "Turn your shoulders toward the camera and face the lens straight on.",
            "roll": "Level the camera grid and line up your eyes with a horizontal grid line.",
        }[axis]
    return _part("pose", "Head angle", reading, "Each angle within 2°", action, loss)


def _composition_parts(data, in_frame):
    offset = height = None
    frame = data.get("frame_px")
    points = data["points"]
    if in_frame and _valid_pair(frame, 100_000) and len(points) == 478:
        width, rows = frame
        anchors = [points[i] for i in (234, 454, 10, 152)]
        if all(isinstance(p, list) and len(p) == 2
               and all(type(x) in (int, float) and 0 <= x <= cap for x, cap in zip(p, frame))
               for p in anchors):
            left, right, top, chin = anchors
            if right[0] > left[0] and chin[1] > top[1]:
                offset = round(100 * ((left[0] + right[0]) / (2 * width) - .5), 1)
                height = round(100 * (chin[1] - top[1]) / rows, 1)
    center = _part(
        "center", "Centering",
        None if offset is None else f"{abs(offset):.1f}% off center",
        "Within 4% of frame width",
        "Include both cheeks in the frame." if offset is None else
        f"Shift the crop toward the {'left' if offset < 0 else 'right'} side of the image "
        "until the cheeks sit equally far from the edges.",
        None if offset is None else (abs(offset) - 4) / 16,
    )
    size = _part(
        "size", "Portrait crop",
        None if height is None else f"{height:.1f}% of frame height",
        "Forehead to chin at 50–70%",
        "Leave space around the whole face." if height is None else
        "Crop the original more tightly above and below the face. Keep the camera distance the same."
        if height < 50 else "Widen the crop or step back to leave space above the forehead and below the chin.",
        None if height is None else (abs(height - 60) - 10) / 30,
    )
    return center, size


def _lighting_part(samples, in_frame):
    loss, reading = None, None
    action = "Use even, diffuse light with both cheeks visible and try the original image."
    if in_frame and _valid_pair(samples, 255):
        left, right = samples
        difference = round(100 * abs(left - right) / max(left, right), 1)
        loss = (difference - 10) / 40
        reading = f"{difference:.1f}% difference"
        side = "left" if left < right else "right"
        action = (f"Turn toward a diffuse window or bounce light with a white card on the darker "
                  f"side (image {side}). Check for hair or a shadow over that cheek.")
    return _part("light", "Even lighting", reading, "Cheek difference ≤10%", action, loss)


def portrait_score(data, screen):
    """Only a complete set of four observations earns a comparable total."""
    parts = [
        _pose_part(screen["estimated_degrees"]),
        *_composition_parts(data, screen["in_frame"]),
        _lighting_part(data.get("cheek_luma"), screen["in_frame"]),
    ]
    complete = all(item["earned"] is not None for item in parts)
    parts.sort(key=lambda part: -1 if part["earned"] is None else part["earned"])
    return {
        "rubric": RUBRIC, "max_per_part": MAX_POINTS,
        "score": sum(item["earned"] for item in parts) if complete else None,
        "parts": parts,
    }


def _styling(metrics):
    """Choose experiment variants. Thresholds are design cues, never scored."""
    # Use the same precision in the decision and the human-readable cue.
    def cue(key, digits=3):
        record = next((item for item in metrics if item["key"] == key), None)
        if record and record["status"] == "measured" and 0 < record["value"] < 10:
            return round(record["value"], digits) or None
        return None

    width = cue("fwhr", 2)
    gap = cue("intercanthal_to_outer_eye_span")
    jaw = cue("jaw_outline_to_cheek_width")
    if gap is not None and gap >= 1:
        gap = None
    if jaw is not None and jaw > 1.2:
        jaw = None

    def tip(area, title, why, action, metric=None):
        return {"area": area, "title": title, "why": why, "action": action, "metric": metric}

    if width is None:
        hair = tip("Hair & silhouette", "Compare two silhouettes", "Try changing one part of the outer frame.",
                   "Take one photo with the sides tucked back and another with the sides loose. "
                   "Choose the outline that best frames your face.")
    elif width >= 2:
        hair = tip("Hair & silhouette", "Try more height at the crown", f"Cheek span is {width:.2f}× the brow-to-lip height. "
                   "A vertical accent can offset the horizontal line.",
                   "Sweep the sides back and lift the roots slightly at the crown. "
                   "Compare with your usual part in the same light.", "fwhr")
    else:
        hair = tip("Hair & silhouette", "Try a little width at the temples", f"Cheek span is {width:.2f}× the brow-to-lip height. "
                   "A side accent can add horizontal emphasis.",
                   "Keep the crown low and let a little volume sit beside the temples. "
                   "If you wear frames, try a stronger horizontal top rim.", "fwhr")

    if gap is None:
        eyes = tip("Brows & eyewear", "Frame the eyes", "Compare where you place the strongest contrast.",
                   "Brush the brows into place with a clean spoolie. Compare a photo with your "
                   "usual framing against one with your hair away from your eyes.")
    else:
        if gap < .30:
            focus = "Try outer-corner accents"
            action = ("Brush the brow tails outward or try glasses with a light bridge and darker temples. "
                      "Check whether the outer corners draw more attention.")
        elif gap > .38:
            focus = "Bring contrast toward the center"
            action = ("Try frames with a visible bridge and quieter outer rims, or brush the inner brows "
                      "upward. Compare where your gaze lands first.")
        else:
            focus = "Follow the brow line"
            action = ("Brush the brows along their natural arc or compare thin frames with a defined "
                      "upper rim. Keep the eyes clear of the rim.")
        eyes = tip("Brows & eyewear", focus, f"The inner eye gap spans {gap:.1%} of the outer eye span. "
                   "Contrast placement is one way to frame that space.", action, "intercanthal_to_outer_eye_span")

    if jaw is None:
        outline = tip("Collar & grooming", "Separate the jaw from the neckline", "Test the outline against the background.",
                      "Try an open collar and sweep hair away from the jaw. Compare with a higher neckline.")
    elif jaw < .80:
        outline = tip("Collar & grooming", "Emphasize the jaw corners", f"Jaw outline width is {jaw:.1%} of cheek width. "
                      "Side accents can give the lower outline more visual width.",
                      "Try a wider collar or tuck hair behind the ears. If you wear a beard, brush volume "
                      "toward the corners instead of concentrating it at the chin.", "jaw_outline_to_cheek_width")
    else:
        outline = tip("Collar & grooming", "Trace a clean lower edge", f"Jaw outline width is {jaw:.1%} of cheek width. "
                      "A clear neckline can bring out the existing outline.",
                      "Try an open V neckline and move hair away from the jaw. If you wear a beard, "
                      "comb the sides close and compare with a fuller finish.", "jaw_outline_to_cheek_width")

    return {
        "balance": [hair, eyes, outline],
        "eyes": [eyes, tip("Hair & parting", "Open up the eye area", "An unobstructed brow is easier to compare.",
                         "Sweep a fringe to one side or move your part slightly. Check whether the "
                         "eyes are the first thing you notice in a small thumbnail.")],
        "jaw": [outline, tip("Light & shadow", "Use a gentle edge shadow", "A slight shadow can separate chin and neck.",
                            "Keep the lens level and try a broad light just above eye height. "
                            "Compare with straight-on light while keeping your head still.")],
    }


def recommendations(data, report):
    screened = report["status"] == "screened"
    plans = _styling(report["metrics"] if screened else [])
    return {
        "portrait": portrait_score(data, report["screening"]),
        "style_basis": "screened" if screened else "general",
        "goals": {key: {"label": label, "tips": plans[key]} for key, label in GOALS.items()},
        "selected_goal": "balance",
    }
