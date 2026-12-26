"""Numerical oracles for the opt-in portrait score and styling rules."""

import json

import pytest

from core.dense_assessment import assess_dense_json
from core.recommendations import RUBRIC
from tests.test_dense_assessment import capture, matrix


def photo():
    data = capture()
    data["frame_px"] = [1000, 1000]
    data["points"][10] = [500, 200]
    data["points"][152] = [500, 800]
    data["cheek_luma"] = [90, 100]
    return data


def assess(data):
    return json.loads(assess_dense_json(json.dumps(data)))


def rubric(data):
    return assess(data)["recommendations"]["portrait"]


def test_full_credit_and_export_privacy():
    report = assess(photo())
    plan = report["recommendations"]
    assert plan["style_basis"] == "screened" and plan["selected_goal"] == "balance"
    assert plan["portrait"]["rubric"] == RUBRIC
    assert plan["portrait"]["score"] == 100
    assert all(part["earned"] == 25 and part["available"] == 0 and part["action"] is None
               for part in plan["portrait"]["parts"])
    assert [tip["metric"] for tip in plan["goals"]["balance"]["tips"]] == [
        "fwhr", "intercanthal_to_outer_eye_span", "jaw_outline_to_cheek_width",
    ]
    for key in ("points", "transform", "cheek_luma", "frame_px", "expression", "rating", "saved"):
        assert f'"{key}":' not in json.dumps(report)


@pytest.mark.parametrize("left,right,side", [(70, 100, "left"), (200, 140, "right")])
def test_lighting_points_and_direction_are_relative(left, right, side):
    result = rubric({**photo(), "cheek_luma": [left, right]})
    first = result["parts"][0]
    assert first["key"] == "light" and first["earned"] == 12
    assert first["available"] == 13 and f"image {side}" in first["action"]
    assert result["score"] == 87


def test_priority_order_and_monotonic_changes():
    data = photo()
    data["points"][234][0] += 90
    data["points"][454][0] += 90
    data["points"][152][1] = 400
    data["cheek_luma"] = [60, 100]
    data["transform"] = matrix(0, 0, -4)
    score = rubric(data)
    assert [part["key"] for part in score["parts"]] == ["size", "light", "center", "pose"]
    assert [part["available"] for part in score["parts"]] == [25, 19, 8, 4]
    assert score["score"] == 44
    assert "tightly" in score["parts"][0]["action"]
    assert "right" in score["parts"][2]["action"]
    assert "grid" in score["parts"][3]["action"]
    data["points"][152][1] = 800
    assert rubric(data)["score"] == 69
    data["cheek_luma"] = [95, 100]
    assert rubric(data)["score"] == 88
    data["points"][10][1] = 30
    crop = next(p for p in rubric(data)["parts"] if p["key"] == "size")
    assert "Widen" in crop["action"]


@pytest.mark.parametrize("field,bad", [
    ("cheek_luma", [True, 40]), ("cheek_luma", [0, 100]), ("cheek_luma", [1, 256]),
    ("cheek_luma", [float("nan"), 40]), ("cheek_luma", None), ("cheek_luma", [99]),
    ("frame_px", []), ("frame_px", [20, 40]), ("frame_px", ["1000", 1000]),
    ("in_frame", False), ("transform", None),
])
def test_missing_inputs_never_reweight_partial_scores(field, bad):
    score = rubric({**photo(), field: bad})
    assert score["score"] is None
    assert score["parts"][0]["earned"] is None
    assert score["parts"][0]["available"] is None and score["parts"][0]["action"]


@pytest.mark.parametrize("explore", [True, False])
def test_failed_checks_never_personalize_or_change_scores_for_checkbox(explore):
    report = assess({**photo(), "distance_confirmed": False, "explore": explore})
    assert report["status"] == ("exploratory" if explore else "retake")
    assert bool(report["metrics"]) == explore
    plan = report["recommendations"]
    assert plan["style_basis"] == "general"
    assert plan["portrait"] == rubric(photo())
    assert all(tip["metric"] is None for goal in plan["goals"].values() for tip in goal["tips"])


def test_styling_choices_follow_observed_features_without_awarding_points():
    data = photo()
    original = assess(data)["recommendations"]
    data["points"][0][1] = 760
    data["points"][133][0], data["points"][362][0] = 420, 580
    data["points"][172][0], data["points"][397][0] = 150, 850
    changed = assess(data)["recommendations"]
    assert changed["portrait"] == original["portrait"]
    old_tips = original["goals"]["balance"]["tips"]
    new_tips = changed["goals"]["balance"]["tips"]
    assert all(old["action"] != new["action"] for old, new in zip(old_tips, new_tips, strict=True))
    assert changed["goals"]["eyes"]["tips"][0] == new_tips[1]
    assert changed["goals"]["jaw"]["tips"][0] == new_tips[2]
    data["points"][133][0], data["points"][362][0] = 400, 600
    middle = assess(data)["recommendations"]["goals"]["eyes"]["tips"][0]
    assert middle["action"] not in (old_tips[1]["action"], new_tips[1]["action"])


def test_missing_measurement_falls_back_individually():
    data = photo()
    data["points"][133] = data["points"][362]
    tips = assess(data)["recommendations"]["goals"]["balance"]["tips"]
    assert [tip["metric"] for tip in tips] == ["fwhr", None, "jaw_outline_to_cheek_width"]
    assert "%" not in tips[1]["why"]


def test_square_crop_is_independent_of_pixel_resolution():
    original = photo()
    scaled = {**original, "points": [[x * 2, y * 2] for x, y in original["points"]], "frame_px": [2000, 2000]}
    assert rubric(scaled) == rubric(original)


@pytest.mark.parametrize("field,advice", [
    ("jawOpen", "lips"), ("mouthPucker", "lips"), ("mouthSmileLeft", "smile"),
    ("mouthSmileRight", "smile"), ("eyeBlinkLeft", "blinks"), ("eyeBlinkRight", "blinks"),
])
def test_targeted_retake_feedback_does_not_rate_expressions(field, advice):
    data = photo()
    data["expression"][field] = .5
    result = assess(data)
    assert result["status"] == "retake"
    assert len(result["screening"]["reasons"]) == 1
    assert advice in result["screening"]["reasons"][0]
    assert result["recommendations"]["portrait"]["score"] == 100


def test_displayed_threshold_values_choose_stable_tips_and_full_credit():
    data = photo()
    data["points"][133][0], data["points"][362][0] = 410, 590
    data["points"][172][0], data["points"][397][0] = 180, 820
    data["points"][152][1] = 700
    data["transform"] = matrix(2)
    plan = assess(data)["recommendations"]
    tips = plan["goals"]["balance"]["tips"]
    assert "crown" in tips[0]["title"] and "brow line" in tips[1]["title"]
    assert "edge" in tips[2]["title"]
    assert plan["portrait"]["score"] == 100
    data["points"][133][0], data["points"][362][0] = 386, 614
    assert assess(data)["recommendations"]["goals"]["eyes"]["tips"][0]["title"] == tips[1]["title"]
