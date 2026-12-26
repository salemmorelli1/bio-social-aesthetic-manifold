"""Independent numerical and failure oracles for the local photo route."""

import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from core.dense_assessment import (
    EXPRESSION_LIMITS, MIRROR_INDICES, assess_dense_json, dense_metrics,
    manual_measurement, pose_angles, screen_capture, trace_json,
)
from core.reference_stats import compare_references, compare_references_json


def mesh():
    """Symmetric test pattern with deliberately distinct iris, eye and chin points."""
    points = np.full((478, 2), 500.0)
    for index, opposite in enumerate(MIRROR_INDICES):
        if index < opposite:
            x = 30 + index
            points[index] = [500 - x, 300 + index]
            points[opposite] = [500 + x, 300 + index]
    for index, x, y in [
        (33, 200, 400), (133, 350, 420), (234, 100, 500), (148, 430, 800),
        (172, 200, 750), (9, 500, 300), (0, 500, 700), (13, 500, 710), (14, 500, 730),
    ]:
        points[index] = [x, y]
        points[MIRROR_INDICES[index]] = [1000 - x, y]
    points[468] = [300, 400]
    points[473] = [700, 400]
    return points


def metrics(points):
    return {m["key"]: m["value"] for m in dense_metrics(points)}


def matrix(x=0, y=0, z=0):
    transform = np.eye(4)
    transform[:3, :3] = 1.2 * Rotation.from_euler("xyz", [x, y, z], degrees=True).as_matrix()
    transform[:3, 3] = [2, -1, -65]
    return transform.flatten(order="F").tolist()


def capture():
    return {
        "points": mesh().tolist(), "in_frame": True, "distance_confirmed": True,
        "transform": matrix(), "expression": dict.fromkeys(EXPRESSION_LIMITS, 0),
    }


def screened():
    return json.loads(assess_dense_json(json.dumps(capture())))


def test_expected_measurements_and_mirror_permutation():
    assert len(MIRROR_INDICES) == 468
    assert sum(i == j for i, j in enumerate(MIRROR_INDICES)) == 28
    assert all(MIRROR_INDICES[j] == i for i, j in enumerate(MIRROR_INDICES))
    assert [MIRROR_INDICES[i] for i in (33, 133, 234, 148, 172, 61)] == [263, 362, 454, 377, 397, 291]
    angle = math.degrees(math.atan2(20, 150))
    assert metrics(mesh()) == pytest.approx({
        "fwhr": 2, "midface_to_ipd": .8, "ipd_to_cheek_width": .5,
        "intercanthal_to_outer_eye_span": .5, "viewer_left_eye_tilt_deg": angle,
        "viewer_right_eye_tilt_deg": angle, "jaw_outline_to_cheek_width": .75,
        "lower_outline_to_cheek_width": .175, "mirror_rms_pct": 0,
    }, abs=1e-11)


def test_asymmetry_displaces_one_side_and_survives_similarity_transform():
    points = mesh()
    points[133, 1] -= 31
    values = metrics(points)
    assert values["viewer_left_eye_tilt_deg"] < 0 < values["viewer_right_eye_tilt_deg"]
    assert values["mirror_rms_pct"] > 0.1
    angle = 1.4
    r = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert metrics((points @ r) * 3.7 + [-600, 200]) == pytest.approx(values, abs=1e-11)
    assert metrics(points + [1e13, -1e13]) == pytest.approx(values, abs=1e-11)
    # Iris points are absent from the canonical 468-vertex geometry.
    points[473] = points[468]
    changed = metrics(points)
    assert changed["midface_to_ipd"] is None and changed["ipd_to_cheek_width"] is None
    assert changed["mirror_rms_pct"] == pytest.approx(values["mirror_rms_pct"])


@pytest.mark.parametrize("a,b,key", [
    (9, 0, "fwhr"), (33, 263, "viewer_right_eye_tilt_deg"),
    (234, 454, "mirror_rms_pct"), (133, 362, "intercanthal_to_outer_eye_span"),
    (172, 397, "jaw_outline_to_cheek_width"),
])
def test_degenerate_spans_do_not_become_zero_scores(a, b, key):
    points = mesh()
    points[a] = points[b]
    result = metrics(points)
    assert result[key] is None
    assert result["midface_to_ipd"] == pytest.approx(.8)


@pytest.mark.parametrize("bad", [True, None, "0.1", float("nan"), float("inf"), 10**350])
def test_invalid_dense_data_cannot_be_coerced(bad):
    data = capture()
    data["points"][470][0] = bad
    assert "error" in json.loads(assess_dense_json(json.dumps(data)))


def test_reject_partial_transposed_and_masked_data():
    for points in (mesh()[:468], mesh().T, np.zeros((478, 2)), np.ma.masked_equal(mesh(), 500)):
        with pytest.raises(ValueError):
            dense_metrics(points)


def test_exact_transform_convention_and_exclusive_screen_boundary():
    assert pose_angles(matrix(1.4, -2.3, .7)) == pytest.approx({"pitch": 1.4, "yaw": -2.3, "roll": .7})
    for axis in range(3):
        for angle in (-5, -3, -2.99, 0, 2.99, 3, 5):
            args = [0, 0, 0]
            args[axis] = angle
            result = screen_capture({**capture(), "transform": matrix(*args)})
            assert result["passed"] == (abs(angle) < 3)


@pytest.mark.parametrize("bad", [
    None, [], [0] * 16, [True] * 16, np.diag([-1, 1, 1, 1]).flatten().tolist(),
    np.diag([2, 1, 1, 1]).flatten().tolist(), matrix(0, 90, 0),
    np.reshape(matrix(), (4, 4)).T.flatten().tolist(),
])
def test_bad_transform_never_certifies_a_frame(bad):
    result = screen_capture({**capture(), "transform": bad})
    assert not result["passed"] and result["estimated_degrees"] is None


@pytest.mark.parametrize("field,value", [
    ("in_frame", False), ("distance_confirmed", 1), ("expression", {}),
    ("expression", {**dict.fromkeys(EXPRESSION_LIMITS, 0), "jawOpen": True}),
    ("expression", {**dict.fromkeys(EXPRESSION_LIMITS, 0), "mouthSmileRight": .25}),
])
def test_screen_is_closed_by_default_and_exploration_is_labelled(field, value):
    data = {**capture(), field: value}
    result = json.loads(assess_dense_json(json.dumps(data)))
    assert result["status"] == "retake" and not result["metrics"]
    data["explore"] = True
    report = json.loads(assess_dense_json(json.dumps(data)))
    assert report["status"] == "exploratory" and len(report["metrics"]) == 9
    assert "error" in json.loads(compare_references_json(json.dumps(report), json.dumps(reference())))


def test_manual_profile_angle_and_ordered_thirds():
    for mode in ("thirds_glabella", "thirds_nasion"):
        result = manual_measurement(mode, [[4, 0], [5, 20], [2, 50], [9, 100]])
        assert result["values"] == pytest.approx({"upper": .2, "middle": .3, "lower": .5})
    angle = manual_measurement("profile_angle", [[0, -1], [0, 0], [math.sqrt(3), 1]])
    assert angle["values"]["angle_deg"] == pytest.approx(120)
    for mode, marks in [
        ("thirds_nasion", [[4, 0], [5, 50], [2, 40], [5, 80]]),
        ("profile_angle", [[1, 1], [1, 1], [2, 2]]),
        ("profile_angle", [[0, 0], [1, 1], [2, 2]]),
        ("unknown", []),
    ]:
        assert "error" in json.loads(trace_json(json.dumps({"mode": mode, "marks": marks})))


def reference():
    # Arithmetic fixture only. No human observations or bundled norms.
    return {
        "schema_version": "frontal-reference-v1", "kind": "empirical",
        "measurement_protocol": "mediapipe-478-frontal-v1",
        "features": ["fwhr", "midface_to_ipd"],
        "cohorts": [{"label": "fixture", "source": "test only", "n": 10, "mean": [1.5, 1.2],
                     "sd": [.25, .4], "covariance": [[.0625, .05], [.05, .16]]}],
    }


def test_correlated_distance_in_feature_order_and_optional_covariance():
    report = screened()
    assert not report["reference_comparisons"]
    assert {"points", "transform", "expression"}.isdisjoint(report)
    spec = reference()
    spec["cohorts"].append({"label": "second", "source": "test only", "n": 8,
                            "mean": [2, .8], "sd": [2, .1]})
    a, b = compare_references(report, json.dumps(spec))
    assert a["z_scores"] == pytest.approx({"fwhr": 2, "midface_to_ipd": -1})
    # Inverse of [[1,.5],[.5,1]] is [[1,-.5],[-.5,1]] / .75.
    assert a["mahalanobis"] == pytest.approx(math.sqrt(7 / .75))
    assert b["mahalanobis"] is None and b["z_scores"]["fwhr"] == pytest.approx(0)
    assert a["source_verified"] is False and len(a["reference_text_sha256"]) == 64


@pytest.mark.parametrize("key,value", [
    ("n", True), ("n", 2), ("source", ""), ("mean", ["1", 2]), ("mean", [1]),
    ("sd", [0, .4]), ("sd", [.25, None]), ("sd", [.25, float("nan")]),
    ("covariance", [[.0625, .04], [.02, .16]]), ("covariance", [[.0625, .1], [.1, .16]]),
    ("covariance", [[.0625, .3], [.3, .16]]), ("covariance", [[1, 0], [0, 1]]),
])
def test_reference_fails_closed_on_invalid_summary(key, value):
    spec = reference()
    spec["cohorts"][0][key] = value
    assert "error" in json.loads(compare_references_json(json.dumps(screened()), json.dumps(spec)))


def test_reference_rejects_duplicate_fields_wrong_protocol_and_unmeasured_dimensions():
    report = screened()
    for override in [{"features": ["fwhr", "fwhr"]}, {"features": ["other"]},
                     {"kind": "simulated"}, {"measurement_protocol": "other"}]:
        with pytest.raises(ValueError):
            compare_references(report, json.dumps({**reference(), **override}))
    with pytest.raises(ValueError, match="Duplicate"):
        compare_references(report, '{"foo": 1, "foo": 2}')
    report["metrics"][0].update(status="unavailable", value=None)
    with pytest.raises(ValueError, match="unavailable"):
        compare_references(report, json.dumps(reference()))


def test_cohort_builder_round_trip_rejects_duplicates_and_unaudited_inputs(tmp_path):
    from scripts.build_frontal_reference import build_reference

    paths = []
    for i in range(4):
        data = capture()
        data["points"][9][1] += 5 * i
        data["points"][13][1] += i**2
        record = {"application": "bio-social-aesthetic-manifold", "source_kind": "photo",
                  "dense_assessment": json.loads(assess_dense_json(json.dumps(data)))}
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(record))
        paths.append(path)
    keys = ["midface_to_ipd", "fwhr"]
    spec = build_reference(paths, keys, "fixture", "test only")
    assert spec["cohorts"][0]["n"] == 4
    expected = [(320 + i**2 / 2) / 400 for i in range(4)]
    assert spec["cohorts"][0]["sd"][0] == pytest.approx(np.std(expected, ddof=1))
    assert compare_references(screened(), json.dumps(spec))[0]["mahalanobis"] > 0
    with pytest.raises(ValueError, match="repeats"):
        build_reference(paths + paths, keys, "fixture", "test only")
    record["dense_assessment"]["status"] = "exploratory"
    paths[-1].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="screen"):
        build_reference(paths, keys, "fixture", "test only")
