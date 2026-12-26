"""Optional local comparison with protocol-matched aggregate summaries.

The project ships no population table. The caller is responsible for checking
the source, acquisition protocol, cohort suitability and rights to use it.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from core.dense_assessment import DENSE_SCHEMA

REFERENCE_SCHEMA = "frontal-reference-v1"


def _unique_fields(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("Duplicate JSON field in reference file.")
    return mapping


def _number_array(values, shape):
    raw = np.asarray(values, dtype=object)
    if raw.shape != shape or any(type(item) not in (int, float) for item in raw.flat):
        raise ValueError("Reference values must be numeric and match the feature list.")
    result = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError("Reference values must be finite.")
    return result


def _text(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 300:
        raise ValueError(f"Include a short, nonempty {key} in each reference.")
    return value.strip()


def _compare_group(group, keys, observed):
    if not isinstance(group, dict):
        raise ValueError("Invalid reference cohort.")
    label, source = _text(group, "label"), _text(group, "source")
    n, p = group.get("n"), len(keys)
    if type(n) is not int or not 2 <= n <= 2**53 - 1:
        raise ValueError("Provide the integer number of independent observations (at least two).")
    mean = _number_array(group.get("mean"), (p,))
    sd = _number_array(group.get("sd"), (p,))
    if np.any(sd <= 0):
        raise ValueError("Standard deviations must be positive.")
    z = (observed - mean) / sd
    if not np.all(np.isfinite(z)):
        raise ValueError("The reference produces non-finite standardized values.")
    distance = None
    if "covariance" in group:
        if n <= p:
            raise ValueError("Sample covariance needs more independent observations than features.")
        cov = _number_array(group["covariance"], (p, p))
        # Work in standardized units to avoid a condition test driven by
        # degrees versus ratios. Use a triangular solve, never an inverse.
        corr = cov / sd[:, None] / sd[None, :]
        if not np.allclose(np.diag(corr), 1, rtol=1e-6, atol=0):
            raise ValueError("Covariance diagonal and squared standard deviations disagree.")
        if not np.allclose(corr, corr.T, atol=1e-10, rtol=0):
            raise ValueError("Covariance must be symmetric.")
        if np.linalg.cond(corr) > 1e10:
            raise ValueError("The standardized covariance is singular or poorly conditioned.")
        try:
            factor = np.linalg.cholesky(corr)
        except np.linalg.LinAlgError as error:
            raise ValueError("Covariance must be positive definite.") from error
        distance = math.hypot(*np.linalg.solve(factor, z))
        if not math.isfinite(distance):
            raise ValueError("The reference produces a non-finite distance.")
    return {
        "label": label, "source": source, "n": n,
        "z_scores": dict(zip(keys, z.tolist(), strict=True)),
        "mahalanobis": distance,
    }


def compare_references(report: dict, reference_text: str) -> list[dict]:
    """Compare one screened photo against one or more preselected cohorts."""
    if (not isinstance(report, dict) or report.get("schema_version") != DENSE_SCHEMA
            or report.get("status") != "screened" or report.get("screening", {}).get("passed") is not True):
        raise ValueError("Comparisons require a photo that passed every capture check.")
    if len(reference_text) > 65536:
        raise ValueError("Use a reference JSON file of 64 KiB or less.")
    spec = json.loads(reference_text, object_pairs_hook=_unique_fields)
    if (not isinstance(spec, dict) or spec.get("schema_version") != REFERENCE_SCHEMA
            or spec.get("measurement_protocol") != DENSE_SCHEMA or spec.get("kind") != "empirical"):
        raise ValueError("Expected a matching empirical frontal-reference-v1 file.")
    available = {item["key"]: item for item in report["metrics"]}
    keys = spec.get("features")
    if (not isinstance(keys, list) or not keys or any(
            not isinstance(key, str) or key not in available for key in keys)
            or len(keys) != len(set(keys))):
        raise ValueError("Supply unique, known dense feature keys in measurement order.")
    if any(available[key]["status"] != "measured" for key in keys):
        raise ValueError("A required measurement is unavailable. No missing value was imputed.")
    observed = _number_array([available[key]["value"] for key in keys], (len(keys),))
    groups = spec.get("cohorts")
    if not isinstance(groups, list) or not 1 <= len(groups) <= 8:
        raise ValueError("Supply one to eight cohort summaries.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        comparisons = [_compare_group(group, keys, observed) for group in groups]
    if len({item["label"] for item in comparisons}) != len(comparisons):
        raise ValueError("Use a distinct label for each cohort.")
    digest = hashlib.sha256(reference_text.encode("utf-8")).hexdigest()
    return [{**item, "reference_text_sha256": digest, "source_verified": False} for item in comparisons]


def compare_references_json(report_json: str, reference_text: str) -> str:
    try:
        comparisons = compare_references(json.loads(report_json), reference_text)
        return json.dumps({"comparisons": comparisons}, allow_nan=False)
    except ValueError as error:
        return json.dumps({"error": str(error)})
    except (ArithmeticError, TypeError, KeyError, RecursionError, np.linalg.LinAlgError):
        return json.dumps({"error": "Reference data are malformed or numerically unstable."})
