"""Summarize independent, screened photo exports locally for a research cohort.

Use one authorized observation per participant, separate from evaluation data.
This utility checks the file protocol, not consent or statistical independence.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dense_assessment import DENSE_SCHEMA  # noqa: E402
from core.reference_stats import REFERENCE_SCHEMA, compare_references  # noqa: E402


def build_reference(paths, features, label, source, *, marginal_only=False):
    if not features or len(features) != len(set(features)):
        raise ValueError("Choose distinct dense metric keys.")
    observations = []
    seen = set()
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        if (record.get("application") != "bio-social-aesthetic-manifold"
                or record.get("source_kind") != "photo"):
            raise ValueError(f"{path.name} is not a photo analysis export.")
        report = record.get("dense_assessment")
        if (not isinstance(report, dict) or report.get("schema_version") != DENSE_SCHEMA
                or report.get("status") != "screened"
                or report.get("screening", {}).get("passed") is not True):
            raise ValueError(f"{path.name} did not pass the required photo screen.")
        metrics = {m["key"]: m for m in report["metrics"]}
        row = []
        for feature in features:
            metric = metrics.get(feature, {})
            value = metric.get("value")
            if (metric.get("status") != "measured" or type(value) not in (float, int)
                    or not math.isfinite(value)):
                raise ValueError(f"{path.name} has no valid value for {feature}.")
            row.append(value)
        # Re-exporting with a different simulated reference changes the outer
        # document but leaves the dense measurement record unchanged.
        fingerprint = json.dumps(metrics, sort_keys=True, allow_nan=False)
        if fingerprint in seen:
            raise ValueError(f"{path.name} repeats an entire measurement record.")
        seen.add(fingerprint)
        observations.append(row)

    if len(observations) < 2:
        raise ValueError("At least two independent screened exports are needed.")
    data = np.asarray(observations, dtype=float)
    group = {
        "label": label, "source": source, "n": len(data),
        "mean": data.mean(axis=0).tolist(),
        "sd": data.std(axis=0, ddof=1).tolist(),
    }
    if not marginal_only:
        group["covariance"] = np.atleast_2d(np.cov(data, rowvar=False, ddof=1)).tolist()
    spec = {
        "schema_version": REFERENCE_SCHEMA,
        "kind": "empirical",
        "measurement_protocol": DENSE_SCHEMA,
        "features": features,
        "cohorts": [group],
    }
    # Exercise the same dimensional, variance and covariance checks as the UI.
    compare_references(report, json.dumps(spec, allow_nan=False))
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Private directory of screened JSON exports")
    parser.add_argument("output", type=Path, help="New aggregate JSON file outside the input directory")
    parser.add_argument("--label", required=True, help="Cohort label without participant identifiers")
    parser.add_argument("--source", required=True, help="Study source, protocol and version")
    parser.add_argument("--features", nargs="+", required=True, help="Ordered dense metric keys")
    parser.add_argument("--marginal-only", action="store_true", help="Omit covariance and distance")
    args = parser.parse_args()
    try:
        if not args.directory.is_dir() or args.output.resolve().is_relative_to(args.directory.resolve()):
            raise ValueError("Use an existing input directory and a separate output location.")
        spec = build_reference(sorted(args.directory.glob("*.json")), args.features, args.label,
                               args.source, marginal_only=args.marginal_only)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(spec, handle, allow_nan=False, indent=2)
            handle.write("\n")
    except (OSError, ValueError, ArithmeticError, KeyError, AttributeError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
