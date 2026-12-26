# Photo morphometrics audit and measurement protocol

**Reviewed base** [3c83068](https://github.com/salemmorelli1/bio-social-aesthetic-manifold/tree/3c83068a470ac2cfb68c9fa7c83fc6be5620f8b7) · December 26, 2026

## What changed

| Finding on the reviewed base | Correction and verification |
|---|---|
| The deployed Pages route discarded all but 68 points. Four extra observations existed only in the Next.js preview. | Project all 478 coordinates to oriented image pixels once. Pass a 68-point subset to the existing shape engine and all points to a separate local report. The four shared metrics agreed within 2 × 10⁻¹⁴ on one test image. |
| A photo could be removed or rotated while the model loaded. The old response could populate the current analysis. | Give each input a revision, reject stale asynchronous results and clear photo-derived state, overlays and exports. Decode each replacement separately. |
| The 68-point module could neither measure iris spacing nor verify frontality. | Add nine dense metrics and an explicit capture screen. Coordinate files and simulations stay on the original path. |
| Points 148 and 377 are adjacent to the chin. | Label this span correctly and provide a second, wider outline proxy. In the pinned canonical model, the two ratios are approximately 0.169 and 0.775. These are geometric checks, not targets. |
| Simulations cannot supply a clinical distribution or a perceived-attractiveness outcome. | Keep the simulated comparison separate. Require a matching external summary for any cohort comparison. |
| A fresh npm audit reported a critical Next.js finding and a moderate semver finding. | Update 15.5.27 to 15.5.31 and 7.8.5 to 7.8.6. The refreshed lock passed npm audit. This describes installed dependencies. The static Pages site does not run a Next.js image server. |

[Next.js advisory](https://github.com/advisories/GHSA-2464-fhr4-w9xw) ·
[semver advisory](https://github.com/advisories/GHSA-rfgr-cjwv-66j6)

## Capture and reading the report

Use **Photo Preview** with one upright, evenly lit face looking straight ahead.
Keep the lens at eye level, about 1.5 m (5 ft) away or farther, then crop if
needed. Avoid a close selfie. [Ward et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5876805/)
modelled changes in projected nasal dimensions with camera distance. The app
asks for distance because a focal length alone cannot establish it. No EXIF,
depth recovery or lens correction is used.

In **Shape Laboratory**, confirm distance only when known and choose **Detect
landmarks & render warp**. The browser verifies the model digest and asks for
up to two faces, accepting exactly one complete mesh. If a check fails, retake
the photo or explicitly allow exploratory measurements. The current synthetic
or coordinate example remains labelled as such if a photo is rejected.

- The [MediaPipe transform](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js)
  is a rendering transform. Read the [column-major data](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/framework/formats/matrix_data.proto),
  reject invalid homogeneous matrices, reflections and axis-scale spreads above
  1%, then use the nearest proper rotation from SVD. The convention is
  `Rz(roll) Ry(yaw) Rx(pitch)`. Each absolute angle must be **below 3°**.
  This is an experimental acquisition criterion. The matrix has no calibrated
  angular error bound. Small residual pose can still affect proportions.
- Retake at or above 0.15 for jaw opening, 0.25 for either smile coefficient
  or 0.35 for lip pursing or either blink. These are provisional engineering
  cutoffs on movement coefficients. A pass cannot guarantee a neutral face.
  Missing movement or pose information, out-of-frame landmarks or unconfirmed
  distance also prevent comparisons.
- **Assessment** shows up to 17 measurements. Select any of the nine photo
  rows to see its vertices. The image crop changes only the display. Cyan
  indicates the first span or measured direction, gold the reference. The
  original [eight measurements](ASSESSMENT_SCOPE.md) remain below.
- **Export analysis JSON** includes capture status, angles, measurements,
  optional comparisons and the existing derived shape data. The application
  omits the photo name, pixels, full dense coordinates, raw transform and
  movement coefficients. Store exports privately because derived geometry
  may still be identifying. Resources load from the configured CDNs on first
  use. Inference and calculations run in the browser and take time.

## Measurement definitions

The protocol key is `mediapipe-478-frontal-v1`. Multiply normalized x and y
by oriented width and height **before** measuring. Centre and scale to unit
centroid size. Let d(a,b) be Euclidean distance and W = d(234,454).
These are projected soft-tissue proxies. The 68-point GPA uses a separate
simulated consensus. No artificial yaw or pitch correction is applied.

| Feature key | Quantity in the current projection |
|---|---|
| `fwhr` | W / d(9,0). Width is the numerator. |
| `midface_to_ipd` | Perpendicular height from the 468–473 line to the midpoint of 13 and 14, divided by d(468,473). The midpoint approximates the lip opening. |
| `ipd_to_cheek_width` | d(468,473) / W. Iris centres are proxies for pupil centres. |
| `intercanthal_to_outer_eye_span` | d(133,362) / d(33,263). |
| `viewer_left_eye_tilt_deg` | Signed inner-to-outer direction 133→33, relative to the outer-corner line. |
| `viewer_right_eye_tilt_deg` | Same definition for 362→263. Both use atan2 of upward and outward components. Positive means the outer corner is higher. |
| `jaw_outline_to_cheek_width` | d(172,397) / W. An outline span, with no skeletal localization. |
| `lower_outline_to_cheek_width` | d(148,377) / W. The narrow chin outline. |
| `mirror_rms_pct` | Reflect x, exchange homologous vertices, recenter, fit a proper SVD rotation, then report 100 × RMS Euclidean residual / W. |

The [canonical model](../THIRD_PARTY_NOTICES.md) gives 220 exact pairs
and 28 midline points. RMS uses 468 vertices. Iris points are excluded from
this one metric. Re-pairing keeps a perfectly symmetric shape at zero.
Spans at or below 10⁻¹² in unit-centroid coordinates are unavailable.
A zero tilt or a zero symmetry residual is valid. Degenerate inputs are
never converted to population means.

## How this relates to published aesthetic conventions

[QOVES describes a six-photo service with more than 160 markers](https://www.qoves.com/man-protocol).
This independent implementation covers selected geometric questions. Its
methods and provisional screens do not reproduce a proprietary algorithm.
There is no demonstrated equivalence, clinical assessment or rating model.

- Their [eye-spacing guide](https://www.qoves.com/insights/measurements/eye-spacing-ratio)
  discusses roughly 0.30–0.38 for this ratio. The requested 0.38–0.42 spans
  a different interval. The UI cites the former as context only. Neither
  band supplies a mean and SD for this detector.
- Their [canthal tilt](https://www.qoves.com/insights/measurements/canthal-tilt)
  uses a horizontal reference. The outer-eye line here cancels in-plane roll
  but can conceal a difference in the heights of the two outer corners.
- In **Photo Preview**, open the tracing tool. On a level image mark the
  hairline, nasal root, nose base and lowest chin point. The alternate
  [profile thirds](https://www.qoves.com/insights/measurements/facial-thirds)
  use the brow prominence in place of the nasal root. The three vertical
  intervals divided by total marked height sum to one. One third is a
  geometric comparison. [Farkas et al.](https://pubmed.ncbi.nlm.nih.gov/3883374/)
  tested the limitations of classical proportions.
- For a [jaw angle](https://www.qoves.com/insights/measurements/gonial-angle)
  use a separate side view and mark the upper rear contour, corner and chin.
  The angle is atan2 of the absolute cross product and dot product of the
  two arms at the corner. This projected contour cannot establish a skeletal
  gonial angle. Manual traces have independent exports and never enter cohort
  calculations. Save a report before replacing its photo.

## Local cohort statistics

There are **no bundled empirical norms**. A ratio of published mean lengths
is generally different from a mean of subject-level ratios. Marginal length
SDs alone cannot recover the covariance of ratios. Do not substitute manual
caliper measurements, unmatched Farkas tables, appearance preferences or the
three simulated ensembles for same-protocol data.

Prepare a licensed or consented reference study outside this public repository.
Use independent observations, one screened export per participant, a
prespecified feature order and a separate evaluation set. Document inclusion,
acquisition, demographic applicability, repeatability and version in the study
record. The builder checks for identical dense measurement records but cannot
identify repeated people. A positive sample SD and a nonsingular covariance
are numerical checks only. Assess stability, bias and calibration separately.

For example, with Python dependencies installed and your private study files
in a separate directory, run this from the repository root.

```bash
python scripts/build_frontal_reference.py \
  "$HOME/private-study/screened" "$HOME/private-study/reference.json" \
  --label "Study cohort" --source "Study record and measurement protocol version" \
  --features fwhr midface_to_ipd intercanthal_to_outer_eye_span
```

The output path must be new. Use `--marginal-only` for means and sample SDs
without a joint distance. A local summary file may also be prepared directly
using the following contract.

| JSON field | Requirement |
|---|---|
| `schema_version`, `kind`, `measurement_protocol` | `frontal-reference-v1`, `empirical`, `mediapipe-478-frontal-v1` |
| `features` | Nonempty ordered list of distinct keys from the table above |
| `cohorts` | Array of one to eight summaries using that same feature order |
| Each summary | Unique `label`, study `source`, independent sample count `n`, and numeric arrays `mean` and `sd` |
| Optional `covariance` per summary | Full symmetric positive definite sample covariance. Its diagonal must agree with sd². Use more observations than features. |

Open **Compare with a local reference cohort** in a screened assessment and
choose the summary JSON (up to 64 KiB). For each explicitly supplied cohort,
the app reports signed z = (x − mean) / SD and the magnitude band in SDs.
When the covariance is available it forms the correlation matrix C and solves
Lw = z for the Cholesky factor LLᵀ = C. The Mahalanobis distance is ‖w‖₂.
A condition number above 10¹⁰ is rejected. A missing required feature prevents
the comparison. There is no independence assumption for missing covariance.

For a prespecified study with two sex-stratified summaries, use both entries
in the same `cohorts` array. Each distance refers to its own supplied cohort.
Differences in dispersion or sample composition can change those distances.
They do not identify a person's sex or measure desirability. No automatic
group selection, percentile, diagnosis or appearance recommendation is made.
The export records the supplied labels, sources, sizes and SHA-256 of the
UTF-8 reference text. The file structure can be checked locally. A source
claim, consent or scientific validity cannot be authenticated by that check.
