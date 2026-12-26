# Third-Party Notices

## MediaPipe canonical face model

`core/analytics.py` includes a centered, unit-scaled two-dimensional projection
of 68 vertices selected from MediaPipe's canonical face model:

- Source: `mediapipe/modules/face_geometry/data/canonical_face_model.obj`
- Source commit: `a908d668c730da128dfa8d9f6bd25d519d006692`
- Copyright: Copyright 2020 The MediaPipe Authors
- License: Apache License 2.0
- Project: https://github.com/google-ai-edge/mediapipe

The selected coordinates were transformed by retaining the horizontal and
vertical components, reversing the vertical axis for image coordinates,
centering the 68 points, and scaling them to unit centroid size. The resulting
template remains a synthetic geometric seed; it is not a person, population
estimate, biological norm, or appearance standard.

The full Apache License 2.0 text is provided in
`LICENSES/Apache-2.0.txt`. MediaPipe and Google do not endorse this project.

## Dense reflection correspondence

`core/dense_assessment.py` uses the same Apache-2.0 canonical model and commit
above to derive a vertex permutation. Each of the 468 triples was matched
exactly to its x-reflected triple in the original OBJ. Only the resulting
ordering and midline indices are encoded. The source file SHA-256 was
`8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618`.
The 10 additional iris points are outside this canonical model.
