# CampusVision course submission

This workflow extends the GAMER-Net Kaggle project for AI-4002. The existing Kaggle score (26.06722) is a separate competition result. CampusVision uses the group's approved development images and the instructor's common benchmark.

## Before the graded experiments

- Record the assigned group number, track and approved team size. Current project authors: Tanisha and Dania Khan.
- Get approval for the dataset plan. Collect about 15–20 overlapping views for each of at least three distinct scenes and 10–15 unrelated outliers. Follow the track-specific counts for Track 8. Keep at least ten overlapping views of one scene for reconstruction.
- Use neutral filenames such as img_0001.jpg. Keep the scene labels in a separate CSV. Save a capture note for each photo and describe any controlled transformation. Obtain permission for restricted locations.
- Copy data/campusvision_manifest_template.csv to dataset_manifest.csv and fill it using the group's real data. Use true or false for is_outlier and OUTLIER as the scene label for unrelated images. Use every input filename once. Share the pictures using the submission method the instructor approves.
- Write a testable hypothesis for the assigned track before comparing results. Define the track condition and its levels, the primary outcome, and which data and settings remain fixed.

## Setup

Run from the repository directory with Python 3.11. The CampusVision workflow does not require a GPU or pretrained model weights.

    python -m pip install -r requirements-campusvision.txt

Set the module path before running. In PowerShell:

    $env:PYTHONPATH = (Resolve-Path src).Path

In a POSIX shell:

    export PYTHONPATH=src

## Labeled development run

    python -m imc.campusvision data/development/images outputs/campusvision-dev --manifest data/development/dataset_manifest.csv --experiments --reconstruct-scene scene_1

Replace scene_1 with the label of your selected reconstruction scene. Use a fresh output directory on each run. If the selected scene has inadequate overlap for COLMAP, first run without the reconstruction option to save the matching and clustering evidence, then choose an overlapping subset for a separate reconstruction run.

The experiments hold the input images fixed. SIFT and ORB use their respective L2 and Hamming distances with the same ratio test, geometric thresholds and graph rules. Relative to SIFT baseline, the next three runs change one setting at a time:

| Run | Changed setting |
| --- | --- |
| ratio_080 | Lowe ratio threshold 0.75 to 0.80 |
| ransac_3px | RANSAC threshold 2 px to 3 px |
| min_inliers_25 | Minimum graph edge inliers 15 to 25 |

The same tentative matches are passed to homography and fundamental-matrix verification. Use the side-by-side match overlays and pair_metrics.csv to explain plausible geometry. A homography is appropriate for a planar surface or near-pure rotation. A fundamental matrix models general two-view geometry with translation and varying scene depth. Inlier counts alone cannot establish which geometry is physically appropriate. A graph edge needs the configured inlier count and at least 20% verified inliers. Louvain finds communities. Isolated or weak nodes and communities below three images are rejected.

Per-run artifacts include predictions.csv, pairwise counts, the weighted GraphML graph and a labeled comparison. Both detector baselines export keypoint counts, sample keypoint images, and raw, ratio-filtered, and geometrically verified overlays. Use the raw and filtered examples to discuss a plausible same-scene pair, a failure and the effects of geometric filtering. The experiment table records ARI on genuine photos and outlier precision, recall and F1. Each rejected genuine image is counted as its own singleton in local ARI. If the instructor supplies their evaluator, report its scoring convention and results separately.

COLMAP exports the reconstruction under reconstruction/. Submit sparse_points.ply, cameras_and_points.png, camera_centers.csv, and summary.json. The summary reports input and registered image counts and point-level reprojection error (mean, median and 90th percentile). The original COLMAP model is under reconstruction/colmap/models.

For the assigned track, repeat on matched development subsets or controlled transforms with the same settings, as appropriate for the hypothesis. Review grouping errors and wrongly rejected genuine images using label_comparison.csv. Report only measured results from the approved development dataset.

## Instructor benchmark and live demo

    python -m imc.campusvision path/to/instructor/images outputs/campusvision-benchmark --method SIFT

Change --method to ORB only if the development experiments support that choice. This command uses the supplied images without labels and writes outputs/campusvision-benchmark/inference/predictions.csv with one image_id,predicted_scene row for every input and OUTLIER for rejected images. Do not include the development manifest for an unseen run.

At the viva, show keypoint and match overlays, the scene graph, and the sparse reconstruction. Be prepared to run the command on the instructor's image folder and explain how a threshold changes graph edges. A Kaggle result can provide supplementary context.

## Final report and hand-in

Update the report with group number, assigned track, hypothesis, capture and labeling protocol, development results, reconstruction evidence and individual contributions. Use the existing GAMER-Net report as background for the learned baseline. Acknowledge sources and explain any AI assistance permitted by the instructor, including assistance with code and the AI-generated presentation illustration. Record each student's actual contribution.

Bundle the report PDF, README, dependencies, source/notebooks, approved data or storage link, manifest, experiment outputs and reconstruction evidence as CVProject_Group_XX.zip with your assigned number. Submit through the instructor's announced channel.

For a public-data rehearsal, see [CampusVision public-data demo](CAMPUSVISION_PUBLIC_DEMO.md).
