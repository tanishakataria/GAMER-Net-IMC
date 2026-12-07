# CampusVision public-data demo

This is a reproducible public-data development study by project team Tanisha and Dania Khan. The proposed research topic is Track 7, repetitive patterns. The course group number and track assignment still need confirmation. The instructor-approved development captures and common hidden evaluation are pending.

## Run the public study

Use Python 3.11 and run from the directory containing this README and the source folders. A GPU is optional.

```powershell
python -m pip install -r requirements-campusvision.txt
$env:PYTHONPATH = (Resolve-Path src).Path
python scripts/prepare_campusvision_public.py public-downloads rerun-development --download
python -m imc.campusvision rerun-development/images rerun-results --manifest rerun-development/dataset_manifest.csv --experiments --reconstruct-scene "Sceaux Castle"
python -m imc.campusvision rerun-development/images rerun-mutual --manifest rerun-development/dataset_manifest.csv --mutual
python scripts/campusvision_motif_test.py public-downloads/outliers rerun-motif
```

The source photos come from [Sceaux Castle](https://github.com/openMVG/ImageDataset_SceauxCastle), [OpenMVG image samples](https://github.com/openMVG/Image_datasets), and [scikit-image examples](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data). Preparation writes 46 resized photos with neutral filenames and a manifest linking each image to its original file. The three target scenes contain 11, 13 and 11 views, alongside 11 unrelated photos. The optional `--pilot` flag prepares only the 11 Sceaux Castle views and 11 outliers. The full public study uses 13 named Palm Desert files because two downloads were incomplete during development. The OpenMVG Flat files are spherical panoramas, which makes them a difficult fit for pinhole geometry. The sources and sample sizes differ from the course's group capture protocol. The package carries the manifest, retrieval script and results. Download the original photos from their source repositories.

For a quick rehearsal, prepare the photos with `--pilot` and run without labels. Replace `rerun-development/images` with the instructor's folder on the day. Choose a new output directory for each run.

```powershell
python -m imc.campusvision rerun-development/images live-demo --method SIFT --mutual
Import-Csv live-demo/inference/predictions.csv | Group-Object predicted_scene
```

## In-person demonstration

1. **Tanisha:** Open the report and explain the task. Show `sift_baseline/same_scene_raw.jpg`, then `same_scene_fundamental.jpg`. Explain the two-nearest descriptor ratio and how fundamental-matrix inliers are selected.
2. **Dania:** Open `similarity_graph.png` and `predictions.csv`. Explain that each image is a node and geometric inliers decide the edge weights. Show `cameras_and_points.png` and open `sparse_points.ply` in a point-cloud viewer if available.
3. **Both:** Run the command above on a supplied image folder. Open `live-demo/inference/predictions.csv`. The CSV must have one row per supported input file. Try `--min-inliers 25` in a new output folder to show the effect of requiring more geometric support.

Use the report alongside the earlier GAMER-Net presentation. The Kaggle leaderboard belongs to the earlier project. For the CampusVision viva, show the public-data matching, scene graph, motif stress test and camera reconstruction. The suggested speaking order is for rehearsal. Record each student's actual contributions before hand-in.

The [course workflow](CAMPUSVISION.md) covers the instructor's development data and evaluation. The public results serve as rehearsal evidence.

## Measured public-data findings

Bidirectional SIFT reached ARI 0.852 and outlier F1 1.000 on the 46-image set. It correctly rejected all 11 outlier photos. Palm Desert still split into groups of nine and four views. The stress test found one-way versus bidirectional false-edge counts of 1 versus 0 (zero copies), 10 versus 6 (four copies), and 15 versus 8 (sixteen copies), out of 15 negative pairs at each level. Use the repeated-motif images in the report to explain the remaining failures.
