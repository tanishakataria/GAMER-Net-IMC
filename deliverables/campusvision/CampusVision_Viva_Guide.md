# CampusVision viva script

**Tanisha and Dania Khan · 5–7 minutes**

## Before the viva

1. Open the updated CampusVision presentation in Spaces.
2. Extract `CampusVision_Public_Demo.zip` and open the `CampusVision_Public_Demo` folder. Keep `report.pdf` and the result files below ready.
3. Open PowerShell in the folder containing the extracted `README.md`. Install dependencies and prepare the 22-image rehearsal set while you have internet:

   ```powershell
   python -m pip install -r requirements-campusvision.txt
   $env:PYTHONPATH = (Resolve-Path src).Path
   python scripts/prepare_campusvision_public.py public-downloads rehearsal-data --pilot --download
   python -m imc.campusvision rehearsal-data/images rehearsal-check --method SIFT --mutual
   ```

   Once the photos and dependencies are ready, live inference can run offline. The saved CSV from rehearsal is at `rehearsal-check/inference/predictions.csv`.

## What to say and show

| Order | Who | Open this | Say this |
|---|---|---|---|
| 1 · 30 seconds | Tanisha | CampusVision cover, then task slide | “Assalamualaikum, Sir. Our project is CampusVision. It takes a mixed folder of photos, groups them by scene, and marks unrelated photos as outliers. We also reconstruct one scene in 3D.” |
| 2 · 60 seconds | Tanisha | `results/sift_baseline/same_scene_raw.jpg`, then `same_scene_fundamental.jpg` from the same folder | “These lines are candidate matches. We use the ratio test to keep distinctive descriptor matches and RANSAC to keep correspondences consistent with the image geometry.” |
| 3 · 60 seconds | Tanisha | Results slide, then `motif-final/motif_16.jpg` | “On 46 public photos, bidirectional SIFT detected all 11 outliers and reached a scene ARI of 0.852. When we pasted the same motif on unrelated photos, it still accepted 8 out of 15 negative pairs at the highest repetition level.” |
| 4 · 60 seconds | Dania | `mutual-results/inference/similarity_graph.png`, then `results/reconstruction/cameras_and_points.png` | “Each graph node is an image. Verified matches connect the images. For Sceaux Castle, COLMAP registered 11 of 11 views and produced 1,890 sparse points. Orange markers are camera centers.” |
| 5 · 1–2 minutes | Both | PowerShell and the resulting `predictions.csv` | “We will now run the pipeline on a folder of images without providing its labels.” |
| 6 · 20 seconds | Dania | Final slide | “Our main remaining failure was Palm Desert splitting into two clusters. These measurements come from public development photos. We can also run the code on a folder supplied during the viva.” |

## Live run

In PowerShell, from the extracted folder:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -m imc.campusvision rehearsal-data/images viva-run --method SIFT --mutual
Import-Csv viva-run/inference/predictions.csv | Format-Table
```

If Sir provides a folder, replace `rehearsal-data/images` with its quoted path, such as `"C:\Users\Tanisha\Downloads\SirPhotos"`. Use a new output folder if `viva-run` already exists. Show the two columns, `image_id` and `predicted_scene`, and point to one `OUTLIER` row if there is one.

If the live command is still running or the machine has a setup problem, show `unlabeled-demo/inference/predictions.csv` and tell Sir it is a saved rehearsal result.

## Questions Sir may ask

- **Why compare SIFT and ORB?** They produce different descriptors. This study compares them on the same images and with the same scoring rules.
- **What does RANSAC do?** It fits a geometric model to subsets of candidate correspondences and looks for a model supported by many inliers.
- **Why do repeated patterns cause errors?** Similar patches can produce matching descriptors at the wrong positions, and some wrong matches are still geometrically consistent.
- **What is ARI?** Adjusted Rand Index measures agreement between predicted and reference clusters while accounting for chance. A perfect match scores 1.
- **What data did you use?** The measured runs used public development images. The group number and track assignment are pending confirmation.
