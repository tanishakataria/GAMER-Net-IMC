# Image Matching Research Project (IMC 2025)

University Computer Vision project on the Kaggle Image Matching Challenge 2025 (Ongoing):
**reproduce** a top-10 solution, **improve** it (GAMER-Net), **evaluate** both with the official metric,
and write a CVPR-style paper.

```
notebooks/   01 EDA, 02 evaluation, 03 baseline, 04 reproduction, 05 GAMER-Net, 06 comparison, 07 final submission
src/imc/     tested helper modules (COLMAP wrapper, scoring, matching filters, GAMER-Net modules)
tests/       unit tests on synthetic data (no GPU, no dataset needed): scripts/run_tests.sh
configs/     parameter files for the baseline and the proposed model
results/     CSVs of the results obtained so far (ETs, stairs)
paper/       CVPR 2027 LaTeX source (official author kit), tables and figures
docs/        RUNBOOK.md, PROJECT_STATUS.md, literature_review.md
```

Start with `docs/RUNBOOK.md`. The honest status of every step, including what has not been run, is in
`docs/PROJECT_STATUS.md`.

Notebooks embed the code from `src/imc/` so each one runs standalone on Kaggle.
All reported scores are on training data with the official scorer; none is a leaderboard score.

## Reproducing the Kaggle comparison

[GAMER-Net IMC 2025 presentation](deliverables/GAMER-Net%20IMC%202025%20Presentation.pptx)

Use [Image Matching Challenge 2025 Ongoing](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/data), the dataset named in the course links for the CVPR 2026 workshop project. The official metric averages per-dataset harmonic means of camera-center mAA and clustering precision. See the [evaluation rules](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing/overview/evaluation).

Notebook 04 adapts the [2025 ninth-place solution](https://www.kaggle.com/competitions/image-matching-challenge-2025/writeups/ymg-aq-9th-place-solution-dinov2-optimized-filteri). In the supplied training logs, E5 scored 32.21 on ETs and stairs versus 25.92 for the plain baseline and 23.40 for notebook 04. E5 averaged 51.32 on the four-dataset run versus 43.34 for E1 in that same run. The roughly 25.9 Kaggle leaderboard score was reported separately. The older notebook 06 output contains figures from a different baseline and reproduction run.

1. Import notebook 07 into Kaggle, enable a GPU and attach the Ongoing competition and `eduardtrulls/imc25-utils`.
2. With internet enabled, run `MODE = "validate"` twice on the same datasets. Run `E5_scene_clustering` first and `E7_superpoint_rescue` second. E7 uses SuperPoint + LightGlue at 1280 px on weak ALIKED pairs, then reruns geometric verification. Compare both validation CSVs on combined score, camera-center mAA, clustering, registration coverage and runtime. Use additional labeled datasets outside the original four for model selection if available. E7 has no verified GPU or leaderboard result yet.
3. Run once with `MODE = "prepare"` and internet enabled. Place the contents of `/kaggle/working/weights` in a private Kaggle dataset. Attach it and set `WEIGHTS_DATASET` to its mounted root containing `torch/`, `hf/` and `wheels/`. Prepare and submit with the same Python platform so the PyCOLMAP wheel matches.
4. Start a fresh Kaggle session with internet disabled, set `MODE = "submit"`, and use the selected experiment. Run All and check the status output. The notebook writes `/kaggle/working/submission.csv` after reconstructing and checking the sample IDs. The runtime guard covers pair matching and cannot interrupt an in-progress COLMAP call.

A stronger reference for a separate follow-up experiment is the [2025 winning MASt3R/VGGT pipeline](https://github.com/ns-rokuyon/kaggle-image-matching-challenge-2025/blob/main/REPORT.md). Its score cannot be transferred to a GAMER-Net configuration without running the full evaluation.

The optional NVS-NAR-IQA experiment is described in the LaTeX source. The archive did not contain the benchmark measurements required to substantiate the earlier correlation table.

## CampusVision AI-4002

Use [the course runbook](docs/CAMPUSVISION.md) for the SIFT/ORB baseline,
controlled experiments, sparse reconstruction export and instructor-format CSV.
The course evaluation uses cluster ARI and outlier precision, recall and F1.
For public-data rehearsal and the proposed repetitive-pattern study, see [CampusVision public-data demo](docs/CAMPUSVISION_PUBLIC_DEMO.md).

### Presentation and viva files

- [PowerPoint presentation](deliverables/campusvision/CampusVision_Presentation.pptx)
- [CampusVision report in IEEE conference format](deliverables/campusvision/CampusVision_Public_Data_Report.pdf) ([LaTeX source](deliverables/campusvision/ieee-source))
- [Full demo ZIP](deliverables/campusvision/CampusVision_Public_Demo.zip)
- [Viva speaking guide](deliverables/campusvision/CampusVision_Viva_Guide.md)

On Windows, clone or download and extract this repository, install Python 3.11, then double-click [Run CampusVision Demo.bat](Run%20CampusVision%20Demo.bat) from the repository root. The first practice run uses the internet to get missing dependencies and the public sample photos. Later runs reuse them. Results open as `predictions.csv` and are saved under `.campusvision-demo/runs/`. Drop a folder of photos onto the launcher to use it as input. The demo ZIP contains the saved experiment outputs and the public image source manifest.
