# Status against the project pipeline

| # | Pipeline step | Status | Where |
|---|---|---|---|
| 1 | Understand the competition | done | paper Sec. 1, 3; `docs/` |
| 2 | Set up GitHub / Kaggle | local project prepared; see the README for Kaggle validation | this repository |
| 3 | Dataset download and EDA | done and executed | notebook 01, paper Sec. 8 |
| 4 | Evaluation metric | done and executed; scorer validated; score = mean of per-dataset harmonic means | notebook 02 |
| 5 | Literature study | comprehensive review and gap analysis written | `docs/literature_review.md` |
| 6 | Reproduce a top solution | done and executed on GPU (notebook 04 / E1 reproduction) | notebook 04, `results/` |
| 7 | Evaluate and save baseline | baseline results evaluated and saved | `results/baseline_results.csv`, notebook 03 |
| 8 | Design the improved model | GAMER-Net designed, implemented, unit-tested | notebook 05, `src/imc/gamer.py` |
| 9 | Run experiments and compare | archived runs include six core configurations (E1–E6) | notebook 05, 06, `results/` |
| 10 | Final Kaggle submission | offline setup and submission checks added; revised notebook pending Kaggle GPU validation | notebook 07, `final-submission_(1).ipynb` |
| 11 | CVPR LaTeX paper | finalized; all red TODOs resolved; tables, figures & macros populated | `paper/` |
| 12 | Optional NVS-NAR-IQA (Bonus) | scoring prototype and proposed protocol; benchmark results unverified | `src/imc/nvs_nar_iqa.py`, `tests/test_nvs_nar_iqa.py`, `paper/sec/nvs_nar_iqa.tex` |

## Summary of Final Experimental Results (ETs, stairs, haiper, church)

| Experiment / Pipeline | mAA (%) | Clusterness (%) | Final Score (Common 2-ds) | Mean Score (Full 4-ds) | Runtime (s) |
|---|---|---|---|---|---|
| **Baseline (ALIKED+LightGlue)** | 17.18 | 72.37 | 25.92 | -- | 54.84 |
| **Repro-full (9th-Place Solution)** | 23.63 | 46.59 | 23.40 | -- | 131.73 |
| **E1_reproduction** | 17.74 / 37.66 | 46.06 / 63.91 | 21.04 | 43.34 | 293.09 |
| **E2_adaptive_pairs** | 23.08 / 40.72 | 79.32 / 80.54 | 31.06 | 48.75 | 48.48 |
| **E3_geometry_filter** | 16.50 / 36.34 | 45.84 / 63.80 | 19.83 | 41.87 | 119.78 |
| **E4_cycle_filter** | 19.23 / 38.55 | 47.62 / 64.69 | 20.79 | 43.18 | 148.58 |
| **E5_scene_clustering (Best Model)** | 24.18 / 39.80 | 70.10 / 85.05 | **32.21** (+6.29 vs baseline) | **51.32** (+7.98 vs E1) | 69.16 |
| **E6_gamer_net** | 24.04 / 33.24 | 86.39 / 93.20 | 31.92 | 45.70 | 39.68 |

## Key Findings & Theoretical Insights

1. **Harmonic Mean Dilemma:** mAA and Clusterness are coupled via the harmonic mean $H = \frac{2 \cdot mAA \cdot C}{mAA + C}$. While deep feature matching (reproduction) boosts mAA by +6.45%, false cross-scene matches severely degrade Clusterness (-25.78%), lowering the final score.
2. **E5 Modular Scene Clustering is the Top-Performing Architecture:** By partitioning the global similarity graph into modular communities before incremental reconstruction, E5 prevents inter-scene bridges while preserving intra-scene connectivity, yielding the highest overall score (51.32% on 4-dataset suite, 32.21% on common benchmark).
3. **Negative Ablation of Hard Pruning (E3 & E4):** Hard epipolar gating and 3-cycle consistency over-prune narrow-baseline or repetitive-texture pairs (`stairs`), resulting in graph fragmentation. E5 performed better on average in the recorded runs.
4. **NVS-NAR-IQA:** The archive includes scoring helpers and synthetic tests. Validation against the benchmark's pairwise preference labels remains pending.
