# Results folder

These CSV files hold the results printed by the executed notebooks on Kaggle (Tesla T4, 2026-11-21 and 2026-11-22) for the datasets ETs and stairs.

- `baseline_results.csv`: notebook 03 (ALIKED + LightGlue + COLMAP, exhaustive pairs).
- `reproduction_results.csv`: notebook 04, full 9th-place reproduction.
- `ablation_results.csv`: notebook 04 ablations. Only per-dataset scores were printed for the ablations, so the other columns are empty for them.
- The `no_dino_filtering` ablation crashed in that run (OpenCV MAGSAC error) and has no result; this is fixed in the current notebook 04.

Replace these files with the CSVs written by the current notebooks (`baseline_results.csv`, `reproduction_results.csv`, `ablation_results.csv`, `gamer_results.csv`) after re-running them.

The revised paper uses these CSVs as its numeric source. The saved outputs in notebook 06 reflect a different baseline and reproduction run. Its previously generated comparison figure is historical.
