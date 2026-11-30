# Runbook: what to run, in which order

All notebooks run on Kaggle (GPU T4 for 03-05 and 07). Attach: the competition data, `imc25-utils`,
and the package dataset that contains the LightGlue wheel (`imc2025-packages-pycolmap-lightglue-rerun-kornia`).

| Step | Notebook | GPU | What to check | Output |
|---|---|---|---|---|
| 1 | `01_IMC2025_EDA` | no | no errors, figures saved | `eda_summary.json`, `figures/` |
| 2 | `02_IMC2025_Evaluation` | no | the four validation tests print PASS | validation table |
| 3 | `03_IMC2025_Baseline` | yes | scorer self-check passes | `baseline_results.csv` |
| 4 | `04_IMC2025_Reproduction_9th_Place` | yes | no failed datasets in `run.log` | `reproduction_results.csv`, `ablation_results.csv` |
| 5 | `05_IMC2025_GAMER_Net` | yes | E1..E6 rows present | `gamer_results.csv`, `fig_matches_*.png` |
| 6 | `06_IMC2025_Comparison_and_Analysis` | no | tables and macros written | `paper_assets/` |
| 7 | `07_IMC2025_Final_Submission` | yes | assertions pass | `submission.csv` |

Default evaluation datasets (03, 04, 05): ETs, stairs, imc2023_haiper, imc2023_theather_imc2024_church.
Set `run_all` / `RUN_ALL = True` for more datasets; this takes much longer, mainly COLMAP. Leave-one-out
ablation for GAMER-Net: `RUN_LEAVE_ONE_OUT = True` in notebook 05.

Notebooks 03 to 05 stop cleanly (press Stop) and keep finished datasets; matches are cached so a re-run resumes.

## After the runs

1. Put `baseline_results.csv`, `reproduction_results.csv`, `ablation_results.csv`, `gamer_results.csv` in `results/`
   (or attach them as a Kaggle dataset) and run notebook 06.
2. Copy `paper_assets/*` into `paper/` (tables/, figures/, `results_macros.tex`, `generated_findings.tex`);
   copy `fig_matches_correct.png`, `fig_matches_wrong.png` from notebook 05 into `paper/figures/`.
3. `cd paper && latexmk -pdf main.tex`. Resolve every red `[TODO: ...]`.
4. Pick the best experiment from notebook 06 and set `FINAL_EXPERIMENT` in notebook 07.
5. Prepare weights once (`MODE = "prepare"`, internet on), create the `imc-weights` dataset, then `MODE = "submit"`.
