# Literature review notes (project step 5)

Every entry below was checked against a publisher, arXiv or dblp page, or comes from a source listed in `paper/references.bib`. Entries in the bib file marked with "and others" in the author field are truncated on purpose; fill in full author lists from the publisher page before camera-ready.

| Work | Venue | Role in this project |
|---|---|---|
| LightGlue (Lindenberger, Sarlin, Pollefeys) | ICCV 2023 | Matcher used in baseline, reproduction and GAMER-Net |
| ALIKED (Zhao et al.) | IEEE Trans. Instrum. Meas. 72, 2023 | Keypoint detector and descriptor |
| DINOv2 (Oquab et al.) | TMLR 2024 | Global descriptors for pair selection |
| Structure-from-Motion Revisited (Schönberger, Frahm) | CVPR 2016 | COLMAP incremental mapping |
| From Coarse to Fine (Sarlin et al.) | CVPR 2019 | HLOC retrieval + matching pipeline |
| SuperGlue (Sarlin et al.) | CVPR 2020 | Predecessor of LightGlue |
| MAGSAC++ (Barath et al.) | CVPR 2020 | Robust fundamental-matrix estimation |
| DBSCAN (Ester et al.) | KDD 1996 | Dense-region selection of matches |
| RANSAC (Fischler, Bolles) | CACM 1981 | Robust estimation background |
| Disambiguating Visual Relations Using Loop Constraints (Zach, Klopschitz, Pollefeys) | CVPR 2010 | Loop/cycle consistency idea behind M3 |
| Louvain method (Blondel et al.) | J. Stat. Mech. 2008 | Community detection used in M4 |
| Doppelgangers (Cai et al.) | ICCV 2023 | Learned disambiguation of similar structures |
| VGGSfM (Wang et al.) | CVPR 2024 | Learned end-to-end SfM, related approach |
| MASt3R (Leroy, Cabon, Revaud) | ECCV 2024 (arXiv 2406.09756) | 1st-place direction, future work |
| GIM (Shen et al.) | ICLR 2024 (arXiv 2402.11095) | Used by 2nd and 8th place, future work |
| IMC 2024 Methods & Solutions Review (Gupta, Sharma, Huang) | arXiv 2407.03172 | Metric description and solution survey |

## Gaps this project targets

1. Pair selection rules in IMC solutions use fixed thresholds or neighbour counts (M1).
2. Matching confidence and geometry are usually combined only through a hard RANSAC threshold (M2).
3. Wrong but plausible relations from repeated structure are rarely checked with loops at the feature-track level (M3).
4. The clustering score rewards correct scene separation, but reconstructions are usually split only by what COLMAP produces (M4).

## Novelty statement

Loop constraints (Zach et al. 2010), Louvain clustering and adaptive thresholds all exist. Our search was limited to the works above and the IMC 2024/2025 solution write-ups, and did not find this exact combination applied to IMC-style scene clustering. That is not proof of novelty; the paper claims only that the combination is evaluated, and reports negative results.

## To read before submission

- Top-10 IMC 2025 write-ups (1st: MASt3R + DINOv2 + ASMK; 2nd: ALIKED + GIM; 4th: RDD + LightGlue) for the gap analysis in Sec. 2 of the paper.
- Full text of the 9th-place write-up, to fill the "verify" values in `configs/baseline.yaml`.

## Not done

The optional NVS-NAR-IQA experiment (image quality vs matching accuracy) was not implemented.
