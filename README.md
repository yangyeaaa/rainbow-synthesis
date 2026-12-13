# Failed and excluded experiments map the synthesis windows of mixed-halide perovskite nanocrystals

Analysis code for the manuscript of the same title (Ye Yang, Yuan Tian). It analyzes all 912 synthesis
conditions (3,648 wells) of the public self-driving-laboratory dataset of Xu et al.,
*Nat. Commun.* **16**, 7841 (2025), [doi:10.1038/s41467-025-63209-4](https://doi.org/10.1038/s41467-025-63209-4),
and draws the figures of the paper.

## What the code does

1. Extracts the peak emission energy, linewidth and proxy PLQY of every well from the raw emission and
   absorption spectra with one procedure, and assigns every condition an outcome state
   (no emission, not measurable, broad or two bands, single band).
2. Models the probability of no emission against the Pb:Cs feed ratio, the probability of single-band emission
   against the DDAB dose (logistic and Firth-penalized logistic models), and proxy PLQY and linewidth against
   the Pb:Cs ratio and the ligand (quadratic and restricted-cubic-spline models).
3. Quantifies how the linewidth cap and the smoothing of the published training table change the
   DDAB-linewidth relation (including a Tobit model of the capped rows).
4. Estimates replicate noise, the error of Gaussian-process and tree models against the distance to the
   sampled recipes, accuracy under campaign and ligand hold-out, and campaign offsets in proxy PLQY.
5. Gives bootstrap intervals over conditions and over whole plates.

## Layout

```
src/            config.py (paths), plotstyle.py and figkit.py (figure settings)
pipeline/       analysis stages 01-17, run in order; botorch/ holds the surrogate refit
figures/        one script per figure of the paper (Figs. 1-7, Supplementary Figs. S1-S2)
data/raw/       input files (not included, see data/raw/README.md)
data/derived/   tables written by the pipeline (created on first run)
output/figures/ PNG files of the figures (created on first run)
run_all.py      runs the pipeline and the figure scripts
```

| Stage | Content | Used in |
|---|---|---|
| 01-02 | parsing of Supplementary Data 1; features of every well | Sections 2.1, 3.1 |
| 03-05 | released feature extraction, published labels and Source Data, single PLQY constant | Sections 2.1, 3.1, 3.4; Fig. 2 |
| 06 | unified features of all wells and conditions | all later stages |
| 07-09 | first checks of the published claims, model benchmark, extraction sensitivity | Sections 3.4, 3.7; Tables S5, S6, S19 |
| 10-11 | noise ceiling, near-duplicate pairs, held-out error against distance, selection effect | Sections 3.4, 3.6; Tables S15-S17 |
| 12-13 | ligand and Pb:Cs summaries, released linewidth rule, band shapes | Sections 3.3-3.5; Tables S9-S14 |
| 14 | outcome states, no-emission model, plate-level intervals, spline curve, ligand checks | Sections 3.2, 3.5; Tables S2-S4, S8 |
| 15 | single-band analyses, DDAB dose-response, Firth models | Sections 3.3, 3.5; Table S4, Note S1 |
| 16 | campaign offsets of proxy PLQY, emission area and absorbance | Section 3.7; Tables S20, S21 |
| botorch, 17 | refit of the released mixed-variable Gaussian process; summary | Section 3.7; Fig. 7a; Table S18 |

## Running

```bash
pip install -r requirements.txt
# put the three input files into data/raw (see data/raw/README.md)
python run_all.py
```

The BoTorch refit uses the library versions of the released code and needs its own environment:

```bash
python3.9 -m venv .venv-botorch && .venv-botorch/bin/pip install -r requirements-botorch.txt
cd data/derived && ../../.venv-botorch/bin/python ../../pipeline/botorch/botorch_surrogate.py && cd ../..
python run_all.py --from 17
```

Each stage reads its inputs from and writes its tables to `data/derived/`; several stages also print the
intermediate counts and estimates quoted in the manuscript. On two CPU cores the pipeline takes about
30 minutes, most of it in stages 08-11, 13 and 15 (bootstrap loops and Gaussian-process benchmarks), and the
BoTorch refit about 13 minutes. The figures use the font TeX Gyre Termes; matplotlib falls back to its
default font where it is not installed.

## Reproducibility check

A clean run of this repository from the three input files (`python run_all.py`) reproduced 67 of the 72
tables of the original analysis exactly, and the PNG files of Figs. 1-6 and Supplementary Figs. S1-S2 pixel
for pixel. The differences are in model fits that are not bitwise repeatable. In the BoTorch refit, one of
the twenty random splits (split 0, RBF kernel) gave a test R2 for emission energy of 0.84 instead of 0.91,
which changes panel a of Fig. 7 slightly; the other values of that table were identical. Three of 80 values
of the scikit-learn anchor splits differ by at most 0.005, and 11 of 132 Sobol indices of stage 08 by at
most 0.0002.

## Notes

The scripts were assembled from the recorded analysis cells in the order in which they were run. File paths
were replaced by the settings in `src/config.py`, the parts of three cells that were stopped or failed during
the analysis and a check of literature records were left out, and each figure script holds the final version
of its figure code. Otherwise the
code is as it was run, so some stages print checks that were made along the way, and a few write small
preview images to `data/derived/`.
