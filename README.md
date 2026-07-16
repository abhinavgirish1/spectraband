# spectraband

## What is this project

How much spectral redundancy is there in a hyperspectral cube, and does informed
band selection actually beat naive subsampling? A 1D CNN classifies pixels in the
Indian Pines hyperspectral dataset (145x145, 200 usable bands, 16 classes), trained
under a spatially disjoint train/val/test split so the reported accuracy isn't
inflated by near-duplicate pixels leaking across train and test.

Two questions drive it: where's the accuracy-vs-band-count knee (how many bands do
you actually need), and does picking bands by mutual information actually beat just
subsampling uniformly across the spectrum.

## Features

Method, briefly:
- Spatially disjoint split: tiles assigned whole to train/val/test, buffer zone
  eroded at every boundary, not a random pixel split.
- 14 of 16 classes. Alfalfa and Oats are each confined to a single spatial tile at
  this tile size, so no disjoint split can ever give them test coverage. Excluded
  and reported as such.
- 1D CNN over the spectral axis only, no spatial context: 3 Conv1d blocks, global
  average pool, linear head, about 37.5k params.
- Checkpoint picked by validation accuracy, never test accuracy.
- OA, AA, and kappa reported together, since Indian Pines is class-imbalanced and OA
  alone flatters.

Baseline (all 200 bands):

| OA | AA | Kappa |
|---|---|---|
| 0.6854 | 0.6204 | 0.6460 |

Band-count study: 10 band counts (k = 200 down to 5) x 2 selection methods (mutual
information, uniform subsampling) x 3 seeds, 60 runs total, same split and
checkpointing logic applied every time.

## Findings & results

![Accuracy vs bands retained](notebooks/band_study_curve.png)

| k | MI (OA) | Uniform (OA) | Winner |
|---|---|---|---|
| 200 | 0.650 ± 0.026 | 0.650 ± 0.026 | tie, identical band set |
| 150 | 0.661 ± 0.012 | 0.633 ± 0.006 | MI |
| 100 | 0.659 ± 0.026 | 0.691 ± 0.021 | uniform |
| 75  | 0.652 ± 0.021 | 0.681 ± 0.035 | uniform |
| 50  | 0.679 ± 0.015 | 0.708 ± 0.023 | uniform |
| 30  | 0.652 ± 0.011 | 0.693 ± 0.016 | uniform |
| 20  | 0.662 ± 0.003 | 0.692 ± 0.004 | uniform |
| 15  | 0.640 ± 0.034 | 0.693 ± 0.022 | uniform |
| 10  | 0.662 ± 0.013 | 0.712 ± 0.003 | uniform (best overall) |
| 5   | 0.610 ± 0.005 | 0.542 ± 0.012 | MI |

There's a real crossover, and it's a win, not just a cheaper option. The best
result in the whole sweep is uniform subsampling at k=10 (OA 0.712 ± 0.003), which
beats the full 200-band model (0.650) by 6.2 points using 5% of the bands. Fewer
bands seems to regularize a ~37k-param model against ~6.3k training pixels better
than feeding it the full 200 dimensions does.

Naive beats informed almost everywhere. Uniform wins 7 of 9 non-trivial k values,
consistently by 3-5 points. Mutual information ranks each band on its own, so its
top-k picks end up clustered in a couple of correlated spectral regions instead of
spread out, a known failure mode of greedy univariate filter selection.
Adjacent-band redundancy is exactly what lets uniform coverage substitute for
informed picking here.

The one place MI wins, k=5, has a physical explanation. Uniform's fixed grid at k=5
has to include bands 0 and 199, the spectral edges, typically the lowest-SNR bands
in an AVIRIS-derived cube. At k=5 there's no room left to absorb a bad pick. MI
never ranks a low-SNR band highly, at any k.

Which wavelengths does MI select? The `.mat` files carry no wavelength metadata, so
the x-axis below is a reconstructed, approximate calibration (linear interpolation
across AVIRIS's nominal 400-2500nm range), not authoritative sensor data.
Region-level conclusions hold up fine under that approximation, individual
nanometer values are less trustworthy.

![MI score vs wavelength](notebooks/band_wavelength_curve.png)

The top 20 MI-ranked bands (mean across 3 seeds) cluster into three groups that all
make physical sense: ~419-692nm (visible, including the vegetation red edge around
692nm), ~1474-1483nm (the shoulder of the ~1450nm leaf-water absorption feature),
and ~1587-2283nm (14 of the 20 bands, concentrated around the ~2100-2300nm
lignin/cellulose absorption window that published crop-residue and
tillage-intensity indices are built on). That last group lines up with the earlier
finding that this model struggles most on classes that differ specifically in
surface crop residue, which is exactly what tillage intensity changes.
