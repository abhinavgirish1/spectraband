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

Baseline (all 200 bands, mean ± std over 3 seeds):

| OA | AA | Kappa |
|---|---|---|
| 0.650 ± 0.026 | 0.599 ± 0.017 | 0.607 ± 0.028 |

Band-count study: 10 band counts (k = 200 down to 5) x 3 selection methods (mutual
information, uniform subsampling, redundancy-penalized MI) x 3 seeds, 90 runs
total, same split and checkpointing logic applied every time.

## Findings & results

![Accuracy vs bands retained](notebooks/band_study_curve.png)

| k | MI (OA) | Uniform (OA) | Redundancy-penalized MI (OA) | Winner |
|---|---|---|---|---|
| 200 | 0.650 ± 0.026 | 0.650 ± 0.026 | 0.650 ± 0.026 | tie, identical band set |
| 150 | 0.661 ± 0.012 | 0.633 ± 0.006 | 0.698 ± 0.008 | redundancy-penalized MI |
| 100 | 0.659 ± 0.026 | 0.691 ± 0.021 | 0.664 ± 0.019 | uniform |
| 75  | 0.652 ± 0.021 | 0.681 ± 0.035 | 0.682 ± 0.020 | redundancy-penalized MI (~tie) |
| 50  | 0.679 ± 0.015 | 0.708 ± 0.023 | 0.665 ± 0.016 | uniform |
| 30  | 0.652 ± 0.011 | 0.693 ± 0.016 | 0.645 ± 0.008 | uniform |
| 20  | 0.662 ± 0.003 | 0.692 ± 0.003 | 0.637 ± 0.010 | uniform |
| 15  | 0.640 ± 0.034 | 0.693 ± 0.022 | 0.642 ± 0.024 | uniform |
| 10  | 0.662 ± 0.013 | 0.712 ± 0.003 | 0.663 ± 0.020 | uniform (best overall) |
| 5   | 0.610 ± 0.005 | 0.542 ± 0.012 | 0.581 ± 0.009 | MI |

There's a real crossover, and it's a win, not just a cheaper option. The best
result in the whole sweep is uniform subsampling at k=10 (OA 0.712 ± 0.003), which
beats the full 200-band model (0.650) by 6.2 points using 5% of the bands. Fewer
bands seems to regularize a ~37k-param model against ~6.3k training pixels better
than feeding it the full 200 dimensions does.

Naive beats informed almost everywhere. Uniform wins 7 of 9 non-trivial k values,
consistently by 3-5 points. A first look at why: MI ranks each band on its own, so
its top-k picks end up clustered in a couple of correlated spectral regions instead
of spread out. At k=10 the MI and uniform band sets share zero bands in common
(0/10 overlap), only 3/20 at k=20, a known failure mode of greedy univariate filter
selection where each additional pick adds less new information than its individual
score suggests.

That explanation predicts something testable: a redundancy-penalized ranking
(pick the band with the best MI minus its correlation with what's already
selected, a cheap version of mRMR) should close most of the gap with uniform. It
doesn't. It beats plain MI at only 5 of 9 k values and beats uniform at only 3 of
9, mostly at the higher k values where the field is close together anyway. In the
actual sweet spot (k=10 through k=30) it sits right next to plain MI, sometimes
below it. So the redundancy story is real (the overlap numbers hold) but isn't the
whole explanation. The more likely second factor: the CNN's conv kernels are meant
to detect local spectral shape, and uniform subsampling keeps every pick evenly
spaced in wavelength, so a kernel sliding over the reduced input still sees a
coherent, if downsampled, version of the real spectral curve. MI-based selection
(with or without the redundancy penalty) has no constraint on spacing, so the
reduced spectrum it produces can jump between unrelated regions from one position
to the next, a fixed-size kernel over that isn't looking at a coherent local
neighbourhood anymore even though every individual band is informative. Not tested
directly here, but it's the more likely remaining explanation given the mrmr result.

The one place MI wins, k=5, has a physical explanation. Uniform's fixed grid at k=5
has to include bands 0 and 199, the spectral edges, typically the lowest-SNR bands
in an AVIRIS-derived cube. At k=5 there's no room left to absorb a bad pick. MI
never ranks a low-SNR band highly, at any k.

Which wavelengths does MI select? The `.mat` product carries no wavelength vector,
but the original JPL/AVIRIS spectral calibration that shipped with the scene does
(`data/Calibration_Information_for_220_Channel_Data_Band_Set.txt`, Purdue PURR
doi:10.4231/R7RX991C). The x-axis below uses those measured band-centre wavelengths
directly, so the nanometer values are authoritative sensor calibration rather than a
reconstruction. (Two faithfully-preserved quirks of the source: the axis isn't
strictly monotonic, since AVIRIS's four spectrometers overlap, and channels 191-192
are listed slightly out of sequence.)

![MI score vs wavelength](notebooks/band_wavelength_curve.png)

The top 20 MI-ranked bands (mean across 3 seeds) cluster into three groups that all
make physical sense: ~420-687nm (visible, including the vegetation red edge around
687nm), ~1472-1482nm (the shoulder of the ~1450nm leaf-water absorption feature),
and ~1591-2311nm (14 of the 20 bands, concentrated around the ~2100-2300nm
lignin/cellulose absorption window that published crop-residue and
tillage-intensity indices are built on). That last group lines up with the earlier
finding that this model struggles most on classes that differ specifically in
surface crop residue, which is exactly what tillage intensity changes.
