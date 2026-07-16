import numpy as np

# the .mat files don't ship a wavelength vector, so this reconstructs one:
# AVIRIS is 224 bands, ~400-2500nm. sources disagree on exactly which 24 bands
# the "corrected" 200-band product removes, this is the set that makes the
# arithmetic work out (224-24=200). treat everything here as approximate.
REMOVED_BANDS_1INDEXED = list(range(104, 109)) + list(range(150, 164)) + list(range(220, 225))
assert len(REMOVED_BANDS_1INDEXED) == 24

_all_224 = np.arange(1, 225)
KEPT_BANDS_1INDEXED = np.array([b for b in _all_224 if b not in REMOVED_BANDS_1INDEXED])
assert len(KEPT_BANDS_1INDEXED) == 200

_wavelengths_224 = np.linspace(400, 2500, 224)  # nm, approximate linear axis
WAVELENGTH_NM = _wavelengths_224[KEPT_BANDS_1INDEXED - 1]  # corrected-band index -> approx nm


if __name__ == "__main__":
    print(WAVELENGTH_NM[0], WAVELENGTH_NM[199])
