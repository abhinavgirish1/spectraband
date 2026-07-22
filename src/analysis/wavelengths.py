from pathlib import Path

import numpy as np

# Authoritative per-band wavelength calibration for the Indian Pines cube.
#
# Source: the original JPL/AVIRIS spectral calibration that shipped with the
# scene, "Calibration_Information_for_220_Channel_Data_Band_Set.txt" (Purdue
# PURR, doi:10.4231/R7RX991C). These are the measured band-centre wavelengths,
# not a reconstruction -- earlier versions of this file linearly interpolated
# 400-2500nm because the .mat product carries no wavelength vector; that was
# accurate to ~10-30nm in the SWIR and is now replaced with the real numbers.
#
# The file lists 224 AVIRIS bands. Four (1, 33, 97, 161) were "not used - the
# band was all 0's", leaving the 220 data channels. The distributed "corrected"
# 200-band product then drops 20 water-absorption / low-SNR channels (verified
# against the file: 104-108 sit on the ~1400nm water band, 150-163 on the
# ~1900nm water band, 220 is the noisy SWIR edge). Removing those 20 from the
# 220 leaves the 200 bands in cube order.
#
# Two faithfully-preserved quirks of the source file: the wavelength axis is
# NOT monotonic (AVIRIS's four spectrometers overlap, so e.g. band 32->34 steps
# 696.5 -> 686.9nm), and data channels 191-192 (2260/2270nm) are listed out of
# sequence between 190 (2202nm) and 193 (2232nm). Both are JPL's values, kept
# as-is rather than "corrected".

CALIBRATION_FILE = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "Calibration_Information_for_220_Channel_Data_Band_Set.txt"
)

# data-channel numbers (1..220) dropped to get the corrected 200-band product
REMOVED_CHANNELS_1INDEXED = sorted(
    set(range(104, 109)) | set(range(150, 164)) | {220}
)
assert len(REMOVED_CHANNELS_1INDEXED) == 20


def _parse_calibration(path):
    # each data row is: AVIRIS_band  data_channel  centre_nm  FWHM_nm  ...
    # "(not used ...)" rows have no data channel and are skipped.
    channel_nm, channel_fwhm = {}, {}
    for line in Path(path).read_text().splitlines():
        if "not used" in line:
            continue
        tok = line.split()
        if len(tok) < 4:
            continue
        try:
            channel, centre, fwhm = int(tok[1]), float(tok[2]), float(tok[3])
        except ValueError:
            continue
        if 1 <= channel <= 220 and 350.0 < centre < 2600.0:
            channel_nm[channel] = centre
            channel_fwhm[channel] = fwhm
    if len(channel_nm) != 220:
        raise ValueError(f"expected 220 data channels, parsed {len(channel_nm)} from {path}")
    return channel_nm, channel_fwhm


_channel_nm, _channel_fwhm = _parse_calibration(CALIBRATION_FILE)

KEPT_CHANNELS_1INDEXED = np.array(
    [c for c in range(1, 221) if c not in set(REMOVED_CHANNELS_1INDEXED)]
)
assert len(KEPT_CHANNELS_1INDEXED) == 200

# cube band index 0..199 -> measured band-centre wavelength (nm)
WAVELENGTH_NM = np.array([_channel_nm[c] for c in KEPT_CHANNELS_1INDEXED])
# cube band index 0..199 -> band width (FWHM, nm)
FWHM_NM = np.array([_channel_fwhm[c] for c in KEPT_CHANNELS_1INDEXED])
assert WAVELENGTH_NM.shape == (200,)


if __name__ == "__main__":
    print(f"band 0   -> {WAVELENGTH_NM[0]:.2f} nm")
    print(f"band 199 -> {WAVELENGTH_NM[-1]:.2f} nm")
    print(f"monotonic increasing: {bool(np.all(np.diff(WAVELENGTH_NM) > 0))}")
