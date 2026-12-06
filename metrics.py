# Adapted from Gil-Tak Kong (NEWMMF): https://github.com/gil-takkong/newmmf

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Image quality metrics for 8-bit grayscale images.

  - psnr: peak signal-to-noise ratio (dB), data range 255
  - ssim: structural similarity (scikit-image), data range 255
  - epi:  edge preservation index (Sattar et al., 1997)
  - gmsd: gradient magnitude similarity deviation (Xue et al., 2014)
"""

import math

import numpy as np
from scipy.ndimage import convolve
from skimage.metrics import structural_similarity as _skim_ssim


def psnr(clean, restored):
    """PSNR (dB) for 8-bit grayscale images. data_range=255.

    The MSE is taken over all pixels in float64; 100.0 is returned if the
    MSE is zero.
    """
    c = clean.astype(np.float64)
    r = restored.astype(np.float64)
    mse = np.mean((c - r) ** 2)
    if mse == 0.0:
        return 100.0
    return 10.0 * np.log10(255.0 ** 2 / mse)


def ssim(clean, restored):
    """SSIM for 8-bit grayscale images. data_range=255.

    skimage.metrics.structural_similarity with data_range=255 and all other
    arguments at their scikit-image 0.22.0 defaults: 7x7 uniform window,
    sample covariance, K1 = 0.01, K2 = 0.03, reflect mode, and the mean of
    the SSIM map cropped by 3 pixels at every border.

    The restored image is rounded before the uint8 conversion, matching
    to_uint8(). Callers normally pass an already-quantized uint8 array, in
    which case this is a no-op.
    """
    return _skim_ssim(
        clean.astype(np.uint8),
        np.clip(np.round(restored), 0, 255).astype(np.uint8),
        data_range=255,
    )


_LAP = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def epi(ref, test):
    """Edge Preservation Index (Sattar et al., 1997).

    Correlation of the mean-removed Laplacian responses of the two images;
    the Laplacian kernel [[0,1,0],[1,-4,1],[0,1,0]] is applied with
    scipy.ndimage.convolve, mode 'reflect'. Higher is better (1 for identical
    images).
    """
    a = convolve(ref.astype(np.float64), _LAP, mode="reflect")
    b = convolve(test.astype(np.float64), _LAP, mode="reflect")
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


_HX = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64) / 3.0
_HY = _HX.T


def gmsd(ref, test, T=170.0):
    """Gradient Magnitude Similarity Deviation (Xue et al., IEEE TIP 2014).

    Both images are averaged with a 2x2 mean filter (reflect) and subsampled
    with [::2, ::2]; gradient magnitudes are computed with Prewitt kernels
    divided by 3 (reflect). The result is the population standard deviation
    of the GMS map (2 gr gt + T) / (gr^2 + gt^2 + T) with T = 170. Lower is
    better (0 for identical images). The boundary handling differs slightly
    from the authors' MATLAB code (conv2 'same').
    """
    def down(x):
        x = x.astype(np.float64)
        k = np.ones((2, 2)) / 4.0
        return convolve(x, k, mode="reflect")[::2, ::2]
    r, t = down(ref), down(test)
    gr = np.sqrt(convolve(r, _HX, mode="reflect") ** 2 + convolve(r, _HY, mode="reflect") ** 2)
    gt = np.sqrt(convolve(t, _HX, mode="reflect") ** 2 + convolve(t, _HY, mode="reflect") ** 2)
    gms = (2 * gr * gt + T) / (gr ** 2 + gt ** 2 + T)
    return float(gms.std())
