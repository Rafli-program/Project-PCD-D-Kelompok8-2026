# Adapted from Gil-Tak Kong (NEWMMF): https://github.com/gil-takkong/newmmf

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Noise generation and image input/output.

  - add_sp_noise:   Bernoulli salt-and-pepper noise
  - to_uint8:       round, clip to [0, 255] and cast to uint8
  - load_grayscale: read an image and convert it to 8-bit grayscale
  - save_image:     write an 8-bit PNG
  - ensure_dir:     create a directory if it does not exist
"""

import os
import numpy as np
import cv2


# ============================================================
# Noise generation
# ============================================================
def add_sp_noise(img, density, seed):
    """
    Add salt-and-pepper noise per pixel (Bernoulli model).

    rng = np.random.default_rng(seed). Two full-image uniform draws U1 and U2
    are taken in this order. A pixel is corrupted if U1 < density; a corrupted
    pixel becomes 0 if U2 < 0.5 and 255 otherwise. Uncorrupted pixels keep
    their original intensity.

    Args:
        img:     2D grayscale image (uint8 or convertible)
        density: noise density in [0.0, 1.0]
        seed:    seed of the pseudorandom number generator (required)

    Returns:
        noisy:      float64 image, corrupted pixels set to 0 or 255
        known_mask: boolean array, True where the pixel was corrupted
    """
    rng = np.random.default_rng(seed)
    noisy = img.copy().astype(np.float64)
    h, w = img.shape
    mask = rng.random((h, w)) < density
    coin = rng.random((h, w))
    noisy[mask & (coin < 0.5)] = 0.0
    noisy[mask & (coin >= 0.5)] = 255.0
    return noisy, mask


# ============================================================
# I/O helpers
# ============================================================
def to_uint8(img):
    """Round to nearest integer, clip to [0, 255], and cast to uint8.

    Rounding (not truncation) is used so that the float -> 8-bit conversion is
    unbiased. The same conversion is applied to the output of every method
    before it is evaluated.
    """
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def ensure_dir(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def save_image(img, path):
    """Save grayscale image as PNG (8-bit)."""
    cv2.imwrite(path, to_uint8(img))


def load_grayscale(path):
    """Load image and convert to grayscale uint8.

    The image is read as a color image and converted with
    cv2.COLOR_BGR2GRAY (0.299 R + 0.587 G + 0.114 B, rounded to 8 bits).

    cv2.imread cannot open non-ASCII absolute paths on Windows; the scripts
    therefore change to the repository root and pass relative paths.
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
