# Adapted from Gil-Tak Kong (NEWMMF): https://github.com/gil-takkong/newmmf

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimental protocol shared by every script.

  - repository root and relative data / result paths
  - the standard images and BSD68
  - noise densities and the 20 noise seeds
  - the compared methods with the parameter settings of the paper
  - the sharding rule used for parallel runs

All scripts call use_repository_root() first and then use relative paths
(data/..., results/...). cv2.imread cannot open non-ASCII absolute paths on
Windows, and relative paths avoid this.
"""

import os
from collections import OrderedDict

import numpy as np

from .utils import to_uint8
from .newmmf import run_newmmf

# ============================================================
# Paths
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def use_repository_root():
    """Change the working directory to the repository root."""
    os.chdir(ROOT)


IMAGE_DIR = os.path.join("data", "images")
BSD68_DIR = os.path.join("data", "BSD68")
RESULTS_DIR = "results"


def results_dir(name):
    """results/<name>, relative to the repository root."""
    return os.path.join(RESULTS_DIR, name)


# ============================================================
# Images
# ============================================================
# Processing order of the standard images (the order used for the paper runs)
STANDARD_IMAGE_FILES = OrderedDict([
    ("Barbara", "Barbara.jpg"),
    ("Baboon", "Baboon.tiff"),
    ("Peppers", "Peppers.tiff"),
])


def list_images(directory):
    """Sorted paths of the image files in a directory."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    if not os.path.isdir(directory):
        return []
    return sorted(os.path.join(directory, f) for f in os.listdir(directory)
                  if f.lower().endswith(exts))


def standard_items():
    """[('standard', name, path)] in STANDARD_IMAGE_FILES order."""
    return [("standard", name, os.path.join(IMAGE_DIR, fn))
            for name, fn in STANDARD_IMAGE_FILES.items()]


def bsd68_items():
    """[('bsd68', name, path)] for test001 ... test068."""
    return [("bsd68", os.path.splitext(os.path.basename(p))[0], p)
            for p in list_images(BSD68_DIR)]


def dataset_items(include_standard=True, include_bsd68=True):
    """Standard images first, then BSD68."""
    items = []
    if include_standard:
        items += standard_items()
    if include_bsd68:
        items += bsd68_items()
    return items


def shard(items, shard, nshards):
    """Items whose index in the given list satisfies index % nshards == shard."""
    return [x for k, x in enumerate(items) if k % nshards == shard]


# ============================================================
# Noise densities and seeds
# ============================================================
DENSITIES = (0.5, 0.6, 0.7, 0.8, 0.9)
N_REALIZATIONS = 20

# The 20 seeds were drawn once, without replacement, from SEED_MIN..SEED_MAX
# with default_rng(SEED_PICK) and sorted. Realization k uses SEEDS[k] for
# every image and every density.
SEED_MIN = 0
SEED_MAX = 1000
SEED_PICK = 20260908
SEEDS = (106, 167, 196, 211, 216, 300, 372, 396, 405, 518,
         554, 632, 638, 641, 683, 751, 859, 902, 909, 946)


def draw_seeds(n=N_REALIZATIONS):
    """Recompute the seed list (tests/selftest.py checks that it equals SEEDS)."""
    rng = np.random.default_rng(SEED_PICK)
    pool = np.arange(SEED_MIN, SEED_MAX + 1)
    return sorted(int(v) for v in rng.choice(pool, size=n, replace=False))


# ============================================================
# Methods
# ============================================================
METHOD_ORDER = ("ACWMF", "DBA", "NAFSMF", "DAMF", "CA-NGMF", "CA-DLHF",
                "GSR", "NEWMMF")
# Rows of the main comparison; NEWMMF-Phase1 is the Phase 1 output of NEWMMF.
MAIN_LABELS = ("ACWMF", "DBA", "NAFSMF", "DAMF", "CA-NGMF", "CA-DLHF",
               "GSR", "NEWMMF-Phase1", "NEWMMF")


def compared_methods():
    """label -> function(noisy float64 image) with the settings of the paper.

    The explicit keyword values equal the defaults of each function.
    """
    return {
        "NEWMMF":  lambda n: run_newmmf(n),
    }
