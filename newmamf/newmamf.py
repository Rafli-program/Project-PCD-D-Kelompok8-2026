# NEWMAMF: Phase 1 adapted from NEWMMF (Gil-Tak Kong), Phase 2 modified with Adaptive Median Filter (AMF)

import numpy as np
from numba import njit
from .helpers import reflect_index, median_array
from .newmmf import _phase1


@njit(cache=True)
def _phase2_amf(img, noise_mask, h, w, s_max=7):
    src = img.copy()
    result = img.copy()
    vals = np.empty(s_max * s_max, np.float64)

    for x in range(h):
        for y in range(w):
            if not noise_mask[x, y]:
                continue

            s = 3
            while s <= s_max:
                half = s // 2
                cc = 0
                z_min = 1e9
                z_max = -1e9

                for dr in range(-half, half + 1):
                    for dc in range(-half, half + 1):
                        nx = reflect_index(x + dr, h)
                        ny = reflect_index(y + dc, w)
                        v = src[nx, ny]
                        vals[cc] = v
                        if v < z_min:
                            z_min = v
                        if v > z_max:
                            z_max = v
                        cc += 1

                z_med = median_array(vals, cc)

                if (z_med - z_min > 0.0) and (z_med - z_max < 0.0):
                    result[x, y] = z_med
                    break
                else:
                    if s + 2 > s_max:
                        result[x, y] = z_med
                        break
                    s += 2

    return result


@njit(cache=True)
def _amf_conventional(img, h, w, s_max=7):
    src = img.copy()
    result = img.copy()
    vals = np.empty(s_max * s_max, np.float64)

    for x in range(h):
        for y in range(w):
            s = 3
            z_xy = src[x, y]
            while s <= s_max:
                half = s // 2
                cc = 0
                z_min = 1e9
                z_max = -1e9

                for dr in range(-half, half + 1):
                    for dc in range(-half, half + 1):
                        nx = reflect_index(x + dr, h)
                        ny = reflect_index(y + dc, w)
                        v = src[nx, ny]
                        vals[cc] = v
                        if v < z_min:
                            z_min = v
                        if v > z_max:
                            z_max = v
                        cc += 1

                z_med = median_array(vals, cc)

                if (z_med - z_min > 0.0) and (z_med - z_max < 0.0):
                    if (z_xy - z_min > 0.0) and (z_xy - z_max < 0.0):
                        result[x, y] = z_xy
                    else:
                        result[x, y] = z_med
                    break
                else:
                    if s + 2 > s_max:
                        result[x, y] = z_med
                        break
                    s += 2

    return result


def run_newmamf(noisy, s_max=7, return_phases=False):
    h, w = noisy.shape
    img_f = noisy.astype(np.float64)
    noise_mask = (img_f == 0.0) | (img_f == 255.0)
    s1 = _phase1(img_f, noise_mask, h, w)
    s2 = _phase2_amf(s1, noise_mask, h, w, s_max=s_max)
    if return_phases:
        return s1, s2
    return s2


def run_amf(noisy, s_max=7):
    h, w = noisy.shape
    img_f = noisy.astype(np.float64)
    return _amf_conventional(img_f, h, w, s_max=s_max)