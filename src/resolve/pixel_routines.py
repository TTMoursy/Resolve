import numpy as np
from numba import njit

@njit
def split(pixel_to_split, uniq):
    return np.concatenate((
        uniq[np.isin(uniq, pixel_to_split, assume_unique=True, invert=True)],
        4*pixel_to_split + np.arange(4)
    ))

@njit
def combine(pixel_to_combine, uniq):
    pixels_to_remove = (pixel_to_combine // 4 ) * 4 + np.arange(4)
    return np.concatenate((
        uniq[np.isin(uniq, pixels_to_remove, assume_unique=True, invert=True)],
        np.array([pixel_to_combine // 4])
    ))

@njit
def get_available_pixels_for_combining(uniq):
    clusters = (uniq[uniq > 15] // 4) * 4
    return np.unique(clusters[(clusters[:,None] == clusters[None]).sum(0) == 4])

@njit
def rasterize(uniq_in, P_in):
    RASTERIZE_NSIDE = 8
    sort = np.argsort(uniq_in)
    nsides = 2**np.floor(np.log2(uniq_in[sort]/4)/2)
    num_steps_in_resolution = np.log2(RASTERIZE_NSIDE/nsides)
    num_subpixels = 4**num_steps_in_resolution
    num_subpixels = np.where(num_subpixels > 1, num_subpixels, 1).astype(np.int64)
    U = np.array([0])
    for i,uniq in enumerate(uniq_in[sort]):
        if uniq < 16*RASTERIZE_NSIDE**2:
            U = np.append(U, (uniq*num_subpixels[i] + np.arange(num_subpixels[i])).astype(np.int64))
        else:
            U = np.append(U, np.array([uniq]))
    P = np.repeat(P_in[sort], np.round(num_subpixels).astype(np.int64))
    return U[1:], P, sort, num_subpixels
