# Set the project root directory (where all scripts and analysis data are located)
import numpy as np

def circular_dist(angles1, angles2):
    """
    compute circular distance between 2 angles (in rads)
    """    
    return np.pi - abs(np.pi - abs(angles1 - angles2))

def circmedian(angs):
    """
    compute circular median of phase distribution (in rads)
    """    
    pdists = angs[np.newaxis, :] - angs[:, np.newaxis]
    pdists = (pdists + np.pi) % (2 * np.pi) - np.pi
    pdists = np.abs(pdists).sum(1)
    return angs[np.argmin(pdists)]

def circ_dist(point, data_pts, r):
    min_dists = []
    for data in data_pts:
        min_dist = np.min([np.abs(point - data), r - np.abs(point - data)])
        min_dists.append(min_dist)
    return min_dists