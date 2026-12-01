"""
Utilities for quantifying how well a set of sampled head points covers a surface mesh.

Used to visualize regions of a skin surface that are under-sampled (far from any head point) or
over-sampled (many head points clustered together), to guide head point acquisition for
registration refinement.
"""

from __future__ import annotations

import typing as tp

from matplotlib.colors import LinearSegmentedColormap, to_rgb
import numpy as np
from scipy.spatial import cKDTree


HeadPointCoverageMetric = tp.Literal['distance', 'density']


def computeHeadPointCoverage(vertices: np.ndarray,
                             points: np.ndarray,
                             metric: HeadPointCoverageMetric,
                             densitySigma: float = 10.,
                             densityTruncateAtNSigma: float = 3.) -> np.ndarray:
    """
    Compute a per-vertex head point coverage metric.

    :param vertices: (N, 3) array of surface vertex coordinates
    :param points: (M, 3) array of head point coordinates, in the same space as vertices
    :param metric:
        - 'distance': Euclidean distance from each vertex to the nearest head point.
        - 'density': Gaussian kernel sum ``sum_j exp(-d_ij^2 / (2 sigma^2))`` over head points j,
          truncated at ``densityTruncateAtNSigma * sigma``. Approximately "effective number of points
          within ~sigma".
    :param densitySigma: Gaussian kernel standard deviation (same units as coordinates)
    :param densityTruncateAtNSigma: ignore point contributions beyond this many sigma
    :return: (N,) array of metric values. If there are no points, distance is inf and density is 0.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    nVertices = vertices.shape[0]

    if points.size == 0:
        match metric:
            case 'distance':
                return np.full(nVertices, np.inf)
            case 'density':
                return np.zeros(nVertices)
            case _:
                raise NotImplementedError(f'Unexpected metric: {metric}')

    pointsTree = cKDTree(points)

    match metric:
        case 'distance':
            dists, _ = pointsTree.query(vertices, k=1)
            return dists

        case 'density':
            verticesTree = cKDTree(vertices)
            # note: use 'ndarray' output rather than a sparse matrix so that pairs with exactly
            # zero distance (e.g. point coincident with a vertex) are not dropped as implicit zeros
            pairs = verticesTree.sparse_distance_matrix(
                pointsTree,
                max_distance=densityTruncateAtNSigma * densitySigma,
                output_type='ndarray')
            weights = np.exp(-pairs['v'] ** 2 / (2 * densitySigma ** 2))
            return np.bincount(pairs['i'], weights=weights, minlength=nVertices)

        case _:
            raise NotImplementedError(f'Unexpected metric: {metric}')


def makeCoverageColormap(colors: tp.Sequence[str | tuple[float, float, float]],
                         baseColor: str | tuple[float, float, float],
                         strength: float = 1.,
                         startFraction: float = 0.,
                         name: str = 'headPtCoverage') -> LinearSegmentedColormap:
    """
    Build a smooth colormap for overlaying a coverage metric on a surface normally drawn in `baseColor`.

    :param colors: colormap colors from low to high; first is typically `baseColor`
    :param baseColor: color that `strength` blends toward (e.g. normal skin color)
    :param strength: 0 to 1; each color is blended toward baseColor by (1 - strength)
    :param startFraction: 0 to <1; first color is held constant from 0 up to this fraction of the color range,
        with remaining colors spread evenly over the rest, to focus dynamic range on larger values
    """
    if not 0. <= startFraction < 1.:
        raise ValueError(f'startFraction must be in [0, 1), got {startFraction}')
    baseRGB = np.asarray(to_rgb(baseColor))
    blended = [tuple(baseRGB + strength * (np.asarray(to_rgb(c)) - baseRGB)) for c in colors]
    n = len(blended) - 1
    stops = [(startFraction + (1. - startFraction) * i / n, c) for i, c in enumerate(blended)]
    if startFraction > 0:
        stops.insert(0, (0., blended[0]))
    return LinearSegmentedColormap.from_list(name, stops)
